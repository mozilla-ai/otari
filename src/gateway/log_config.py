import copy
import logging
from collections.abc import Sequence
from typing import Any

from rich.console import Console
from rich.logging import RichHandler

from gateway.secret_shapes import mask_credentials

logger = logging.getLogger("gateway")

_MAX_LOGGED_TOOL_NAMES = 50

# Not ``[redacted]``: the handler renders Rich markup, which would read that as
# a style tag and print nothing.
_LOG_PLACEHOLDER = "<redacted>"


def format_tool_names_for_log(names: Sequence[str]) -> str:
    shown = sorted(names)[:_MAX_LOGGED_TOOL_NAMES]
    if len(names) > _MAX_LOGGED_TOOL_NAMES:
        shown.append("...")
    return ", ".join(shown)


class CredentialMaskingFilter(logging.Filter):
    """Mask credentials in a record's message and traceback before any handler prints them.

    A provider's error can echo the request back, credentials included, and the
    gateway logs provider errors verbatim. A traceback keeps its rich rendering
    unless masking changed its text.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        masked = mask_credentials(message, _LOG_PLACEHOLDER)
        if masked != message and not _mask_args(record):
            record.msg, record.args = masked, None
        if record.exc_info and record.exc_info[1] is not None:
            text = logging.Formatter().formatException(record.exc_info)
            masked_text = mask_credentials(text, _LOG_PLACEHOLDER)
            if masked_text != text:
                record.exc_info, record.exc_text = None, masked_text
        return True


def _mask_args(record: logging.LogRecord) -> bool:
    """Mask a record's string arguments in place, when that alone masks its message.

    Keeps the arguments a formatter unpacks: uvicorn's access log reads the
    client, method and path back out of ``record.args``.
    """
    if not isinstance(record.msg, str) or not isinstance(record.args, tuple):
        return False
    args = tuple(mask_credentials(arg, _LOG_PLACEHOLDER) if isinstance(arg, str) else arg for arg in record.args)
    try:
        message = record.msg % args
    except (TypeError, ValueError):
        return False
    if mask_credentials(message, _LOG_PLACEHOLDER) != message:
        return False
    record.args = args
    return True


class ProbeAccessFilter(logging.Filter):
    """Drop uvicorn's access line for a successful request to a health probe path.

    A container's health check asks every 30 seconds, and its lines push
    everything else, the first start's setup link included, off the screen. A
    probe that fails is still logged.
    """

    def __init__(self, paths: tuple[str, ...]) -> None:
        super().__init__()
        self._paths = frozenset(paths)

    def filter(self, record: logging.LogRecord) -> bool:
        # uvicorn's access record: (client, method, path with query, HTTP version, status).
        args = record.args
        if not isinstance(args, tuple) or len(args) < 5:
            return True
        path, status = args[2], args[4]
        if not isinstance(path, str) or not isinstance(status, int):
            return True
        return status >= 400 or path.partition("?")[0] not in self._paths


# uvicorn's access record: ``(client, method, path with query, HTTP version, status)``.
_ACCESS_MESSAGE = '%s - "%s %s HTTP/%s" %d'
# ``%.0s`` takes the emptied client argument and prints nothing, so the tuple keeps its five items.
_ACCESS_MESSAGE_WITHOUT_CLIENT = '%.0s"%s %s HTTP/%s" %d'
_ACCESS_FORMAT_WITHOUT_CLIENT = '%(levelprefix)s "%(request_line)s" %(status_code)s'


class ClientAddressFilter(logging.Filter):
    """Empty the caller's address in uvicorn's access record, which keeps its five arguments.

    A person's IP address is stored only with their consent, and a log line is
    stored too. Set on the ``uvicorn.access`` logger, not on a handler, because
    a logger's filter runs before every handler: one attached later, such as an
    OpenTelemetry exporter that reads the formatted message, never sees the
    address either.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if record.msg == _ACCESS_MESSAGE and isinstance(args, tuple) and len(args) == 5:
            record.msg = _ACCESS_MESSAGE_WITHOUT_CLIENT
            record.args = ("", *args[1:])
        return True


def uvicorn_log_config(level: int = logging.INFO, probe_paths: tuple[str, ...] = ()) -> dict[str, Any]:
    """uvicorn's own logging config, with its handlers masking credentials as the gateway's does.

    uvicorn's loggers print through handlers of their own, so the gateway
    handler's filter never sees them, and an access log line carries the query
    string.

    uvicorn's lifecycle lines ("Started server process", "Application startup
    complete") repeat what the gateway says itself at startup, so they print
    only when ``level`` is DEBUG, and so do the access lines of successful
    requests to ``probe_paths``. Its warnings, errors and every other access
    line are unchanged, except that no access line carries the caller's address.
    """
    from uvicorn.config import LOGGING_CONFIG

    config = copy.deepcopy(LOGGING_CONFIG)
    config.setdefault("filters", {})["mask_credentials"] = {"()": CredentialMaskingFilter}
    config["filters"]["no_client_address"] = {"()": ClientAddressFilter}
    config["loggers"]["uvicorn.access"].setdefault("filters", []).append("no_client_address")
    config["formatters"]["access"]["fmt"] = _ACCESS_FORMAT_WITHOUT_CLIENT
    for handler in config["handlers"].values():
        handler.setdefault("filters", []).append("mask_credentials")
    if level > logging.DEBUG:
        for name in ("uvicorn", "uvicorn.error"):
            config["loggers"][name]["level"] = "WARNING"
        if probe_paths:
            config["filters"]["probes"] = {"()": ProbeAccessFilter, "paths": probe_paths}
            config["handlers"]["access"]["filters"].append("probes")
    return config


def _log_console() -> Console:
    """Return the console used by the active RichHandler, or a stderr fallback."""
    for handler in logger.handlers:
        if isinstance(handler, RichHandler):
            return handler.console
    return Console(stderr=True)


def log_secret(message: str, secret: str, *, level: int = logging.WARNING) -> None:
    """Log a message, then emit a secret value on its own unbroken line.

    RichHandler hard-wraps long tokens within its narrow message column, which
    splits a value like an API key across multiple physical lines and makes it
    impossible to copy reliably from container logs. We log the contextual
    message normally, then write the secret through a soft-wrapping console so
    it stays on a single line that can be copied verbatim.
    """
    logger.log(level, message)
    if not logger.isEnabledFor(level):
        return
    _log_console().print(secret, soft_wrap=True, crop=False, highlight=False, markup=False)


def log_plain(*lines: str, level: int = logging.INFO) -> None:
    """Print lines as they are, with no timestamp, level or source columns, when ``level`` is enabled.

    For the few lines a person reads at startup, such as where the gateway is
    running. They bypass the credential filter, as :func:`log_secret` does, so
    the setup link survives; pass nothing here that should have been masked.
    """
    if not logger.isEnabledFor(level):
        return
    console = _log_console()
    for line in lines:
        console.print(line, soft_wrap=True, crop=False, highlight=False, markup=False)


def setup_logger(
    level: int = logging.WARNING,
    rich_tracebacks: bool = True,
    log_format: str | None = None,
    propagate: bool = False,
    **kwargs: Any,
) -> None:
    """Configure the gateway logger with the specified settings.

    Args:
        level: The logging level to use (default: logging.INFO)
        rich_tracebacks: Whether to enable rich tracebacks (default: True)
        log_format: Optional custom log format string
        propagate: Whether to propagate logs to parent loggers (default: False)
        **kwargs: Additional keyword arguments to pass to RichHandler

    """
    logger.setLevel(level)
    logger.propagate = propagate

    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # The source column takes a third of an 80-column container log and wraps
    # every message beside it, so it is kept for debugging.
    kwargs.setdefault("show_path", level <= logging.DEBUG)
    handler = RichHandler(rich_tracebacks=rich_tracebacks, markup=True, **kwargs)
    handler.addFilter(CredentialMaskingFilter())

    if log_format:
        formatter = logging.Formatter(log_format)
        handler.setFormatter(formatter)

    logger.addHandler(handler)

    # A library logger with no handler of its own (any-llm, httpx) prints through the last resort.
    last_resort = logging.lastResort
    if last_resort is not None and not any(isinstance(f, CredentialMaskingFilter) for f in last_resort.filters):
        last_resort.addFilter(CredentialMaskingFilter())


setup_logger()
