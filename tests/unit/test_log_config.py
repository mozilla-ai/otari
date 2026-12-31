import io
import logging
from collections.abc import Iterator

import pytest
from rich.console import Console
from rich.logging import RichHandler

from gateway import log_config

# A token long enough that RichHandler's narrow message column would hard-wrap it.
LONG_SECRET = "gw-0cfzM-l0TufXyaDVCVE8J-P4dIgCle_lF8SVsF45Ty46Os3djCG8RfmLq8O-Mqwl"


@pytest.fixture
def captured_logger() -> Iterator[io.StringIO]:
    """Point the gateway logger at a fixed-width StringIO console (mimics container logs)."""
    buffer = io.StringIO()
    console = Console(file=buffer, width=80)
    logger = log_config.logger
    saved_handlers = logger.handlers[:]
    saved_level = logger.level
    logger.handlers = [RichHandler(console=console, markup=False)]
    logger.setLevel(logging.WARNING)
    try:
        yield buffer
    finally:
        logger.handlers = saved_handlers
        logger.setLevel(saved_level)


def test_log_secret_keeps_value_on_single_unbroken_line(captured_logger: io.StringIO) -> None:
    log_config.log_secret("Save this key now:", LONG_SECRET)

    output = captured_logger.getvalue()
    # The whole secret must appear verbatim (no hard-wrap newlines inserted mid-token).
    assert LONG_SECRET in output
    # And it must occupy its own line with nothing else on it, so it copies cleanly.
    assert any(line.strip() == LONG_SECRET for line in output.splitlines())


def test_log_secret_emits_context_message(captured_logger: io.StringIO) -> None:
    log_config.log_secret("Save this key now:", LONG_SECRET)

    assert "Save this key now:" in captured_logger.getvalue()


def test_log_secret_respects_log_level(captured_logger: io.StringIO) -> None:
    log_config.logger.setLevel(logging.ERROR)

    log_config.log_secret("Save this key now:", LONG_SECRET, level=logging.INFO)

    assert captured_logger.getvalue() == ""


@pytest.fixture
def configured_logger() -> Iterator[io.StringIO]:
    """The gateway logger as ``setup_logger`` builds it, printing to a StringIO console."""
    buffer = io.StringIO()
    logger = log_config.logger
    saved_handlers = logger.handlers[:]
    saved_level = logger.level
    log_config.setup_logger(console=Console(file=buffer, width=240))
    try:
        yield buffer
    finally:
        logger.handlers = saved_handlers
        logger.setLevel(saved_level)


# Built at runtime so no literal credential sits in the repository.
GITHUB_TOKEN = "gho_" + "A1b2" * 9


def test_a_credential_in_a_log_message_is_masked(configured_logger: io.StringIO) -> None:
    log_config.logger.warning("Provider call failed: echoed %s api_key=sk-live-123456789", GITHUB_TOKEN)

    output = configured_logger.getvalue()
    assert GITHUB_TOKEN not in output
    assert "sk-live-123456789" not in output
    assert output.count("<redacted>") == 2


def test_masking_leaves_what_an_operator_debugs_with(configured_logger: io.StringIO) -> None:
    line = "Routed 3f2c9a1b7e8d4c6f to https://api.openai.com/v1 at 9f8e7d6c5b4a39281706f5e4d3c2b1a098765432"

    log_config.logger.warning(line)

    assert line in configured_logger.getvalue()


def test_a_password_in_a_url_is_masked_and_the_host_kept(configured_logger: io.StringIO) -> None:
    log_config.logger.warning("Connecting to postgresql://otari:hunter2@db.internal:5432/otari")

    output = configured_logger.getvalue()
    assert "hunter2" not in output
    assert "postgresql://<redacted>@db.internal:5432/otari" in output


def test_a_credential_in_a_traceback_is_masked(configured_logger: io.StringIO) -> None:
    try:
        raise RuntimeError(f"upstream said {GITHUB_TOKEN}")
    except RuntimeError:
        log_config.logger.exception("Request failed")

    output = configured_logger.getvalue()
    assert GITHUB_TOKEN not in output
    assert "RuntimeError: upstream said <redacted>" in output


def test_log_secret_still_prints_the_one_time_key(configured_logger: io.StringIO) -> None:
    """The bootstrap key is printed on purpose, past the logger and so past the mask."""
    log_config.log_secret("Save this key now:", LONG_SECRET)

    assert any(line.strip() == LONG_SECRET for line in configured_logger.getvalue().splitlines())


def test_a_reference_to_where_a_credential_comes_from_is_kept(configured_logger: io.StringIO) -> None:
    log_config.logger.warning("Name the key it reads (api_key: ${OPENAI_API_KEY})")

    assert "api_key: ${OPENAI_API_KEY}" in configured_logger.getvalue()


# A Mistral-shaped key: 32 characters mixing cases and digits, built at runtime.
MISTRAL_KEY = "Ab3dE" * 6 + "Zz"


@pytest.mark.parametrize(
    "secret",
    ["key-abcdefgh12345678", MISTRAL_KEY],
)
def test_a_key_with_no_vendor_prefix_is_masked(configured_logger: io.StringIO, secret: str) -> None:
    log_config.logger.warning("Provider said: Incorrect API key provided: %s", secret)

    output = configured_logger.getvalue()
    assert secret not in output
    assert "Incorrect API key provided: <redacted>" in output


def test_prose_and_ids_that_look_like_keys_are_kept(configured_logger: io.StringIO) -> None:
    line = (
        "Scheduled key-rotation-schedule for 3f2c9a1b-7e8d-4c6f-9a1b-7e8d4c6f9a1b and 9F8E7D6C5B4A39281706F5E4D3C2B1A0"
    )

    log_config.logger.warning(line)

    assert line in configured_logger.getvalue()


def test_an_access_log_line_is_masked_and_still_formats() -> None:
    """uvicorn's access formatter unpacks ``record.args``, so masking keeps them a tuple."""
    from uvicorn.logging import AccessFormatter

    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        0,
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:5000", "GET", "/api/v1/models?api_key=s3cr3t", "1.1", 200),
        None,
    )

    assert log_config.CredentialMaskingFilter().filter(record)
    line = AccessFormatter('%(client_addr)s - "%(request_line)s" %(status_code)s', use_colors=False).format(record)

    assert "s3cr3t" not in line
    assert line == '127.0.0.1:5000 - "GET /api/v1/models?<redacted> HTTP/1.1" 200 OK'


def _access_line(path: str) -> str:
    from uvicorn.logging import AccessFormatter

    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        0,
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:5000", "GET", path, "1.1", 200),
        None,
    )
    assert log_config.CredentialMaskingFilter().filter(record)
    return AccessFormatter('%(client_addr)s - "%(request_line)s" %(status_code)s', use_colors=False).format(record)


@pytest.mark.parametrize("scope_type", ["api_token", "api_key", "token"])
def test_a_query_value_naming_a_credential_kind_is_kept(scope_type: str) -> None:
    """A value at the end of the path sits next to ``HTTP/1.1``, which is no credential."""
    path = f"/api/v1/scoped-budgets?skip=0&limit=1000&scope_type={scope_type}"

    assert _access_line(path) == f'127.0.0.1:5000 - "GET {path} HTTP/1.1" 200 OK'


@pytest.mark.parametrize("param", ["api_key", "token", "access_token", "password"])
def test_a_credential_query_parameter_is_still_masked(param: str) -> None:
    line = _access_line(f"/api/v1/models?{param}=s3cr3t-12345678")

    assert "s3cr3t" not in line


def test_a_bearer_credential_is_still_masked(configured_logger: io.StringIO) -> None:
    log_config.logger.warning("Upstream echoed Authorization: Bearer %s", "abcdefgh12345678")

    assert "abcdefgh12345678" not in configured_logger.getvalue()


def test_every_uvicorn_handler_masks_credentials(capsys: pytest.CaptureFixture[str]) -> None:
    import logging.config

    config = log_config.uvicorn_log_config()
    assert config["handlers"], "uvicorn ships handlers of its own"
    assert all("mask_credentials" in handler["filters"] for handler in config["handlers"].values())

    loggers = [logging.getLogger(name) for name in config["loggers"]]
    saved = [(each.handlers[:], each.level, each.propagate) for each in loggers]
    try:
        logging.config.dictConfig(config)
        logging.getLogger("uvicorn.error").error("Upstream refused %s", GITHUB_TOKEN)
    finally:
        for each, (handlers, level, propagate) in zip(loggers, saved, strict=True):
            each.handlers, each.level, each.propagate = handlers, level, propagate

    captured = capsys.readouterr()
    assert GITHUB_TOKEN not in captured.err
    assert "Upstream refused <redacted>" in captured.err


def test_a_library_logger_without_a_handler_is_masked(
    configured_logger: io.StringIO, capsys: pytest.CaptureFixture[str]
) -> None:
    """A record no handler takes falls to ``logging.lastResort``, which setup_logger gives the filter."""
    assert logging.lastResort is not None
    record = logging.getLogger("httpx").makeRecord(
        "httpx", logging.WARNING, __file__, 0, "sent %s", (GITHUB_TOKEN,), None
    )

    logging.lastResort.handle(record)

    assert GITHUB_TOKEN not in capsys.readouterr().err


def test_uvicorn_lifecycle_lines_print_only_when_debugging() -> None:
    quiet = log_config.uvicorn_log_config(logging.INFO)["loggers"]
    assert quiet["uvicorn.error"]["level"] == "WARNING"
    # Requests are still logged, and so is anything uvicorn warns about.
    assert quiet["uvicorn.access"]["level"] == "INFO"

    assert log_config.uvicorn_log_config(logging.DEBUG)["loggers"]["uvicorn.error"]["level"] == "INFO"


def test_log_plain_prints_lines_without_columns_or_wrapping(captured_logger: io.StringIO) -> None:
    link = "http://localhost:8000/setup#key=" + LONG_SECRET

    log_config.log_plain("Open this link:", link, level=logging.WARNING)

    assert captured_logger.getvalue() == f"Open this link:\n{link}\n"


def test_log_plain_is_silent_below_the_logger_level(captured_logger: io.StringIO) -> None:
    log_config.log_plain("Otari is running", level=logging.INFO)

    assert captured_logger.getvalue() == ""


def _access_record(path: str, status: int) -> logging.LogRecord:
    return logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        "",
        0,
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:1", "GET", path, "1.1", status),
        None,
    )


def test_successful_health_probes_leave_the_access_log_and_nothing_else_does() -> None:
    probes = ("/api/v1/health", "/api/v1/health/readiness")
    config = log_config.uvicorn_log_config(logging.INFO, probe_paths=probes)
    assert "probes" in config["handlers"]["access"]["filters"]
    assert "probes" not in config["handlers"]["default"]["filters"]
    probe_filter = log_config.ProbeAccessFilter(probes)

    assert probe_filter.filter(_access_record("/api/v1/health", 200)) is False
    assert probe_filter.filter(_access_record("/api/v1/health/readiness?verbose=1", 200)) is False
    # A failing probe, and every other request, is still logged.
    assert probe_filter.filter(_access_record("/api/v1/health/readiness", 503)) is True
    assert probe_filter.filter(_access_record("/api/v1/models", 200)) is True
    assert probe_filter.filter(_access_record("/api/v1/healthy", 200)) is True


def test_debug_level_logs_health_probes_too() -> None:
    config = log_config.uvicorn_log_config(logging.DEBUG, probe_paths=("/api/v1/health",))

    assert "probes" not in config["handlers"]["access"]["filters"]


class _Collected(logging.Handler):
    """A handler attached after the config, as an OpenTelemetry exporter is, keeping each message."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def test_no_access_line_carries_the_callers_address(capsys: pytest.CaptureFixture[str]) -> None:
    import logging.config

    config = log_config.uvicorn_log_config()
    loggers = [logging.getLogger(name) for name in config["loggers"]]
    saved = [(each.handlers[:], each.level, each.propagate, each.filters[:]) for each in loggers]
    access = logging.getLogger("uvicorn.access")
    exported = _Collected()
    try:
        logging.config.dictConfig(config)
        access.addHandler(exported)
        access.info('%s - "%s %s HTTP/%s" %d', "203.0.113.7:51234", "GET", "/api/v1/models", "1.1", 200)
    finally:
        for each, (handlers, level, propagate, filters) in zip(loggers, saved, strict=True):
            each.handlers, each.level, each.propagate, each.filters = handlers, level, propagate, filters

    printed = capsys.readouterr().out
    assert "203.0.113.7" not in printed
    assert '"GET /api/v1/models HTTP/1.1" 200' in printed
    assert exported.messages == ['"GET /api/v1/models HTTP/1.1" 200']


def test_a_record_that_is_not_an_access_line_is_left_alone() -> None:
    record = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, "%s connected", ("203.0.113.7",), None)

    assert log_config.ClientAddressFilter().filter(record)
    assert record.getMessage() == "203.0.113.7 connected"


@pytest.mark.parametrize("text", ["p:m[/x]", "[type=missing]", "[redacted]"])
def test_text_that_reads_as_markup_is_logged_as_it_is(configured_logger: io.StringIO, text: str) -> None:
    """Rich parses a message's markup outside its handleError guard, so a model named like a tag
    either raised into the caller or vanished from the line.
    """
    log_config.logger.warning("Batch for %s was rejected", text)

    assert f"Batch for {text} was rejected" in configured_logger.getvalue()
