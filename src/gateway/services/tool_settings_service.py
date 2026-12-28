"""URL validation is structural, not an SSRF deny-list, which would reject the bundled docker-
compose sidecars the operator configures here.
"""

from dataclasses import dataclass
from urllib.parse import urlsplit

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.config import GatewayConfig
from gateway.core.env import otari_env
from gateway.log_config import logger
from gateway.models.platform import RuntimeSetting
from gateway.models.tools import CodeExecutor
from gateway.services.runtime_settings_service import SettingValue

WEB_SEARCH_URL = "web_search_url"
WEB_SEARCH_ENGINES = "web_search_engines"
WEB_SEARCH_MAX_RESULTS = "web_search_max_results"
WEB_SEARCH_EXTRACT = "web_search_extract"
WEB_SEARCH_PURPOSE_HINT = "web_search_purpose_hint"
WEB_SEARCH_INTERCEPT = "web_search_intercept"
WEB_SEARCH_DEFAULT_TOOL = "web_search_default_tool"
WEB_FETCH_DEFAULT_TOOL = "web_fetch_default_tool"
WEB_SEARCH_MAX_CALLS = "web_search_max_calls"
SANDBOX_URL = "sandbox_url"
SANDBOX_PURPOSE_HINT = "sandbox_purpose_hint"
SANDBOX_SESSION_IMAGE = "sandbox_session_image"
CODE_EXECUTION_EXECUTOR = "code_execution_executor"
GUARDRAILS_URL = "guardrails_url"


@dataclass(frozen=True)
class _ToolSpec:
    """is_name marks a str field stored without surrounding whitespace, as every read takes it."""

    type: str
    ge: int | None = None
    options: tuple[str, ...] | None = None
    is_name: bool = False


# These fields are kept apart from runtime_settings so they can never be reached through the generic
# /v1/settings PATCH.
_TOOL_SPECS: dict[str, _ToolSpec] = {
    WEB_SEARCH_URL: _ToolSpec("url"),
    SANDBOX_URL: _ToolSpec("url"),
    GUARDRAILS_URL: _ToolSpec("url"),
    WEB_SEARCH_ENGINES: _ToolSpec("str"),
    WEB_SEARCH_PURPOSE_HINT: _ToolSpec("str"),
    # Whether a default names an instance is checked by the route at write, since this also runs at
    # startup before stored search tools load.
    WEB_SEARCH_DEFAULT_TOOL: _ToolSpec("str", is_name=True),
    WEB_FETCH_DEFAULT_TOOL: _ToolSpec("str", is_name=True),
    SANDBOX_PURPOSE_HINT: _ToolSpec("str"),
    SANDBOX_SESSION_IMAGE: _ToolSpec("str"),
    CODE_EXECUTION_EXECUTOR: _ToolSpec("str", options=tuple(executor.value for executor in CodeExecutor)),
    WEB_SEARCH_MAX_RESULTS: _ToolSpec("int", ge=1),
    WEB_SEARCH_MAX_CALLS: _ToolSpec("int", ge=1),
    WEB_SEARCH_EXTRACT: _ToolSpec("bool"),
    WEB_SEARCH_INTERCEPT: _ToolSpec("bool"),
}

TOOL_SETTABLE_KEYS = tuple(_TOOL_SPECS)

_FIELD_SERVICE: dict[str, str] = {
    WEB_SEARCH_URL: "web_search",
    WEB_SEARCH_ENGINES: "web_search",
    WEB_SEARCH_MAX_RESULTS: "web_search",
    WEB_SEARCH_EXTRACT: "web_search",
    WEB_SEARCH_PURPOSE_HINT: "web_search",
    WEB_SEARCH_INTERCEPT: "web_search",
    WEB_SEARCH_DEFAULT_TOOL: "web_search",
    WEB_FETCH_DEFAULT_TOOL: "web_search",
    WEB_SEARCH_MAX_CALLS: "web_search",
    SANDBOX_URL: "sandbox",
    SANDBOX_PURPOSE_HINT: "sandbox",
    SANDBOX_SESSION_IMAGE: "sandbox",
    CODE_EXECUTION_EXECUTOR: "sandbox",
    GUARDRAILS_URL: "guardrails",
}

SERVICE_URL_FIELD: dict[str, str] = {
    "web_search": WEB_SEARCH_URL,
    "sandbox": SANDBOX_URL,
    "guardrails": GUARDRAILS_URL,
}


def _is_blank(value: SettingValue) -> bool:
    return value is None or (isinstance(value, str) and value.strip() == "")


def validate_url(value: str) -> str:
    """A typo guard for a trusted operator, not an SSRF gate: private and loopback hosts stay
    allowed because the bundled sidecars live there.
    """
    candidate = value.strip()
    try:
        parts = urlsplit(candidate)
    except ValueError as exc:
        msg = f"Not a valid URL: {value!r}"
        raise ValueError(msg) from exc
    if parts.scheme not in ("http", "https"):
        msg = f"URL must use http or https, got {parts.scheme or 'no'} scheme."
        raise ValueError(msg)
    if not parts.hostname:
        msg = "URL must include a host."
        raise ValueError(msg)
    return candidate


def validate_value(key: str, value: SettingValue) -> SettingValue:
    spec = _TOOL_SPECS.get(key)
    if spec is None:
        msg = f"Unknown tool setting: {key!r}"
        raise ValueError(msg)

    # A blank value clears the override regardless of the field's type.
    if _is_blank(value):
        return None

    if spec.type == "bool":
        if not isinstance(value, bool):
            msg = f"{key} must be a boolean."
            raise ValueError(msg)
        return value

    if spec.type == "int":
        # bool is an int subclass; reject it so a stray ``true`` is not stored as 1.
        if isinstance(value, bool) or not isinstance(value, int):
            msg = f"{key} must be an integer."
            raise ValueError(msg)
        if spec.ge is not None and value < spec.ge:
            msg = f"{key} must be >= {spec.ge}."
            raise ValueError(msg)
        return value

    if not isinstance(value, str):
        msg = f"{key} must be a string."
        raise ValueError(msg)
    if spec.type == "url":
        return validate_url(value)
    if spec.options is not None:
        normalized = value.strip().lower()
        if normalized not in spec.options:
            msg = f"{key} must be one of {', '.join(spec.options)}."
            raise ValueError(msg)
        return normalized
    if spec.is_name:
        return value.strip()
    return value


def _serialize(value: SettingValue) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _parse(key: str, raw: str) -> SettingValue:
    spec = _TOOL_SPECS[key]
    if raw == "":
        return None
    if spec.type == "bool":
        return raw.strip().lower() == "true"
    if spec.type == "int":
        return int(raw)
    return raw


async def load_overrides(session: AsyncSession, *, report_invalid: bool = True) -> dict[str, SettingValue]:
    """The periodic refresh passes report_invalid=False because startup already reported each
    invalid row and a write stores only valid values.
    """
    rows = (
        (await session.execute(select(RuntimeSetting).where(RuntimeSetting.key.in_(TOOL_SETTABLE_KEYS))))
        .scalars()
        .all()
    )
    overrides: dict[str, SettingValue] = {}
    for row in rows:
        try:
            overrides[row.key] = validate_value(row.key, _parse(row.key, row.value))
        except (ValueError, TypeError):
            # Log the key only: a *_url value may embed credentials (https://user:secret@host).
            if report_invalid:
                logger.warning("Ignoring invalid stored tool setting %s", row.key)
    return overrides


def apply_override(config: GatewayConfig, key: str, value: SettingValue) -> None:
    setattr(config, key, value)


async def apply_overrides_from_db(config: GatewayConfig, session: AsyncSession) -> dict[str, SettingValue]:
    overrides = await load_overrides(session)
    for key, value in overrides.items():
        apply_override(config, key, value)
        # Key only: a *_url override value may embed credentials.
        logger.info("Applied tool setting override %s", key)
    return overrides


async def stage_override(session: AsyncSession, key: str, value: SettingValue) -> SettingValue:
    """The caller commits first, then applies, so a failed commit never leaves this worker running
    against an unpersisted value.
    """
    normalized = validate_value(key, value)
    row = await session.get(RuntimeSetting, key)
    if row is None:
        session.add(RuntimeSetting(key=key, value=_serialize(normalized)))
    else:
        row.value = _serialize(normalized)
    return normalized


def effective_value(config: GatewayConfig, key: str) -> SettingValue:
    """Mirrors request-path read sites: config.<attr> with an otari_env fallback, so the dashboard
    shows what a request resolves to.
    """
    value: SettingValue = getattr(config, key, None)
    if value is not None:
        return value
    raw_env = otari_env(key.upper())
    if raw_env is None or raw_env == "":
        return None
    spec = _TOOL_SPECS[key]
    if spec.type == "int":
        try:
            return int(raw_env)
        except ValueError:
            return None
    if spec.type == "bool":
        return raw_env.strip().lower() not in {"0", "false", "no", "off"}
    return raw_env


def effective_values(config: GatewayConfig) -> dict[str, SettingValue]:
    return {key: effective_value(config, key) for key in _TOOL_SPECS}


def field_service(key: str) -> str:
    return _FIELD_SERVICE[key]


def field_type(key: str) -> str:
    return _TOOL_SPECS[key].type


def get_field_options(key: str) -> list[str] | None:
    options = _TOOL_SPECS[key].options
    return list(options) if options is not None else None
