"""SSRF gates (mcp_allow_*, web_search_allow_private_hosts, *_url) are deliberately not settable:
loosening one is a security decision.
"""

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.config import VISION_STRATEGIES, GatewayConfig
from gateway.core.settings.budgets import STREAM_MISSING_USAGE_POLICIES
from gateway.core.settings.pricing import PRICING_REFRESH_POLICIES
from gateway.log_config import logger
from gateway.models.platform import RuntimeSetting
from gateway.services.pricing_service import configure_default_pricing

MODEL_DISCOVERY = "model_discovery"
DEFAULT_PRICING = "default_pricing"
REQUIRE_PRICING = "require_pricing"
REJECT_USER_MISMATCH = "reject_user_mismatch"
MODEL_CACHE_TTL_SECONDS = "model_cache_ttl_seconds"
STREAM_MISSING_USAGE_POLICY = "stream_missing_usage_policy"
MODEL_DISCOVERY_TIMEOUT_SECONDS = "model_discovery_timeout_seconds"
MODEL_DISCOVERY_NEGATIVE_TTL_SECONDS = "model_discovery_negative_ttl_seconds"
MODELS_DEV_METADATA = "models_dev_metadata"
MODELS_DEV_CACHE_TTL_SECONDS = "models_dev_cache_ttl_seconds"
VISION_STRATEGY = "vision_strategy"
VISION_DESCRIBE_MODEL = "vision_describe_model"
VISION_DESCRIBE_MAX_TOKENS = "vision_describe_max_tokens"
BUDGET_ESTIMATE_DEFAULT_OUTPUT_TOKENS = "budget_estimate_default_output_tokens"
PRICING_REFRESH = "pricing_refresh"
PUBLIC_CATALOG = "public_catalog"

# Stored as a string in runtime_settings and parsed back per the key's spec; None is valid only for
# a nullable string and is stored as empty.
SettingValue = bool | int | float | str | None


@dataclass(frozen=True)
class _Spec:
    """Mirrors the GatewayConfig field so a dashboard write cannot push the running gateway into a
    state a fresh config load would reject.
    """

    type: str  # "bool" | "int" | "float" | "str"
    ge: float | None = None
    gt: float | None = None
    options: tuple[str, ...] | None = None
    nullable: bool = False


# Each field carries the constraints its GatewayConfig field declares; SETTABLE_KEYS derives from
# this so they never drift.
_SPECS: dict[str, _Spec] = {
    MODEL_DISCOVERY: _Spec("bool"),
    DEFAULT_PRICING: _Spec("bool"),
    REQUIRE_PRICING: _Spec("bool"),
    REJECT_USER_MISMATCH: _Spec("bool"),
    MODELS_DEV_METADATA: _Spec("bool"),
    MODEL_CACHE_TTL_SECONDS: _Spec("int", ge=0),
    MODELS_DEV_CACHE_TTL_SECONDS: _Spec("int", ge=0),
    VISION_DESCRIBE_MAX_TOKENS: _Spec("int", gt=0),
    BUDGET_ESTIMATE_DEFAULT_OUTPUT_TOKENS: _Spec("int", ge=0),
    MODEL_DISCOVERY_TIMEOUT_SECONDS: _Spec("float", gt=0),
    MODEL_DISCOVERY_NEGATIVE_TTL_SECONDS: _Spec("float", ge=0),
    STREAM_MISSING_USAGE_POLICY: _Spec("str", options=STREAM_MISSING_USAGE_POLICIES),
    VISION_STRATEGY: _Spec("str", options=VISION_STRATEGIES),
    VISION_DESCRIBE_MODEL: _Spec("str", nullable=True),
    PRICING_REFRESH: _Spec("str", options=PRICING_REFRESH_POLICIES),
    PUBLIC_CATALOG: _Spec("bool"),
}

SETTABLE_KEYS = tuple(_SPECS)


def settable_options(key: str) -> tuple[str, ...] | None:
    spec = _SPECS.get(key)
    return spec.options if spec is not None else None


def settable_bounds(key: str) -> tuple[float | None, float | None]:
    """Lets the dashboard gate a numeric input against the same bound, so a gt=0 field disables Save
    at 0 rather than round-tripping to a 422.
    """
    spec = _SPECS.get(key)
    if spec is None:
        return (None, None)
    return (spec.ge, spec.gt)


def _serialize(value: SettingValue) -> str:
    if value is None:
        return ""
    # bool is a subclass of int, so check it first.
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _parse(key: str, raw: str) -> SettingValue:
    spec = _SPECS[key]
    if spec.type == "bool":
        return raw.strip().lower() == "true"
    if spec.type == "int":
        return int(raw)
    if spec.type == "float":
        return float(raw)
    if spec.nullable and raw == "":
        return None
    return raw


def validate_value(key: str, value: SettingValue) -> SettingValue:
    spec = _SPECS.get(key)
    if spec is None:
        msg = f"Unknown runtime setting: {key!r}"
        raise ValueError(msg)

    if spec.type == "bool":
        if not isinstance(value, bool):
            msg = f"{key} must be a boolean."
            raise ValueError(msg)
        return value

    if spec.type in ("int", "float"):
        # bool is a subclass of int; reject it so a stray ``true`` is not stored as 1.
        if isinstance(value, bool):
            msg = f"{key} must be a number."
            raise ValueError(msg)
        if spec.type == "int":
            if not isinstance(value, int):
                msg = f"{key} must be an integer."
                raise ValueError(msg)
            number: float = value
        else:
            if not isinstance(value, (int, float)):
                msg = f"{key} must be a number."
                raise ValueError(msg)
            number = float(value)
        if spec.ge is not None and number < spec.ge:
            msg = f"{key} must be >= {spec.ge}."
            raise ValueError(msg)
        if spec.gt is not None and number <= spec.gt:
            msg = f"{key} must be > {spec.gt}."
            raise ValueError(msg)
        return number if spec.type == "float" else value

    if spec.nullable and (value is None or (isinstance(value, str) and value.strip() == "")):
        return None
    if not isinstance(value, str):
        msg = f"{key} must be a string."
        raise ValueError(msg)
    if spec.options is not None:
        normalized = value.strip().lower()
        if normalized not in spec.options:
            msg = f"{key} must be one of {sorted(spec.options)}."
            raise ValueError(msg)
        return normalized
    return value


async def load_overrides(session: AsyncSession) -> dict[str, SettingValue]:
    """A row whose key is no longer settable or whose value no longer validates is skipped and
    logged rather than crashing startup.
    """
    rows = (await session.execute(select(RuntimeSetting))).scalars().all()
    overrides: dict[str, SettingValue] = {}
    for row in rows:
        if row.key not in _SPECS:
            continue
        try:
            overrides[row.key] = validate_value(row.key, _parse(row.key, row.value))
        except (ValueError, TypeError):
            logger.warning("Ignoring invalid stored runtime setting %s=%r", row.key, row.value)
    return overrides


def apply_override(config: GatewayConfig, key: str, value: SettingValue) -> None:
    if key == DEFAULT_PRICING:
        config.default_pricing = bool(value)
        configure_default_pricing(bool(value))
        return
    setattr(config, key, value)


async def apply_overrides_from_db(config: GatewayConfig, session: AsyncSession) -> None:
    overrides = await load_overrides(session)
    for key, value in overrides.items():
        apply_override(config, key, value)
        logger.info("Applied runtime setting override %s=%s", key, value)


async def stage_override(session: AsyncSession, key: str, value: SettingValue) -> SettingValue:
    """The caller commits first and only then applies: applying before a failed commit would leave
    this worker metering a value never persisted.
    """
    normalized = validate_value(key, value)
    row = await session.get(RuntimeSetting, key)
    if row is None:
        session.add(RuntimeSetting(key=key, value=_serialize(normalized)))
    else:
        row.value = _serialize(normalized)
    return normalized
