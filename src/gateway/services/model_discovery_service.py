"""Positive and negative caching plus single-flight keep a broken or slow provider from causing a
storm of upstream calls.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import httpx
from any_llm import AnyLLM, LLMProvider, alist_models
from any_llm.types.model import Model

from gateway.core.config import GatewayConfig
from gateway.core.database import describe_database_error
from gateway.log_config import logger
from gateway.services.catalog import EngineSettings, read_engine_settings, record_served_models
from gateway.services.provider_kwargs import (
    credential_ladder_exhausted,
    get_provider_kwargs,
    keyless_placeholder_api_key,
)
from gateway.services.upstream_redaction import redact_upstream_message
from gateway.services.url_safety import UnsafeURLError, validate_provider_api_base

# Applies only to direct callers; the route passes model_discovery_timeout_seconds so saved and
# unsaved paths agree.
_ADHOC_DISCOVERY_TIMEOUT_SECONDS = 10.0

# Keeps a mismatch that persists across refreshes from being logged on every refresh.
_warned_undiscovered: dict[str, frozenset[str]] = {}


@dataclass
class ProviderDiscovery:
    provider: str
    models: list[Model]
    error: str | None = None
    # True when the backend has no model-listing endpoint, not when it is unreachable; it still
    # serves completions.
    discovery_unsupported: bool = False
    # A caller that dialed more than one credential cannot tell from the message which was refused.
    credentials_rejected: bool = False
    # True when models is what configuration declares, so a model absent from it was not delisted by
    # the provider.
    declared_only: bool = False
    engine_settings: EngineSettings | None = None


def _copy_discovery(discovery: ProviderDiscovery) -> ProviderDiscovery:
    """Every read returns a copy so a caller mutating .models or .error cannot corrupt the cached
    entry.
    """
    return ProviderDiscovery(
        provider=discovery.provider,
        models=list(discovery.models),
        error=discovery.error,
        discovery_unsupported=discovery.discovery_unsupported,
        credentials_rejected=discovery.credentials_rejected,
        declared_only=discovery.declared_only,
        engine_settings=discovery.engine_settings,
    )


@dataclass
class _CacheEntry:
    result: ProviderDiscovery
    cached_at: float  # time.monotonic(), for TTL math (immune to wall-clock jumps)
    checked_at: datetime
    by_id: dict[str, Model] = field(init=False)

    def __post_init__(self) -> None:
        self.by_id = {model.id: model for model in self.result.models}


@dataclass
class ModelCache:
    _store: dict[str, _CacheEntry] = field(default_factory=dict)
    _inflight: dict[str, "asyncio.Task[ProviderDiscovery]"] = field(default_factory=dict)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def get(self, provider: str, ttl: int) -> list[Model] | None:
        """Read-only: never triggers discovery or returns a negatively cached failure; returns a
        copy.
        """
        if ttl <= 0:
            return None
        entry = self._store.get(provider)
        if entry is None or entry.result.error is not None:
            return None
        if time.monotonic() - entry.cached_at >= ttl:
            return None
        return list(entry.result.models)

    def set(self, provider: str, models: list[Model]) -> None:
        self._store[provider] = _CacheEntry(
            result=ProviderDiscovery(provider=provider, models=list(models)),
            cached_at=time.monotonic(),
            checked_at=datetime.now(UTC),
        )

    def listed_model(self, provider: str, model_id: str) -> Model | None:
        """Never dials; no TTL bounds this since what a listing says about one model does not go
        stale like the model list.
        """
        entry = self._store.get(provider)
        return entry.by_id.get(model_id) if entry is not None else None

    def checked_at(self, provider: str) -> datetime | None:
        """Reported as each instance's last checked time, so a cached status shows when the provider
        was actually dialed.
        """
        entry = self._store.get(provider)
        return entry.checked_at if entry is not None else None

    def clear(self, provider: str | None = None) -> None:
        """Detaches in-flight discovery so a caller after the clear never rides a result from stale
        credentials, keeping test connection live.
        """
        if provider is None:
            self._store.clear()
            self._inflight.clear()
        else:
            self._store.pop(provider, None)
            self._inflight.pop(provider, None)

    def _fresh(self, provider: str, positive_ttl: float, negative_ttl: float) -> ProviderDiscovery | None:
        entry = self._store.get(provider)
        if entry is None:
            return None
        ttl = negative_ttl if entry.result.error is not None else positive_ttl
        if ttl <= 0:
            return None
        if time.monotonic() - entry.cached_at >= ttl:
            return None
        return entry.result

    def stale(self, provider: str) -> ProviderDiscovery | None:
        """Read-only, never dials, and unlike get does not hide failures, so reads can answer from
        cache while the refresher owns dialing.
        """
        entry = self._store.get(provider)
        return _copy_discovery(entry.result) if entry is not None else None

    async def get_or_discover(
        self,
        provider: str,
        *,
        positive_ttl: float,
        negative_ttl: float,
        discover: Callable[[], Awaitable[ProviderDiscovery]],
        serve_stale: bool = False,
    ) -> ProviderDiscovery:
        """A provider with no entry still dials under single-flight even with serve_stale, so a cold
        worker does not claim it has no models.
        """
        if serve_stale:
            stale = self.stale(provider)
            if stale is not None:
                return stale

        cached = self._fresh(provider, positive_ttl, negative_ttl)
        if cached is not None:
            return _copy_discovery(cached)

        async with self._lock:
            cached = self._fresh(provider, positive_ttl, negative_ttl)
            if cached is not None:
                return _copy_discovery(cached)
            task = self._inflight.get(provider)
            if task is None:
                task = asyncio.ensure_future(self._run(provider, discover))
                self._inflight[provider] = task

        # shield keeps one caller's cancellation from aborting a discovery others await; callers get
        # a copy so the cached entry is never shared.
        return _copy_discovery(await asyncio.shield(task))

    async def _run(
        self,
        provider: str,
        discover: Callable[[], Awaitable[ProviderDiscovery]],
    ) -> ProviderDiscovery:
        task = asyncio.current_task()
        try:
            result = await discover()
            async with self._lock:
                # A clear() between start and finish detaches this task, so its stale result must
                # not repopulate the cache or clobber a newer entry.
                if self._inflight.get(provider) is task:
                    self._store[provider] = _CacheEntry(
                        result=result, cached_at=time.monotonic(), checked_at=datetime.now(UTC)
                    )
            return result
        finally:
            async with self._lock:
                if self._inflight.get(provider) is task:
                    self._inflight.pop(provider, None)


_model_cache = ModelCache()


def get_model_cache() -> ModelCache:
    return _model_cache


def _supports_list_models(provider_name: str) -> bool:
    try:
        provider_class = AnyLLM.get_provider_class(provider_name)
        metadata = provider_class.get_provider_metadata()
        return metadata.list_models
    except (ImportError, AttributeError, Exception):
        return False


DiscoveryDial = Callable[[], Awaitable[ProviderDiscovery]]

# Injected because the providers domain holds the credentials: dials are made after the transaction
# so no session spans an upstream call.
HostedDiscovery = Callable[[], Awaitable[Mapping[str, DiscoveryDial]]]


def _discoverable_instances(config: GatewayConfig) -> list[str]:
    """Discovery is limited to configured instances, so an empty gateway lists nothing even when a
    provider's credential env var is set.
    """
    return list(config.providers.keys())


async def discovery_sources(config: GatewayConfig, hosted: HostedDiscovery | None) -> dict[str, DiscoveryDial | None]:
    """A hosted provider shadowed by an instance of the same name is left out; a failure reading
    hosted providers leaves the configured ones alone.
    """
    sources: dict[str, DiscoveryDial | None] = dict.fromkeys(_discoverable_instances(config))
    if hosted is None:
        return sources
    try:
        dials = await hosted()
    except Exception as exc:
        logger.warning(
            "Could not read the hosted providers for discovery; listing configured instances only: %s",
            describe_database_error(exc),
        )
        return sources
    for provider, dial in dials.items():
        sources.setdefault(provider, dial)
    return sources


def _declared_models(config: GatewayConfig, instance: str) -> list[Model]:
    """For backends with no /v1/models; owned_by is the instance name so the listing key matches the
    request selector.
    """
    entry = config.providers.get(instance) or {}
    declared = entry.get("models") or []
    return [Model(id=model_id, created=0, object="model", owned_by=instance) for model_id in declared]


async def _discover_for_provider(
    provider_name: str,
    config: GatewayConfig,
) -> tuple[list[Model], EngineSettings | None]:
    provider_enum = LLMProvider(config.provider_instance_type(provider_name))
    kwargs = get_provider_kwargs(config, provider_enum, instance=provider_name)

    api_key = kwargs.pop("api_key", None)
    api_base = kwargs.pop("api_base", None)
    client_args = kwargs.pop("client_args", None)

    # Opt-in SSRF gate, raised before the declared-models fallback so a blocked endpoint fails
    # outright instead of serving its declared listing.
    if api_base:
        await validate_provider_api_base(api_base)

    try:
        # any-llm builds AsyncOpenAI with no timeout (about 600s with 2 retries), so the live call
        # is bounded here.
        models: Sequence[Model] = await asyncio.wait_for(
            alist_models(
                provider=provider_enum,
                api_key=api_key,
                api_base=api_base,
                client_args=client_args,
                **kwargs,
            ),
            timeout=config.model_discovery_timeout_seconds,
        )
    except Exception as exc:
        # Operator-chosen key and header values have no shape for redaction to match, so the failure
        # is tagged with what was sent and cut out.
        sent = listing_sent_values(api_key, client_args)
        exc._otari_sent_values = sent  # type: ignore[attr-defined]
        declared = _declared_models(config, provider_name)
        if declared:
            # Logged at debug so a real misconfig on a backend that supports /v1/models stays
            # diagnosable, with sent values cut out.
            logger.debug(
                "list_models failed for instance '%s': %s",
                provider_name,
                _without_sent_values(str(exc), sent),
            )
            logger.info(
                "list_models failed for instance '%s'; using declared models: list (%d)",
                provider_name,
                len(declared),
            )
            return declared, None
        raise
    models = await _serverless_only(
        provider_enum,
        models,
        timeout=config.model_discovery_timeout_seconds,
        api_key=api_key,
        api_base=api_base,
        client_args=client_args,
        **kwargs,
    )
    _warn_about_undiscovered_declared_models(config, provider_name, models)
    return list(models), await read_engine_settings(models, api_base=api_base, api_key=api_key)


def listing_sent_values(api_key: str | None, client_args: Mapping[str, object] | None) -> tuple[str | None, ...]:
    """A header value is a credential as much as the key: an upstream echoing its refusal can send
    either back.
    """
    headers = _default_headers(client_args) or {}
    return (api_key, *headers.values())


def _warn_about_undiscovered_declared_models(config: GatewayConfig, instance: str, models: Sequence[Model]) -> None:
    """A self-hosted server can list a model under another id than the declared one (llama-server
    without --alias lists the GGUF path).
    """
    discovered = {model.id for model in models}
    missing = frozenset(model.id for model in _declared_models(config, instance) if model.id not in discovered)
    if missing == _warned_undiscovered.get(instance, frozenset()):
        return
    _warned_undiscovered[instance] = missing
    if missing:
        logger.warning(
            "Instance '%s' declares models its backend does not list: %s; it lists: %s",
            instance,
            ", ".join(sorted(missing)),
            ", ".join(sorted(discovered)) or "nothing",
        )


# A provider error is redacted before capping: it can carry the deployment's key, a self-hosted
# api_base or an account id.
_ERROR_MAX_CHARS = 300


# Below this length a value cannot be cut out without mangling the message, and last4 is published
# anyway; it matches the tenant credential floor.
_SCRUBBABLE_LENGTH = 8

_REDACTED = "[redacted]"


def _merged_spans(text: str, values: Sequence[str | None]) -> list[tuple[int, int]]:
    """Spans are merged rather than replaced one at a time, since replacing changes the text the
    next value must match.
    """
    spans: list[tuple[int, int]] = []
    for value in values:
        if value is None or len(value) < _SCRUBBABLE_LENGTH:
            continue
        start = text.find(value)
        while start != -1:
            spans.append((start, start + len(value)))
            start = text.find(value, start + 1)
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _without_sent_values(text: str, values: Sequence[str | None]) -> str:
    """A tenant-chosen value has no shape for redact_upstream_message to match, so only the caller
    that knows what it sent can remove it.
    """
    pieces: list[str] = []
    cursor = 0
    for start, end in _merged_spans(text, values):
        pieces.append(text[cursor:start])
        pieces.append(_REDACTED)
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


def _short_error(exc: BaseException, provider: str | None = None, *, sent_values: Sequence[str | None] = ()) -> str:
    """An upstream that echoes the refused request can put a sent credential in its own error text."""
    message = str(exc).strip() or exc.__class__.__name__
    # Applied first because every later step rewrites the text, and a value only matches the text it
    # was sent in.
    message = _without_sent_values(message, sent_values)
    # any-llm prefixes provider errors with [provider]; the tag is dropped only when it names the
    # provider being tested.
    if provider and message.startswith(f"[{provider}]"):
        # A message that was only the tag strips to empty, so the class name is the fallback.
        message = message[len(provider) + 2 :].lstrip() or exc.__class__.__name__
    # Redaction runs before the cap, since truncating first can split a secret; an empty result
    # means rejected whole (a request echo).
    message = redact_upstream_message(message) or exc.__class__.__name__
    if len(message) > _ERROR_MAX_CHARS:
        return message[: _ERROR_MAX_CHARS - 1] + "…"
    return message


_CREDENTIAL_REJECTION_STATUSES = frozenset({401, 403})


# An OpenAI-compatible deployment without /v1/models answers 404 while still serving completions.
_MISSING_ENDPOINT_STATUSES = frozenset({404, 405, 501})


_MAX_EXCEPTION_CHAIN = 5


def _status_code(exc: BaseException) -> int | None:
    """With ANY_LLM_UNIFIED_EXCEPTIONS any-llm wraps the SDK error without a status, so the
    original_exception and __cause__ chain is walked.
    """
    queue: list[BaseException] = [exc]
    seen: set[int] = set()
    while queue and len(seen) < _MAX_EXCEPTION_CHAIN:
        candidate = queue.pop(0)
        if id(candidate) in seen:
            continue
        seen.add(id(candidate))
        code = getattr(candidate, "status_code", None)
        if code is None:
            code = getattr(getattr(candidate, "response", None), "status_code", None)
        if isinstance(code, int):
            return code
        queue.extend(
            wrapped
            for wrapped in (getattr(candidate, "original_exception", None), candidate.__cause__)
            if isinstance(wrapped, BaseException)
        )
    return None


def _is_missing_models_endpoint(exc: BaseException) -> bool:
    return _status_code(exc) in _MISSING_ENDPOINT_STATUSES


def _is_credential_rejection(exc: BaseException) -> bool:
    return _status_code(exc) in _CREDENTIAL_REJECTION_STATUSES


async def _discover_uncached(config: GatewayConfig, instance: str) -> ProviderDiscovery:
    impl = config.provider_instance_type(instance)
    if not _supports_list_models(impl):
        declared = _declared_models(config, instance)
        if declared:
            return ProviderDiscovery(provider=instance, models=declared)
        return ProviderDiscovery(
            provider=instance,
            models=[],
            error=(
                f"Provider '{impl}' cannot list models. Declare the model ids this instance "
                "serves under its 'models:' key in config.yml."
            ),
            discovery_unsupported=True,
        )

    try:
        models, settings = await _discover_for_provider(instance, config)
    except Exception as exc:
        # Log the class only: some providers echo a partial key or endpoint in the message.
        logger.info("Model discovery failed for instance '%s' (%s)", instance, type(exc).__name__)
        return ProviderDiscovery(
            provider=instance,
            models=[],
            error=_short_error(exc, provider=impl, sent_values=getattr(exc, "_otari_sent_values", ())),
            discovery_unsupported=_is_missing_models_endpoint(exc),
        )

    return ProviderDiscovery(provider=instance, models=models, engine_settings=settings)


async def _discover_and_record(name: str, discover: DiscoveryDial) -> ProviderDiscovery:
    discovery = await discover()
    if discovery.error is None:
        await record_served_models(name, discovery.models, discovery.engine_settings)
    return discovery


async def discover_provider_models(
    config: GatewayConfig,
    instance: str,
    *,
    serve_stale: bool = False,
    force: bool = False,
    dial: DiscoveryDial | None = None,
) -> ProviderDiscovery:
    """force expires every entry without clearing, so the in-flight registration still coalesces the
    refresher and a request arriving mid-tick.
    """
    cache = get_model_cache()
    return await cache.get_or_discover(
        instance,
        positive_ttl=0 if force else config.model_cache_ttl_seconds,
        negative_ttl=0 if force else config.model_discovery_negative_ttl_seconds,
        discover=lambda: _discover_and_record(instance, dial or (lambda: _discover_uncached(config, instance))),
        serve_stale=serve_stale and not force,
    )


def _default_headers(client_args: Mapping[str, object] | None) -> dict[str, str] | None:
    headers = (client_args or {}).get("default_headers")
    return {str(k): str(v) for k, v in headers.items()} if isinstance(headers, Mapping) else None


async def test_provider_credentials(
    impl_name: str,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, object] | None = None,
    declared: bool,
    timeout: float = _ADHOC_DISCOVERY_TIMEOUT_SECONDS,
    engine_client: httpx.AsyncClient | None = None,
    sent_values: Sequence[str | None] = (),
) -> ProviderDiscovery:
    """Never echoes the api key, only sanitized capped provider errors; engine_client's default
    headers go on the read so a proxied server answers.
    """
    if not _supports_list_models(impl_name):
        return ProviderDiscovery(
            provider=impl_name,
            models=[],
            error=f"Provider '{impl_name}' cannot list models, so a connection cannot be verified this way.",
            discovery_unsupported=True,
        )
    try:
        provider_enum = LLMProvider(impl_name)
    except ValueError:
        return ProviderDiscovery(
            provider=impl_name,
            models=[],
            error=f"'{impl_name}' is not a known provider implementation.",
        )
    # Opt-in SSRF gate: refuse an internal api_base before dialing, reported like any failure so the
    # key is never echoed.
    if api_base:
        try:
            await validate_provider_api_base(api_base)
        except UnsafeURLError as exc:
            logger.info("Provider connection test blocked for '%s': api_base failed SSRF gate", impl_name)
            return ProviderDiscovery(provider=impl_name, models=[], error=str(exc))
    # A keyless custom endpoint would be rejected by any-llm before connecting, so the saved path's
    # placeholder key is supplied.
    api_key = api_key or keyless_placeholder_api_key(api_base, api_key)
    if not api_key and credential_ladder_exhausted(provider_enum, {}, declared=declared):
        return ProviderDiscovery(provider=impl_name, models=[], error=f"Provider '{impl_name}' needs an API key.")
    try:
        # Bounded so a black-holed endpoint cannot hang the test button for the SDK's roughly 600s
        # default.
        models = await asyncio.wait_for(
            alist_models(
                provider=provider_enum,
                api_key=api_key,
                api_base=api_base,
                client_args=client_args,
            ),
            timeout=timeout,
        )
    except Exception as exc:
        logger.info("Provider connection test failed for '%s' (%s)", impl_name, type(exc).__name__)
        return ProviderDiscovery(
            provider=impl_name,
            models=[],
            error=_short_error(exc, provider=impl_name, sent_values=sent_values),
            discovery_unsupported=_is_missing_models_endpoint(exc),
            credentials_rejected=_is_credential_rejection(exc),
        )
    models = await _serverless_only(
        provider_enum, models, timeout=timeout, api_key=api_key, api_base=api_base, client_args=client_args
    )
    return ProviderDiscovery(
        provider=impl_name,
        models=models,
        engine_settings=await read_engine_settings(
            models,
            api_base=api_base,
            api_key=api_key,
            client=engine_client,
            extra_headers=_default_headers(client_args),
        ),
    )


async def _serverless_only(
    provider: LLMProvider, models: Sequence[Model], *, timeout: float, **listing: Any
) -> list[Model]:
    """Together lists every model it can deploy; the undocumented serverless=true narrows it, and an
    unknown parameter returns the whole listing.
    """
    if provider is not LLMProvider.TOGETHER:
        return list(models)
    try:
        serverless = await asyncio.wait_for(
            alist_models(provider=provider, **{**listing, "serverless": True}), timeout=timeout
        )
    except Exception as exc:
        logger.info("Serverless model listing failed for '%s' (%s)", provider, type(exc).__name__)
        return list(models)
    served = {model.id for model in serverless}
    if len(served) >= len({model.id for model in models}):
        return list(models)
    return [model for model in models if model.id in served]


async def discover_models_with_status(
    config: GatewayConfig,
    *,
    hosted: HostedDiscovery | None,
    serve_stale: bool = False,
    force: bool = False,
) -> list[ProviderDiscovery]:
    """Not gated on config.model_discovery, which only governs the public listing; includes every
    hosted provider whatever organization it is restricted to.
    """
    sources = await discovery_sources(config, hosted)
    instances = list(sources)
    # return_exceptions so one provider escaping _discover_uncached cannot 500 the operator listing;
    # real cancellation still bubbles.
    results = await asyncio.gather(
        *(
            discover_provider_models(config, name, serve_stale=serve_stale, force=force, dial=dial)
            for name, dial in sources.items()
        ),
        return_exceptions=True,
    )
    discoveries: list[ProviderDiscovery] = []
    for name, result in zip(instances, results, strict=True):
        if isinstance(result, BaseException):
            if not isinstance(result, Exception):
                raise result
            logger.warning("Model discovery raised for provider '%s': %s", name, result)
            discoveries.append(ProviderDiscovery(provider=name, models=[], error=_short_error(result, provider=name)))
        else:
            discoveries.append(result)
    return discoveries


async def discover_all_models(
    config: GatewayConfig,
    provider_filter: str | None = None,
    *,
    serve_stale: bool = False,
    cached_only: bool = False,
) -> list[tuple[str, Model]]:
    """A hosted provider is not dialed here: it contributes the roster the operator switched on,
    which ModelProviderPort answers per organization.
    """
    discoverable = _discoverable_instances(config)
    if provider_filter:
        instances = [provider_filter] if provider_filter in discoverable else []
    else:
        instances = discoverable

    results: list[ProviderDiscovery | BaseException]
    if cached_only:
        # stale never dials and returns None for a provider never dialed, which reads as no models.
        cache = get_model_cache()
        results = [cache.stale(name) or ProviderDiscovery(provider=name, models=[]) for name in instances]
    else:
        # Single-flight dials a failing provider at most once per negative-TTL window;
        # return_exceptions keeps one provider from aborting the build.
        results = list(
            await asyncio.gather(
                *(discover_provider_models(config, name, serve_stale=serve_stale) for name in instances),
                return_exceptions=True,
            )
        )

    result_models: list[tuple[str, Model]] = []
    for name, discovery in zip(instances, results, strict=True):
        if isinstance(discovery, BaseException):
            if not isinstance(discovery, Exception):
                raise discovery
            logger.warning("Model discovery raised for provider '%s': %s", name, discovery)
            continue
        # A failed provider is dropped so one bad provider does not blank the whole listing.
        result_models.extend((discovery.provider, model) for model in discovery.models)
    return result_models


# model_cache_ttl_seconds is operator-facing; a tiny value would become a re-dial storm, so
# refreshes run no faster than this floor.
_MIN_REFRESH_INTERVAL_SECONDS = 30.0


def background_discovery_enabled(config: GatewayConfig) -> bool:
    """A TTL of 0 must keep meaning dial on every read, and discovery off must not start a refresher
    fanning out to metered providers.
    """
    return config.model_discovery and config.model_cache_ttl_seconds > 0


async def discovery_would_dial(config: GatewayConfig, *, hosted: HostedDiscovery | None, refresh: bool = False) -> bool:
    """A never-cached provider dials even with the refresher on, so this is more than not
    serve_stale.
    """
    if refresh or not background_discovery_enabled(config):
        return True
    cache = get_model_cache()
    return any(cache.stale(name) is None for name in await discovery_sources(config, hosted))


def _refresh_interval(config: GatewayConfig, *, had_failure: bool = False) -> float:
    """A round with a failure retries sooner so a recovered provider reappears quickly; the floor
    still prevents a retry storm.
    """
    interval = float(config.model_cache_ttl_seconds)
    if had_failure:
        interval = min(interval, float(config.model_discovery_negative_ttl_seconds))
    return max(_MIN_REFRESH_INTERVAL_SECONDS, interval)


async def refresh_discovery_cache(config: GatewayConfig, *, hosted: HostedDiscovery | None) -> bool:
    discoveries = await discover_models_with_status(config, hosted=hosted, force=True)
    return any(discovery.error is not None for discovery in discoveries)


async def run_discovery_refresher(
    config: GatewayConfig, *, hosted: HostedDiscovery | None, interval: float | None = None
) -> None:
    """Re-checks background_discovery_enabled every tick because model_cache_ttl_seconds is runtime-
    settable and 0 means reads dial themselves.
    """
    while True:
        had_failure = False
        try:
            if background_discovery_enabled(config):
                had_failure = await refresh_discovery_cache(config, hosted=hosted)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Model discovery refresh failed; retrying on the next tick", exc_info=True)
            # An unexpected error counts as a failed round, so retry on the short cadence.
            had_failure = True
        delay = interval if interval is not None else _refresh_interval(config, had_failure=had_failure)
        await asyncio.sleep(delay)


def reset_discovery_cache() -> None:
    get_model_cache().clear()
