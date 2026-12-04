"""Auto-discovery of models from configured providers with in-memory TTL caching.

One process-level cache backs all discovery consumers (``GET /v1/models``,
``GET /v1/models/discoverable``, and the stored-provider connection test). It
does three things that keep a broken or slow provider from turning into a storm
of upstream calls:

- **Positive caching**: a successful ``list_models`` result is reused for
  ``model_cache_ttl_seconds``.
- **Negative caching**: a *failure* is remembered for
  ``model_discovery_negative_ttl_seconds`` (shorter), so an unreachable provider
  is not re-dialed on every single request. Without this, failures are never
  cached and each request re-pays the provider's full timeout.
- **Single-flight**: concurrent callers for the same provider share one
  in-flight ``list_models`` call instead of each firing their own. This is what
  stops ``/v1/models`` and ``/v1/models/discoverable`` (both mounted on the
  dashboard's Models page) from doubling every fanout.
- **Background refresh**: while ``model_cache_ttl_seconds`` is above 0 a
  refresher task (``run_discovery_refresher``, wired in the lifespan) owns the
  dialing, and reads answer from the cache at any age (``serve_stale``). So the
  TTLs above describe when the *refresher* re-dials, not what a read waits for.
  The exceptions are a provider that has never been dialed, which the arriving
  read still dials so a cold worker does not claim the provider has no models,
  and ``model_cache_ttl_seconds = 0``, which turns the refresher off and puts
  every read back on the dialing path.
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

# Fallback bound for ad-hoc credential tests when a caller does not pass one. The
# route passes ``model_discovery_timeout_seconds`` so the saved and unsaved paths
# agree even when an operator raises the configured timeout; this default only
# applies to direct callers (e.g. tests).
_ADHOC_DISCOVERY_TIMEOUT_SECONDS = 10.0

# Where Tinfoil's routers serve the OpenAI API, and so its model list.
_TINFOIL_API_BASE = "https://inference.tinfoil.sh/v1"

# The undiscovered declared ids last warned about per instance, so a mismatch
# that persists across refreshes is logged once rather than on every refresh.
_warned_undiscovered: dict[str, frozenset[str]] = {}


@dataclass
class ProviderDiscovery:
    """One instance's discovery result, including why it came back empty."""

    provider: str
    models: list[Model]
    error: str | None = None
    # True when the failure is "this backend has no model-listing endpoint"
    # rather than "this provider could not be reached or authenticated". Such a
    # provider still serves completions, so the dashboard warns that discovery is
    # unavailable instead of calling the provider unreachable (issue #447).
    discovery_unsupported: bool = False
    # True when the address refused what it was sent rather than failing some
    # other way. A caller that dialed with more than one credential cannot tell
    # from the message which of them was refused, so it says so itself.
    credentials_rejected: bool = False
    # True when ``models`` is what configuration declares for a provider that
    # cannot list, so a model absent from it was not delisted by the provider.
    declared_only: bool = False
    # How an SGLang server says it was started; ``None`` from any other provider.
    engine_settings: EngineSettings | None = None


def _copy_discovery(discovery: ProviderDiscovery) -> ProviderDiscovery:
    """Shallow copy so the cache stays immutable from the outside.

    The cache stores one canonical result per provider; every read hands back a
    copy so a caller mutating ``.models`` or ``.error`` cannot corrupt the cached
    entry (or the view another concurrent awaiter holds).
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
    """A single provider's cached discovery result (success or failure)."""

    result: ProviderDiscovery
    cached_at: float  # time.monotonic(), for TTL math (immune to wall-clock jumps)
    checked_at: datetime  # wall-clock time the result was produced, for "last checked" display
    by_id: dict[str, Model] = field(init=False)

    def __post_init__(self) -> None:
        self.by_id = {model.id: model for model in self.result.models}


@dataclass
class ModelCache:
    """In-memory cache for discovered models, keyed by provider instance name.

    Holds both successful and failed discoveries (freshness is governed per read
    by separate positive/negative TTLs) and coalesces concurrent discoveries of
    the same provider through ``_inflight`` so only one upstream call is made.
    """

    _store: dict[str, _CacheEntry] = field(default_factory=dict)
    _inflight: dict[str, "asyncio.Task[ProviderDiscovery]"] = field(default_factory=dict)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def get(self, provider: str, ttl: int) -> list[Model] | None:
        """Peek at a fresh, *successful* cached listing, else ``None``.

        Read-only: never triggers discovery and never returns a negatively
        cached failure. Returns a shallow copy so callers cannot mutate the
        internal cache. Freshness is bound by the caller-supplied ``ttl``.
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
        """Store a successful listing (priming/test helper)."""
        self._store[provider] = _CacheEntry(
            result=ProviderDiscovery(provider=provider, models=list(models)),
            cached_at=time.monotonic(),
            checked_at=datetime.now(UTC),
        )

    def listed_model(self, provider: str, model_id: str) -> Model | None:
        """The model as ``provider``'s last successful listing described it, at any age, or ``None``.

        Never dials. What a listing says about one model (its kind, say) does not
        go stale the way the list of models does, so no TTL bounds this read.
        """
        entry = self._store.get(provider)
        return entry.by_id.get(model_id) if entry is not None else None

    def checked_at(self, provider: str) -> datetime | None:
        """Wall-clock time this provider's cached result was produced, or ``None``.

        The provider-health monitor reports this as each instance's "last checked"
        time, so a status served from the cache honestly shows when the underlying
        provider was actually dialed rather than when the dashboard last asked.
        """
        entry = self._store.get(provider)
        return entry.checked_at if entry is not None else None

    def clear(self, provider: str | None = None) -> None:
        """Invalidate one or all cached results.

        Also detaches any in-flight discovery, so a caller arriving after the
        clear starts a fresh one instead of riding a result computed from the
        now-stale credentials. The detached task still finishes for callers that
        were already awaiting it, but it no longer repopulates the cache (see
        ``_run``). This is what keeps the post-write "test connection" a live
        check rather than the pre-change listing.
        """
        if provider is None:
            self._store.clear()
            self._inflight.clear()
        else:
            self._store.pop(provider, None)
            self._inflight.pop(provider, None)

    def _fresh(self, provider: str, positive_ttl: float, negative_ttl: float) -> ProviderDiscovery | None:
        """Return the cached result if still fresh under the applicable TTL."""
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
        """The last known result for ``provider`` at any age, or ``None``.

        Read-only and never dials, unlike :meth:`get`, which is bounded by a TTL
        and hides failures. This is what lets a read endpoint answer from the
        cache while the background refresher owns the dialing: freshness is then
        bounded by the refresh interval rather than paid for by whoever happens
        to arrive after the TTL lapsed.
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
        """Return a cached result, or run ``discover`` once (single-flight).

        A hit (positive or negative) returns immediately. On a miss, the first
        caller starts the discovery and every concurrent caller for the same
        provider awaits that one task, so a slow provider is dialed once, not
        once per request. ``discover`` is expected to report failure by
        returning a ``ProviderDiscovery`` with ``error`` set rather than raising.

        ``serve_stale`` accepts a cached result of any age, so a read never waits
        on a provider that has been dialed at least once. A provider with no
        entry at all still dials (single-flighted), which keeps a cold worker
        correct rather than briefly claiming the provider has no models.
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

        # shield so one caller's cancellation does not abort the shared discovery
        # that other callers are still awaiting. Copy on the way out so the cached
        # entry (stored by _run) is never handed to a caller by reference.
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
                # Cache only if still the registered in-flight: a clear() (e.g. a
                # credential change) between start and finish detaches us, and this
                # now-stale result must neither repopulate the cache nor clobber a
                # newer discovery's entry. Storing ``result`` directly is safe
                # because ``get_or_discover`` hands every caller a copy, so no
                # external reference to this stored object survives.
                if self._inflight.get(provider) is task:
                    self._store[provider] = _CacheEntry(
                        result=result, cached_at=time.monotonic(), checked_at=datetime.now(UTC)
                    )
            return result
        finally:
            async with self._lock:
                if self._inflight.get(provider) is task:
                    self._inflight.pop(provider, None)


# Module-level singleton shared across requests within a worker process.
_model_cache = ModelCache()


def get_model_cache() -> ModelCache:
    """Return the module-level model cache singleton."""
    return _model_cache


def _supports_list_models(provider_name: str) -> bool:
    """Check whether a provider supports model listing without instantiating it."""
    try:
        provider_class = AnyLLM.get_provider_class(provider_name)
        metadata = provider_class.get_provider_metadata()
        return metadata.list_models
    except (ImportError, AttributeError, Exception):
        return False


async def _list_models(
    provider: LLMProvider,
    *,
    api_key: str | None,
    api_base: str | None,
    client_args: dict[str, Any] | None,
    **kwargs: Any,
) -> Sequence[Model]:
    """The provider's models as any-llm lists them, except Tinfoil's, read from its public list.

    any-llm's Tinfoil provider attests an enclave before it sends anything, blocking for seconds,
    and the list it would read through that enclave is published in the clear.
    """
    if provider != LLMProvider.TINFOIL:
        return await alist_models(
            provider=provider, api_key=api_key, api_base=api_base, client_args=client_args, **kwargs
        )
    async with httpx.AsyncClient() as client:
        response = await client.get(
            f"{(api_base or _TINFOIL_API_BASE).rstrip('/')}/models",
            headers={
                **(_default_headers(client_args) or {}),
                **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
            },
        )
    response.raise_for_status()
    return [Model.model_validate(entry) for entry in response.json()["data"]]


# Lists one provider's models on a credential the caller already holds,
# reporting failure rather than raising, as ``_discover_uncached`` does.
DiscoveryDial = Callable[[], Awaitable[ProviderDiscovery]]

# The deployment's hosted providers, each with the dial that lists its models.
# Injected, because the providers domain holds their credentials: the names are
# read in one transaction and the dials made after it, so no session is open
# across an upstream call or shared between concurrent ones.
HostedDiscovery = Callable[[], Awaitable[Mapping[str, DiscoveryDial]]]


def _discoverable_instances(config: GatewayConfig) -> list[str]:
    """Instance names to run discovery for: the configured provider instances only.

    "Configured" means the instances in ``config.providers``, which is the
    ``providers:`` block from config.yml plus any provider added at runtime through
    the Providers page (overlaid onto ``config.providers`` by the provider store).
    Discovery is scoped to these deliberately: a provider is only a source of models
    once an operator has configured it, so an empty gateway (no configured
    providers) lists no discovered models even when a provider's credential env var
    happens to be present in the environment.
    """
    return list(config.providers.keys())


async def discovery_sources(config: GatewayConfig, hosted: HostedDiscovery | None) -> dict[str, DiscoveryDial | None]:
    """The configured instances, then the hosted providers no instance shadows.

    ``None`` in place of a dial means a configured instance, dialed from
    ``config``. A hosted provider an instance of the same name shadows is left
    out, because the instance serves every request that names it. A failure to
    read the hosted providers leaves the configured instances to answer alone.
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
    """Build Model rows from an instance's declared ``models:`` list.

    Used for instances whose backend has no ``/v1/models`` endpoint, so the
    operator declares the served model ids in config instead. ``owned_by`` is the
    instance name so the listing key (``instance:model``) matches the request
    selector.
    """
    entry = config.providers.get(instance) or {}
    declared = entry.get("models") or []
    return [Model(id=model_id, created=0, object="model", owned_by=instance) for model_id in declared]


async def _discover_for_provider(
    provider_name: str,
    config: GatewayConfig,
) -> tuple[list[Model], EngineSettings | None]:
    """Discover models for a single instance, with how an SGLang server says it was started.

    ``provider_name`` is the configured instance; the underlying implementation
    is resolved from its ``provider_type``. When the live ``list_models`` call
    fails (e.g. an OpenAI-compatible backend that does not implement
    ``/v1/models``), fall back to the instance's declared ``models:`` list.
    """
    provider_enum = LLMProvider(config.provider_instance_type(provider_name))
    kwargs = get_provider_kwargs(config, provider_enum, instance=provider_name)

    api_key = kwargs.pop("api_key", None)
    api_base = kwargs.pop("api_base", None)
    client_args = kwargs.pop("client_args", None)

    # Opt-in SSRF gate (default allow-all). Raised before the declared-models
    # fallback below so a blocked endpoint fails outright rather than silently
    # serving its declared listing. Truthy check so an empty/absent api_base
    # (the "use the SDK default endpoint" case) is not treated as a URL.
    if api_base:
        await validate_provider_api_base(api_base)

    try:
        # Bound the live call so an unreachable or slow provider fails fast
        # instead of pinning discovery for the underlying client's default
        # timeout (any-llm builds an AsyncOpenAI with no timeout, so that
        # default is ~600s with 2 retries).
        models: Sequence[Model] = await asyncio.wait_for(
            _list_models(
                provider_enum,
                api_key=api_key,
                api_base=api_base,
                client_args=client_args,
                **kwargs,
            ),
            timeout=config.model_discovery_timeout_seconds,
        )
    except Exception as exc:
        # The operator chose these, so a key or header value has no shape for
        # redaction to match. Tag the failure with what this call put on the
        # wire, and every reader below cuts it out the way the ad-hoc
        # credentials test does.
        sent = _sent_values(api_key, client_args)
        exc._otari_sent_values = sent  # type: ignore[attr-defined]
        declared = _declared_models(config, provider_name)
        if declared:
            # At debug so a real misconfig (bad auth, wrong api_base) on a
            # backend that *does* support /v1/models is diagnosable rather than
            # silently masked, with what the call sent cut out first.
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


def _sent_values(api_key: str | None, client_args: Mapping[str, object] | None) -> tuple[str | None, ...]:
    """The credential and configured header values a listing call puts on the wire.

    A header value is a credential as much as the key is: an upstream echoing
    its own refusal can send either back.
    """
    headers = _default_headers(client_args) or {}
    return (api_key, *headers.values())


def _warn_about_undiscovered_declared_models(config: GatewayConfig, instance: str, models: Sequence[Model]) -> None:
    """Warn when the instance declares a model id its backend does not list.

    A self-hosted server can serve a model under an id other than the one the
    operator declared and priced (llama-server without ``--alias`` lists the
    GGUF path), and a request for the declared id then fails upstream.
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


# A provider error is echoed into a health or test response, so it is redacted
# before it is capped: the message comes from a call made with the deployment's
# own credentials and can carry that key, a self-hosted ``api_base``, or an
# upstream account id. The cap keeps a stack-trace-sized message from filling
# the response.
_ERROR_MAX_CHARS = 300


# Below this length a value is too short to cut out of a message without
# mangling it, and its last four characters are published as ``last4`` anyway,
# so cutting it out protects nothing. It matches the floor a tenant's endpoint
# credential is held to at the boundary.
_SCRUBBABLE_LENGTH = 8

_REDACTED = "[redacted]"


def _merged_spans(text: str, values: Sequence[str | None]) -> list[tuple[int, int]]:
    """Where each of ``values`` sits in ``text``, with places that overlap merged into one.

    Merged rather than replaced one value at a time, because replacing one
    changes the text the next has to match: a value sharing characters with
    another would leave the rest of that other value behind.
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
    """``text`` with every credential this call put on the wire cut out of it.

    :func:`redact_upstream_message` masks the credential shapes it knows, and a
    value a tenant chose has no shape to know, so the only reader that can
    remove it is the one that knows what it sent.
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
    """One line describing ``exc``, with nothing in it that the call put on the wire.

    ``sent_values`` are the credentials this call sent, which a caller that
    chose them passes in. An upstream that echoes the request it refused can
    put one in its own error text.
    """
    message = str(exc).strip() or exc.__class__.__name__
    # First, because every step below rewrites the text and a value only matches
    # the text it was sent in: the tag strip removes a prefix a value may itself
    # begin with, and the cap can cut one in half.
    message = _without_sent_values(message, sent_values)
    # any-llm prefixes a provider error with a "[provider]" tag (e.g.
    # "[anthropic] No anthropic API key provided…"). Every surface that shows this
    # is already provider-specific, so the tag is redundant noise; drop it when it
    # names the provider being tested. Any other bracketed text is left intact.
    if provider and message.startswith(f"[{provider}]"):
        # Re-apply the class-name fallback: a message that was only the tag (e.g.
        # "[anthropic]") strips to "", which would render as a blank error.
        message = message[len(provider) + 2 :].lstrip() or exc.__class__.__name__
    # Before the cap, not after: truncating first can split a secret and leave
    # the surviving half unmatched by the patterns. An empty result means the
    # message was rejected whole (a request echo), so fall back to the class
    # name rather than rendering a blank error, as the tag strip above does.
    message = redact_upstream_message(message) or exc.__class__.__name__
    if len(message) > _ERROR_MAX_CHARS:
        return message[: _ERROR_MAX_CHARS - 1] + "…"
    return message


# Statuses that mean the address refused the credentials it was sent, as opposed
# to serving no model-listing endpoint there or not answering at all.
_CREDENTIAL_REJECTION_STATUSES = frozenset({401, 403})


# Statuses that mean the backend serves no model-listing endpoint at this URL,
# as opposed to refusing the credentials (401/403) or not answering at all. An
# OpenAI-compatible deployment that has not implemented /v1/models answers 404
# here while still serving completions perfectly well.
_MISSING_ENDPOINT_STATUSES = frozenset({404, 405, 501})


_MAX_EXCEPTION_CHAIN = 5


def _status_code(exc: BaseException) -> int | None:
    """HTTP status carried by a provider SDK exception, if it exposes one.

    Covers the two shapes the provider SDKs use: an OpenAI-style ``status_code``
    on the exception itself, and an httpx-style ``response.status_code``.

    The status is not always on the outermost exception. With
    ``ANY_LLM_UNIFIED_EXCEPTIONS`` set, any-llm replaces the SDK error with one of
    its own (``ModelNotFoundError`` for a 404), which carries no status and keeps
    the original on ``original_exception`` and as ``__cause__``. That mode is
    slated to become the default, so the chain is walked rather than only its
    first link, bounded by ``_MAX_EXCEPTION_CHAIN`` and cycle-guarded.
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
    """Whether ``exc`` says the provider has no model-listing endpoint."""
    return _status_code(exc) in _MISSING_ENDPOINT_STATUSES


def _is_credential_rejection(exc: BaseException) -> bool:
    """Whether ``exc`` says the address refused the credentials it was sent."""
    return _status_code(exc) in _CREDENTIAL_REJECTION_STATUSES


async def _discover_uncached(config: GatewayConfig, instance: str) -> ProviderDiscovery:
    """Resolve one instance's models, reporting failure rather than raising.

    Pure discovery with no cache interaction: the cache layer
    (``ModelCache.get_or_discover``) is responsible for reuse and single-flight.
    """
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
        # Log the class only, never str(exc): some providers echo a partial key
        # or endpoint in the message. The capped text still reaches the
        # master-key caller in the response, where it is a useful diagnostic.
        logger.info("Model discovery failed for instance '%s' (%s)", instance, type(exc).__name__)
        return ProviderDiscovery(
            provider=instance,
            models=[],
            error=_short_error(exc, provider=impl, sent_values=getattr(exc, "_otari_sent_values", ())),
            discovery_unsupported=_is_missing_models_endpoint(exc),
        )

    return ProviderDiscovery(provider=instance, models=models, engine_settings=settings)


async def _discover_and_record(name: str, discover: DiscoveryDial) -> ProviderDiscovery:
    """Dial, then keep what a successful listing's engine says about each model under ``name``."""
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
    """Discover one instance's models, cached (positive + negative) and single-flighted.

    ``discover_all_models`` drops a failing provider and logs it, which is right
    for a catalog served to API callers: one broken provider should not blank the
    listing. An operator choosing a model needs the opposite, because an empty
    dropdown and a provider whose key is wrong look identical.

    ``serve_stale`` answers from the cache at any age (see
    :meth:`ModelCache.get_or_discover`). ``force`` treats every cached entry as
    expired so the provider is dialed, without clearing the cache first: the
    in-flight registration still coalesces concurrent callers, so the background
    refresher and a request arriving mid-tick share one dial rather than racing.

    ``dial`` lists a hosted provider's models in place of the configured
    instance's (see :data:`HostedDiscovery`); it is cached under the same name.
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
    """The default headers in ``client_args``, where it names any."""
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
    """List models for ad-hoc credentials without storing them.

    Backs the dashboard's "test connection" before a provider is saved, and the
    model listing of an organization's stored provider keys. Reports
    failure rather than raising, and never echoes the api key (only sanitized,
    capped provider errors, which may include the api_base but never the key).
    ``timeout`` defaults to the module bound; the route passes
    ``model_discovery_timeout_seconds`` so the saved and unsaved paths agree.
    ``declared`` is whether the credentials will back a ``providers:`` entry, which
    a keyless or ambient-credential provider needs in place of a key.
    ``engine_client`` is what reads an SGLang server's settings where the
    caller pinned the address; ``client_args`` then carries the SDK's own, and
    any default headers in it go on that read as well, so a server behind a
    proxy answers it.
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
    # Opt-in SSRF gate (default allow-all): refuse an internal api_base before we
    # dial it, when the operator has turned the gate on. Reported like any other
    # test failure so the key is never echoed. Truthy check so an empty/absent
    # api_base (the "use the SDK default endpoint" case) is not treated as a URL.
    if api_base:
        try:
            await validate_provider_api_base(api_base)
        except UnsafeURLError as exc:
            logger.info("Provider connection test blocked for '%s': api_base failed SSRF gate", impl_name)
            return ProviderDiscovery(provider=impl_name, models=[], error=str(exc))
    # A keyless custom endpoint (api_base set, no key) would otherwise be rejected
    # by any-llm before the connection is even attempted; supply the same
    # placeholder the saved path uses so "Test connection" honors the optional key.
    api_key = api_key or keyless_placeholder_api_key(api_base, api_key)
    if not api_key and credential_ladder_exhausted(provider_enum, {}, declared=declared):
        return ProviderDiscovery(provider=impl_name, models=[], error=f"Provider '{impl_name}' needs an API key.")
    try:
        # Bounded like the stored-provider path so a black-holed endpoint cannot
        # hang the test button for the SDK's ~600s default.
        models = await asyncio.wait_for(
            _list_models(
                provider_enum,
                api_key=api_key,
                api_base=api_base,
                client_args=client_args,
            ),
            timeout=timeout,
        )
    except Exception as exc:
        # Class only in the log (see _discover_uncached); the capped
        # message still goes back to the master-key caller who owns the key.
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
    """Drop the models Together lists but serves only on a dedicated endpoint.

    Together lists every model it can deploy and refuses most of them on a plain
    key; ``serverless=true`` narrows the listing to the ones it serves. The
    parameter is undocumented, and Together answers one it does not know with
    the whole listing, so a narrowed listing no shorter than the whole, or a
    failed one, leaves the listing as it came. ``listing`` is what the whole
    listing was asked with.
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
    """Discover every configured instance's and hosted provider's models concurrently, keeping errors.

    Deliberately not gated on ``config.model_discovery``: that flag governs what
    GET /v1/models publishes to API callers, and an operator who curates that
    listing still has to be able to see what their own credentials can reach.
    That includes the deployment's hosted providers (``hosted``), every one of
    them whatever organization it is restricted to, since this is the
    deployment's view and not any tenant's.
    """
    sources = await discovery_sources(config, hosted)
    instances = list(sources)
    # return_exceptions so one provider that somehow escapes _discover_uncached
    # cannot 500 the whole operator listing (this route awaits with no guard);
    # surface it as a per-provider error instead. Real cancellation still bubbles.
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
    """Discover models from the configured providers with caching.

    Discovery is scoped to the configured provider instances
    (``_discoverable_instances``): a provider only sources models once an operator
    has configured it (in config.yml or via the Providers page), so an empty
    gateway lists nothing even if a provider's credential env var is present.

    A hosted provider is not dialed here, although the operator views above
    dial it. What it contributes to the catalog is the roster the operator
    switched on, which ``ModelProviderPort`` answers per organization; its
    upstream listing is wider than that, and the same for every organization.

    Args:
        config: Gateway configuration with provider credentials.
        provider_filter: If set, only discover models for this provider.
        serve_stale: Accept a cached result of any age rather than waiting on a dial.
        cached_only: Never dial; answer from whatever the cache holds, and report
            a provider with no entry as having no models. For a caller that runs
            off the request path and must not fan out to every provider (the
            selector index refresher), which is also what keeps
            ``model_cache_ttl_seconds = 0`` meaning "reads dial for themselves"
            rather than gaining a second dialer.

    Returns:
        List of (provider_name, Model) tuples so callers can build model_key
        from the configured provider key rather than relying on ``owned_by``.

    """
    discoverable = _discoverable_instances(config)
    if provider_filter:
        instances = [provider_filter] if provider_filter in discoverable else []
    else:
        instances = discoverable

    results: list[ProviderDiscovery | BaseException]
    if cached_only:
        # ``stale`` never dials and returns None for a provider never dialed,
        # which reads here as "no models" rather than as a reason to go and ask.
        cache = get_model_cache()
        results = [cache.stale(name) or ProviderDiscovery(provider=name, models=[]) for name in instances]
    else:
        # Each instance goes through the shared cache + single-flight path, so a
        # failing provider is dialed at most once per negative-TTL window and the
        # concurrent discoverable listing reuses the same in-flight call.
        # return_exceptions so a single provider cannot abort the catalog build; real
        # cancellation still bubbles.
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
        # A failed provider comes back with error set and no models: drop it from
        # the API catalog so one bad provider does not blank the whole listing.
        result_models.extend((discovery.provider, model) for model in discovery.models)
    return result_models


# --------------------------------------------------------------------------- #
# Background refresh
# --------------------------------------------------------------------------- #

# Floor on the refresh cadence. ``model_cache_ttl_seconds`` is an operator-facing
# freshness knob, and a very small value would otherwise turn into a re-dial storm
# against every configured provider. Reads still serve the cache below this floor;
# they are simply refreshed no faster than this.
_MIN_REFRESH_INTERVAL_SECONDS = 30.0


def background_discovery_enabled(config: GatewayConfig) -> bool:
    """Whether reads may answer from the cache because a refresher fills it.

    Tied to ``model_cache_ttl_seconds``, which is already the switch for this:
    setting it to 0 is the documented way to disable discovery caching, and that
    has to keep meaning "dial on every read" rather than silently becoming "serve
    a cache nothing refreshes". There is deliberately no second knob for "cache
    but do not refresh": that combination only produces a cache that goes stale
    forever, which is not a mode worth offering.

    Also gated on ``model_discovery``. An operator who turned that off did so to
    stop the gateway dialing providers, and a background refresher would fan out
    across every configured provider every interval for the life of the process,
    with nobody watching, which is new unrequested traffic against a provider
    that may meter or rate-limit ``list_models``. With it off the two operator
    endpoints keep dialing on read, exactly as they did before this refresher
    existed.
    """
    return config.model_discovery and config.model_cache_ttl_seconds > 0


def _refresh_interval(config: GatewayConfig, *, had_failure: bool = False) -> float:
    """How long to wait before the next round of dials.

    A round that reported at least one failure comes back sooner, bounded by
    ``model_discovery_negative_ttl_seconds`` rather than the success cadence.
    Reads serve a cached failure at any age, so the refresh interval is what now
    decides how quickly a recovered provider reappears; leaving that at the
    success TTL would keep a provider that came back 30s ago looking unreachable
    for the rest of a 300s window. The floor still applies, so this cannot become
    a retry storm.
    """
    interval = float(config.model_cache_ttl_seconds)
    if had_failure:
        interval = min(interval, float(config.model_discovery_negative_ttl_seconds))
    return max(_MIN_REFRESH_INTERVAL_SECONDS, interval)


async def refresh_discovery_cache(config: GatewayConfig, *, hosted: HostedDiscovery | None) -> bool:
    """Re-dial every configured instance and hosted provider and store the result.

    Returns whether any provider reported a failure, which sets the next tick's
    delay. Failures are already per-provider (``discover_models_with_status``
    reports them rather than raising), so this only guards against an unexpected
    error taking the refresher down with it.
    """
    discoveries = await discover_models_with_status(config, hosted=hosted, force=True)
    return any(discovery.error is not None for discovery in discoveries)


async def run_discovery_refresher(
    config: GatewayConfig, *, hosted: HostedDiscovery | None, interval: float | None = None
) -> None:
    """Keep the discovery cache warm so no read waits on a provider dial.

    Discovery was the last cache in the gateway still filled on the request path,
    which put ``model_discovery_timeout_seconds`` (10s by default, per unreachable
    provider) on the critical path of a dashboard page load, and held that page's
    database session open for the duration. This is the same refresher shape the
    alias, policy, provider and price caches already use.

    Primes once immediately so the first read is served from cache, then re-dials
    on the interval. Every error is swallowed and retried on the next tick so one
    bad round cannot freeze the catalog. Cancelled at shutdown.

    Re-checks ``background_discovery_enabled`` every tick rather than being
    started only when it holds: ``model_cache_ttl_seconds`` is runtime-settable,
    and while it is 0 the reads dial for themselves, so refreshing here would
    only add a second dialer. Ticking without dialing keeps the loop ready to
    resume the moment an operator turns caching back on.

    ``hosted`` is asked each tick, so a hosted provider added, switched off or
    rekeyed since the last one is dialed as it now stands.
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
            # An unexpected error is a failed round too: come back on the short
            # cadence rather than sleeping out the full success interval.
            had_failure = True
        delay = interval if interval is not None else _refresh_interval(config, had_failure=had_failure)
        await asyncio.sleep(delay)


def reset_discovery_cache() -> None:
    """Drop every cached discovery (shutdown, and tests)."""
    get_model_cache().clear()
