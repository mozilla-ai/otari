import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

import httpx

from gateway.core.config import GatewayConfig
from gateway.log_config import logger
from gateway.services.pricing import bundled_catalog
from gateway.types.model_endpoint import ModelEndpoint, models_dev_endpoints
from gateway.types.model_type import ModelType, models_dev_model_type
from gateway.types.models_dev import (
    MODELS_DEV_BASE_URL,
    MODELS_DEV_SOURCES,
    ModelsDevCatalog,
    ModelsDevModel,
    ModelsDevSource,
)

# A short timeout keeps a slow models.dev from stalling a dashboard load; a failure serves the last
# good copy.
_FETCH_TIMEOUT_SECONDS = 15.0

# The body is read incrementally so a compromised models.dev cannot force an unbounded buffer;
# overflow is a failed fetch.
_MAX_CATALOG_BYTES = 64 * 1024 * 1024

# A failed fetch is cached briefly so an offline gateway does not wait out the timeout on every
# request.
_NEGATIVE_TTL_SECONDS = 60


@dataclass
class ModelCatalogEntry:
    name: str | None = None
    description: str | None = None
    family: str | None = None
    canonical_model_id: str | None = None
    """models.dev's provider-independent id, ``vendor/model``: who made the model."""
    input_modalities: list[str] = field(default_factory=list)
    output_modalities: list[str] = field(default_factory=list)
    reasoning: bool = False
    reasoning_efforts: list[str] = field(default_factory=list)
    reasoning_default_effort: str | None = None
    reasoning_default_enabled: bool | None = None
    tool_call: bool = False
    structured_output: bool = False
    attachment: bool = False
    temperature: bool = False
    context_window: int | None = None
    max_output_tokens: int | None = None
    knowledge_cutoff: str | None = None
    release_date: str | None = None
    last_updated: str | None = None
    open_weights: bool = False
    deprecated: bool = False
    cost_input: float | None = None
    cost_output: float | None = None
    type: ModelType | None = None
    """The kind models.dev gives the model; ``None`` from a v1 document, which gives none."""
    endpoints: list[ModelEndpoint] = field(default_factory=list)
    """The Otari routes that serve the model, from its ``api`` block; none from a v1 document, which has none."""

    @classmethod
    def from_model(cls, model: ModelsDevModel) -> "ModelCatalogEntry":
        rates = model.cost.rates if model.cost is not None else None
        return cls(
            name=model.name,
            description=model.description,
            family=model.family,
            canonical_model_id=model.canonical_model_id,
            input_modalities=list(model.input_modalities),
            output_modalities=list(model.output_modalities),
            reasoning=model.reasoning,
            reasoning_efforts=list(model.reasoning_efforts),
            reasoning_default_effort=model.reasoning_default_effort,
            reasoning_default_enabled=model.reasoning_default_enabled,
            tool_call=model.tool_call,
            structured_output=model.structured_output,
            attachment=model.attachment,
            temperature=model.temperature,
            context_window=model.context_window,
            max_output_tokens=model.max_output_tokens,
            knowledge_cutoff=model.knowledge,
            release_date=model.release_date,
            last_updated=model.last_updated,
            open_weights=model.open_weights,
            deprecated=model.status == "deprecated",
            cost_input=None if rates is None or rates.input is None else float(rates.input),
            cost_output=None if rates is None or rates.output is None else float(rates.output),
            type=models_dev_model_type(model.type),
            endpoints=list(models_dev_endpoints(api.protocol for api in model.api)),
        )


@dataclass
class _CatalogCache:
    """ok and at describe this worker's last fetch attempt and so which TTL governs the next; data
    is kept through a failed fetch.
    """

    data: ModelsDevCatalog | None = None
    fetched_at: datetime | None = None
    source: str | None = None
    ok: bool = False
    at: float = 0.0  # time.monotonic() of the last attempt, 0.0 when never tried
    replaced: int = 0  # how many times data was


_cache = _CatalogCache()
_lock = asyncio.Lock()

_base_url = MODELS_DEV_BASE_URL


def configure_models_dev_base_url(url: str) -> None:
    global _base_url
    _base_url = url.rstrip("/")


def models_dev_base_url() -> str:
    return _base_url


def catalog_source_changed() -> bool:
    """True after a restart moved models_dev_base_url until the new source is served; the old
    catalog stays as fallback but never counts as fresh.
    """
    return _cache.data is not None and _cache.source != _base_url


_MISS = object()
_bundled: ModelsDevCatalog | None = None


def _fallback() -> ModelsDevCatalog | None:
    global _bundled
    if _bundled is None:
        _bundled = bundled_catalog()
    return _bundled


def load_bundled_fallback() -> None:
    if _cache.data is None:
        _fallback()


def _served() -> ModelsDevCatalog | None:
    return _cache.data if _cache.data is not None else _fallback()


def cached_models_dev_catalog() -> ModelsDevCatalog | None:
    """Reads off the request path must not bind the fetch lock to their own loop."""
    return _served()


def serve_catalog(catalog: ModelsDevCatalog, fetched_at: datetime, source: str | None) -> None:
    global _bundled
    _cache.data = catalog
    _cache.fetched_at = fetched_at
    _cache.source = source
    _cache.replaced += 1
    _bundled = None


def catalog_replacements() -> int:
    """How many times this process replaced the catalog it serves, whoever asked for it."""
    return _cache.replaced


def clear_catalog_cache() -> None:
    _cache.data = None
    _cache.fetched_at = None
    _cache.source = None
    _cache.ok = False
    _cache.at = 0.0


def _read_cache(ttl: int) -> object:
    """A TTL of 0 disables caching so a success is never fresh; a failed fetch is held only for
    _NEGATIVE_TTL_SECONDS.
    """
    if _cache.at == 0.0 or (_cache.ok and ttl == 0):
        return _MISS
    limit = ttl if _cache.ok else _NEGATIVE_TTL_SECONDS
    if (time.monotonic() - _cache.at) < limit:
        return _cache.data
    return _MISS


class ModelsDevFetchError(Exception): ...


class ModelsDevRefusedError(ModelsDevFetchError): ...


async def _download() -> ModelsDevCatalog:
    failure: ModelsDevFetchError | None = None
    for source in MODELS_DEV_SOURCES:
        if failure is not None:
            logger.warning("%s; reading the models.dev %s catalog instead", failure, source.name)
        try:
            return await _download_from(source)
        except ModelsDevFetchError as exc:
            failure = exc
    assert failure is not None
    raise failure


async def _download_from(source: ModelsDevSource) -> ModelsDevCatalog:
    """A document whose shape cannot be read is refused; one with a few damaged models is kept with
    a warning.
    """
    name = f"models.dev {source.name} catalog"
    try:
        async with (
            httpx.AsyncClient(timeout=_FETCH_TIMEOUT_SECONDS) as client,
            client.stream("GET", source.url_for(_base_url), headers={"User-Agent": "otari-gateway"}) as resp,
        ):
            resp.raise_for_status()
            chunks: list[bytes] = []
            total = 0
            async for chunk in resp.aiter_bytes():
                total += len(chunk)
                if total > _MAX_CATALOG_BYTES:
                    raise ModelsDevFetchError(f"{name} exceeded {_MAX_CATALOG_BYTES} bytes")
                chunks.append(chunk)
        data = json.loads(b"".join(chunks))
    except ModelsDevFetchError:
        raise
    except Exception as exc:
        raise ModelsDevFetchError(f"{name} fetch failed: {exc}") from exc
    if not isinstance(data, dict):
        raise ModelsDevRefusedError(f"{name} refused: it is not a JSON object")
    catalog = source.parse(data)
    if (reason := catalog.refusal()) is not None:
        raise ModelsDevRefusedError(f"{name} refused: {reason}")
    issues = catalog.issues
    if issues.count or issues.unknown_units or issues.unknown_conditions:
        # A condition added upstream only skips its rule, so it stays off the screen; a unit added
        # upstream leaves a price uncharged.
        level = logging.WARNING if issues.count or issues.unknown_units else logging.DEBUG
        # The line carries fetched text, so the console handler must not read it as markup.
        logger.log(level, "%s read with %s", name, issues.describe(), extra={"markup": False})
    return catalog


async def _fetch() -> ModelsDevCatalog | None:
    try:
        return await _download()
    except ModelsDevRefusedError as exc:
        logger.error("%s; keeping the last good copy", exc)
        return None
    except ModelsDevFetchError as exc:
        logger.warning("%s; keeping the last good copy", exc)
        return None


def _fresh_cached(reuse_within: float) -> ModelsDevCatalog | None:
    fetched_at = _cache.fetched_at
    if catalog_source_changed() or reuse_within <= 0 or fetched_at is None:
        return None
    if (datetime.now(UTC) - fetched_at).total_seconds() < reuse_within:
        return _cache.data
    return None


async def fetch_models_dev_document(*, reuse_within: float = 0.0, fill_cache: bool = False) -> ModelsDevCatalog:
    """A catalog downloaded within reuse_within seconds by this worker or the one that stored it is
    returned instead of downloading again.
    """
    async with _lock:
        if (reused := _fresh_cached(reuse_within)) is not None:
            return reused
        data = await _download()
        if fill_cache:
            serve_catalog(data, datetime.now(UTC), _base_url)
        return data


async def load_models_dev_catalog(config: GatewayConfig, *, serve_stale: bool = False) -> ModelsDevCatalog | None:
    """serve_stale is for reads the refresher keeps warm so they never wait on models.dev; a failed
    fetch returns the last good catalog.
    """
    if not config.models_dev_metadata or serve_stale:
        return _served()

    ttl = config.models_dev_cache_ttl_seconds
    if _read_cache(ttl) is not _MISS:
        return _served()

    async with _lock:
        # Double-checked under the lock so a burst of loads triggers one fetch.
        if _read_cache(ttl) is not _MISS:
            return _served()
        data = await _fetch()
        if data is not None:
            serve_catalog(data, datetime.now(UTC), _base_url)
        _cache.ok = data is not None
        _cache.at = time.monotonic()
        return _served()


# A tiny configured TTL must not become a fetch storm against models.dev.
_MIN_REFRESH_INTERVAL_SECONDS = 300.0


def background_catalog_enabled(config: GatewayConfig) -> bool:
    """models_dev_cache_ttl_seconds = 0 is the documented way to disable caching, so it keeps
    meaning fetch on every read.
    """
    return config.models_dev_metadata and config.models_dev_cache_ttl_seconds > 0


def catalog_refresh_interval(config: GatewayConfig) -> float:
    return max(_MIN_REFRESH_INTERVAL_SECONDS, float(config.models_dev_cache_ttl_seconds))


def build_metadata_map(config: GatewayConfig, catalog: ModelsDevCatalog | None) -> dict[str, ModelCatalogEntry]:
    """Keys use the configured instance name, while models.dev is looked up by the instance's
    provider type.
    """
    out: dict[str, ModelCatalogEntry] = {}
    if catalog is None:
        return out
    for instance in config.providers:
        provider = catalog.provider_for(config.provider_instance_type(instance))
        if provider is None:
            continue
        for model_id, model in provider.models.items():
            out[f"{instance}:{model_id}"] = ModelCatalogEntry.from_model(model)
    return out
