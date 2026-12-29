"""Embedding calls go through run_passthrough as the attaching key, so its user, rate limit,
pricing, budget and usage row apply as to its own call.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from decimal import Decimal
from functools import partial
from typing import TYPE_CHECKING, Any

from any_llm.exceptions import (
    AnyLLMError,
    ContextLengthExceededError,
    GatewayTimeoutError,
    RateLimitError,
    UnsupportedParameterError,
)
from any_llm.types.completion import CreateEmbeddingResponse
from fastapi import HTTPException, status
from starlette.requests import Request

from gateway.api.deps import (
    build_budget_service,
    build_vector_store_ingestion,
    get_api_key_service,
    get_unit_of_work,
)
from gateway.api.routes._helpers import RECORDED_COUNTRY_SCOPE_KEY
from gateway.api.routes._passthrough import run_passthrough
from gateway.api.routes.embeddings import (
    USAGE_ENDPOINT,
    call_embedding_provider,
    embedding_estimate,
    refuse_non_embedding,
)
from gateway.core.config import GatewayConfig
from gateway.core.database import create_session
from gateway.core.error_codes import BUDGET_EXCEEDED, COUNTRY_NOT_SUPPORTED, INSUFFICIENT_FUNDS, error_code_of
from gateway.exceptions import TenancyError
from gateway.inflight import get_registry, release_scope
from gateway.log_config import logger
from gateway.models.vector_stores import VectorStoreReindexReason
from gateway.services.api_keys import key_refusal
from gateway.services.catalog import EMBEDDING
from gateway.services.inference import EMBEDDINGS_BILLING, upstream_exception_chain, upstream_exception_shape
from gateway.services.model_access import resolve_request_allowlist
from gateway.services.pricing_service import model_context_window
from gateway.services.provider_kwargs import ResolvedProvider, resolve_provider_selector
from gateway.services.vector_stores import (
    ActingKey,
    EmbeddingInputTooLongError,
    EmbeddingTargetMovedError,
    IngestionRateLimitedError,
    IngestionRefusedError,
    IngestionRetryableError,
    ReindexSlots,
    TextRefusedError,
    VectorStoreIngestion,
    VectorStoreReindexing,
)
from gateway.types.key_scope import KeyScope

if TYPE_CHECKING:
    from starlette.applications import Starlette

    from gateway.models.api_keys import APIKey

# A failed file's message never repeats a refusal's detail: it is read by whoever can read the
# store, and a budget's detail can name its spend.
_DETAIL_CHARS = 300
# Checked again before the file is read and before each embedding call, so a key narrowed since the
# attach stops acting for it.
_ATTACH_SCOPES = (KeyScope.VECTOR_STORES_WRITE, KeyScope.FILES_READ, KeyScope.INFERENCE_RUN)
# Only read on a 400 or 413: a throttle can say "too many tokens" and a timeout "took too long".
_TOO_LONG_WORDS = ("maximum context length", "maximum input length", "input is too long", "too long for")
_TOO_LONG_STATUSES = (status.HTTP_400_BAD_REQUEST, status.HTTP_413_CONTENT_TOO_LARGE)
_DIMENSIONS_STATUSES = (status.HTTP_400_BAD_REQUEST, status.HTTP_422_UNPROCESSABLE_CONTENT)


class _InputTooLong(HTTPException):
    def __init__(self) -> None:
        super().__init__(status_code=status.HTTP_400_BAD_REQUEST, detail="An input is longer than the model takes.")


def _input_too_long(exc: Exception) -> HTTPException | None:
    """A rate limit, timeout, network failure or other status is never a too-long input, whatever
    its message says, so it keeps its meaning (a retry).
    """
    chain = list(upstream_exception_chain(exc))
    if any(isinstance(current, RateLimitError | GatewayTimeoutError) for current in chain):
        return None
    kind, code = upstream_exception_shape(exc)
    if kind is not None or (code is not None and code not in _TOO_LONG_STATUSES):
        return None
    if any(isinstance(current, ContextLengthExceededError) for current in chain):
        return _InputTooLong()
    if code is not None and any(words in str(current).lower() for current in chain for words in _TOO_LONG_WORDS):
        return _InputTooLong()
    return None


class _DimensionsRefused(HTTPException):
    def __init__(self) -> None:
        super().__init__(status_code=status.HTTP_400_BAD_REQUEST, detail="The model does not take dimensions.")


def _dimensions_refused(exc: Exception) -> bool:
    chain = list(upstream_exception_chain(exc))
    if any(isinstance(current, RateLimitError | GatewayTimeoutError) for current in chain):
        return False
    if any(isinstance(current, UnsupportedParameterError) and "dimension" in str(current).lower() for current in chain):
        return True
    _kind, code = upstream_exception_shape(exc)
    return code in _DIMENSIONS_STATUSES and any("dimension" in str(current).lower() for current in chain)


def _rate_limited(exc: Exception) -> bool:
    _kind, code = upstream_exception_shape(exc)
    return code == status.HTTP_429_TOO_MANY_REQUESTS or any(
        isinstance(current, RateLimitError) for current in upstream_exception_chain(exc)
    )


def _provider_error(dimensions: int | None) -> Callable[[Exception], HTTPException | None]:

    def mapped(exc: Exception) -> HTTPException | None:
        if dimensions is not None and _dimensions_refused(exc):
            return _DimensionsRefused()
        if _rate_limited(exc):
            return HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="The provider limits the rate.")
        return _input_too_long(exc)

    return mapped


def _request_for(app: Starlette, country: str | None) -> Request:
    """It carries the country of the request that attached the file, so a provider's country list is
    checked as it would have been then.
    """
    return Request(
        {
            "type": "http",
            "app": app,
            "method": "POST",
            "path": USAGE_ENDPOINT,
            "raw_path": USAGE_ENDPOINT.encode(),
            "root_path": "",
            "scheme": "http",
            "query_string": b"",
            "headers": [],
            "client": None,
            "server": None,
            "http_version": "1.1",
            RECORDED_COUNTRY_SCOPE_KEY: country,
        }
    )


def _refusal(exc: HTTPException, country: str | None) -> Exception:
    """A budget's or balance's refusal fails the file but keeps what was embedded, so attaching it
    again carries on instead of paying twice.
    """
    code = exc.status_code
    if isinstance(exc, _InputTooLong):
        return EmbeddingInputTooLongError()
    if isinstance(exc, _DimensionsRefused):
        return IngestionRefusedError(
            "server_error",
            "The embedding model does not take the embedding_dimension this store was created with. Create the "
            "store without embedding_dimension, or with a model that takes it.",
            reason=VectorStoreReindexReason.EMBEDDING_DIMENSION,
        )
    if code == status.HTTP_429_TOO_MANY_REQUESTS:
        return IngestionRateLimitedError()
    if code >= status.HTTP_500_INTERNAL_SERVER_ERROR or code == status.HTTP_408_REQUEST_TIMEOUT:
        return IngestionRetryableError(
            "The embedding model could not be reached.", reason=VectorStoreReindexReason.EMBEDDING_MODEL
        )
    reason = error_code_of(exc.headers)
    logger.warning(
        "Ingestion's embedding call was refused (%s, %s): %s",
        code,
        reason or "no code",
        str(exc.detail)[:_DETAIL_CHARS],
    )
    if reason == BUDGET_EXCEEDED:
        return IngestionRefusedError(
            "server_error",
            "The embedding calls were refused: a budget that applies to this key is spent.",
            resumable=True,
            reason=VectorStoreReindexReason.BUDGET,
        )
    if reason == INSUFFICIENT_FUNDS:
        return IngestionRefusedError(
            "server_error",
            "The embedding calls were refused: the balance is too low.",
            resumable=True,
            reason=VectorStoreReindexReason.BUDGET,
        )
    if reason == COUNTRY_NOT_SUPPORTED and country is None:
        return IngestionRefusedError(
            "server_error",
            "The embedding call was refused, since the country this file was attached from was not known and "
            "a provider's country list refuses that.",
            reason=VectorStoreReindexReason.ACCESS,
        )
    if reason == COUNTRY_NOT_SUPPORTED:
        return IngestionRefusedError(
            "server_error",
            "The embedding call was refused for the country this file was attached from.",
            reason=VectorStoreReindexReason.ACCESS,
        )
    if code == status.HTTP_424_FAILED_DEPENDENCY:
        return IngestionRefusedError(
            "server_error",
            "The embedding model's credentials were rejected.",
            reason=VectorStoreReindexReason.EMBEDDING_MODEL,
        )
    # The provider refused these inputs rather than the caller: a content filter does, for one file's text.
    message = f"The embedding call was refused (HTTP {code})."
    if code in (
        status.HTTP_400_BAD_REQUEST,
        status.HTTP_413_CONTENT_TOO_LARGE,
        status.HTTP_422_UNPROCESSABLE_CONTENT,
    ):
        return TextRefusedError("server_error", message)
    return IngestionRefusedError("server_error", message, reason=VectorStoreReindexReason.EMBEDDING_MODEL)


def _key_refused(message: str) -> IngestionRefusedError:
    return IngestionRefusedError("server_error", message, reason=VectorStoreReindexReason.API_KEY)


class GatewayEmbedder:
    def __init__(self, app: Starlette, config: GatewayConfig) -> None:
        self._app = app
        self._config = config

    async def _key(
        self, db: Any, api_key_id: str | None, workspace_id: uuid.UUID, user_id: str | None = None
    ) -> APIKey:
        if api_key_id is None:
            raise _key_refused("The API key that attached this file was deleted.")
        key = await get_api_key_service(get_unit_of_work(db)).key(api_key_id)
        if key is None:
            raise _key_refused("The API key that attached this file was deleted.")
        refusal = key_refusal(key, datetime.now(UTC))
        if refusal is not None:
            raise _key_refused(f"The API key that attached this file is unusable: {refusal[1]}.")
        if key.user_id is None or key.workspace_id != workspace_id:
            raise _key_refused("The API key that attached this file cannot act for it.")
        if user_id is not None and key.user_id != user_id:
            # A key declared in the configuration keeps its id when its owner changes.
            raise _key_refused("The API key that attached this file now belongs to another user.")
        missing = [scope for scope in _ATTACH_SCOPES if scope not in key.scopes]
        if missing:
            raise _key_refused(f"The API key that attached this file no longer holds the {missing[0].value} scope.")
        return key

    async def identify(self, api_key_id: str | None, workspace_id: uuid.UUID, user_id: str | None) -> ActingKey:
        async with create_session() as db:
            key = await self._key(db, api_key_id, workspace_id, user_id)
        assert key.user_id is not None
        return ActingKey(key.id, key.user_id, workspace_id)

    async def confirm(self, acting: ActingKey) -> None:
        async with create_session() as db:
            await self._key(db, acting.api_key_id, acting.workspace_id, acting.user_id)

    async def resolve(self, acting: ActingKey, model: str) -> str | None:
        # As the embeddings route resolves it for this key's user and workspace, which their aliases may change.
        async with create_session() as db:
            key = await self._key(db, acting.api_key_id, acting.workspace_id, acting.user_id)
            allowlist = await resolve_request_allowlist(db, key)
        try:
            resolved = resolve_provider_selector(
                self._config,
                model,
                key.user_id,
                workspace_id=key.workspace_id,
                capability=EMBEDDING,
                allowlist=allowlist,
            )
        except (ValueError, AnyLLMError):
            return None
        return f"{resolved.instance}:{resolved.model}"

    def text_limit(self, target: str) -> int | None:
        try:
            resolved = resolve_provider_selector(self._config, target, capability=EMBEDDING)
        except (ValueError, AnyLLMError):
            return None
        return model_context_window(resolved.provider.value, resolved.model)

    async def embed(
        self,
        acting: ActingKey,
        model: str,
        inputs: list[str],
        country: str | None,
        dimensions: int | None = None,
        *,
        before_sending: Callable[[], Awaitable[None]],
        billed: Callable[[Decimal | None], Awaitable[None]],
    ) -> list[list[float]]:
        request = _request_for(self._app, country)
        try:
            async with create_session() as db:
                key = await self._key(db, acting.api_key_id, acting.workspace_id, acting.user_id)
                try:
                    outcome = await run_passthrough(
                        endpoint=USAGE_ENDPOINT,
                        raw_request=request,
                        response=None,
                        auth_result=(key, False),
                        db=db,
                        config=self._config,
                        log_writer=self._app.state.log_writer,
                        model=model,
                        user=None,
                        budgets=build_budget_service(db),
                        call_provider=partial(
                            _call_reaching_exactly,
                            model,
                            inputs=inputs,
                            dimensions=dimensions,
                            seconds=self._config.provider_request_timeout_seconds,
                            before_sending=before_sending,
                        ),
                        refuse_model=partial(refuse_non_embedding, model),
                        map_provider_error=_provider_error(dimensions),
                        estimate=embedding_estimate(inputs),
                        enforce_require_pricing=True,
                        billing=EMBEDDINGS_BILLING,
                        capability=EMBEDDING,
                        # Shielded there with the charge, so a cancelled call that was charged is reported too.
                        on_served=lambda served: billed(served.cost),
                    )
                except _TargetMoved:
                    raise EmbeddingTargetMovedError from None
                except _NotSent as exc:
                    raise exc.reason from None
                except HTTPException as exc:
                    raise _refusal(exc, country) from None
                except TenancyError as exc:
                    logger.warning("Ingestion's embedding call was refused: %s", str(exc)[:_DETAIL_CHARS])
                    raise IngestionRefusedError(
                        "server_error",
                        "The embedding call was refused by the workspace's access rules.",
                        reason=VectorStoreReindexReason.ACCESS,
                    ) from None
        finally:
            release_scope(get_registry(request), request.scope)
        data = sorted(outcome.result.data, key=lambda item: item.index)
        if [item.index for item in data] != list(range(len(inputs))):
            # A duplicate or missing index would store a chunk under another input's vector.
            raise IngestionRetryableError(
                "The embedding model answered with vectors that do not match its inputs.",
                reason=VectorStoreReindexReason.EMBEDDING_MODEL,
            )
        return [list(item.embedding) for item in data]


class _TargetMoved(HTTPException):
    """An HTTPException, so the call is refused before it is sent and its hold given back like any
    refusal.
    """

    def __init__(self) -> None:
        super().__init__(status.HTTP_409_CONFLICT, "The embedding model moved.")


class _NotSent(HTTPException):
    """An HTTPException for the same reason as ``_TargetMoved``: any other error would be recorded
    as the provider's failure.
    """

    def __init__(self, reason: Exception) -> None:
        super().__init__(status.HTTP_409_CONFLICT, "The embedding call was not sent.")
        self.reason = reason


async def _call_reaching_exactly(
    model: str,
    resolved: ResolvedProvider,
    *,
    inputs: list[str],
    dimensions: int | None,
    seconds: float,
    before_sending: Callable[[], Awaitable[None]],
) -> CreateEmbeddingResponse:
    """Bounded by ``seconds``, the SDK's own retries included: a stalled provider would otherwise
    hold a worker and its workspace's slot until the job limit.
    """
    if f"{resolved.instance}:{resolved.model}" != model:
        logger.warning(
            "Ingestion's embedding model %s reached %s:%s; not sent", model, resolved.instance, resolved.model
        )
        raise _TargetMoved
    try:
        await before_sending()
    except Exception as exc:
        raise _NotSent(exc) from exc
    async with asyncio.timeout(seconds):
        return await call_embedding_provider(resolved, selector=model, inputs=inputs, dimensions=dimensions)


_LONGEST_IDLE_WAIT = 30.0


async def run_vector_store_ingestion(config: GatewayConfig, app: Starlette | None) -> None:
    if app is None:
        logger.warning("Vector store ingestion needs the app it serves; it is not running.")
        return
    poll_interval = config.vector_store_ingestion_poll_interval_sec
    slots = ReindexSlots(config.vector_store_ingestion_concurrency)

    def build() -> VectorStoreReindexing:
        return build_vector_store_ingestion(app, config, GatewayEmbedder(app, config), slots=slots)

    await VectorStoreIngestion.run_workers(
        build,
        steering=build,
        concurrency=config.vector_store_ingestion_concurrency,
        poll_interval=poll_interval,
        # Work is queued through the API, so a process that serves none never learns of it but by looking.
        longest_wait=max(poll_interval, _LONGEST_IDLE_WAIT) if app.state.serves_api else None,
    )
