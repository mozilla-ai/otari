"""The vector store ingestion worker, wired to the gateway: its files, its embeddings path, the tenant's database.

The worker's embedding calls go through ``run_passthrough``, the scaffold the
embeddings route runs, on a request made for the purpose: the key that attached
the file is the caller, so the same user, workspace, rate limit, pricing,
budget reservation, usage row and settlement apply as to that key's own
``/v1/embeddings`` call, and the row is recorded under the same endpoint label.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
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
from gateway.services.api_keys import key_refusal
from gateway.services.inference import EMBEDDINGS_BILLING, upstream_exception_chain, upstream_exception_shape
from gateway.services.provider_kwargs import ResolvedProvider, resolve_provider_selector
from gateway.services.vector_stores import (
    ActingKey,
    EmbeddingInputTooLongError,
    EmbeddingTargetMovedError,
    IngestionRefusedError,
    IngestionRetryableError,
    VectorStoreIngestion,
)
from gateway.types.key_scope import KeyScope

if TYPE_CHECKING:
    from starlette.applications import Starlette

    from gateway.models.api_keys import APIKey

# How much of a refusal's detail the worker's log repeats. A failed file's message never does: it is read by
# whoever can read the store, who need not be the key's owner, and a budget's detail can name its spend.
_DETAIL_CHARS = 300
# Every scope attaching a file needs, checked again before the file is read and before each embedding call, so a
# key narrowed since the attach stops acting for it.
_ATTACH_SCOPES = (KeyScope.VECTOR_STORES_WRITE, KeyScope.FILES_READ, KeyScope.INFERENCE_RUN)
# Words a provider's 400 refusing an input longer than the model takes is phrased in, where any-llm did not type it.
# Only ever read on a 400 or a 413: a throttle can say "too many tokens" and a timeout "took too long".
_TOO_LONG_WORDS = ("maximum context length", "maximum input length", "input is too long", "too long for")
_TOO_LONG_STATUSES = (status.HTTP_400_BAD_REQUEST, status.HTTP_413_CONTENT_TOO_LARGE)
_DIMENSIONS_STATUSES = (status.HTTP_400_BAD_REQUEST, status.HTTP_422_UNPROCESSABLE_CONTENT)


class _InputTooLong(HTTPException):
    """The provider refused an input as longer than the model takes."""

    def __init__(self) -> None:
        super().__init__(status_code=status.HTTP_400_BAD_REQUEST, detail="An input is longer than the model takes.")


def _input_too_long(exc: Exception) -> HTTPException | None:
    """``run_passthrough``'s provider-error hook: name a too-long input, which ingestion splits and retries.

    Trusts any-llm's typed error, or a 400 or 413 in those words. A rate limit, a timeout, a network failure
    or any other status is never one, whatever its message says, so it keeps its own meaning (a retry).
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
    """The model does not take the ``dimensions`` the store asks of it."""

    def __init__(self) -> None:
        super().__init__(status_code=status.HTTP_400_BAD_REQUEST, detail="The model does not take dimensions.")


def _dimensions_refused(exc: Exception) -> bool:
    """Whether a call sent with ``dimensions`` failed for that parameter: any-llm's typed refusal of it, or a
    provider's 400 or 422 naming it. A throttle, a timeout or any other status never is."""
    chain = list(upstream_exception_chain(exc))
    if any(isinstance(current, RateLimitError | GatewayTimeoutError) for current in chain):
        return False
    if any(isinstance(current, UnsupportedParameterError) and "dimension" in str(current).lower() for current in chain):
        return True
    _kind, code = upstream_exception_shape(exc)
    return code in _DIMENSIONS_STATUSES and any("dimension" in str(current).lower() for current in chain)


def _provider_error(dimensions: int | None) -> Callable[[Exception], HTTPException | None]:
    """``run_passthrough``'s provider-error hook: a too-long input, or a refused ``dimensions`` when one was sent."""

    def mapped(exc: Exception) -> HTTPException | None:
        if dimensions is not None and _dimensions_refused(exc):
            return _DimensionsRefused()
        return _input_too_long(exc)

    return mapped


def _request_for(app: Starlette, country: str | None) -> Request:
    """A request on ``app`` with no client, headers or body, for a call the worker makes on a key's behalf.

    It carries the country of the request that attached the file, which the country gate reads in place of
    its own (none), so a provider's country list is checked as it would have been then.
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
    """What a refused or failed embedding call means for the file: fail it now, or retry it later.

    A budget's or a balance's refusal fails the file but keeps what was embedded, as a failure that may pass
    does once its retries run out, so attaching the file again carries on instead of paying for them again.
    The file's message is fixed wording per kind; the refusal's own detail goes to the log.
    """
    code = exc.status_code
    if isinstance(exc, _InputTooLong):
        return EmbeddingInputTooLongError()
    if isinstance(exc, _DimensionsRefused):
        return IngestionRefusedError(
            "server_error",
            "The embedding model does not take the embedding_dimension this store was created with. Create the "
            "store without embedding_dimension, or with a model that takes it.",
        )
    if code == status.HTTP_429_TOO_MANY_REQUESTS:
        return IngestionRetryableError("The embedding calls were rate limited.")
    if code >= status.HTTP_500_INTERNAL_SERVER_ERROR or code == status.HTTP_408_REQUEST_TIMEOUT:
        return IngestionRetryableError("The embedding model could not be reached.")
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
        )
    if reason == INSUFFICIENT_FUNDS:
        return IngestionRefusedError(
            "server_error", "The embedding calls were refused: the balance is too low.", resumable=True
        )
    if reason == COUNTRY_NOT_SUPPORTED and country is None:
        return IngestionRefusedError(
            "server_error",
            "The embedding call was refused, since the country this file was attached from was not known and "
            "a provider's country list refuses that.",
        )
    if reason == COUNTRY_NOT_SUPPORTED:
        return IngestionRefusedError(
            "server_error", "The embedding call was refused for the country this file was attached from."
        )
    if code == status.HTTP_424_FAILED_DEPENDENCY:
        return IngestionRefusedError("server_error", "The embedding model's credentials were rejected.")
    return IngestionRefusedError("server_error", f"The embedding call was refused (HTTP {code}).")


class GatewayEmbedder:
    """Embeds as the key that attached the file, through the embeddings route's own scaffold."""

    def __init__(self, app: Starlette, config: GatewayConfig) -> None:
        self._app = app
        self._config = config

    async def _key(
        self, db: Any, api_key_id: str | None, workspace_id: uuid.UUID, user_id: str | None = None
    ) -> APIKey:
        """The key, once shown able to act in ``workspace_id`` now, and still to be ``user_id``'s when one is given."""
        if api_key_id is None:
            raise IngestionRefusedError("server_error", "The API key that attached this file was deleted.")
        key = await get_api_key_service(get_unit_of_work(db)).key(api_key_id)
        if key is None:
            raise IngestionRefusedError("server_error", "The API key that attached this file was deleted.")
        refusal = key_refusal(key, datetime.now(UTC))
        if refusal is not None:
            raise IngestionRefusedError(
                "server_error", f"The API key that attached this file is unusable: {refusal[1]}."
            )
        if key.user_id is None or key.workspace_id != workspace_id:
            raise IngestionRefusedError("server_error", "The API key that attached this file cannot act for it.")
        if user_id is not None and key.user_id != user_id:
            # A key declared in the configuration keeps its id when its owner changes.
            raise IngestionRefusedError(
                "server_error", "The API key that attached this file now belongs to another user."
            )
        missing = [scope for scope in _ATTACH_SCOPES if scope not in key.scopes]
        if missing:
            raise IngestionRefusedError(
                "server_error",
                f"The API key that attached this file no longer holds the {missing[0].value} scope.",
            )
        return key

    async def identify(self, api_key_id: str | None, workspace_id: uuid.UUID, user_id: str | None) -> ActingKey:
        async with create_session() as db:
            key = await self._key(db, api_key_id, workspace_id, user_id)
        assert key.user_id is not None  # _key refuses a key with no user
        return ActingKey(key.id, key.user_id, workspace_id)

    async def confirm(self, acting: ActingKey) -> None:
        async with create_session() as db:
            await self._key(db, acting.api_key_id, acting.workspace_id, acting.user_id)

    async def resolve(self, acting: ActingKey, model: str) -> str | None:
        # As the embeddings route resolves it for this key's user and workspace, which their aliases may change.
        async with create_session() as db:
            key = await self._key(db, acting.api_key_id, acting.workspace_id, acting.user_id)
        try:
            resolved = resolve_provider_selector(self._config, model, key.user_id, workspace_id=key.workspace_id)
        except (ValueError, AnyLLMError):
            return None
        return f"{resolved.instance}:{resolved.model}"

    async def embed(
        self,
        acting: ActingKey,
        model: str,
        inputs: list[str],
        country: str | None,
        dimensions: int | None = None,
        *,
        before_sending: Callable[[], Awaitable[None]],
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
                        "server_error", "The embedding call was refused by the workspace's access rules."
                    ) from None
        finally:
            release_scope(get_registry(request), request.scope)
        data = sorted(outcome.result.data, key=lambda item: item.index)
        if [item.index for item in data] != list(range(len(inputs))):
            # A duplicate or missing index would store a chunk under another input's vector.
            raise IngestionRetryableError("The embedding model answered with vectors that do not match its inputs.")
        return [list(item.embedding) for item in data]


class _TargetMoved(HTTPException):
    """An HTTPException, so the call is refused before it is sent and its hold given back like any refusal."""

    def __init__(self) -> None:
        super().__init__(status.HTTP_409_CONFLICT, "The embedding model moved.")


class _NotSent(HTTPException):
    """What ``before_sending`` raised, as an HTTPException for the same reason as ``_TargetMoved``: any other error
    would be recorded as the provider's failure."""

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
    """Send the call only if ``model`` (an ``instance:model``) reached that very model as it was resolved for it.

    Bounded by ``seconds``, the SDK's own retries included: a provider that stalls would otherwise hold a worker, and
    its workspace's running slot, until the whole job's time limit.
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


async def run_vector_store_ingestion(config: GatewayConfig, app: Starlette | None) -> None:
    """Ingest the files attached to vector stores until shutdown."""
    if app is None:
        logger.warning("Vector store ingestion needs the app it serves; it is not running.")
        return
    await VectorStoreIngestion.run_workers(
        lambda: build_vector_store_ingestion(app, config, GatewayEmbedder(app, config)),
        concurrency=config.vector_store_ingestion_concurrency,
        poll_interval=config.vector_store_ingestion_poll_interval_sec,
    )
