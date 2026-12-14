"""The vector store ingestion worker, wired to the gateway: its files, its embeddings path, the tenant's database.

The worker's embedding calls go through ``run_passthrough``, the scaffold the
embeddings route runs, on a request made for the purpose: the key that attached
the file is the caller, so the same user, workspace, rate limit, pricing,
budget reservation, usage row and settlement apply as to that key's own
``/v1/embeddings`` call, and the row is recorded under the same endpoint label.
"""

from __future__ import annotations

import os
import socket
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException, status
from starlette.requests import Request

from gateway.api.deps import build_budget_service, build_file_service, get_api_key_service, get_unit_of_work
from gateway.api.routes._passthrough import run_passthrough
from gateway.api.routes.embeddings import (
    USAGE_ENDPOINT,
    call_embedding_provider,
    embedding_estimate,
    refuse_non_embedding,
)
from gateway.core.config import GatewayConfig
from gateway.core.database import create_session
from gateway.core.unit_of_work import create_unit_of_work
from gateway.exceptions import TenancyError
from gateway.inflight import get_registry, release_scope
from gateway.log_config import logger
from gateway.services.api_keys import key_refusal
from gateway.services.files import FileBackends
from gateway.services.inference import EMBEDDINGS_BILLING
from gateway.services.vector_stores import (
    AnyVectorDatabases,
    IngestedFiles,
    IngestionRefusedError,
    IngestionRetryableError,
    VectorDatabaseOpener,
    VectorStoreIngestion,
)

if TYPE_CHECKING:
    from starlette.applications import Starlette

    from gateway.models.api_keys import APIKey

# How much of a refusal's public detail a failed file's message repeats.
_DETAIL_CHARS = 300


def _worker_name() -> str:
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"


def _request_for(app: Starlette) -> Request:
    """A request on ``app`` with no client, headers or body, for a call the worker makes on a key's behalf."""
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
        }
    )


def _refusal(exc: HTTPException) -> Exception:
    """What a refused or failed embedding call means for the file: fail it now, or retry it later."""
    detail = str(exc.detail)[:_DETAIL_CHARS]
    code = exc.status_code
    if code == status.HTTP_429_TOO_MANY_REQUESTS:
        return IngestionRetryableError("The embedding calls were rate limited.")
    if code >= status.HTTP_500_INTERNAL_SERVER_ERROR or code == status.HTTP_408_REQUEST_TIMEOUT:
        return IngestionRetryableError("The embedding model could not be reached.")
    if code == status.HTTP_402_PAYMENT_REQUIRED:
        return IngestionRefusedError("server_error", f"The embedding cost was refused: {detail}")
    if code == status.HTTP_424_FAILED_DEPENDENCY:
        return IngestionRefusedError("server_error", "The embedding model's credentials were rejected.")
    return IngestionRefusedError("server_error", f"The embedding call was refused: {detail}")


class GatewayEmbedder:
    """Embeds as the key that attached the file, through the embeddings route's own scaffold."""

    def __init__(self, app: Starlette, config: GatewayConfig) -> None:
        self._app = app
        self._config = config

    async def _key(self, db: Any, api_key_id: str | None, workspace_id: uuid.UUID | None) -> APIKey:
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
        if key.user_id is None or (workspace_id is not None and key.workspace_id != workspace_id):
            raise IngestionRefusedError("server_error", "The API key that attached this file cannot act for it.")
        return key

    async def billed_user(self, api_key_id: str | None, workspace_id: uuid.UUID) -> str:
        async with create_session() as db:
            key = await self._key(db, api_key_id, workspace_id)
        assert key.user_id is not None  # _key refuses a key with no user
        return key.user_id

    async def embed(self, api_key_id: str, model: str, inputs: list[str]) -> list[list[float]]:
        request = _request_for(self._app)
        try:
            async with create_session() as db:
                key = await self._key(db, api_key_id, None)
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
                        call_provider=partial(call_embedding_provider, selector=model, inputs=inputs),
                        refuse_model=partial(refuse_non_embedding, model),
                        estimate=embedding_estimate(inputs),
                        enforce_require_pricing=True,
                        billing=EMBEDDINGS_BILLING,
                    )
                except HTTPException as exc:
                    raise _refusal(exc) from None
                except TenancyError as exc:
                    raise IngestionRefusedError(
                        "server_error", f"The embedding call was refused: {str(exc)[:_DETAIL_CHARS]}"
                    ) from None
        finally:
            release_scope(get_registry(request), request.scope)
        data = sorted(outcome.result.data, key=lambda item: item.index)
        return [list(item.embedding) for item in data]


def _file_backends(app: Starlette) -> FileBackends | None:
    storage = getattr(app.state, "file_store", None)
    provider_files = getattr(app.state, "provider_files", None)
    if storage is None or provider_files is None:
        return None
    return FileBackends(storage=storage, provider_files=provider_files)


def build_vector_store_ingestion(
    app: Starlette,
    config: GatewayConfig,
    *,
    databases: VectorDatabaseOpener | None = None,
    worker: str | None = None,
    clock: Callable[[], datetime] | None = None,
) -> VectorStoreIngestion:
    """The ingestion service as the worker runs it, on ``app``'s file store, log writer and rate limits."""

    @asynccontextmanager
    async def files() -> AsyncIterator[IngestedFiles | None]:
        backends = _file_backends(app)
        if backends is None:
            yield None
            return
        async with create_unit_of_work() as uow:
            yield build_file_service(uow, backends, config)

    return VectorStoreIngestion(
        units=create_unit_of_work,
        files=files,
        embedder=GatewayEmbedder(app, config),
        databases=databases or AnyVectorDatabases(),
        config=config,
        worker=worker or _worker_name(),
        **({"clock": clock} if clock is not None else {}),
    )


async def run_vector_store_ingestion(config: GatewayConfig, app: Starlette | None) -> None:
    """Ingest the files attached to vector stores until shutdown."""
    if app is None:
        logger.warning("Vector store ingestion needs the app it serves; it is not running.")
        return
    await VectorStoreIngestion.run_workers(
        lambda: build_vector_store_ingestion(app, config),
        concurrency=config.vector_store_ingestion_concurrency,
        poll_interval=config.vector_store_ingestion_poll_interval_sec,
    )
