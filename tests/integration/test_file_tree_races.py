"""Two writers landing at one Otari Files path at once, against PostgreSQL's unique index over a tree's paths."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session

from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.api.deps.vector_stores import file_removal_listener
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.api_keys import APIKey
from gateway.models.files import FileObject
from gateway.ports.provider_file_port import ProviderFilePort
from gateway.repositories.files import FileProviderCopyRepository, FileRepositories, FileRepository
from gateway.services.files import FileBackends, FileService, NewFile

from .conftest import _to_async_url

_PATH = "AGENTS.md"


class _PausingFiles(FileRepository):
    """A file repository that stops once, between retiring a path's old version and serving the new one."""

    def __init__(self, uow: UnitOfWork, pause: Callable[[], Awaitable[None]]) -> None:
        super().__init__(uow)
        self._pause: Callable[[], Awaitable[None]] | None = pause

    async def retire_path(self, record: FileObject, at: datetime) -> list[str]:
        retired = await super().retire_path(record, at)
        if self._pause is not None:
            pause, self._pause = self._pause, None
            await pause()
        return retired


async def _chunks(data: bytes) -> AsyncIterator[bytes]:
    yield data


def _upload(user_id: str, workspace_id: uuid.UUID, data: bytes) -> NewFile:
    return NewFile(
        user_id=user_id,
        workspace_id=workspace_id,
        filename=None,
        content_type="text/markdown",
        purpose="user_data",
        chunks=_chunks(data),
        path=_PATH,
    )


async def _race(database_url: str, store: LocalDirFileStore, user_id: str, workspace_id: uuid.UUID) -> None:
    engine = create_async_engine(_to_async_url(database_url))
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    backends = FileBackends(storage=store, provider_files=cast(ProviderFilePort, None))
    first_paused, first_may_go = asyncio.Event(), asyncio.Event()

    async def pause() -> None:
        first_paused.set()
        await first_may_go.wait()

    async def default_workspace() -> uuid.UUID:
        return workspace_id

    async def write(data: bytes, *, pausing: bool) -> None:
        async with sessions() as session:
            uow = UnitOfWork(session)
            files = _PausingFiles(uow, pause) if pausing else FileRepository(uow)
            repositories = FileRepositories(files=files, provider_copies=FileProviderCopyRepository(uow))
            config = GatewayConfig()
            service = FileService(
                uow, repositories, backends, config, default_workspace, file_removal_listener(uow, config)
            )
            if not pausing:
                # The second writer lands its whole commit inside the first one's.
                await first_paused.wait()
            try:
                await service.store(_upload(user_id, workspace_id, data))
            finally:
                if not pausing:
                    first_may_go.set()

    try:
        await asyncio.gather(write(b"committed second", pausing=True), write(b"committed first", pausing=False))
    finally:
        await engine.dispose()


def test_two_writers_at_one_path_leave_the_last_to_commit_served(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    test_config: GatewayConfig,
    tmp_path: Path,
) -> None:
    """The loser of the unique index retries once rather than answering 500, and the first version's bytes go."""
    client.post(f"{API_ROOT}/users", json={"user_id": "racer", "alias": "racer"}, headers=master_key_header)
    created = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "racer", "user_id": "racer", "scopes": ["files:read", "files:write"]},
        headers=master_key_header,
    )
    assert created.status_code == 200, created.text
    session = db_session_factory()
    try:
        workspace_id = session.execute(select(APIKey.workspace_id).where(APIKey.user_id == "racer")).scalar_one()
    finally:
        session.close()

    store = LocalDirFileStore(str(tmp_path))
    asyncio.run(_race(test_config.database_url, store, "racer", workspace_id))

    headers = {"Authorization": f"Bearer {created.json()['key']}"}
    cast(Any, client.app).state.file_store = store
    assert client.get(f"{API_ROOT}/fs/{_PATH}", headers=headers).content == b"committed second"
    assert [blob.read_bytes() for blob in tmp_path.rglob("*") if blob.is_file()] == [b"committed second"]
