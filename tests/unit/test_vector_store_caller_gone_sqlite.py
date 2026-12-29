"""A row naming a user or key deleted meanwhile is refused as the caller's on SQLite, which names no constraint."""

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest
from sqlalchemy import event
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the shared metadata)
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import Organization, Workspace
from gateway.models.users import User
from gateway.models.vector_stores import VectorStore, VectorStoreFile, VectorStoreJobKind
from gateway.repositories.vector_stores import CallerGone, VectorStoreRepositories

_WORKSPACE = uuid.uuid4()


class _Undone(Exception):
    """Rolls the live caller's write back, so the second is the same write rather than a duplicate."""


_WRITES: dict[str, Callable[[VectorStoreRepositories, str], Awaitable[object]]] = {
    "create": lambda repos, caller: repos.stores.add(
        workspace_id=_WORKSPACE, collection_name="c2", embedding_model="m", created_by=caller
    ),
    "attach": lambda repos, caller: repos.files.add(
        vector_store_id="vs_1", file_id="file-new", chunking_strategy={}, attached_by=caller
    ),
    "queue": lambda repos, caller: repos.jobs.enqueue(
        vector_store_id="vs_1",
        workspace_id=_WORKSPACE,
        file_id="file-here",
        kind=VectorStoreJobKind.INGEST_FILE,
        api_key_id=caller,
        user_id=None,
    ),
    "re-index": lambda repos, caller: repos.reindexes.add(
        vector_store_id="vs_1",
        workspace_id=_WORKSPACE,
        user_id=caller,
        from_index_version=1,
        from_collection="c",
        from_embedding_model="m",
        to_index_version=2,
        to_collection="c2",
        to_embedding_model="n",
    ),
}


@pytest.mark.parametrize("write", _WRITES)
def test_a_write_naming_a_deleted_caller_says_so(tmp_path: Path, write: str) -> None:
    """The same write goes through for a live caller, so the caller is the one reference missing in the second."""

    async def scenario() -> None:
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'gone.db'}")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(SQLModel.metadata.create_all)
            sessions = async_sessionmaker(engine, expire_on_commit=False)
            async with sessions() as seed:
                organization = Organization(name="Org", slug="org")
                seed.add(organization)
                await seed.flush()
                seed.add(Workspace(id=_WORKSPACE, name="Main", organization_id=organization.id))
                await seed.flush()
                seed.add(VectorStore(id="vs_1", workspace_id=_WORKSPACE, collection_name="c", embedding_model="m"))
                await seed.flush()
                seed.add(VectorStoreFile(vector_store_id="vs_1", file_id="file-here", chunking_strategy={}))
                seed.add(User(user_id="live"))
                await seed.flush()
                seed.add(APIKey(id="live", key_hash="h", workspace_id=_WORKSPACE, user_id="live"))
                await seed.commit()
            await engine.dispose()
            # As the app does for every SQLite connection.
            event.listen(engine.sync_engine, "connect", lambda raw, _: raw.execute("PRAGMA foreign_keys=ON"))
            async with sessions() as session:
                uow = UnitOfWork(session)
                with pytest.raises(_Undone):
                    async with uow:
                        await _WRITES[write](VectorStoreRepositories.on(uow), "live")
                        raise _Undone
                with pytest.raises(CallerGone):
                    async with uow:
                        await _WRITES[write](VectorStoreRepositories.on(uow), "gone")
        finally:
            await engine.dispose()

    asyncio.run(scenario())
