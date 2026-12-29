"""Where the stores of a workspace stand, and how far their runs are, is worked out in SQL: on SQLite as on PostgreSQL,
which the integration tests cover."""

import asyncio
import uuid
from pathlib import Path

from sqlalchemy import update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the shared metadata)
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.tenancy import Organization, Workspace
from gateway.models.vector_stores import VectorStore, VectorStoreFile, VectorStoreJob, VectorStoreReindex
from gateway.repositories.vector_stores import (
    IndexProgress,
    MissingFiles,
    PageCut,
    PausedRun,
    StoreAudience,
    StoreMove,
    VectorStoreRepositories,
    WorkspaceMove,
)


def _run(store_id: str, model: str, dimension: int | None, **values: object) -> VectorStoreReindex:
    return VectorStoreReindex(
        id=f"vsri_{store_id}",
        vector_store_id=store_id,
        from_index_version=1,
        from_collection="c",
        from_embedding_model="old",
        to_index_version=2,
        to_collection="c2",
        to_embedding_model=model,
        to_embedding_dimension=dimension,
        **values,
    )


def test_stores_and_runs_are_counted_on_sqlite(tmp_path: Path) -> None:
    workspace_id = uuid.uuid4()

    async def scenario() -> None:
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'moves.db'}")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(SQLModel.metadata.create_all)
            async with async_sessionmaker(engine, expire_on_commit=False)() as session:
                organization = Organization(name="Org", slug="org")
                session.add(organization)
                await session.flush()
                session.add(Workspace(id=workspace_id, name="Main", organization_id=organization.id))
                await session.flush()
                for store_id, model in (("left", "old"), ("on", "new"), ("moving", "old"), ("elsewhere", "new")):
                    session.add(
                        VectorStore(
                            id=store_id,
                            workspace_id=workspace_id,
                            collection_name="c",
                            embedding_model=model,
                            embedding_dimension=8,
                            visibility="workspace",
                        )
                    )
                await session.flush()
                for store_id in ("left", "moving"):
                    for number in range(3):
                        session.add(
                            VectorStoreFile(
                                vector_store_id=store_id,
                                file_id=f"file-{number}",
                                status="completed",
                                chunking_strategy={},
                                chunk_count=2,
                                usage_bytes=10,
                                published_generation=uuid.uuid4(),
                            )
                        )
                session.add(_run("moving", "new", 8, workspace_id=workspace_id))
                session.add(_run("elsewhere", "new", 4, workspace_id=workspace_id, to_dimension_requested=True))
                await session.flush()
                session.add(
                    VectorStoreJob(
                        generation=uuid.uuid4(),
                        vector_store_id="moving",
                        workspace_id=workspace_id,
                        file_id="file-0",
                        kind="reindex_file",
                        status="failed",
                        reindex_id="vsri_moving",
                    )
                )
                await session.commit()

                uow = UnitOfWork(session)
                move = WorkspaceMove(StoreAudience(workspace_id, None), "new", None)
                async with uow:
                    repos = VectorStoreRepositories.on(uow)
                    rows = await repos.reindexes.page_of_move(move, PageCut(limit=10), standing=None)
                    assert {row.store_id: row.standing for row in rows} == {
                        "left": StoreMove.TO_MOVE,
                        "on": StoreMove.ON_MODEL,
                        "moving": StoreMove.MOVING,
                        "elsewhere": StoreMove.MOVING_ELSEWHERE,
                    }
                    standings = await repos.reindexes.standings(move)
                    assert all(sum(by_visibility.values()) == 1 for by_visibility in standings.values())
                    assert await repos.reindexes.stores_to_move(move) == ["left"]
                    size = MissingFiles(3, 6, 30)
                    assert await repos.files.searchable_size_of_all(move.to_move()) == size
                    assert await repos.files.searchable_sizes(["left", "on"]) == {"left": size}
                    assert await repos.files.searchable_sizes(move.to_move()) == {"left": size}
                    await repos.stores.limit_lock_waits(10)
                    progress = await repos.files.progress(["vsri_moving", "vsri_elsewhere"])
                    assert progress == {"vsri_moving": IndexProgress(total=3, missing=3, failed=1)}

                await session.execute(update(VectorStoreReindex).values(status="paused", pauses=1))
                await session.execute(update(VectorStoreJob).values(failed_after_pauses=0))
                await session.commit()
                async with uow:
                    repos = VectorStoreRepositories.on(uow)
                    assert await repos.reindexes.paused(move.audience) == [
                        PausedRun("vsri_elsewhere", "elsewhere", "new", prepared=False),
                        PausedRun("vsri_moving", "moving", "new", prepared=False),
                    ]
                    for skip_failed, moving in ((False, 30), (True, 20)):
                        assert await repos.files.left_of_paused(
                            move.audience, skip_failed=skip_failed, retry_skipped=False
                        ) == {"vsri_moving": moving}
        finally:
            await engine.dispose()

    asyncio.run(scenario())
