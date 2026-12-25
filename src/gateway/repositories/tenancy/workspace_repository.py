import uuid
from collections.abc import Collection, Sequence
from typing import Any

from sqlalchemy import Select, and_, delete, func, select, union
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.core.database import database_refusal
from gateway.core.sql import LIKE_ESCAPE, contains_pattern
from gateway.core.unit_of_work import UnitOfWork, session_for
from gateway.exceptions.organizations_exceptions import WorkspaceMemberAlreadyExistsError, WorkspaceNotFoundError
from gateway.models.tenancy import (
    WORKSPACE_MEMBER_WORKSPACE_FK,
    DepartedWorkspaceMember,
    User,
    Workspace,
    WorkspaceCreate,
    WorkspaceMember,
    WorkspaceMemberUpdate,
    WorkspaceUpdate,
)
from gateway.repositories.base_repository import BaseRepository
from gateway.repositories.tenancy.user_repository import user_alphabetical_order

_ORGANIZATION_CHUNK = 500

_MEMBER_UNIQUE = "uq_workspace_member_workspace_user"
_UNIQUE_VIOLATION = frozenset({"23505", "SQLITE_CONSTRAINT_UNIQUE"})
# SQLite's foreign-key refusal carries no constraint name, so it cannot be told
# from any other foreign key on this table and is not listed here.
_FOREIGN_KEY_VIOLATION = frozenset({"23503"})


def ids_in_organization(organization_id: uuid.UUID) -> Select[uuid.UUID]:
    return select(col(Workspace.id)).where(col(Workspace.organization_id) == organization_id)


class WorkspaceRepository(BaseRepository[Workspace, WorkspaceCreate, WorkspaceUpdate]):
    def __init__(self, db: AsyncSession | UnitOfWork):
        super().__init__(db, Workspace)

    async def lock(self, workspace_id: uuid.UUID) -> None:
        """PostgreSQL only: FOR UPDATE is a no-op on SQLite, so the read-decide-write races this
        lock closes are not serialized there.
        """
        await self.db.execute(select(col(Workspace.id)).where(col(Workspace.id) == workspace_id).with_for_update())

    async def lock_in_organization(self, organization_id: uuid.UUID) -> list[uuid.UUID]:
        """In id order so two callers locking overlapping sets cannot deadlock."""
        result = await self.db.execute(
            select(col(Workspace.id))
            .where(col(Workspace.organization_id) == organization_id)
            .order_by(col(Workspace.id))
            .with_for_update()
        )
        return list(result.scalars().all())

    async def lock_in_organizations_for_no_key_update(self, organization_ids: Collection[uuid.UUID]) -> None:
        """FOR NO KEY UPDATE: a holder of lock still waits for it, but inserts of rows referencing a
        workspace do not.
        """
        if not organization_ids:
            return
        await self.db.execute(
            select(col(Workspace.id))
            .where(col(Workspace.organization_id).in_(list(organization_ids)))
            .order_by(col(Workspace.id))
            .with_for_update(key_share=True)
        )

    async def get_by_ids(self, workspace_ids: Collection[uuid.UUID]) -> Sequence[Workspace]:
        if not workspace_ids:
            return []
        result = await self.db.execute(select(Workspace).where(col(Workspace.id).in_(list(workspace_ids))))
        return list(result.scalars().all())

    async def get_by_organization_and_ids(
        self, organization_id: uuid.UUID, workspace_ids: Collection[uuid.UUID]
    ) -> Sequence[Workspace]:
        if not workspace_ids:
            return []
        result = await self.db.execute(
            select(Workspace).where(
                col(Workspace.organization_id) == organization_id,
                col(Workspace.id).in_(list(workspace_ids)),
            )
        )
        return list(result.scalars().all())

    async def get_by_organization(
        self,
        organization_id: uuid.UUID,
        *,
        skip: int = 0,
        limit: int = 100,
    ) -> tuple[Sequence[Workspace], int]:
        count_result = await self.db.execute(
            select(func.count()).select_from(Workspace).where(col(Workspace.organization_id) == organization_id)
        )
        count = count_result.scalar_one()

        result = await self.db.execute(
            select(Workspace)
            .where(col(Workspace.organization_id) == organization_id)
            .order_by(col(Workspace.created_at).desc(), col(Workspace.id))
            .offset(skip)
            .limit(limit)
        )
        return list(result.scalars().all()), count

    async def get_ids_by_organization(self, organization_id: uuid.UUID) -> list[uuid.UUID]:
        result = await self.db.execute(
            select(col(Workspace.id)).where(col(Workspace.organization_id) == organization_id)
        )
        return list(result.scalars().all())

    async def page_for_contributor(
        self,
        organization_id: uuid.UUID,
        *,
        member_id: uuid.UUID | None,
        contributor_roles: Collection[str],
        search: str,
        skip: int,
        limit: int,
    ) -> tuple[Sequence[Workspace], int]:
        query = select(Workspace).where(col(Workspace.organization_id) == organization_id)
        if member_id is not None:
            query = query.join(WorkspaceMember, col(WorkspaceMember.workspace_id) == col(Workspace.id)).where(
                col(WorkspaceMember.user_id) == member_id,
                col(WorkspaceMember.status) == "active",
                col(WorkspaceMember.role).in_(contributor_roles),
            )
        if term := search.strip():
            query = query.where(func.lower(col(Workspace.name)).like(contains_pattern(term), escape=LIKE_ESCAPE))
        count = (await self.db.execute(select(func.count()).select_from(query.subquery()))).scalar_one()
        rows = await self.db.execute(
            query.order_by(func.lower(col(Workspace.name)), col(Workspace.id)).offset(skip).limit(limit)
        )
        return list(rows.scalars().all()), count

    async def page_openable(
        self, organization_id: uuid.UUID, *, user_id: uuid.UUID, every_workspace: bool, limit: int
    ) -> Sequence[tuple[uuid.UUID, str, str | None]]:
        """Return the id and name of the workspaces a user can open, with the role on their own row in each.

        The ones the user has an active row in, oldest first. With ``every_workspace``, the organization's
        others follow by name, with no role. ``limit`` drops from the end, so it never drops a workspace
        the user was added to.

        NOTE: callers must authorize ``every_workspace`` themselves.
        """
        result = await self.db.execute(
            select(col(Workspace.id), col(Workspace.name), col(WorkspaceMember.role))
            .join(
                WorkspaceMember,
                and_(
                    col(WorkspaceMember.workspace_id) == col(Workspace.id),
                    col(WorkspaceMember.user_id) == user_id,
                    col(WorkspaceMember.status) == "active",
                ),
                isouter=every_workspace,
            )
            .where(col(Workspace.organization_id) == organization_id)
            .order_by(
                col(WorkspaceMember.created_at).asc().nulls_last(),
                col(WorkspaceMember.id).asc().nulls_last(),
                func.lower(col(Workspace.name)),
                col(Workspace.id),
            )
            .limit(limit)
        )
        return list(result.tuples().all())

    async def get_as_stored(self, workspace_id: uuid.UUID) -> Workspace | None:
        """A deletion can commit before the lock is granted, and get would answer from the identity
        map with the removed row.
        """
        result = await self.db.execute(
            select(Workspace).where(col(Workspace.id) == workspace_id).execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def get_organization_id(self, workspace_id: uuid.UUID) -> uuid.UUID | None:
        result = await self.db.execute(select(col(Workspace.organization_id)).where(col(Workspace.id) == workspace_id))
        return result.scalar_one_or_none()

    async def list_workspace_organizations(self, organization_ids: Collection[uuid.UUID]) -> dict[uuid.UUID, uuid.UUID]:
        ids = list(organization_ids)
        organizations: dict[uuid.UUID, uuid.UUID] = {}
        for start in range(0, len(ids), _ORGANIZATION_CHUNK):
            result = await self.db.execute(
                select(col(Workspace.id), col(Workspace.organization_id)).where(
                    col(Workspace.organization_id).in_(ids[start : start + _ORGANIZATION_CHUNK])
                )
            )
            organizations.update((workspace_id, organization_id) for workspace_id, organization_id in result.all())
        return organizations

    async def get_organization_ids(self, workspace_ids: Collection[uuid.UUID]) -> set[uuid.UUID]:
        if not workspace_ids:
            return set()
        result = await self.db.execute(
            select(col(Workspace.organization_id)).where(col(Workspace.id).in_(list(workspace_ids))).distinct()
        )
        return set(result.scalars().all())

    async def get_by_organization_and_name(self, organization_id: uuid.UUID, name: str) -> Workspace | None:
        result = await self.db.execute(
            select(Workspace).where(
                col(Workspace.organization_id) == organization_id,
                col(Workspace.name) == name,
            )
        )
        return result.scalars().first()

    async def get_sole_by_organization(self, organization_id: uuid.UUID) -> Workspace | None:
        result = await self.db.execute(
            select(Workspace).where(col(Workspace.organization_id) == organization_id).limit(2)
        )
        workspaces = result.scalars().all()
        return workspaces[0] if len(workspaces) == 1 else None

    async def create_workspace(
        self,
        *,
        name: str,
        organization_id: uuid.UUID,
        created_by_user_id: uuid.UUID | None,
        description: str | None = None,
    ) -> Workspace:
        workspace = Workspace(
            name=name,
            description=description,
            organization_id=organization_id,
            created_by_user_id=created_by_user_id,
        )
        self.db.add(workspace)
        await self.db.flush()
        await self.db.refresh(workspace)
        return workspace

    async def update_workspace(self, workspace: Workspace, update_data: dict[str, Any]) -> Workspace:
        workspace.sqlmodel_update(update_data)
        self.db.add(workspace)
        await self.db.flush()
        await self.db.refresh(workspace)
        return workspace

    async def delete_workspace(self, workspace: Workspace) -> None:
        await self.db.delete(workspace)
        await self.db.flush()


class WorkspaceMemberRepository:
    def __init__(self, db: AsyncSession | UnitOfWork):
        self._db = db

    @property
    def db(self) -> AsyncSession:
        return session_for(self._db) if isinstance(self._db, UnitOfWork) else self._db

    async def get_by_workspace(
        self,
        workspace_id: uuid.UUID,
        *,
        skip: int = 0,
        limit: int = 100,
    ) -> tuple[Sequence[WorkspaceMember], int]:
        count_result = await self.db.execute(
            select(func.count()).select_from(WorkspaceMember).where(col(WorkspaceMember.workspace_id) == workspace_id)
        )
        count = count_result.scalar_one()

        result = await self.db.execute(
            select(WorkspaceMember)
            .join(User, col(WorkspaceMember.user_id) == col(User.id))
            .where(col(WorkspaceMember.workspace_id) == workspace_id)
            .order_by(user_alphabetical_order(), col(WorkspaceMember.id))
            .offset(skip)
            .limit(limit)
        )
        return list(result.scalars().all()), count

    async def get_by_workspace_and_user(
        self,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> WorkspaceMember | None:
        result = await self.db.execute(
            select(WorkspaceMember).where(
                col(WorkspaceMember.workspace_id) == workspace_id,
                col(WorkspaceMember.user_id) == user_id,
            )
        )
        return result.scalars().first()

    async def active_role(self, workspace_id: uuid.UUID, user_id: uuid.UUID) -> str | None:
        result = await self.db.execute(
            select(col(WorkspaceMember.role)).where(
                col(WorkspaceMember.workspace_id) == workspace_id,
                col(WorkspaceMember.user_id) == user_id,
                col(WorkspaceMember.status) == "active",
            )
        )
        return result.scalar_one_or_none()

    async def get_active_by_workspace_and_user(
        self,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> WorkspaceMember | None:
        """A suspended membership grants nothing, unlike the any-status variant that mutation paths
        use to revive a row.
        """
        result = await self.db.execute(
            select(WorkspaceMember).where(
                col(WorkspaceMember.workspace_id) == workspace_id,
                col(WorkspaceMember.user_id) == user_id,
                col(WorkspaceMember.status) == "active",
            )
        )
        return result.scalars().first()

    async def active_user_ids_with_roles(self, workspace_id: uuid.UUID, roles: Collection[str]) -> list[uuid.UUID]:
        if not roles:
            return []
        result = await self.db.execute(
            select(col(WorkspaceMember.user_id))
            .where(
                col(WorkspaceMember.workspace_id) == workspace_id,
                col(WorkspaceMember.status) == "active",
                col(WorkspaceMember.role).in_(list(roles)),
            )
            .order_by(col(WorkspaceMember.created_at), col(WorkspaceMember.id))
        )
        return list(result.scalars().all())

    async def get_active_pairs(
        self, workspace_ids: Collection[uuid.UUID], user_ids: Collection[uuid.UUID], *, lock: bool = False
    ) -> set[tuple[uuid.UUID, uuid.UUID]]:
        """lock holds the memberships found until the transaction ends, so a removal waits
        (PostgreSQL only).
        """
        if not workspace_ids or not user_ids:
            return set()
        statement = select(col(WorkspaceMember.workspace_id), col(WorkspaceMember.user_id)).where(
            col(WorkspaceMember.workspace_id).in_(list(workspace_ids)),
            col(WorkspaceMember.user_id).in_(list(user_ids)),
            col(WorkspaceMember.status) == "active",
        )
        if lock:
            statement = statement.with_for_update()
        result = await self.db.execute(statement)
        return set(result.tuples().all())

    async def get_by_workspaces_and_user(
        self,
        workspace_ids: Collection[uuid.UUID],
        user_id: uuid.UUID,
    ) -> list[WorkspaceMember]:
        """populate_existing so a caller reading under the workspace locks sees what another
        transaction committed.
        """
        if not workspace_ids:
            return []
        result = await self.db.execute(
            select(WorkspaceMember)
            .where(
                col(WorkspaceMember.workspace_id).in_(workspace_ids),
                col(WorkspaceMember.user_id) == user_id,
            )
            .execution_options(populate_existing=True)
        )
        return list(result.scalars().all())

    async def get_workspaces_for_user(
        self,
        *,
        user_id: uuid.UUID,
        organization_id: uuid.UUID,
        skip: int = 0,
        limit: int = 100,
    ) -> tuple[Sequence[WorkspaceMember], int]:
        count_result = await self.db.execute(
            select(func.count())
            .select_from(WorkspaceMember)
            .join(Workspace, col(Workspace.id) == col(WorkspaceMember.workspace_id))
            .where(
                col(WorkspaceMember.user_id) == user_id,
                col(Workspace.organization_id) == organization_id,
                col(WorkspaceMember.status) == "active",
            )
        )
        count = count_result.scalar_one()

        result = await self.db.execute(
            select(WorkspaceMember)
            .join(Workspace, col(Workspace.id) == col(WorkspaceMember.workspace_id))
            .where(
                col(WorkspaceMember.user_id) == user_id,
                col(Workspace.organization_id) == organization_id,
                col(WorkspaceMember.status) == "active",
            )
            .order_by(col(WorkspaceMember.created_at), col(WorkspaceMember.id))
            .offset(skip)
            .limit(limit)
        )
        return list(result.scalars().all()), count

    async def get_workspace_ids_for_user(
        self,
        *,
        user_id: uuid.UUID,
        organization_id: uuid.UUID,
        roles: Collection[str] | None = None,
    ) -> list[uuid.UUID]:
        """Unpaged on purpose: a page boundary would silently drop workspaces from the caller's
        usage totals.
        """
        result = await self.db.execute(
            select(col(WorkspaceMember.workspace_id))
            .join(Workspace, col(Workspace.id) == col(WorkspaceMember.workspace_id))
            .where(
                col(WorkspaceMember.user_id) == user_id,
                col(Workspace.organization_id) == organization_id,
                col(WorkspaceMember.status) == "active",
                *([col(WorkspaceMember.role).in_(list(roles))] if roles is not None else []),
            )
        )
        return list(result.scalars().all())

    async def user_ids_for_members(self, member_ids: Collection[uuid.UUID]) -> list[uuid.UUID]:
        if not member_ids:
            return []
        result = await self.db.execute(
            select(col(WorkspaceMember.user_id)).where(col(WorkspaceMember.id).in_(list(member_ids))).distinct()
        )
        return list(result.scalars().all())

    async def ids_for_user(self, user_id: uuid.UUID) -> list[uuid.UUID]:
        result = await self.db.execute(
            union(
                select(col(WorkspaceMember.id)).where(col(WorkspaceMember.user_id) == user_id),
                select(DepartedWorkspaceMember.member_id).where(DepartedWorkspaceMember.user_id == user_id),
            )
        )
        return list(result.scalars().all())

    async def ids_for_workspace(self, workspace_id: uuid.UUID) -> list[uuid.UUID]:
        result = await self.db.execute(
            union(
                select(col(WorkspaceMember.id)).where(col(WorkspaceMember.workspace_id) == workspace_id),
                select(DepartedWorkspaceMember.member_id).where(DepartedWorkspaceMember.workspace_id == workspace_id),
            )
        )
        return list(result.scalars().all())

    async def page_active_ids_for_workspace(
        self, workspace_id: uuid.UUID, *, skip: int, limit: int
    ) -> tuple[list[uuid.UUID], int]:
        """Ordered by ID so two pages of an unchanged set neither repeat nor omit a row."""
        active = (col(WorkspaceMember.workspace_id) == workspace_id, col(WorkspaceMember.status) == "active")
        count_result = await self.db.execute(select(func.count()).select_from(WorkspaceMember).where(*active))
        result = await self.db.execute(
            select(col(WorkspaceMember.id)).where(*active).order_by(col(WorkspaceMember.id)).offset(skip).limit(limit)
        )
        return list(result.scalars().all()), count_result.scalar_one()

    async def get_workspace_id(self, workspace_member_id: uuid.UUID) -> uuid.UUID | None:
        """A removed member's membership ID still answers with the workspace they were removed from."""
        result = await self.db.execute(
            union(
                select(col(WorkspaceMember.workspace_id)).where(col(WorkspaceMember.id) == workspace_member_id),
                select(DepartedWorkspaceMember.workspace_id).where(
                    DepartedWorkspaceMember.member_id == workspace_member_id
                ),
            )
        )
        return result.scalar_one_or_none()

    async def get_ids_by_organization(self, organization_id: uuid.UUID) -> list[uuid.UUID]:
        result = await self.db.execute(
            union(
                select(col(WorkspaceMember.id))
                .join(Workspace, col(Workspace.id) == col(WorkspaceMember.workspace_id))
                .where(col(Workspace.organization_id) == organization_id),
                select(DepartedWorkspaceMember.member_id).where(
                    DepartedWorkspaceMember.workspace_id.in_(ids_in_organization(organization_id))
                ),
            )
        )
        return list(result.scalars().all())

    async def _returning_id(self, workspace_id: uuid.UUID, user_id: uuid.UUID) -> uuid.UUID | None:
        """Callers hold the workspace's row lock, so two additions of one person cannot both claim
        it.
        """
        result = await self.db.execute(
            delete(DepartedWorkspaceMember)
            .where(
                DepartedWorkspaceMember.workspace_id == workspace_id,
                DepartedWorkspaceMember.user_id == user_id,
            )
            .returning(DepartedWorkspaceMember.member_id)
        )
        return result.scalar_one_or_none()

    async def create(
        self,
        *,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
        role: str = "member",
        status: str = "active",
    ) -> WorkspaceMember:
        member = WorkspaceMember(workspace_id=workspace_id, user_id=user_id, role=role, status=status)
        returning_id = await self._returning_id(workspace_id, user_id)
        if returning_id is not None:
            member.id = returning_id
        self.db.add(member)
        await self.db.flush()
        await self.db.refresh(member)
        return member

    async def add(self, *, workspace_id: uuid.UUID, user_id: uuid.UUID, role: str = "member") -> WorkspaceMember:
        """No savepoint: on SQLite it would be the outermost transaction, and releasing it would
        commit the member before the caller's listener has run.
        """
        member = WorkspaceMember(workspace_id=workspace_id, user_id=user_id, role=role, status="active")
        returning_id = await self._returning_id(workspace_id, user_id)
        if returning_id is not None:
            member.id = returning_id
        self.db.add(member)
        try:
            await self.db.flush()
        except IntegrityError as exc:
            code, constraint = database_refusal(exc)
            # SQLite names no constraint, but the pair is the table's only unique one
            # besides the generated primary key.
            if code in _UNIQUE_VIOLATION and constraint in (_MEMBER_UNIQUE, None):
                raise WorkspaceMemberAlreadyExistsError(user_id) from None
            if code in _FOREIGN_KEY_VIOLATION and constraint == WORKSPACE_MEMBER_WORKSPACE_FK:
                raise WorkspaceNotFoundError(workspace_id) from None
            raise
        await self.db.refresh(member)
        return member

    async def update(self, member: WorkspaceMember, update: WorkspaceMemberUpdate) -> WorkspaceMember:
        member.sqlmodel_update(update.model_dump(exclude_unset=True))
        self.db.add(member)
        await self.db.flush()
        await self.db.refresh(member)
        return member

    async def delete(self, member: WorkspaceMember) -> None:
        await self.db.execute(
            delete(DepartedWorkspaceMember).where(
                DepartedWorkspaceMember.workspace_id == member.workspace_id,
                DepartedWorkspaceMember.user_id == member.user_id,
            )
        )
        self.db.add(
            DepartedWorkspaceMember(workspace_id=member.workspace_id, user_id=member.user_id, member_id=member.id)
        )
        await self.db.delete(member)
        await self.db.flush()


__all__ = ["WorkspaceMemberRepository", "WorkspaceRepository"]
