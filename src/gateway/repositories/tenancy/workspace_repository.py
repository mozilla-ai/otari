"""Data access for workspaces and their memberships."""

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

_MEMBER_UNIQUE = "uq_workspace_member_workspace_user"
_UNIQUE_VIOLATION = frozenset({"23505", "SQLITE_CONSTRAINT_UNIQUE"})
# SQLite's foreign-key refusal carries no constraint name, so it cannot be told
# from any other foreign key on this table and is not listed here.
_FOREIGN_KEY_VIOLATION = frozenset({"23503"})


def ids_in_organization(organization_id: uuid.UUID) -> Select[uuid.UUID]:
    """Select the ID of every workspace in an organization, for use as a subquery."""
    return select(col(Workspace.id)).where(col(Workspace.organization_id) == organization_id)


class WorkspaceRepository(BaseRepository[Workspace, WorkspaceCreate, WorkspaceUpdate]):
    """Repository for workspace rows."""

    def __init__(self, db: AsyncSession | UnitOfWork):
        super().__init__(db, Workspace)

    async def lock(self, workspace_id: uuid.UUID) -> None:
        """Take a row lock on the workspace, serializing what is read and written against it.

        Mirrors ``OrganizationRepository.lock``: a writer that reads several of
        a workspace's own rows, decides something from their combined state,
        and writes based on that decision needs the whole read-decide-write
        sequence to run as if serialized, which no single row's unique index
        can enforce on its own. Several independent races share this lock:

        - "At most one pinned provider-key override per workspace+provider"
          spans a variable set of override rows, one per candidate key.
        - A budget default's creation reads the workspace's current members
          before materializing, and a concurrent membership-creation path
          reads the workspace's current defaults before materializing the new
          member; without a shared lock both transactions can run their read
          before either commits its write, and the member who joined right
          around the default's creation gets neither's ceiling. Every
          membership-creation path (``WorkspaceService.create_workspace``
          excepted, since a just-created workspace has no default that could
          race it) takes this same lock before its own read, so the two either
          serialize or, for ``create_workspace``, never overlap.
        - A workspace's deletion reads its memberships before announcing them,
          and a membership created after that read rides the delete cascade
          while the ceiling keyed on it survives.
        - A workspace's deletion sweeps the ceilings keyed on the workspace and
          on its memberships, and a ceiling created directly on either scope
          after that sweep outlives the workspace.

        PostgreSQL only, for the reason ``OrganizationRepository.lock`` gives:
        ``FOR UPDATE`` is a no-op on SQLite and a bare ``SELECT`` opens no
        transaction there, so this serializes nothing. A deployment that needs
        these guarantees runs PostgreSQL.
        """
        await self.db.execute(select(col(Workspace.id)).where(col(Workspace.id) == workspace_id).with_for_update())

    async def lock_in_organization(self, organization_id: uuid.UUID) -> list[uuid.UUID]:
        """Take ``lock`` on every workspace in an organization, in id order, and return their ids.

        In id order so two callers locking overlapping sets cannot deadlock.
        """
        result = await self.db.execute(
            select(col(Workspace.id))
            .where(col(Workspace.organization_id) == organization_id)
            .order_by(col(Workspace.id))
            .with_for_update()
        )
        return list(result.scalars().all())

    async def lock_in_organizations_for_no_key_update(self, organization_ids: Collection[uuid.UUID]) -> None:
        """Lock every workspace in these organizations, in id order, against ``lock`` and no more.

        ``FOR NO KEY UPDATE`` rather than the ``FOR UPDATE`` that :meth:`lock` takes, for the reason
        ``OrganizationRepository.lock_settings`` gives: a holder of ``lock`` still waits for this one,
        while an insert of a row that references a workspace does not. A caller that goes on to lock
        a row such an insert also references would otherwise deadlock with it.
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
        """Return the workspaces named by a batch of ids (order unspecified).

        Lets a caller resolve only the workspaces it references instead of
        paging the organization's whole list.
        """
        if not workspace_ids:
            return []
        result = await self.db.execute(select(Workspace).where(col(Workspace.id).in_(list(workspace_ids))))
        return list(result.scalars().all())

    async def get_by_organization_and_ids(
        self, organization_id: uuid.UUID, workspace_ids: Collection[uuid.UUID]
    ) -> Sequence[Workspace]:
        """Return an organization's own workspaces named by a batch of ids (order unspecified).

        A workspace id outside the organization is excluded by the query, not filtered afterward.
        """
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
        """Return a page of an organization's workspaces, newest first, plus the total."""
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
        """Return the ID of every workspace in an organization."""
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
        """Search a page of writable workspaces, restricted to active membership for a non-manager."""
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
        """Return the id and name of the workspaces a user can open, with their role in each.

        The ones the user is an active member of, oldest membership first. With ``every_workspace``, the
        organization's others follow by name, with no role. ``limit`` drops from the end, so it never
        drops a membership to make room for a workspace the user is not in.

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
        """Return the workspace as the database holds it now, past this session's copy of the row.

        For a caller that waited on ``lock``: a deletion of the workspace commits before that lock is granted,
        and :meth:`get` would answer from the identity map with the row the deletion removed.
        """
        result = await self.db.execute(
            select(Workspace).where(col(Workspace.id) == workspace_id).execution_options(populate_existing=True)
        )
        return result.scalar_one_or_none()

    async def get_organization_id(self, workspace_id: uuid.UUID) -> uuid.UUID | None:
        """Return the ID of the organization that owns a workspace, or None."""
        result = await self.db.execute(select(col(Workspace.organization_id)).where(col(Workspace.id) == workspace_id))
        return result.scalar_one_or_none()

    async def get_organization_ids(self, workspace_ids: Collection[uuid.UUID]) -> set[uuid.UUID]:
        """Return the organizations these workspaces belong to, in one query."""
        if not workspace_ids:
            return set()
        result = await self.db.execute(
            select(col(Workspace.organization_id)).where(col(Workspace.id).in_(list(workspace_ids))).distinct()
        )
        return set(result.scalars().all())

    async def get_by_organization_and_name(self, organization_id: uuid.UUID, name: str) -> Workspace | None:
        """Return an organization's workspace with this name, or None."""
        result = await self.db.execute(
            select(Workspace).where(
                col(Workspace.organization_id) == organization_id,
                col(Workspace.name) == name,
            )
        )
        return result.scalars().first()

    async def get_sole_by_organization(self, organization_id: uuid.UUID) -> Workspace | None:
        """Return the organization's workspace when it has exactly one, or None."""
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
        """Stage a new workspace."""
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
        """Stage an update from a plain mapping of columns."""
        workspace.sqlmodel_update(update_data)
        self.db.add(workspace)
        await self.db.flush()
        await self.db.refresh(workspace)
        return workspace

    async def delete_workspace(self, workspace: Workspace) -> None:
        """Stage a deletion. Members ride the database cascade."""
        await self.db.delete(workspace)
        await self.db.flush()


class WorkspaceMemberRepository:
    """Repository for workspace membership rows."""

    def __init__(self, db: AsyncSession | UnitOfWork):
        self._db = db

    @property
    def db(self) -> AsyncSession:
        """The session this repository's operations run on, resolved per call when built on a Unit of Work."""
        return session_for(self._db) if isinstance(self._db, UnitOfWork) else self._db

    async def get_by_workspace(
        self,
        workspace_id: uuid.UUID,
        *,
        skip: int = 0,
        limit: int = 100,
    ) -> tuple[Sequence[WorkspaceMember], int]:
        """Return a page of a workspace's members, directory-ordered, plus the total."""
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
        """Return the membership joining a user to a workspace, or None."""
        result = await self.db.execute(
            select(WorkspaceMember).where(
                col(WorkspaceMember.workspace_id) == workspace_id,
                col(WorkspaceMember.user_id) == user_id,
            )
        )
        return result.scalars().first()

    async def active_role(self, workspace_id: uuid.UUID, user_id: uuid.UUID) -> str | None:
        """Return the role of the active membership joining a user to a workspace, read from the row.

        A read rather than an attribute of an instance already in hand, because an
        in-hand instance may predate the write that changed its role, as
        ``OrganizationMemberRepository.active_role`` says.
        """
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
        """Return the *active* membership joining a user to a workspace, or None.

        The any-status variant above is what the mutation paths want: adding
        someone whose membership is suspended has to see that row in order to
        revive it rather than insert beside it. Every path that asks "may this
        caller see this workspace" wants this one instead, because a suspended
        membership grants nothing.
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
        """The users holding an active membership of one of ``roles`` in a workspace, oldest membership first."""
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
        """Return each (workspace, user) of these that an *active* membership joins, in one query.

        ``lock`` holds the memberships found until the caller's transaction ends, so a removal
        that changes one waits for it (PostgreSQL only).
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
        """Return a user's memberships across a batch of workspaces, whatever their status.

        One ``IN`` query so applying N workspace assignments costs one lookup
        rather than N. Any status, for the same reason
        ``get_by_workspace_and_user`` is: the caller revives a suspended row.

        NOTE: ``populate_existing`` so a caller reading these rows under the
        workspace locks sees what another transaction committed, rather than an
        instance this session loaded earlier.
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
        """Return a user's *active* memberships in one organization's workspaces, plus the total.

        Suspended memberships are excluded from both the page and the count,
        so a member who was removed from a workspace stops seeing it listed.
        """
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
        """Every workspace in one organization the user actively belongs to, as ids, in one of ``roles`` if given.

        Unpaged on purpose, unlike :meth:`get_workspaces_for_user` beside it. Its
        caller is the usage scope (``resolve_visible_workspace_scope``), where a
        page boundary would not shorten a list but silently drop rows out of the
        caller's own totals, and a total that quietly omits a workspace is worse
        than a slow one. Ids only, so the unbounded result stays a set of uuids
        rather than a set of rows.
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
        """The identity each of these memberships joins, in one query."""
        if not member_ids:
            return []
        result = await self.db.execute(
            select(col(WorkspaceMember.user_id)).where(col(WorkspaceMember.id).in_(list(member_ids))).distinct()
        )
        return list(result.scalars().all())

    async def ids_for_user(self, user_id: uuid.UUID) -> list[uuid.UUID]:
        """Every membership ID this person holds, in any workspace, including those kept for them on removal."""
        result = await self.db.execute(
            union(
                select(col(WorkspaceMember.id)).where(col(WorkspaceMember.user_id) == user_id),
                select(DepartedWorkspaceMember.member_id).where(DepartedWorkspaceMember.user_id == user_id),
            )
        )
        return list(result.scalars().all())

    async def ids_for_workspace(self, workspace_id: uuid.UUID) -> list[uuid.UUID]:
        """Every membership ID in a workspace, including the ID a removed member would get back."""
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
        """Return a page of the IDs of a workspace's active memberships, plus how many there are.

        Ordered by ID, so two pages of an unchanged set neither repeat nor omit a row.
        """
        active = (col(WorkspaceMember.workspace_id) == workspace_id, col(WorkspaceMember.status) == "active")
        count_result = await self.db.execute(select(func.count()).select_from(WorkspaceMember).where(*active))
        result = await self.db.execute(
            select(col(WorkspaceMember.id)).where(*active).order_by(col(WorkspaceMember.id)).offset(skip).limit(limit)
        )
        return list(result.scalars().all()), count_result.scalar_one()

    async def get_workspace_id(self, workspace_member_id: uuid.UUID) -> uuid.UUID | None:
        """Return the ID of the workspace a membership belongs to, or None.

        A removed member's membership ID still answers with the workspace they were removed from.
        """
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
        """Return the ID of every membership in an organization's workspaces, whatever its status.

        Includes the ID each member removed from one of them would get back.
        """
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
        """Claim the membership ID this person held when removed from this workspace, or None.

        Callers hold the workspace's row lock, so two additions of one person cannot both claim it.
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
        """Stage a new workspace membership, under the ID the person held if they were removed from it."""
        member = WorkspaceMember(workspace_id=workspace_id, user_id=user_id, role=role, status=status)
        returning_id = await self._returning_id(workspace_id, user_id)
        if returning_id is not None:
            member.id = returning_id
        self.db.add(member)
        await self.db.flush()
        await self.db.refresh(member)
        return member

    async def add(self, *, workspace_id: uuid.UUID, user_id: uuid.UUID, role: str = "member") -> WorkspaceMember:
        """Stage a new active membership and return it with its generated values.

        A person removed from the workspace gets back the membership ID they held.

        The refusal is read from the error itself. The caller's Unit of Work rolls the
        whole step back when this raises, so nothing is queried afterwards and no
        savepoint is needed. A savepoint here would also be the outermost transaction on
        SQLite, which begins none for a SELECT, and releasing it would commit the member
        before the caller's listener has run.

        A refusal that is neither a duplicate nor a deleted workspace is raised as it came,
        so it fails the step instead of being reported as one of them. SQLite does not name
        the foreign key it enforced, so there a missing workspace is raised as it came too.

        Raises:
            WorkspaceMemberAlreadyExistsError: the user is already a member of this workspace.
            WorkspaceNotFoundError: the workspace no longer exists.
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
        """Stage an update from an update schema, applying only the fields it sets."""
        member.sqlmodel_update(update.model_dump(exclude_unset=True))
        self.db.add(member)
        await self.db.flush()
        await self.db.refresh(member)
        return member

    async def delete(self, member: WorkspaceMember) -> None:
        """Stage a deletion, keeping the membership ID for the person to get back if added again."""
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
