import uuid
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any, cast

from sqlalchemy import ColumnElement, CursorResult, delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.provider_keys import (
    OrgProviderKey,
    WorkspaceProviderKeyOverride,
    WorkspaceProviderModelRestriction,
)
from gateway.repositories.base_repository import BaseRepository
from gateway.schemas.providers import (
    OrgProviderKeyCreateRequest,
    OrgProviderKeyUpdateRequest,
)
from gateway.types.endpoint_auth import EndpointAuth, endpoint_auth_columns

Candidate = tuple[OrgProviderKey, WorkspaceProviderKeyOverride | None]


@dataclass(frozen=True)
class KeyCiphertexts:
    """A value left out of this set is a credential a rotation silently leaves behind."""

    api_key: str | None
    client_args: str | None
    endpoint_auth_secret: str | None

    @classmethod
    def of(cls, key: OrgProviderKey) -> "KeyCiphertexts":
        return cls(
            api_key=key.encrypted_api_key,
            client_args=key.encrypted_client_args,
            endpoint_auth_secret=key.encrypted_endpoint_auth_secret,
        )

    def mapped(self, seal: Callable[[str | None], str | None]) -> "KeyCiphertexts":
        return KeyCiphertexts(
            api_key=seal(self.api_key),
            client_args=seal(self.client_args),
            endpoint_auth_secret=seal(self.endpoint_auth_secret),
        )

    def any_held(self) -> bool:
        return any(value is not None for value in (self.api_key, self.client_args, self.endpoint_auth_secret))


def resolve_active_key(candidates: Sequence[Candidate]) -> OrgProviderKey | None:
    """candidates must already be ordered oldest-first for the third tier; callers query in that
    order rather than sorting here.
    """
    enabled = [(key, override) for key, override in candidates if override is None or not override.disabled]

    for key, override in enabled:
        if override is not None and override.is_default:
            return key

    for key, _ in enabled:
        if key.is_org_default:
            return key

    return enabled[0][0] if enabled else None


def _unchanged(column: Any, value: str | None) -> ColumnElement[bool]:
    expression: ColumnElement[bool] = column.is_(None) if value is None else column == value
    return expression


def _same_prefix(provider: str, slug: str | None) -> ColumnElement[bool]:
    named = col(OrgProviderKey.slug).is_(None) if slug is None else col(OrgProviderKey.slug) == slug
    return (col(OrgProviderKey.provider) == provider) & named


class OrgProviderKeyRepository(
    BaseRepository[OrgProviderKey, OrgProviderKeyCreateRequest, OrgProviderKeyUpdateRequest]
):
    def __init__(self, db: AsyncSession | UnitOfWork):
        super().__init__(db, OrgProviderKey)

    async def live_provider_pairs(self, providers: Collection[str]) -> set[tuple[uuid.UUID, str]]:
        """Live means unarchived, whether or not the stored secret decrypts: a key this process
        cannot read is still a tenant's key. A slugged key is also paired under its slug, the
        prefix its overrides are stored on.
        """
        wanted = set(providers)
        if not wanted:
            return set()
        result = await self.db.execute(
            select(col(OrgProviderKey.organization_id), col(OrgProviderKey.provider), col(OrgProviderKey.slug))
            .where(
                col(OrgProviderKey.archived_at).is_(None),
                or_(col(OrgProviderKey.provider).in_(wanted), col(OrgProviderKey.slug).in_(wanted)),
            )
            .distinct()
        )
        pairs: set[tuple[uuid.UUID, str]] = set()
        for organization_id, provider, slug in result.all():
            if provider in wanted:
                pairs.add((organization_id, provider))
            if slug is not None and slug in wanted:
                pairs.add((organization_id, slug))
        return pairs

    async def get_in_organization(self, key_id: uuid.UUID, organization_id: uuid.UUID) -> OrgProviderKey | None:
        """Scoping the read keeps a cross-organization id indistinguishable from one that does not
        exist.
        """
        result = await self.db.execute(
            select(OrgProviderKey).where(
                col(OrgProviderKey.id) == key_id,
                col(OrgProviderKey.organization_id) == organization_id,
            )
        )
        return result.scalars().first()

    async def lock(self, key_id: uuid.UUID) -> bool:
        """Taken before a rule counts this key's rows, so two changes cannot each count past the
        other's write. A no-op update takes SQLite's write lock, which has no row locks.
        """
        if dialect_name(self.db) == "sqlite":
            touched = cast(
                CursorResult[Any],
                await self.db.execute(
                    update(OrgProviderKey)
                    .where(col(OrgProviderKey.id) == key_id)
                    # ``updated_at`` is named so its ``onupdate`` does not move it.
                    .values(id=col(OrgProviderKey.id), updated_at=col(OrgProviderKey.updated_at))
                    .execution_options(synchronize_session=False)
                ),
            )
            return touched.rowcount == 1
        locked = await self.db.execute(
            select(col(OrgProviderKey.id)).where(col(OrgProviderKey.id) == key_id).with_for_update()
        )
        return locked.scalar_one_or_none() is not None

    async def lock_and_reload(self, key: OrgProviderKey) -> bool:
        if not await self.lock(key.id):
            return False
        await self.db.refresh(key)
        return True

    async def get_by_org_provider_name(
        self,
        *,
        organization_id: uuid.UUID,
        provider: str,
        name: str,
    ) -> OrgProviderKey | None:
        result = await self.db.execute(
            select(OrgProviderKey).where(
                col(OrgProviderKey.organization_id) == organization_id,
                col(OrgProviderKey.provider) == provider,
                col(OrgProviderKey.name) == name,
            )
        )
        return result.scalars().first()

    async def get_by_org_slug(self, organization_id: uuid.UUID, slug: str) -> OrgProviderKey | None:
        result = await self.db.execute(
            select(OrgProviderKey).where(
                col(OrgProviderKey.organization_id) == organization_id,
                col(OrgProviderKey.slug) == slug,
            )
        )
        return result.scalars().first()

    async def any_under_prefix(
        self, organization_id: uuid.UUID, prefix: str, *, live: bool = False, excluding: uuid.UUID | None = None
    ) -> bool:
        named = (col(OrgProviderKey.slug) == prefix) | (
            col(OrgProviderKey.slug).is_(None) & (col(OrgProviderKey.provider) == prefix)
        )
        query = (
            select(col(OrgProviderKey.id)).where(col(OrgProviderKey.organization_id) == organization_id, named).limit(1)
        )
        if live:
            query = query.where(col(OrgProviderKey.archived_at).is_(None))
        if excluding is not None:
            query = query.where(col(OrgProviderKey.id) != excluding)
        return (await self.db.execute(query)).first() is not None

    async def list_live_keys(self, organization_id: uuid.UUID) -> Sequence[OrgProviderKey]:
        """Unpaginated because a page would silently hide providers a tenant may reach; rows,
        because reachability depends on whether a key decrypts.
        """
        result = await self.db.execute(
            select(OrgProviderKey)
            .where(
                col(OrgProviderKey.organization_id) == organization_id,
                col(OrgProviderKey.archived_at).is_(None),
            )
            .order_by(col(OrgProviderKey.provider), col(OrgProviderKey.created_at), col(OrgProviderKey.id))
        )
        return list(result.scalars().all())

    async def list_all_live(self) -> Sequence[OrgProviderKey]:
        result = await self.db.execute(
            select(OrgProviderKey)
            .where(col(OrgProviderKey.archived_at).is_(None))
            .order_by(
                col(OrgProviderKey.organization_id),
                col(OrgProviderKey.provider),
                col(OrgProviderKey.created_at),
                col(OrgProviderKey.id),
            )
        )
        return list(result.scalars().all())

    async def list_encrypted(self) -> Sequence[OrgProviderKey]:
        """Archived keys are included: one can be restored, and a credential left unreadable under
        the retired secret would come back dead.
        """
        result = await self.db.execute(
            select(OrgProviderKey).where(
                col(OrgProviderKey.encrypted_api_key).is_not(None)
                | col(OrgProviderKey.encrypted_client_args).is_not(None)
                | col(OrgProviderKey.encrypted_endpoint_auth_secret).is_not(None)
            )
        )
        return list(result.scalars().all())

    async def swap_ciphertexts(
        self, key_id: uuid.UUID, *, expected: KeyCiphertexts, replacement: KeyCiphertexts
    ) -> bool:
        """A conditional UPDATE, so an edit committed while a rotation ran is not overwritten."""
        result = cast(
            CursorResult[Any],
            await self.db.execute(
                update(OrgProviderKey)
                .where(
                    col(OrgProviderKey.id) == key_id,
                    _unchanged(col(OrgProviderKey.encrypted_api_key), expected.api_key),
                    _unchanged(col(OrgProviderKey.encrypted_client_args), expected.client_args),
                    _unchanged(col(OrgProviderKey.encrypted_endpoint_auth_secret), expected.endpoint_auth_secret),
                )
                .values(
                    encrypted_api_key=replacement.api_key,
                    encrypted_client_args=replacement.client_args,
                    encrypted_endpoint_auth_secret=replacement.endpoint_auth_secret,
                )
                .execution_options(synchronize_session=False)
            ),
        )
        return result.rowcount == 1

    async def list_for_organization(
        self,
        organization_id: uuid.UUID,
        *,
        include_archived: bool = False,
        skip: int = 0,
        limit: int = 100,
    ) -> tuple[Sequence[OrgProviderKey], int]:
        filters = [col(OrgProviderKey.organization_id) == organization_id]
        if not include_archived:
            filters.append(col(OrgProviderKey.archived_at).is_(None))

        count_result = await self.db.execute(select(func.count()).select_from(OrgProviderKey).where(*filters))
        count = count_result.scalar_one()

        stmt = (
            select(OrgProviderKey)
            .where(*filters)
            .order_by(col(OrgProviderKey.provider), col(OrgProviderKey.created_at), col(OrgProviderKey.id))
            .offset(skip)
            .limit(limit)
        )
        rows = (await self.db.execute(stmt)).scalars().all()
        return rows, count

    async def create_key(
        self,
        *,
        organization_id: uuid.UUID,
        provider: str,
        name: str,
        encrypted_api_key: str | None,
        last4: str | None,
        api_base: str | None,
        encrypted_client_args: str | None,
        zero_data_retention: bool = False,
        slug: str | None = None,
        endpoint_auth: EndpointAuth | None = None,
    ) -> OrgProviderKey:
        key = OrgProviderKey(
            organization_id=organization_id,
            provider=provider,
            name=name,
            slug=slug,
            encrypted_api_key=encrypted_api_key,
            last4=last4,
            api_base=api_base,
            encrypted_client_args=encrypted_client_args,
            zero_data_retention=zero_data_retention,
        )
        key.sqlmodel_update(endpoint_auth_columns(endpoint_auth))
        self.db.add(key)
        await self.db.flush()
        await self.db.refresh(key)
        return key

    async def update_key(self, key: OrgProviderKey, update_data: dict[str, object]) -> OrgProviderKey:
        key.sqlmodel_update(update_data)
        self.db.add(key)
        await self.db.flush()
        await self.db.refresh(key)
        return key

    async def delete_key(self, key: OrgProviderKey) -> None:
        """Overrides and model restrictions ride the database cascade."""
        await self.db.delete(key)
        await self.db.flush()

    async def set_org_default(self, key: OrgProviderKey) -> OrgProviderKey:
        """The partial unique index uq_org_provider_keys_org_default is the race arbiter; the loser
        fails at flush and the service maps it to a conflict error.
        """
        await self.db.execute(
            update(OrgProviderKey)
            .where(
                col(OrgProviderKey.organization_id) == key.organization_id,
                _same_prefix(key.provider, key.slug),
                col(OrgProviderKey.id) != key.id,
                col(OrgProviderKey.is_org_default).is_(True),
            )
            .values(is_org_default=False)
            .execution_options(synchronize_session=False)
        )
        key.is_org_default = True
        self.db.add(key)
        await self.db.flush()
        await self.db.refresh(key)
        return key

    async def forget_secrets(
        self, organization_ids: Collection[uuid.UUID], workspace_ids: Collection[uuid.UUID]
    ) -> None:
        if not organization_ids:
            return
        await self.db.execute(
            update(OrgProviderKey)
            .where(col(OrgProviderKey.organization_id).in_(list(organization_ids)))
            .values(
                encrypted_api_key=None,
                last4=None,
                encrypted_client_args=None,
                **endpoint_auth_columns(None),
            )
            .execution_options(synchronize_session=False)
        )


class WorkspaceProviderKeyOverrideRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def get(
        self, *, workspace_id: uuid.UUID, org_provider_key_id: uuid.UUID
    ) -> WorkspaceProviderKeyOverride | None:
        result = await self.db.execute(
            select(WorkspaceProviderKeyOverride).where(
                col(WorkspaceProviderKeyOverride.workspace_id) == workspace_id,
                col(WorkspaceProviderKeyOverride.org_provider_key_id) == org_provider_key_id,
            )
        )
        return result.scalars().first()

    async def create(
        self,
        *,
        workspace_id: uuid.UUID,
        organization_id: uuid.UUID,
        org_provider_key_id: uuid.UUID,
        is_default: bool,
        disabled: bool,
    ) -> WorkspaceProviderKeyOverride:
        override = WorkspaceProviderKeyOverride(
            workspace_id=workspace_id,
            organization_id=organization_id,
            org_provider_key_id=org_provider_key_id,
            is_default=is_default,
            disabled=disabled,
        )
        self.db.add(override)
        await self.db.flush()
        await self.db.refresh(override)
        return override

    async def update(
        self,
        override: WorkspaceProviderKeyOverride,
        *,
        is_default: bool,
        disabled: bool,
    ) -> WorkspaceProviderKeyOverride:
        override.is_default = is_default
        override.disabled = disabled
        self.db.add(override)
        await self.db.flush()
        await self.db.refresh(override)
        return override

    async def delete(self, override: WorkspaceProviderKeyOverride) -> None:
        await self.db.delete(override)
        await self.db.flush()

    async def clear_workspace_pinned_default(
        self,
        *,
        workspace_id: uuid.UUID,
        organization_id: uuid.UUID,
        provider: str,
        except_key_id: uuid.UUID,
        slug: str | None = None,
    ) -> None:
        """except_key_id spares the key being re-pinned: the raw UPDATE bypasses ORM tracking, so
        setting is_default=True again would emit no UPDATE.
        """
        await self.db.execute(
            update(WorkspaceProviderKeyOverride)
            .where(
                col(WorkspaceProviderKeyOverride.workspace_id) == workspace_id,
                col(WorkspaceProviderKeyOverride.org_provider_key_id) != except_key_id,
                col(WorkspaceProviderKeyOverride.org_provider_key_id).in_(
                    select(col(OrgProviderKey.id)).where(
                        col(OrgProviderKey.organization_id) == organization_id,
                        _same_prefix(provider, slug),
                    )
                ),
                col(WorkspaceProviderKeyOverride.is_default).is_(True),
            )
            .values(is_default=False)
            .execution_options(synchronize_session=False)
        )

    async def candidates_for_provider(
        self,
        *,
        organization_id: uuid.UUID,
        provider: str,
        workspace_id: uuid.UUID,
        slug: str | None = None,
    ) -> list[Candidate]:
        result = await self.db.execute(
            select(OrgProviderKey, WorkspaceProviderKeyOverride)
            .outerjoin(
                WorkspaceProviderKeyOverride,
                (col(WorkspaceProviderKeyOverride.org_provider_key_id) == col(OrgProviderKey.id))
                & (col(WorkspaceProviderKeyOverride.workspace_id) == workspace_id),
            )
            .where(
                col(OrgProviderKey.organization_id) == organization_id,
                _same_prefix(provider, slug),
                col(OrgProviderKey.archived_at).is_(None),
            )
            .order_by(col(OrgProviderKey.created_at), col(OrgProviderKey.id))
        )
        return [(key, override) for key, override in result.all()]

    async def all_candidates(
        self,
        *,
        organization_id: uuid.UUID,
        workspace_id: uuid.UUID,
    ) -> list[Candidate]:
        result = await self.db.execute(
            select(OrgProviderKey, WorkspaceProviderKeyOverride)
            .outerjoin(
                WorkspaceProviderKeyOverride,
                (col(WorkspaceProviderKeyOverride.org_provider_key_id) == col(OrgProviderKey.id))
                & (col(WorkspaceProviderKeyOverride.workspace_id) == workspace_id),
            )
            .where(
                col(OrgProviderKey.organization_id) == organization_id,
                col(OrgProviderKey.archived_at).is_(None),
            )
            .order_by(col(OrgProviderKey.provider), col(OrgProviderKey.created_at), col(OrgProviderKey.id))
        )
        return [(key, override) for key, override in result.all()]

    async def candidates_for_workspaces(
        self,
        *,
        organization_id: uuid.UUID,
        workspace_ids: Collection[uuid.UUID],
    ) -> dict[uuid.UUID, list[Candidate]]:
        """A workspace with no override rows still appears, holding the organization's keys with no
        override.
        """
        requested = list(dict.fromkeys(workspace_ids))
        if not requested:
            return {}
        result = await self.db.execute(
            select(OrgProviderKey, WorkspaceProviderKeyOverride)
            .outerjoin(
                WorkspaceProviderKeyOverride,
                (col(WorkspaceProviderKeyOverride.org_provider_key_id) == col(OrgProviderKey.id))
                & col(WorkspaceProviderKeyOverride.workspace_id).in_(requested),
            )
            .where(
                col(OrgProviderKey.organization_id) == organization_id,
                col(OrgProviderKey.archived_at).is_(None),
            )
            .order_by(col(OrgProviderKey.provider), col(OrgProviderKey.created_at), col(OrgProviderKey.id))
        )
        rows = result.all()
        # Every requested workspace gets an entry; a key joined to no override belongs to all of
        # them, one joined to an override to that workspace alone.
        by_workspace: dict[uuid.UUID, list[Candidate]] = {workspace_id: [] for workspace_id in requested}
        overridden: dict[tuple[uuid.UUID, uuid.UUID], WorkspaceProviderKeyOverride] = {
            (override.workspace_id, key.id): override for key, override in rows if override is not None
        }
        seen: set[uuid.UUID] = set()
        for key, _ in rows:
            if key.id in seen:
                continue
            seen.add(key.id)
            for workspace_id in requested:
                by_workspace[workspace_id].append((key, overridden.get((workspace_id, key.id))))
        return by_workspace


class WorkspaceProviderModelRestrictionRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def list_for_workspace_key(self, *, workspace_id: uuid.UUID, org_provider_key_id: uuid.UUID) -> list[str]:
        result = await self.db.execute(
            select(col(WorkspaceProviderModelRestriction.model))
            .where(
                col(WorkspaceProviderModelRestriction.workspace_id) == workspace_id,
                col(WorkspaceProviderModelRestriction.org_provider_key_id) == org_provider_key_id,
            )
            .order_by(col(WorkspaceProviderModelRestriction.model))
        )
        return list(result.scalars().all())

    async def list_for_workspace_keys(
        self, pairs: Collection[tuple[uuid.UUID, uuid.UUID]]
    ) -> dict[tuple[uuid.UUID, uuid.UUID], list[str]]:
        """An absent pair means every model of that key is allowed, so a caller must not read a
        missing key as an empty allow-list.
        """
        wanted = set(pairs)
        if not wanted:
            return {}
        result = await self.db.execute(
            select(
                col(WorkspaceProviderModelRestriction.workspace_id),
                col(WorkspaceProviderModelRestriction.org_provider_key_id),
                col(WorkspaceProviderModelRestriction.model),
            )
            .where(
                col(WorkspaceProviderModelRestriction.workspace_id).in_({workspace for workspace, _ in wanted}),
                col(WorkspaceProviderModelRestriction.org_provider_key_id).in_({key for _, key in wanted}),
            )
            .order_by(col(WorkspaceProviderModelRestriction.model))
        )
        # Filtered on the two columns independently, which can match a pair nobody asked about, so
        # the combination is checked here.
        grouped: dict[tuple[uuid.UUID, uuid.UUID], list[str]] = {}
        for workspace_id, key_id, model in result.all():
            if (workspace_id, key_id) in wanted:
                grouped.setdefault((workspace_id, key_id), []).append(model)
        return grouped

    async def get(
        self, *, workspace_id: uuid.UUID, org_provider_key_id: uuid.UUID, model: str
    ) -> WorkspaceProviderModelRestriction | None:
        result = await self.db.execute(
            select(WorkspaceProviderModelRestriction).where(
                col(WorkspaceProviderModelRestriction.workspace_id) == workspace_id,
                col(WorkspaceProviderModelRestriction.org_provider_key_id) == org_provider_key_id,
                col(WorkspaceProviderModelRestriction.model) == model,
            )
        )
        return result.scalars().first()

    async def add(
        self,
        *,
        workspace_id: uuid.UUID,
        organization_id: uuid.UUID,
        org_provider_key_id: uuid.UUID,
        model: str,
    ) -> WorkspaceProviderModelRestriction:
        restriction = WorkspaceProviderModelRestriction(
            workspace_id=workspace_id,
            organization_id=organization_id,
            org_provider_key_id=org_provider_key_id,
            model=model,
        )
        self.db.add(restriction)
        await self.db.flush()
        await self.db.refresh(restriction)
        return restriction

    async def remove(self, restriction: WorkspaceProviderModelRestriction) -> None:
        await self.db.delete(restriction)
        await self.db.flush()

    async def delete_for_workspace_key(self, *, workspace_id: uuid.UUID, org_provider_key_id: uuid.UUID) -> None:
        """Called when a workspace disables the key, so a stale list does not resurface when it is
        re-enabled.
        """
        await self.db.execute(
            delete(WorkspaceProviderModelRestriction)
            .where(
                col(WorkspaceProviderModelRestriction.workspace_id) == workspace_id,
                col(WorkspaceProviderModelRestriction.org_provider_key_id) == org_provider_key_id,
            )
            .execution_options(synchronize_session=False)
        )
        await self.db.flush()


__all__ = [
    "Candidate",
    "OrgProviderKeyRepository",
    "WorkspaceProviderKeyOverrideRepository",
    "WorkspaceProviderModelRestrictionRepository",
    "resolve_active_key",
]
