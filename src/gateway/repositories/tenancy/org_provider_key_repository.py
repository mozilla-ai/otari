"""Data access for organization-scoped provider keys.

Three repositories, one per table in `gateway.models.provider_keys`. Every
column reference goes through `sqlmodel.col()` (see the package docstring).
Precedence resolution (`resolve_active_key`) is a module-level pure function
rather than a repository method: it takes plain in-memory data, so it is
unit-testable with no database and reusable from
`services/tenancy/org_provider_key_service.py`'s cache refresh, which needs
the same three-tier logic applied across every workspace at once rather than
one workspace at a time.
"""

import uuid
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any, cast

from sqlalchemy import ColumnElement, CursorResult, delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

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

# One (key, override) pair per candidate; the override is None when the
# workspace has never departed from inheriting this key.
Candidate = tuple[OrgProviderKey, WorkspaceProviderKeyOverride | None]


@dataclass(frozen=True)
class KeyCiphertexts:
    """Every encrypted value one organization provider key holds.

    Named as a unit because re-sealing a key under a new secret reads and
    writes all of them in one conditional write. A value left out of that unit
    is a credential a rotation silently leaves behind, and the only place that
    knows which values there are is here, beside the columns.
    """

    api_key: str | None
    client_args: str | None
    endpoint_auth_secret: str | None

    @classmethod
    def of(cls, key: OrgProviderKey) -> "KeyCiphertexts":
        """What this key currently holds."""
        return cls(
            api_key=key.encrypted_api_key,
            client_args=key.encrypted_client_args,
            endpoint_auth_secret=key.encrypted_endpoint_auth_secret,
        )

    def mapped(self, seal: Callable[[str | None], str | None]) -> "KeyCiphertexts":
        """Every value put through ``seal``, which answers None for None."""
        return KeyCiphertexts(
            api_key=seal(self.api_key),
            client_args=seal(self.client_args),
            endpoint_auth_secret=seal(self.endpoint_auth_secret),
        )

    def any_held(self) -> bool:
        """Whether the key holds anything encrypted at all."""
        return any(value is not None for value in (self.api_key, self.client_args, self.endpoint_auth_secret))


def resolve_active_key(candidates: Sequence[Candidate]) -> OrgProviderKey | None:
    """Pick the key a workspace should use for one provider.

    Ported from otari-ai's ``WorkspaceProviderKeyAccessRepository``, with every
    managed/phantom-bucket branch dropped: every otari-side key is BYO, so
    there is one tier ladder per provider rather than one per bucket.

    1. A workspace-pinned default (``is_default``, not ``disabled``) wins
       outright. At most one should exist per (workspace, provider): the
       service clears any sibling pin before setting a new one.
    2. Otherwise, the organization's default for this provider, unless this
       workspace has disabled it.
    3. Otherwise, the earliest-created key this workspace has not disabled.
       ``candidates`` must already be ordered oldest-first for this tier to be
       correct; callers query in that order rather than sorting here, so a
       cache-refresh pass building many workspaces' answers from one query
       does not re-sort per workspace.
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
    """That ``column`` still holds ``value``, an absent value included.

    ``column`` is a SQLModel column expression, which is untyped at this edge.
    """
    expression: ColumnElement[bool] = column.is_(None) if value is None else column == value
    return expression


def _same_prefix(provider: str, slug: str | None) -> ColumnElement[bool]:
    """Keys a selector names together: one provider's keys without a slug, or the one key a slug names."""
    named = col(OrgProviderKey.slug).is_(None) if slug is None else col(OrgProviderKey.slug) == slug
    return (col(OrgProviderKey.provider) == provider) & named


class OrgProviderKeyRepository(
    BaseRepository[OrgProviderKey, OrgProviderKeyCreateRequest, OrgProviderKeyUpdateRequest]
):
    """Repository for `org_provider_keys` rows.

    Creation and update go through bespoke methods rather than the inherited
    generic ones: the plaintext key never lands in a column, so the service
    hands this repository an already-encrypted payload instead of the create
    request as-is.
    """

    def __init__(self, db: AsyncSession | UnitOfWork):
        super().__init__(db, OrgProviderKey)

    async def live_provider_pairs(self, providers: Collection[str]) -> set[tuple[uuid.UUID, str]]:
        """Each ``(organization_id, provider)`` for which an organization holds a live key.

        Live means unarchived, whether or not the stored secret decrypts: a key
        this process cannot read is still a tenant's key.
        """
        wanted = set(providers)
        if not wanted:
            return set()
        result = await self.db.execute(
            select(col(OrgProviderKey.organization_id), col(OrgProviderKey.provider))
            .where(col(OrgProviderKey.provider).in_(wanted), col(OrgProviderKey.archived_at).is_(None))
            .distinct()
        )
        return {(organization_id, provider) for organization_id, provider in result.all()}

    async def get_in_organization(self, key_id: uuid.UUID, organization_id: uuid.UUID) -> OrgProviderKey | None:
        """Return a key by id, scoped to the organization it must belong to.

        Scoping the read rather than checking afterward is what keeps a
        cross-organization id from being distinguishable from one that does
        not exist at all.
        """
        result = await self.db.execute(
            select(OrgProviderKey).where(
                col(OrgProviderKey.id) == key_id,
                col(OrgProviderKey.organization_id) == organization_id,
            )
        )
        return result.scalars().first()

    async def reload_locked(self, key: OrgProviderKey) -> None:
        """Re-read ``key`` from the database and lock its row until the commit."""
        await self.db.refresh(key, with_for_update=True)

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
        """The key ``slug`` names in this organization, archived or not."""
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
        """Whether the organization holds a key that a selector names by ``prefix``.

        Archived keys count unless ``live``; ``excluding`` leaves one key out.
        """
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
        """Every non-archived key this organization holds, oldest-first per provider.

        Unpaginated, unlike :meth:`list_for_organization`, because the caller is
        deciding what a tenant may reach and a page of it would silently hide
        providers. Rows rather than distinct provider names, because whether a
        provider is reachable depends on whether any of its keys can be
        decrypted, which only the row can answer.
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
        """Every non-archived key on the deployment, for a read that spans organizations.

        The selector index is rebuilt for every organization in one pass, so
        this is one query rather than :meth:`list_live_keys` once per tenant.
        """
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
        """Every key holding an encrypted value, for a secret rotation.

        Archived keys included: one can be restored, and a credential left
        unreadable under the retired secret would come back dead.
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
        """Replace a key's encrypted values if it still holds ``expected``.

        A conditional UPDATE, so an edit committed while a rotation ran is not
        overwritten. Returns whether the row was written.
        """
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
        """Return a page of an organization's keys, plus the total matching count.

        Mirrors ``WorkspaceRepository.get_by_organization``'s shape: a
        deployment with unbounded keys per organization would otherwise page
        every row on every list call, and the total lets a caller page
        correctly without a second unbounded query.
        """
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
        """Stage a deletion. Overrides and model restrictions ride the database cascade."""
        await self.db.delete(key)
        await self.db.flush()

    async def set_org_default(self, key: OrgProviderKey) -> OrgProviderKey:
        """Make ``key`` the organization's default for its provider.

        Clears any sibling default in the same ``(organization_id, provider)``
        first, in the same flush, so the two writes commit atomically rather
        than leaving a window with two (or zero) defaults visible to a
        concurrent reader. The partial unique index
        (``uq_org_provider_keys_org_default``) is the actual race arbiter: two
        concurrent calls for different keys both pass this method and one
        loses at flush/commit, which the service catches as ``IntegrityError``
        and maps to ``OrgDefaultProviderKeyConflictError``.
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
        """Stage clearing every stored credential of every key these organizations hold."""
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
    """Repository for `workspace_provider_key_overrides` rows.

    Not a ``BaseRepository``: every access is keyed by the (workspace, key)
    pair or resolves candidates across a whole provider, not by the override
    row's own id. Pure data access, no tri-state merging or conflict
    resolution: that business logic lives in the service, which is what
    `BaseRepository`'s own docstring asks of every repository here.
    """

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
        """Unset this workspace's pin on every *other* key of ``provider``, if any.

        Called before setting a new pin, so a workspace can never hold two
        pinned defaults for the same provider (the unique index is per
        (workspace, key), not per (workspace, provider), so nothing at the
        database enforces that on its own; the caller is expected to hold
        ``WorkspaceRepository.lock(workspace_id)`` for the duration of the
        read-clear-set sequence this is one step of, since a bare
        conditional UPDATE cannot serialize two different keys racing to
        become the same workspace's pin).

        ``except_key_id`` excludes the key about to be (re-)pinned. Without
        it, re-pinning a key that is already this workspace's default clears
        its own override row via this raw UPDATE, bypassing the ORM's change
        tracking; the caller then sets ``is_default = True`` on the very same
        Python value it loaded, which SQLAlchemy sees as no change and skips
        re-emitting the UPDATE, leaving the row cleared in the database while
        the caller's in-memory object (and its API response) still say pinned.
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
        """Every non-archived key a selector prefix names in the organization, with this workspace's override.

        Ordered oldest-first, which is the order `resolve_active_key`'s
        fallback tier requires.
        """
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
        """Every non-archived key in the organization, with this workspace's override.

        Used to build the effective view across every provider at once
        (`GET /v1/workspaces/{id}/provider-keys`) and by the dispatch-path
        cache refresh, which needs every workspace's answer for every
        provider in one pass rather than one query per (workspace, provider).
        """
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
        """:meth:`all_candidates` for several workspaces in one query.

        Keyed by workspace, each list ordered oldest-first as
        ``resolve_active_key``'s fallback tier requires. A workspace with no
        override rows still appears, holding the organization's keys with no
        override beside them, so a caller can read the answer for every id it
        asked about without a second pass.

        The override join carries ``workspace_id`` into the row rather than
        filtering on one, which is what lets the query span workspaces: the same
        key appears once per workspace, with that workspace's override or none.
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
        # Every requested workspace gets an entry, so an id with no override rows
        # is answered rather than missing. A key joined to no override belongs to
        # all of them; one joined to an override belongs to that workspace alone.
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
    """Repository for `workspace_provider_model_restrictions` rows."""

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
        """:meth:`list_for_workspace_key` for several (workspace, key) pairs at once.

        Only pairs with at least one restriction appear. An absent pair means
        every model of that key is allowed, which is what an absent row means
        everywhere else, so a caller must not read a missing key as an empty
        allow-list.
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
        # Filtered on the two columns independently, which is one query rather
        # than one per pair but can also match a pair nobody asked about, so the
        # combination is checked here.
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
        """Drop every restriction a workspace holds for one key.

        Called when a workspace disables that key: a restriction on a key the
        workspace can no longer use is meaningless, and leaving it behind
        would resurface as soon as the key was re-enabled with a stale list
        nobody chose at that point.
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
