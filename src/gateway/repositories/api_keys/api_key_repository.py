import uuid
from collections.abc import Collection, Sequence
from datetime import datetime
from typing import Never

from sqlalchemy import Update, case, inspect, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.api_keys import APIKey, DisabledReason
from gateway.repositories.base_repository import BaseRepository
from gateway.types.key_scope import KeyScopeSet

_NAMES_BATCH = 10_000


def detached_copy(api_key: APIKey, *, allowed_models: list[str] | None) -> APIKey:
    """A copy no session tracks, so a rollback of the session that loaded the key cannot expire it."""
    values = {column.key: getattr(api_key, column.key) for column in inspect(APIKey).mapper.column_attrs}
    return APIKey(**{**values, "allowed_models": allowed_models})


class ApiKeyRepository(BaseRepository[APIKey, Never, Never]):
    def __init__(self, db: AsyncSession | UnitOfWork) -> None:
        super().__init__(db, APIKey)

    async def issue_app_key(
        self,
        *,
        key_id: str,
        key_hash: str,
        prefix: str,
        suffix: str,
        name: str,
        user_id: str,
        workspace_id: uuid.UUID,
        client_id: str,
        scopes: KeyScopeSet,
        expires_at: datetime | None = None,
        reject_user_mismatch: bool | None = None,
    ) -> None:
        self.db.add(
            APIKey(
                id=key_id,
                key_hash=key_hash,
                key_prefix=prefix,
                key_suffix=suffix,
                key_name=name,
                user_id=user_id,
                workspace_id=workspace_id,
                self_service=True,
                exclude_from_budget=False,
                scopes=scopes,
                expires_at=expires_at,
                reject_user_mismatch=reject_user_mismatch,
                metadata_={"oauth_client_id": client_id},
            )
        )
        await self.db.flush()

    async def owner_holds_any(self, user_id: str) -> bool:
        result = await self.db.execute(select(APIKey.id).where(APIKey.user_id == user_id).limit(1))
        return result.scalar_one_or_none() is not None

    async def get_workspace_id_for_key(self, key_id: str) -> uuid.UUID | None:
        result = await self.db.execute(select(APIKey.workspace_id).where(APIKey.id == key_id))
        return result.scalar_one_or_none()

    async def revoke_by_hash(self, key_hash: str) -> None:
        """Possession of a key grants revocation of that credential only, and no caller can undo it."""
        await self.db.execute(
            update(APIKey)
            .where(APIKey.key_hash == key_hash)
            .values(is_active=False, disabled_reason=DisabledReason.REVOKED)
        )

    async def get_key_ids_in_workspaces(self, workspace_ids: Sequence[uuid.UUID]) -> list[str]:
        result = await self.db.execute(select(APIKey.id).where(APIKey.workspace_id.in_(workspace_ids)))
        return list(result.scalars().all())

    async def revoke_in_workspaces(self, workspace_ids: Collection[uuid.UUID]) -> None:
        if not workspace_ids:
            return
        await self.db.execute(
            update(APIKey)
            .where(APIKey.workspace_id.in_(list(workspace_ids)))
            .values(is_active=False, disabled_reason=DisabledReason.REVOKED)
            .execution_options(synchronize_session=False)
        )

    async def reload_locked(self, key: APIKey) -> None:
        await self.db.refresh(key, with_for_update=True)

    def _owned_in_workspaces(
        self, user_id: str, workspace_ids: Collection[uuid.UUID], *, self_service_only: bool
    ) -> Update:
        statement = update(APIKey).where(APIKey.user_id == user_id, APIKey.workspace_id.in_(workspace_ids))
        return statement.where(APIKey.self_service.is_(True)) if self_service_only else statement

    async def disable_owned_in_workspaces(
        self, user_id: str, workspace_ids: Collection[uuid.UUID], *, self_service_only: bool
    ) -> None:
        """Records no reason, so the owner can enable the keys again."""
        if not workspace_ids:
            return
        statement = self._owned_in_workspaces(user_id, workspace_ids, self_service_only=self_service_only)
        await self.db.execute(statement.where(APIKey.is_active.is_(True)).values(is_active=False))

    async def disable_owned_in_workspaces_with_reason(
        self,
        user_id: str,
        workspace_ids: Collection[uuid.UUID],
        *,
        self_service_only: bool,
        reason: DisabledReason,
    ) -> None:
        """A key that already carries a reason keeps it; the reason is what the owner cannot clear."""
        if not workspace_ids:
            return
        await self.db.execute(
            self._owned_in_workspaces(user_id, workspace_ids, self_service_only=self_service_only).values(
                is_active=False,
                disabled_reason=case((APIKey.disabled_reason.is_(None), reason), else_=APIKey.disabled_reason),
            )
        )

    async def disable_self_service_owned(self, user_id: str) -> None:
        await self.db.execute(
            update(APIKey)
            .where(APIKey.user_id == user_id, APIKey.self_service.is_(True), APIKey.is_active.is_(True))
            .values(is_active=False)
        )

    async def names_by_id(
        self, key_ids: Collection[str], *, workspace_ids: Collection[uuid.UUID] | None
    ) -> dict[str, str | None]:
        ids = sorted(key_ids)
        names: dict[str, str | None] = {}
        in_workspaces = [] if workspace_ids is None else [APIKey.workspace_id.in_(sorted(workspace_ids))]
        for start in range(0, len(ids), _NAMES_BATCH):
            result = await self.db.execute(
                select(APIKey.id, APIKey.key_name).where(
                    APIKey.id.in_(ids[start : start + _NAMES_BATCH]), *in_workspaces
                )
            )
            names.update({key_id: name for key_id, name in result.all()})
        return names

    async def names_defaulting_end_users_to(self, budget_id: str) -> list[str]:
        result = await self.db.execute(
            select(APIKey.key_name, APIKey.id).where(APIKey.end_user_budget_id == budget_id).order_by(APIKey.id)
        )
        return [name or key_id for name, key_id in result.all()]

    async def summaries_in_workspace(
        self, workspace_id: uuid.UUID, key_ids: Collection[str] | None = None
    ) -> list[tuple[str, str | None, str | None, bool]]:
        statement = (
            select(APIKey.id, APIKey.key_name, APIKey.user_id, APIKey.is_active)
            .where(APIKey.workspace_id == workspace_id)
            .order_by(APIKey.created_at, APIKey.id)
        )
        if key_ids is not None:
            statement = statement.where(APIKey.id.in_(list(key_ids)))
        return [
            (key_id, name, user_id, active)
            for key_id, name, user_id, active in (await self.db.execute(statement)).all()
        ]

    async def owners_in_workspace(self, workspace_id: uuid.UUID, user_ids: Collection[str]) -> set[str]:
        result = await self.db.execute(
            select(APIKey.user_id)
            .where(APIKey.workspace_id == workspace_id, APIKey.user_id.in_(list(user_ids)))
            .distinct()
        )
        return {user_id for user_id in result.scalars().all() if user_id is not None}

    async def remove_end_user_budget(self, budget_id: str) -> None:
        """Filtered in Python because SQL has no portable JSON containment test."""
        result = await self.db.execute(select(APIKey).where(APIKey.end_user_budget_ids.is_not(None)))
        for key in result.scalars():
            if key.end_user_budget_ids and budget_id in key.end_user_budget_ids:
                key.end_user_budget_ids = [listed for listed in key.end_user_budget_ids if listed != budget_id]

    async def access_lists(self) -> list[tuple[str | None, list[str] | None, list[str] | None]]:
        result = await self.db.execute(
            select(APIKey.user_id, APIKey.allowed_models, APIKey.allowed_tools).where(APIKey.is_active.is_(True))
        )
        return [(user_id, models, tools) for user_id, models, tools in result.all()]

    async def usable_in_workspace(
        self, workspace_id: uuid.UUID, now: datetime
    ) -> list[tuple[str, list[str] | None, KeyScopeSet]]:
        """The user, model list and scopes of each key that authenticates now; one with no user bills nobody, so it
        is left out.
        """
        result = await self.db.execute(
            select(APIKey.user_id, APIKey.allowed_models, APIKey.scopes).where(
                APIKey.workspace_id == workspace_id,
                APIKey.is_active.is_(True),
                or_(APIKey.expires_at.is_(None), APIKey.expires_at >= now),
            )
        )
        return [(user_id, models, scopes) for user_id, models, scopes in result.all() if user_id is not None]

    async def keys_reading_tools_off_models(self, user_id: str) -> list[APIKey]:
        """Filtered in Python: an explicit None in a JSON column is stored as JSON null, which IS
        NULL does not match.
        """
        result = await self.db.execute(select(APIKey).where(APIKey.user_id == user_id))
        return [key for key in result.scalars() if key.allowed_models is not None and key.allowed_tools is None]

    async def get_by_config_name(self, config_name: str) -> APIKey | None:
        result = await self.db.execute(select(APIKey).where(APIKey.config_name == config_name))
        return result.scalar_one_or_none()

    async def get_by_hash(self, key_hash: str) -> APIKey | None:
        result = await self.db.execute(select(APIKey).where(APIKey.key_hash == key_hash))
        return result.scalar_one_or_none()

    async def touch_last_used(self, key_id: str, key_hash: str, when: datetime) -> None:
        """Matching the hash keeps a bump that lands after a rotation from marking the new secret used."""
        await self.db.execute(
            update(APIKey).where(APIKey.id == key_id, APIKey.key_hash == key_hash).values(last_used_at=when)
        )

    async def add_declared_if_absent(
        self,
        *,
        config_name: str,
        workspace_id: uuid.UUID,
        user_id: str,
        key_hash: str,
        key_prefix: str,
        key_suffix: str,
    ) -> bool:
        """The insert runs in a SAVEPOINT, so losing the race to another replica rolls back this row
        alone.
        """
        try:
            async with self.db.begin_nested():
                self.db.add(
                    APIKey(
                        id=str(uuid.uuid4()),
                        config_name=config_name,
                        workspace_id=workspace_id,
                        user_id=user_id,
                        key_hash=key_hash,
                        key_prefix=key_prefix,
                        key_suffix=key_suffix,
                        key_name=config_name,
                        metadata_={},
                    )
                )
        except IntegrityError:
            return False
        return True

    async def release_config_names(self, keep: Collection[str]) -> list[str]:
        result = await self.db.execute(
            select(APIKey).where(APIKey.config_name.is_not(None), APIKey.config_name.not_in(list(keep)))
        )
        released: list[str] = []
        for key in result.scalars():
            released.append(str(key.config_name))
            key.config_name = None
            key.declared_digest = None
        await self.db.flush()
        return released
