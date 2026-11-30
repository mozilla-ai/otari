"""Data access for the deployment's hosted providers and the models offered on them.

Built on the Unit of Work. Flushes, never commits. Creation goes through
bespoke methods rather than the inherited generic one: the plaintext key never
lands in a column, so the service hands these repositories encrypted payloads.
"""

import uuid
from collections.abc import Collection, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Never, cast

from sqlalchemy import CursorResult, delete, inspect, select, update
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import IntegrityError

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.providers import (
    ConfiguredProviderImport,
    HostedModelDisabledReason,
    HostedProvider,
    HostedProviderDisabledVendor,
    HostedProviderModel,
    ProviderCredential,
)
from gateway.repositories.base_repository import BaseRepository

# An operator adds hosted providers by hand, so a full listing stays small
# enough never to page.
_ALL_PROVIDERS = 1000


class HostedProviderConflict(Exception):
    """The unique constraint refused a name that already has a row.

    Raised in place of ``IntegrityError`` because the service that maps it to
    a domain error may not import a database library.
    """

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.name = name


class HostedModelConflict(Exception):
    """The unique constraint refused a model already offered on this provider.

    ``model`` names it where one name was staged; a bulk insert cannot say
    which of its names the constraint refused, so it carries None.
    """

    def __init__(self, model: str | None) -> None:
        super().__init__(model)
        self.model = model


class HostedProviderRepository(BaseRepository[HostedProvider, Never, Never]):
    """Repository for `hosted_providers` rows."""

    def __init__(self, uow: UnitOfWork):
        super().__init__(uow, HostedProvider)

    async def get_by_name(self, name: str) -> HostedProvider | None:
        """One stored hosted provider by its name, or None."""
        result = await self.db.execute(select(HostedProvider).where(HostedProvider.name == name))
        return result.scalar_one_or_none()

    async def list_all(self) -> Sequence[HostedProvider]:
        """Every hosted provider by name, bounded."""
        result = await self.db.execute(select(HostedProvider).order_by(HostedProvider.name).limit(_ALL_PROVIDERS))
        return result.scalars().all()

    async def list_all_detached(self) -> list[HostedProvider] | None:
        """Every hosted provider by name as objects no session holds, or None when there are more than a listing holds.

        Detached so a caller may keep them past the transaction that read them:
        a rollback expires every object its session holds, and reading one
        afterwards is sync IO on an async session.
        """
        result = await self.db.execute(select(HostedProvider).order_by(HostedProvider.name).limit(_ALL_PROVIDERS + 1))
        rows = result.scalars().all()
        if len(rows) > _ALL_PROVIDERS:
            return None
        columns = [attribute.key for attribute in inspect(HostedProvider).column_attrs]
        return [HostedProvider(**{column: getattr(row, column) for column in columns}) for row in rows]

    async def list_encrypted(self) -> Sequence[HostedProvider]:
        """Every hosted provider holding a ciphertext, for a key rotation."""
        result = await self.db.execute(
            select(HostedProvider).where(
                (HostedProvider.encrypted_api_key.is_not(None)) | (HostedProvider.encrypted_client_args.is_not(None))
            )
        )
        return result.scalars().all()

    async def swap_ciphertexts(
        self,
        row_id: uuid.UUID,
        *,
        expected: tuple[str | None, str | None],
        replacement: tuple[str | None, str | None],
    ) -> bool:
        """Replace a row's key and extras ciphertexts if they still hold ``expected``.

        A conditional UPDATE, so an edit committed while a rotation ran is not
        overwritten. Returns whether the row was written.
        """
        key, client_args = expected
        result = cast(
            CursorResult[Any],
            await self.db.execute(
                update(HostedProvider)
                .where(
                    HostedProvider.id == row_id,
                    HostedProvider.encrypted_api_key.is_(None)
                    if key is None
                    else HostedProvider.encrypted_api_key == key,
                    HostedProvider.encrypted_client_args.is_(None)
                    if client_args is None
                    else HostedProvider.encrypted_client_args == client_args,
                )
                .values(encrypted_api_key=replacement[0], encrypted_client_args=replacement[1])
                .execution_options(synchronize_session=False)
            ),
        )
        return result.rowcount == 1

    async def insert(self, **fields: Any) -> HostedProvider:
        """Stage a new hosted provider.

        Flushed here so the unique constraint answers while the caller can
        still say which name it refused.

        Raises:
            HostedProviderConflict: a row of that name already exists.
        """
        row = HostedProvider(**fields)
        self.db.add(row)
        try:
            await self.db.flush()
        except IntegrityError as exc:
            raise HostedProviderConflict(row.name) from exc
        await self.db.refresh(row)
        return row

    async def lock(self, row_id: uuid.UUID) -> bool:
        """Lock one provider's row until the transaction ends, so changes to it and its regions run one at a time.

        False when the row is gone. On SQLite, which has no row locks and
        ignores FOR UPDATE, a no-op write takes the database's write lock now,
        before the caller reads anything, so a second change waits for this one
        to commit rather than reading past it.
        """
        if dialect_name(self.db) == "sqlite":
            touched = cast(
                CursorResult[Any],
                await self.db.execute(
                    update(HostedProvider)
                    .where(HostedProvider.id == row_id)
                    .values(id=HostedProvider.id)
                    .execution_options(synchronize_session=False)
                ),
            )
            return touched.rowcount == 1
        locked = await self.db.execute(select(HostedProvider.id).where(HostedProvider.id == row_id).with_for_update())
        return locked.scalar_one_or_none() is not None

    async def lock_and_reload(self, row: HostedProvider) -> bool:
        """Lock ``row`` until the transaction ends and read it again, so what it says is what committed before.

        False when the row was deleted before the lock was taken.
        """
        if not await self.lock(row.id):
            return False
        await self.db.refresh(row)
        return True

    async def save(self, row: HostedProvider) -> HostedProvider:
        """Flush a changed row and read back what the database filled in."""
        self.db.add(row)
        await self.db.flush()
        await self.db.refresh(row)
        return row

    async def delete_row(self, row: HostedProvider) -> None:
        await self.db.delete(row)
        await self.db.flush()

    # The deployment providers the retired dashboard page stored (``provider_credentials``)
    # are what moves onto hosted providers, so the move reads and removes them
    # here. The table goes once the move has run everywhere.

    async def list_deployment_providers(self) -> Sequence[ProviderCredential]:
        """Every deployment provider the retired dashboard page stored, by instance name, bounded."""
        result = await self.db.execute(
            select(ProviderCredential).order_by(ProviderCredential.instance).limit(_ALL_PROVIDERS)
        )
        return result.scalars().all()

    async def get_deployment_provider(self, instance: str) -> ProviderCredential | None:
        """One stored deployment provider by instance name, or None."""
        return await self.db.get(ProviderCredential, instance)

    async def delete_deployment_provider(self, row: ProviderCredential) -> None:
        """Remove one stored deployment provider, flushed so the caller's block sees it gone."""
        await self.db.delete(row)
        await self.db.flush()

    async def imported_configured_names(self) -> set[str]:
        result = await self.db.execute(select(ConfiguredProviderImport.name))
        return set(result.scalars().all())

    async def record_configured_import(self, name: str) -> None:
        self.db.add(ConfiguredProviderImport(name=name))
        await self.db.flush()


class HostedProviderModelRepository(BaseRepository[HostedProviderModel, Never, Never]):
    """Repository for `hosted_provider_models` rows."""

    def __init__(self, uow: UnitOfWork):
        super().__init__(uow, HostedProviderModel)

    async def get_in_provider(self, model_id: uuid.UUID, provider: str) -> HostedProviderModel | None:
        """One offered model by id, scoped to the provider it must belong to."""
        result = await self.db.execute(
            select(HostedProviderModel).where(
                HostedProviderModel.id == model_id, HostedProviderModel.provider == provider
            )
        )
        return result.scalar_one_or_none()

    async def get_by_model(self, provider: str, model: str) -> HostedProviderModel | None:
        result = await self.db.execute(
            select(HostedProviderModel).where(
                HostedProviderModel.provider == provider, HostedProviderModel.model == model
            )
        )
        return result.scalar_one_or_none()

    async def list_all_for_provider(
        self, provider: str, *, reload: bool = False, lock: bool = False
    ) -> Sequence[HostedProviderModel]:
        """Every offered row on one provider, for the pass that reprices them.

        ``reload`` reads each row afresh even where the session already holds it, for a
        write that must see what another request committed since this one first read it.
        ``lock`` also locks the rows until the transaction ends, for a write that counts
        on what it read. SQLite ignores the lock.
        """
        statement = (
            select(HostedProviderModel)
            .where(HostedProviderModel.provider == provider)
            .order_by(HostedProviderModel.model)
        )
        if lock:
            statement = statement.with_for_update()
        if reload or lock:
            statement = statement.execution_options(populate_existing=True)
        result = await self.db.execute(statement)
        return result.scalars().all()

    async def names_for_provider(self, provider: str) -> set[str]:
        result = await self.db.execute(
            select(HostedProviderModel.model).where(HostedProviderModel.provider == provider)
        )
        return set(result.scalars().all())

    async def offered_keys(self, providers: Collection[str]) -> set[str]:
        """Every model offered under the named providers as a ``provider:model`` key, in both switch states."""
        wanted = set(providers)
        if not wanted:
            return set()
        result = await self.db.execute(
            select(HostedProviderModel.provider, HostedProviderModel.model).where(
                HostedProviderModel.provider.in_(wanted)
            )
        )
        return {f"{provider}:{model}" for provider, model in result.all()}

    async def rostered_providers(self) -> set[str]:
        """Every provider name with at least one offered row, whether or not anything still defines it."""
        result = await self.db.execute(select(HostedProviderModel.provider).distinct())
        return set(result.scalars().all())

    async def enabled_models_for_providers(self, providers: Collection[str]) -> dict[str, set[str]]:
        """The served models of each named provider. A provider absent from the result serves none."""
        wanted = set(providers)
        if not wanted:
            return {}
        result = await self.db.execute(
            select(HostedProviderModel.provider, HostedProviderModel.model).where(
                HostedProviderModel.provider.in_(wanted), HostedProviderModel.enabled.is_(True)
            )
        )
        served: dict[str, set[str]] = {}
        for provider, model in result.all():
            served.setdefault(provider, set()).add(model)
        return served

    async def states_for_providers(
        self, providers: Collection[str]
    ) -> list[tuple[str, str, bool, HostedModelDisabledReason | None]]:
        """Each offered model of the named providers as ``(provider, model, enabled, disabled_reason)``."""
        wanted = set(providers)
        if not wanted:
            return []
        result = await self.db.execute(
            select(
                HostedProviderModel.provider,
                HostedProviderModel.model,
                HostedProviderModel.enabled,
                HostedProviderModel.disabled_reason,
            ).where(HostedProviderModel.provider.in_(wanted))
        )
        return [(provider, model, enabled, reason) for provider, model, enabled, reason in result.all()]

    async def switch_off(self, provider: str, models: Collection[str], *, reason: HostedModelDisabledReason) -> int:
        """Stop serving these models under ``provider``, off for ``reason``. Returns how many were still switched on."""
        if not models:
            return 0
        result = cast(
            CursorResult[Any],
            await self.db.execute(
                update(HostedProviderModel)
                .where(
                    HostedProviderModel.provider == provider,
                    HostedProviderModel.model.in_(set(models)),
                    HostedProviderModel.enabled.is_(True),
                )
                .values(enabled=False, disabled_reason=reason)
                .execution_options(synchronize_session=False)
            ),
        )
        return int(result.rowcount or 0)

    async def create_many(
        self,
        provider: str,
        names: Sequence[str],
        *,
        disabled: Mapping[str, HostedModelDisabledReason] | None = None,
        unpriced_served: Collection[str] = (),
    ) -> Sequence[HostedProviderModel]:
        """Stage one offered row per name, switched on except those ``disabled`` names, off for that reason.

        A name in ``unpriced_served`` is marked as served without a rate.

        Raises:
            HostedModelConflict: one of these models is already offered here.
        """
        if not names:
            return []
        reasons = disabled or {}
        rows = [
            HostedProviderModel(
                provider=provider,
                model=name,
                enabled=name not in reasons,
                disabled_reason=reasons.get(name),
                serves_unpriced=name in unpriced_served,
            )
            for name in names
        ]
        self.db.add_all(rows)
        try:
            await self.db.flush()
        except IntegrityError as exc:
            raise HostedModelConflict(names[0] if len(names) == 1 else None) from exc
        return rows

    async def save(self, row: HostedProviderModel) -> HostedProviderModel:
        """Flush a changed row and read back what the database filled in."""
        self.db.add(row)
        await self.db.flush()
        await self.db.refresh(row)
        return row

    async def flush(self) -> None:
        """Flush rows edited in place, in one round trip rather than one per row."""
        await self.db.flush()

    async def delete_row(self, row: HostedProviderModel) -> None:
        await self.db.delete(row)
        await self.db.flush()

    async def delete_rows(self, rows: Sequence[HostedProviderModel]) -> None:
        """Remove several offered rows in one flush."""
        for row in rows:
            await self.db.delete(row)
        await self.db.flush()

    async def delete_for_provider(self, provider: str) -> int:
        """Remove every offered row of one provider, returning how many went.

        What the database would do with a foreign key, done here instead,
        because the roster is keyed on the provider's name so it can outlive a
        row (a provider declared in configuration has none).
        """
        result = cast(
            CursorResult[Any],
            await self.db.execute(delete(HostedProviderModel).where(HostedProviderModel.provider == provider)),
        )
        await self.db.flush()
        return result.rowcount


class HostedProviderVendorRepository(BaseRepository[HostedProviderDisabledVendor, Never, Never]):
    """Repository for `hosted_provider_disabled_vendors` rows: the vendors a hosted provider does not serve."""

    def __init__(self, uow: UnitOfWork):
        super().__init__(uow, HostedProviderDisabledVendor)

    async def disabled_for(self, provider: str) -> set[str]:
        """The vendors switched off on one provider."""
        result = await self.db.execute(
            select(HostedProviderDisabledVendor.vendor).where(HostedProviderDisabledVendor.provider == provider)
        )
        return set(result.scalars().all())

    async def disabled_for_providers(self, providers: Collection[str]) -> dict[str, set[str]]:
        """The vendors switched off on each named provider. A provider absent from the result has none."""
        wanted = set(providers)
        if not wanted:
            return {}
        result = await self.db.execute(
            select(HostedProviderDisabledVendor.provider, HostedProviderDisabledVendor.vendor).where(
                HostedProviderDisabledVendor.provider.in_(wanted)
            )
        )
        disabled: dict[str, set[str]] = {}
        for provider, vendor in result.all():
            disabled.setdefault(provider, set()).add(vendor)
        return disabled

    async def switch_off(self, provider: str, vendor: str) -> bool:
        """Stop serving ``vendor`` on ``provider``. Returns whether it was on.

        An insert that skips a row already there, so two requests switching the
        same vendor off at once both succeed.
        """
        insert = postgresql_insert if dialect_name(self.db) == "postgresql" else sqlite_insert
        result = cast(
            CursorResult[Any],
            await self.db.execute(
                insert(HostedProviderDisabledVendor)
                .values(id=uuid.uuid4(), provider=provider, vendor=vendor, created_at=datetime.now(UTC))
                .on_conflict_do_nothing(
                    index_elements=[HostedProviderDisabledVendor.provider, HostedProviderDisabledVendor.vendor]
                )
            ),
        )
        await self.db.flush()
        return bool(result.rowcount)

    async def switch_on(self, provider: str, vendor: str) -> bool:
        """Serve ``vendor`` on ``provider`` again. Returns whether it was off."""
        result = cast(
            CursorResult[Any],
            await self.db.execute(
                delete(HostedProviderDisabledVendor).where(
                    HostedProviderDisabledVendor.provider == provider, HostedProviderDisabledVendor.vendor == vendor
                )
            ),
        )
        await self.db.flush()
        return bool(result.rowcount)

    async def delete_for_provider(self, provider: str) -> int:
        """Remove every vendor switch of one provider, returning how many went."""
        result = cast(
            CursorResult[Any],
            await self.db.execute(
                delete(HostedProviderDisabledVendor).where(HostedProviderDisabledVendor.provider == provider)
            ),
        )
        await self.db.flush()
        return int(result.rowcount or 0)
