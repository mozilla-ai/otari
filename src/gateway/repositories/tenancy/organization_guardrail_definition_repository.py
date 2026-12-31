"""Every write reports its refusal as a return value, because the service above may not import
SQLAlchemy to recognize an IntegrityError.
"""

import uuid
from collections.abc import Collection
from typing import Never

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.guardrails import OrganizationGuardrail, OrganizationGuardrailDefinition
from gateway.repositories.base_repository import BaseRepository


class OrganizationGuardrailDefinitionRepository(BaseRepository[OrganizationGuardrailDefinition, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, OrganizationGuardrailDefinition)

    async def count_in_organization(self, organization_id: uuid.UUID) -> int:
        result = await self.db.execute(
            select(func.count())
            .select_from(OrganizationGuardrailDefinition)
            .where(OrganizationGuardrailDefinition.organization_id == organization_id)
        )
        return result.scalar_one()

    async def list_in_organization(
        self, organization_id: uuid.UUID, *, skip: int, limit: int
    ) -> list[OrganizationGuardrailDefinition]:
        result = await self.db.execute(
            select(OrganizationGuardrailDefinition)
            .where(OrganizationGuardrailDefinition.organization_id == organization_id)
            .order_by(OrganizationGuardrailDefinition.name)
            .offset(skip)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def list_enabled_in_every_organization(self) -> list[OrganizationGuardrailDefinition]:
        """The one read with no tenant predicate: the caller is a process-wide cache of built
        guardrails, bounded by MAX_DEFINITIONS_PER_ORGANIZATION.
        """
        result = await self.db.execute(
            select(OrganizationGuardrailDefinition)
            .where(OrganizationGuardrailDefinition.enabled.is_(True))
            .order_by(OrganizationGuardrailDefinition.organization_id, OrganizationGuardrailDefinition.name)
        )
        return list(result.scalars().all())

    async def get_in_organization(
        self, definition_id: uuid.UUID, organization_id: uuid.UUID, *, for_update: bool = False, refresh: bool = False
    ) -> OrganizationGuardrailDefinition | None:
        """The tenant predicate is in the query, so a foreign id cannot be distinguished from an
        absent one.
        """
        statement = select(OrganizationGuardrailDefinition).where(
            OrganizationGuardrailDefinition.id == definition_id,
            OrganizationGuardrailDefinition.organization_id == organization_id,
        )
        if for_update:
            statement = statement.with_for_update()
        if refresh:
            statement = statement.execution_options(populate_existing=True)
        result = await self.db.execute(statement)
        return result.scalar_one_or_none()

    async def add_unless_name_taken(self, definition: OrganizationGuardrailDefinition) -> bool:
        """A SAVEPOINT, so a lost race on uq_org_guardrail_definitions_org_name rolls back this row
        alone and drops it from the session.
        """
        try:
            async with self.db.begin_nested():
                self.db.add(definition)
        except IntegrityError:
            return False
        return True

    async def flush_unless_name_taken(self) -> bool:
        try:
            async with self.db.begin_nested():
                await self.db.flush()
        except IntegrityError:
            return False
        return True

    async def delete_unless_mandated(self, definition: OrganizationGuardrailDefinition) -> bool:
        """The foreign key is RESTRICT, so the DELETE raises; a SAVEPOINT keeps the session usable,
        and a pre-check would race a new mandate.
        """
        try:
            async with self.db.begin_nested():
                await self.db.delete(definition)
                await self.db.flush()
        except IntegrityError:
            return False
        return True

    async def mandating_profiles(self, definition_id: uuid.UUID) -> list[str]:
        result = await self.db.execute(
            select(OrganizationGuardrail.profile)
            .where(OrganizationGuardrail.definition_id == definition_id)
            .order_by(OrganizationGuardrail.profile)
        )
        return list(result.scalars().all())

    async def forget_secrets(
        self, organization_ids: Collection[uuid.UUID], workspace_ids: Collection[uuid.UUID]
    ) -> None:
        if not organization_ids:
            return
        await self.db.execute(
            update(OrganizationGuardrailDefinition)
            .where(OrganizationGuardrailDefinition.organization_id.in_(list(organization_ids)))
            .values(encrypted_create_secrets=None)
            .execution_options(synchronize_session=False)
        )
        await self.db.execute(
            update(OrganizationGuardrail)
            .where(OrganizationGuardrail.organization_id.in_(list(organization_ids)))
            .values(encrypted_credential=None, encrypted_validate_kwargs=None)
            .execution_options(synchronize_session=False)
        )
