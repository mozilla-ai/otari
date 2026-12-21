import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from typing import Annotated

from fastapi import Depends

from gateway.api.deps._base import UnitOfWorkDep
from gateway.api.deps.identity import CurrentIdentity, build_identity_people
from gateway.api.deps.organizations import OrganizationServiceDep
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.repositories.audit import AuditRepositories
from gateway.services.audit import EXPORT_BATCH_SIZE, AuditService
from gateway.types.audit import AuditEntry, AuditQuery


def build_audit_service(uow: UnitOfWork) -> AuditService:
    return AuditService(uow, AuditRepositories.on(uow), build_identity_people(uow))


def get_audit_service(uow: UnitOfWorkDep) -> AuditService:
    return build_audit_service(uow)


AuditServiceDep = Annotated[AuditService, Depends(get_audit_service)]


async def get_audited_organization_id(identity: CurrentIdentity, organizations: OrganizationServiceDep) -> uuid.UUID:
    """Owners and admins of the caller's active organization only."""
    organization = await organizations.get_active_organization_for_user(identity)
    await organizations.require_active_organization_management_access(user=identity, organization=organization)
    return organization.id


AuditedOrganizationId = Annotated[uuid.UUID, Depends(get_audited_organization_id)]


async def stream_audit_export(query: AuditQuery) -> AsyncIterator[Sequence[AuditEntry]]:
    """Opens a unit of work per batch so a slow download never pins a pooled connection."""
    while True:
        async with create_unit_of_work() as uow:
            page = await build_audit_service(uow).page(query, limit=EXPORT_BATCH_SIZE)
        if page.entries:
            yield page.entries
        if page.next_cursor is None:
            return
        query = replace(query, before_id=page.next_cursor)
