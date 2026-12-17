import uuid
from collections.abc import AsyncIterator, Sequence
from typing import Annotated

from fastapi import Depends

from gateway.api.deps._base import UnitOfWorkDep
from gateway.api.deps.identity import CurrentIdentity
from gateway.api.deps.organizations import OrganizationServiceDep
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.repositories.audit import AuditRepositories
from gateway.repositories.tenancy import UserRepository
from gateway.services.audit import AuditService
from gateway.types.audit import AuditEntry, AuditQuery


def build_audit_service(uow: UnitOfWork) -> AuditService:
    return AuditService(uow, AuditRepositories.on(uow), UserRepository(uow))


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
    """Its own unit of work, since a streamed body outlives the request's session."""
    async with create_unit_of_work() as uow:
        async for batch in build_audit_service(uow).export(query):
            yield batch
