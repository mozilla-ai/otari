from sqlalchemy.ext.asyncio import AsyncSession

from gateway.repositories.organizations import BootstrapMarkerRepository
from gateway.repositories.tenancy import OrganizationMemberRepository, UserRepository
from gateway.services.identity import DeploymentAdministrationAccess
from gateway.services.organizations import BootstrapOperatorMarker


def deployment_administration_access(db: AsyncSession) -> DeploymentAdministrationAccess:
    return DeploymentAdministrationAccess(
        UserRepository(db),
        OrganizationMemberRepository(db),
        BootstrapOperatorMarker(BootstrapMarkerRepository(db)),
    )
