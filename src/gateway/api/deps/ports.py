from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps._base import (
    ContainerDep,
    PortSessionDep,
    UnitOfWorkDep,
    get_config,
    get_container,
    get_unit_of_work,
)
from gateway.api.deps.auth import (
    verify_master_key,
)
from gateway.container import Container
from gateway.core.config import (
    GatewayConfig,
)
from gateway.core.database import get_db, release_session
from gateway.ports.account_country_port import AccountCountryPort
from gateway.ports.agent_model_recommender_port import AgentModelRecommenderPort
from gateway.ports.api_key_format_port import ApiKeyFormatPort
from gateway.ports.billing_port import (
    BillingPort,
)
from gateway.ports.code_execution_port import CodeExecutionPort
from gateway.ports.entitlement_port import EntitlementPort
from gateway.ports.feedback_delivery_port import FeedbackDeliveryPort
from gateway.ports.growth_signal_port import GrowthSignalPort
from gateway.ports.identity_provider_port import IdentityProviderPort
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.ports.signup_address_port import SignupAddressPort
from gateway.ports.signup_challenge_port import SignupChallengePort
from gateway.ports.signup_invite_port import SignupInvitePort
from gateway.ports.telemetry_storage_port import TelemetryStoragePort


def get_agent_model_recommender_port(container: ContainerDep) -> AgentModelRecommenderPort:
    """No session: the adapter asks a model, not this database, and the call is metered on the
    route's own session.
    """
    return container.resolve(AgentModelRecommenderPort, None)


AgentModelRecommenderPortDep = Annotated[AgentModelRecommenderPort, Depends(get_agent_model_recommender_port)]


def get_api_key_format_port(db: PortSessionDep, container: ContainerDep) -> ApiKeyFormatPort:
    return container.resolve(ApiKeyFormatPort, db)


ApiKeyFormatPortDep = Annotated[ApiKeyFormatPort, Depends(get_api_key_format_port)]


def get_billing_port(db: PortSessionDep, container: ContainerDep) -> BillingPort:
    return container.resolve(BillingPort, db)


BillingPortDep = Annotated[BillingPort, Depends(get_billing_port)]


def billing_port_on(request: Request, db: AsyncSession) -> BillingPort:
    return get_container(request).resolve(BillingPort, db)


async def get_code_execution_port(
    config: Annotated[GatewayConfig, Depends(get_config)],
    container: ContainerDep,
) -> CodeExecutionPort | None:
    """None where no sandbox is configured: every completion resolves this, so a request that never
    asks for code execution must not be refused.
    """
    if not config.sandbox_configured():
        return None
    return container.resolve(CodeExecutionPort, None)


CodeExecutionPortDep = Annotated[CodeExecutionPort | None, Depends(get_code_execution_port)]


def get_entitlement_port(db: PortSessionDep, container: ContainerDep) -> EntitlementPort:
    return container.resolve(EntitlementPort, db)


EntitlementPortDep = Annotated[EntitlementPort, Depends(get_entitlement_port)]


async def get_feedback_delivery_port(
    container: Annotated[Container, Depends(get_container)],
    db: Annotated[AsyncSession, Depends(get_db)],
    _authenticated: Annotated[str | None, Depends(verify_master_key)],
) -> FeedbackDeliveryPort:
    """Delivery can wait seconds on the network, so the request's connection goes back to the pool
    here.
    """
    await release_session(db)
    return container.resolve(FeedbackDeliveryPort, None)


def get_growth_signal_port(
    db: Annotated[AsyncSession, Depends(get_db)],
    container: ContainerDep,
) -> GrowthSignalPort:
    return container.resolve(GrowthSignalPort, db)


GrowthSignalPortDep = Annotated[GrowthSignalPort, Depends(get_growth_signal_port)]


def get_person_growth_signal_port(
    growth: Annotated[GrowthSignalPort, Depends(get_growth_signal_port)],
    master_key: Annotated[str | None, Depends(verify_master_key)],
) -> GrowthSignalPort | None:
    """A header master key is the deployment's credential, not a person's, so automation on a tenant
    route reports nothing.
    """
    return None if master_key is not None else growth


PersonGrowthSignalPortDep = Annotated[GrowthSignalPort | None, Depends(get_person_growth_signal_port)]


# The adapter writes and does not commit, so it shares the session of the Unit of Work whose block commits its writes.
def get_identity_provider_port(
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: UnitOfWorkDep,
    container: ContainerDep,
) -> IdentityProviderPort:
    return container.resolve(IdentityProviderPort, db, uow=uow)


IdentityProviderPortDep = Annotated[IdentityProviderPort, Depends(get_identity_provider_port)]


def get_model_provider_port(
    db: PortSessionDep,
    uow: UnitOfWorkDep,
    container: ContainerDep,
) -> ModelProviderPort:
    return container.resolve(ModelProviderPort, db, uow=uow)


ModelProviderPortDep = Annotated[ModelProviderPort, Depends(get_model_provider_port)]


def model_provider_port_on(request: Request, db: AsyncSession) -> ModelProviderPort:
    return get_container(request).resolve(ModelProviderPort, db, uow=get_unit_of_work(db))


def account_country_port_on(request: Request, db: AsyncSession) -> AccountCountryPort:
    return get_container(request).resolve(AccountCountryPort, db)


def get_signup_address_port(container: ContainerDep) -> SignupAddressPort:
    return container.resolve(SignupAddressPort, None)


SignupAddressPortDep = Annotated[SignupAddressPort, Depends(get_signup_address_port)]


def get_signup_challenge_port(container: ContainerDep) -> SignupChallengePort:
    return container.resolve(SignupChallengePort, None)


SignupChallengePortDep = Annotated[SignupChallengePort, Depends(get_signup_challenge_port)]


def get_signup_invite_port(
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: UnitOfWorkDep,
    container: ContainerDep,
) -> SignupInvitePort:
    """The port requires an implementation to read through the request's own Unit of Work and hold
    the invitation it answers for.
    """
    return container.resolve(SignupInvitePort, db, uow=uow)


SignupInvitePortDep = Annotated[SignupInvitePort, Depends(get_signup_invite_port)]


def get_telemetry_storage_port(
    db: Annotated[AsyncSession, Depends(get_db)],
    container: ContainerDep,
) -> TelemetryStoragePort:
    return container.resolve(TelemetryStoragePort, db)


TelemetryStoragePortDep = Annotated[TelemetryStoragePort, Depends(get_telemetry_storage_port)]
