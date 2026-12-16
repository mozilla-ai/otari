"""The caller's organization's guardrails.

Thin composition over `gateway.services.tenancy.organization_guardrail_service`:
resolve the caller's identity, call the service, return its typed result. The
role gate and the scope rules live there, and the domain errors it raises carry
their own statuses (see `gateway.exceptions.guardrails_exceptions`), so nothing
here catches them.

Scoped to ``/me`` for the reason `routes/organization_pricing.py` and
`routes/organizations.py` are: a deployment with no overlay has exactly one
organization and the caller's identity already points at it, so a request cannot
name one. Multi-organization administration is the overlay's to contribute.

These entries sit *above* ``/api/v1/tool-settings``, which stays the deployment's own
guardrail configuration. ``guardrails_url`` there is still what a guardrail
without an endpoint of its own is sent to, and an organization with no entries
changes nothing about how a request is checked.
"""

import uuid
from typing import Annotated, cast

from fastapi import APIRouter, BackgroundTasks, Depends, Query, status

from gateway.api.deps import (
    CurrentIdentity,
    OrganizationGuardrailServiceDep,
    PersonGrowthSignalPortDep,
    get_config,
    verify_master_key,
)
from gateway.api.routes.organizations import Message
from gateway.core.config import GatewayConfig
from gateway.core.surface import Surface
from gateway.services.tenancy.organization_guardrail_service import (
    OrganizationGuardrailCreate,
    OrganizationGuardrailPublic,
    OrganizationGuardrailsPublic,
    OrganizationGuardrailTest,
    OrganizationGuardrailTestResult,
    OrganizationGuardrailUpdate,
)
from gateway.services.tool_settings_service import GUARDRAILS_URL, effective_value

# Master key on the router, as every management router declares it.
# The role gate is a separate question answered in the service: the credential
# says a request is the operator's, the membership says whether that identity may
# change what every workspace of the organization is checked against.
router = APIRouter(
    prefix="/organizations/me/guardrails",
    tags=["organization-guardrails"],
    dependencies=[Depends(verify_master_key)],
)

# One name over both guardrail routers, the definitions next door included,
# because one dashboard page shows both: a definition is what a check is and a
# mandate is where it runs, and an admin fills them in together.
# ``org_provider_keys`` declares one surface over two routers for the same
# reason.
SURFACE = Surface("organization_guardrails")


def _guardrails_url(config: GatewayConfig) -> str | None:
    """The deployment's guardrails service, where a mandate with no ``url`` of its own is sent."""
    return cast("str | None", effective_value(config, GUARDRAILS_URL))


@router.get("")
async def list_organization_guardrails(
    service: OrganizationGuardrailServiceDep,
    current_identity: CurrentIdentity,
    skip: Annotated[int, Query(ge=0, description="Number of records to skip")] = 0,
    limit: Annotated[int, Query(ge=1, le=1000, description="Maximum number of records to return")] = 100,
) -> OrganizationGuardrailsPublic:
    """List the guardrails the caller's organization mandates.

    Organization owners and admins only, unlike the pricing overrides next door
    that any member may read: these rows name the endpoints this gateway
    connects to and say which of them carry a credential. A credential is never
    returned, only whether one is set.
    """
    return await service.list_guardrails(user=current_identity, skip=skip, limit=limit)


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_organization_guardrail(
    service: OrganizationGuardrailServiceDep,
    current_identity: CurrentIdentity,
    config: Annotated[GatewayConfig, Depends(get_config)],
    body: OrganizationGuardrailCreate,
    growth: PersonGrowthSignalPortDep,
    background_tasks: BackgroundTasks,
) -> OrganizationGuardrailPublic:
    """Mandate a guardrail across the organization. Organization owners and admins only.

    The guardrail runs on every request from the workspaces it is scoped to, in
    addition to whatever the caller asked for, with the stricter of the two
    settings applying to a profile both name. Set
    ``applies_to_all_workspaces`` for it to cover workspaces created later;
    otherwise a new workspace inherits nothing and the entry runs only in the
    workspaces ``workspace_ids`` lists.

    An entry with no ``url`` of its own goes to the deployment's guardrails
    service, and may send it only the ``validate_kwargs`` its catalog declares
    for the profile, never ``model_id`` or ``system_prompt``: anything else is
    a 400.
    """
    return await service.create_guardrail(
        user=current_identity,
        request=body,
        growth=growth,
        background_tasks=background_tasks,
        deployment_url=_guardrails_url(config),
    )


@router.patch("/{guardrail_id}")
async def update_organization_guardrail(
    service: OrganizationGuardrailServiceDep,
    current_identity: CurrentIdentity,
    config: Annotated[GatewayConfig, Depends(get_config)],
    guardrail_id: uuid.UUID,
    body: OrganizationGuardrailUpdate,
) -> OrganizationGuardrailPublic:
    """Change a guardrail's profile, endpoint, credential, modes, or scope.

    Organization owners and admins only. Omitted fields are left as they are;
    ``workspace_ids`` replaces the scope whole when sent, and ``url`` and
    ``credential`` are cleared by sending an empty string rather than null.
    An entry left with no ``url`` of its own is held to the deployment
    guardrails service's catalog, as on a create.
    A change that sends the checks somewhere else (another ``url``, a new path
    included, a definition, or the deployment's guardrails URL) must send ``credential``
    and any secret ``validate_kwargs`` again, or clear them, while any are
    stored: otherwise it is a 400. A change of ``profile``, or of anything in
    ``validate_kwargs`` beside a ``***`` but a top-level number or switch,
    must send the secret ``validate_kwargs`` again; the credential may stay.
    While the stored arguments cannot be decrypted, a move or a ``profile``
    change is a 400: they would go with it, and nothing overwrites them.
    """
    return await service.update_guardrail(
        user=current_identity,
        guardrail_id=guardrail_id,
        request=body,
        deployment_url=_guardrails_url(config),
    )


@router.post("/{guardrail_id}/test")
async def test_organization_guardrail(
    service: OrganizationGuardrailServiceDep,
    current_identity: CurrentIdentity,
    config: Annotated[GatewayConfig, Depends(get_config)],
    guardrail_id: uuid.UUID,
    body: OrganizationGuardrailTest,
) -> OrganizationGuardrailTestResult:
    """Post some text to the guardrails service a mandate names and return its verdict.

    Organization owners and admins only. Uses the mandate's own endpoint and
    credential, or the deployment's guardrails URL when it names none, and
    faces the same safety check a request does. Nothing is stored.
    ``validate_kwargs`` replaces the stored arguments for this call, a
    ``***`` in it keeps the value stored under that name, and omitting it
    sends the stored arguments.

    A mandate that runs a configured guardrail answers 409: test that
    guardrail through ``/api/v1/organizations/me/guardrail-definitions``. So
    does one with nowhere to send the check. A service that cannot be reached,
    or answers something malformed, answers 502, and the reason is in the
    gateway's log only.
    """
    return await service.test_guardrail(
        user=current_identity,
        guardrail_id=guardrail_id,
        request=body,
        default_url=_guardrails_url(config),
    )


@router.delete("/{guardrail_id}")
async def delete_organization_guardrail(
    service: OrganizationGuardrailServiceDep,
    current_identity: CurrentIdentity,
    guardrail_id: uuid.UUID,
) -> Message:
    """Stop mandating a guardrail, discarding its credential and scope.

    Organization owners and admins only. Use ``enabled: false`` instead to stop
    it everywhere while keeping both.
    """
    await service.delete_guardrail(user=current_identity, guardrail_id=guardrail_id)
    return Message(message="Organization guardrail deleted")
