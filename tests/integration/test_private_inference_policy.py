"""Whether an organization lets its members use private inference, which Otari relays without reading.

At the service layer, as `test_organization_guardrails.py` is: the rules that
matter (a plain member refused, a mandate turning the default off) need
identities at roles the API cannot build.
"""

from collections.abc import Iterator

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.organizations_exceptions import NotAuthorizedError
from gateway.models.tenancy import Organization, User, Workspace
from gateway.repositories.tenancy import (
    OrganizationMemberRepository,
    OrganizationRepository,
    UserRepository,
    WorkspaceMemberRepository,
    WorkspaceRepository,
)
from gateway.services.secret_box import generate_secret_key
from gateway.services.tenancy import OrganizationService
from gateway.services.tenancy.organization_guardrail_service import (
    OrganizationGuardrailCreate,
    OrganizationGuardrailService,
)
from gateway.services.tenancy.organization_service import (
    PRIVATE_INFERENCE_GUARDED_DETAIL,
    PRIVATE_INFERENCE_OFF_DETAIL,
)

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _secret_key(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    yield


async def _setup(db: AsyncSession, *, role: str = "owner") -> tuple[Organization, User, Workspace]:
    organization = await OrganizationRepository(db).create_organization(
        name="Acme", slug="acme", created_by_user_id=None
    )
    user = await UserRepository(db).create_local_identity(full_name="Person", active_organization_id=organization.id)
    await OrganizationMemberRepository(db).create_membership(
        organization_id=organization.id, user_id=user.id, role=role
    )
    workspace = await WorkspaceRepository(db).create_workspace(
        name="Default", organization_id=organization.id, created_by_user_id=user.id
    )
    await WorkspaceMemberRepository(db).create(workspace_id=workspace.id, user_id=user.id, role="owner")
    return organization, user, workspace


async def _mandate_a_guardrail(db: AsyncSession, owner: User, workspace: Workspace) -> None:
    await OrganizationGuardrailService(db).create_guardrail(
        user=owner,
        request=OrganizationGuardrailCreate(profile="prompt-injection", mode="block", workspace_ids=[workspace.id]),
    )


async def _refusal(db: AsyncSession, organization: Organization, workspace: Workspace) -> str | None:
    return await OrganizationService(db, membership_listener=None, uow=UnitOfWork(db)).private_inference_refusal(
        organization_id=organization.id, workspace_id=workspace.id
    )


async def test_an_organization_with_no_mandate_allows_it_by_default(async_db: AsyncSession) -> None:
    organization, _, workspace = await _setup(async_db)

    assert await _refusal(async_db, organization, workspace) is None


async def test_a_mandated_guardrail_turns_the_default_off(async_db: AsyncSession) -> None:
    organization, owner, workspace = await _setup(async_db)
    await _mandate_a_guardrail(async_db, owner, workspace)

    assert await _refusal(async_db, organization, workspace) == PRIVATE_INFERENCE_GUARDED_DETAIL


async def test_an_admin_can_allow_it_despite_a_mandate_and_return_to_the_default(async_db: AsyncSession) -> None:
    organization, owner, workspace = await _setup(async_db)
    await _mandate_a_guardrail(async_db, owner, workspace)
    service = OrganizationService(async_db, membership_listener=None, uow=UnitOfWork(async_db))

    context = await service.set_private_inference_for_user(user=owner, enabled=True)
    assert context.organization.private_inference_enabled is True
    assert await _refusal(async_db, organization, workspace) is None

    await service.set_private_inference_for_user(user=owner, enabled=None)
    assert await _refusal(async_db, organization, workspace) == PRIVATE_INFERENCE_GUARDED_DETAIL


async def test_an_admin_can_turn_it_off_with_no_mandate(async_db: AsyncSession) -> None:
    organization, owner, workspace = await _setup(async_db)

    await OrganizationService(
        async_db, membership_listener=None, uow=UnitOfWork(async_db)
    ).set_private_inference_for_user(user=owner, enabled=False)

    assert await _refusal(async_db, organization, workspace) == PRIVATE_INFERENCE_OFF_DETAIL


async def test_a_plain_member_cannot_change_it(async_db: AsyncSession) -> None:
    organization, member, workspace = await _setup(async_db, role="member")

    with pytest.raises(NotAuthorizedError):
        await OrganizationService(
            async_db, membership_listener=None, uow=UnitOfWork(async_db)
        ).set_private_inference_for_user(user=member, enabled=True)

    assert await _refusal(async_db, organization, workspace) is None
