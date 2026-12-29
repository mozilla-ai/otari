"""The tenant-scoped budget and spend-ceiling endpoints, and their tenant boundary.

Two halves, for the reason `test_organization_pricing_routes.py` gives.

The **HTTP surface** is exercised through the client, which can only ever act as
the one superuser operator identity a standalone deployment provisions. That is
enough for the statuses, the shapes, and the rules that do not depend on who is
asking (a period stated twice, a duplicate ceiling, a delete refused while
something names the budget).

The **rules that decide who may reach what** are exercised at the service layer,
with identities built at whatever role and in whatever organization a case needs.
That is where the interesting failures live, and they are the point of this
surface existing: before otari-ai#1943 a tenant could reach neither budgets nor
ceilings, and the risk in opening them is that an admin reaches *another*
tenant's.
"""

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session
from sqlmodel import col

from gateway.api.deps import get_api_key_service, get_user_access
from gateway.core.config import API_ROOT
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions import TenancyValidationError
from gateway.exceptions.budget_exceptions import (
    OrganizationBudgetHeldElsewhereError,
    OrganizationBudgetInUseError,
    OrganizationBudgetNotFoundError,
    OrganizationScopedBudgetAlreadyExistsError,
    OrganizationScopedBudgetNotFoundError,
    OrganizationScopeNotFoundError,
)
from gateway.exceptions.organizations_exceptions import NotAuthorizedError
from gateway.models.api_keys import APIKey
from gateway.models.budgets import Budget, BudgetResetLog, ScopedBudget, WorkspaceBudgetDefault
from gateway.models.tenancy import (
    DashboardSession,
    Organization,
    OrganizationMember,
    User,
    Workspace,
    WorkspaceMember,
)
from gateway.models.users import User as ApiUser
from gateway.repositories.budgets import BudgetRepositories
from gateway.repositories.tenancy import (
    OrganizationMemberRepository,
    OrganizationRepository,
    UserRepository,
    WorkspaceMemberRepository,
    WorkspaceRepository,
)
from gateway.schemas.budgets import (
    OrganizationBudgetCreate,
    OrganizationBudgetUpdate,
    OrganizationScopedBudgetCreate,
    OrganizationScopedBudgetUpdate,
)
from gateway.services.budgets import BudgetService
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token
from gateway.services.tenancy.authorization import WorkspaceAccess
from gateway.services.tenancy.organization_service import OrganizationService

_BUDGETS = f"{API_ROOT}/organizations/me/budgets"
_CEILINGS = f"{API_ROOT}/organizations/me/spend-ceilings"

# `HTTP_422_UNPROCESSABLE_CONTENT`, not `..._ENTITY`, in the schema-refusal
# assertions below. The two are both 422; `_ENTITY` is the deprecated alias and
# reading it emits a `StarletteDeprecationWarning` (verified against Starlette
# 1.3.1). Noted here because the swap has been suggested twice in review, in the
# wrong direction each time.


# =============================================================================
# The HTTP surface
# =============================================================================


def _budget_body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"name": "Engineering monthly", "max_budget": 250.0, "reset_alignment": "calendar_month"}
    body.update(overrides)
    return body


def test_a_budget_is_created_listed_changed_and_deleted(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    created = client.post(_BUDGETS, json=_budget_body(), headers=master_key_header)
    assert created.status_code == status.HTTP_201_CREATED, created.text
    budget = created.json()
    assert budget["max_budget"] == 250.0
    assert budget["reset_alignment"] == "calendar_month"
    # Nothing names it yet, which is what makes it deletable below.
    assert budget["ceiling_count"] == 0
    # Stamped with the caller's organization rather than left for the client to
    # claim: the request cannot name one at all.
    assert budget["organization_id"]

    listed = client.get(_BUDGETS, headers=master_key_header)
    assert listed.status_code == status.HTTP_200_OK, listed.text
    assert listed.json()["count"] == 1
    assert listed.json()["data"][0]["budget_id"] == budget["budget_id"]

    changed = client.patch(
        f"{_BUDGETS}/{budget['budget_id']}",
        json={"max_budget": 500.0, "name": "Engineering monthly (raised)"},
        headers=master_key_header,
    )
    assert changed.status_code == status.HTTP_200_OK, changed.text
    assert changed.json()["max_budget"] == 500.0
    # Untouched by a patch that did not mention it.
    assert changed.json()["reset_alignment"] == "calendar_month"

    deleted = client.delete(f"{_BUDGETS}/{budget['budget_id']}", headers=master_key_header)
    assert deleted.status_code == status.HTTP_200_OK, deleted.text
    assert client.get(_BUDGETS, headers=master_key_header).json()["count"] == 0


def test_a_budget_refuses_two_period_sources(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """``ck_budgets_single_period_source`` as a 400 naming the pair, not a 500."""
    refused = client.post(
        _BUDGETS,
        json=_budget_body(budget_duration_sec=86_400, reset_alignment="calendar_month"),
        headers=master_key_header,
    )
    assert refused.status_code == status.HTTP_400_BAD_REQUEST, refused.text
    assert "not both" in refused.json()["detail"]


def test_a_patch_that_would_state_both_periods_is_refused(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The *resulting* pair is what the CHECK refuses, and neither field alone looks wrong.

    A budget already resetting on a calendar boundary, sent a duration and
    nothing else, is the case a check on the submitted body would miss.
    """
    budget = client.post(_BUDGETS, json=_budget_body(), headers=master_key_header).json()

    refused = client.patch(
        f"{_BUDGETS}/{budget['budget_id']}",
        json={"budget_duration_sec": 86_400},
        headers=master_key_header,
    )
    assert refused.status_code == status.HTTP_400_BAD_REQUEST, refused.text


@pytest.mark.parametrize("alignment", ["weekly", "calendar_fortnight", "CALENDAR_DAY", ""])
def test_an_unrecognized_reset_alignment_is_refused_on_the_request(
    client: TestClient,
    master_key_header: dict[str, str],
    alignment: str,
) -> None:
    """422 on the request that introduces it, not 500 on the next window derivation.

    An unrecognized alignment stores happily and then raises out of
    ``period_window`` the first time a window is derived from it, which is
    creating a ceiling or retiming one after a cadence change. "weekly" is the
    plausible mistake: it is a period name a caller would reasonably try, and it
    is not one of the three calendar boundaries.
    """
    refused = client.post(
        _BUDGETS,
        json={"name": "Monthly", "max_budget": 100.0, "reset_alignment": alignment},
        headers=master_key_header,
    )
    assert refused.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT, refused.text


def test_an_unrecognized_reset_alignment_is_refused_on_an_update(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The update path too, which is the one that reaches the retiming."""
    budget = client.post(_BUDGETS, json=_budget_body(), headers=master_key_header).json()

    refused = client.patch(
        f"{_BUDGETS}/{budget['budget_id']}",
        json={"reset_alignment": "weekly"},
        headers=master_key_header,
    )
    assert refused.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT, refused.text


def test_every_recognized_alignment_is_accepted(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The other half, so the constraint cannot creep into refusing a valid boundary."""
    for alignment in ("calendar_day", "calendar_week", "calendar_month"):
        created = client.post(
            _BUDGETS,
            json={"name": alignment, "max_budget": 10.0, "reset_alignment": alignment},
            headers=master_key_header,
        )
        assert created.status_code == status.HTTP_201_CREATED, created.text
        assert created.json()["reset_alignment"] == alignment


def test_a_gateway_user_may_not_be_created_on_an_organizations_budget(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """404, the same one an id naming nothing gets.

    A ``users`` row is deployment-wide with no tenancy column, so a tenant's
    budget is never the right cap for one: the admin editing its figure would be
    moving what a gateway user may spend, and neither side can see the coupling.
    """
    tenant = client.post(_BUDGETS, json=_budget_body(), headers=master_key_header).json()
    user_id = f"holder-{uuid.uuid4().hex[:8]}"

    refused = client.post(
        f"{API_ROOT}/users",
        json={"user_id": user_id, "budget_id": tenant["budget_id"]},
        headers=master_key_header,
    )
    assert refused.status_code == status.HTTP_404_NOT_FOUND, refused.text
    assert refused.json()["detail"] == f"Budget with id '{tenant['budget_id']}' not found"

    # Refused whole, rather than the user landing uncapped.
    assert client.get(f"{API_ROOT}/users/{user_id}", headers=master_key_header).status_code == status.HTTP_404_NOT_FOUND


def test_a_gateway_user_may_not_be_moved_onto_an_organizations_budget(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The other assignment site, and the cap it already had survives the refusal."""
    deployment = client.post(f"{API_ROOT}/budgets", json={"max_budget": 10.0}, headers=master_key_header).json()
    tenant = client.post(_BUDGETS, json=_budget_body(), headers=master_key_header).json()
    user_id = f"holder-{uuid.uuid4().hex[:8]}"
    created = client.post(
        f"{API_ROOT}/users",
        json={"user_id": user_id, "budget_id": deployment["budget_id"]},
        headers=master_key_header,
    )
    assert created.status_code == status.HTTP_200_OK, created.text

    refused = client.patch(
        f"{API_ROOT}/users/{user_id}",
        json={"budget_id": tenant["budget_id"]},
        headers=master_key_header,
    )
    assert refused.status_code == status.HTTP_404_NOT_FOUND, refused.text

    still_capped = client.get(f"{API_ROOT}/users/{user_id}", headers=master_key_header)
    assert still_capped.json()["budget_id"] == deployment["budget_id"]


def test_an_unknown_budget_is_not_found(client: TestClient, master_key_header: dict[str, str]) -> None:
    missing = client.patch(f"{_BUDGETS}/nope", json={"name": "x"}, headers=master_key_header)
    assert missing.status_code == status.HTTP_404_NOT_FOUND, missing.text


def test_a_ceiling_is_created_listed_relabeled_and_deleted(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    budget = client.post(_BUDGETS, json=_budget_body(), headers=master_key_header).json()
    organization_id = budget["organization_id"]

    created = client.post(
        _CEILINGS,
        json={
            "scope_type": "organization",
            "scope_id": organization_id,
            "budget_id": budget["budget_id"],
            "name": "Whole org",
        },
        headers=master_key_header,
    )
    assert created.status_code == status.HTTP_201_CREATED, created.text
    ceiling = created.json()
    # The figure and the period are read through the budget and carried here, so
    # a page can render a ceiling without fetching every budget to resolve one id.
    assert ceiling["max_budget"] == 250.0
    assert ceiling["reset_alignment"] == "calendar_month"
    # A calendar-aligned budget opens a window immediately, rather than on first
    # spend, so a periodic cap has a defined end before any request arrives.
    assert ceiling["period_start"] is not None
    assert ceiling["period_end"] is not None
    # This organization's own budget, so its figure is changeable here.
    assert ceiling["manageable"] is True

    listed = client.get(_CEILINGS, headers=master_key_header)
    assert listed.status_code == status.HTTP_200_OK, listed.text
    assert [row["id"] for row in listed.json()["data"]] == [ceiling["id"]]

    relabeled = client.patch(
        f"{_CEILINGS}/{ceiling['id']}",
        json={"name": None},
        headers=master_key_header,
    )
    assert relabeled.status_code == status.HTTP_200_OK, relabeled.text
    # An explicit null clears the label back to unnamed, which a create can produce.
    assert relabeled.json()["name"] is None

    deleted = client.delete(f"{_CEILINGS}/{ceiling['id']}", headers=master_key_header)
    assert deleted.status_code == status.HTTP_200_OK, deleted.text
    assert client.get(_CEILINGS, headers=master_key_header).json()["count"] == 0


def test_a_second_ceiling_on_one_scope_is_refused(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The partial unique index, reported as words a caller can act on."""
    budget = client.post(_BUDGETS, json=_budget_body(), headers=master_key_header).json()
    body = {
        "scope_type": "organization",
        "scope_id": budget["organization_id"],
        "budget_id": budget["budget_id"],
    }
    assert client.post(_CEILINGS, json=body, headers=master_key_header).status_code == status.HTTP_201_CREATED

    refused = client.post(_CEILINGS, json=body, headers=master_key_header)
    assert refused.status_code == status.HTTP_409_CONFLICT, refused.text


def test_a_ceiling_on_an_unknown_scope_is_refused(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """Refused rather than created, because a scope naming nothing never binds.

    A ceiling on a typo is created, listed, and silently unenforced, with nothing
    anywhere to surface it. Same rule ``POST /api/v1/scoped-budgets`` states.
    """
    budget = client.post(_BUDGETS, json=_budget_body(), headers=master_key_header).json()

    refused = client.post(
        _CEILINGS,
        json={
            "scope_type": "workspace",
            "scope_id": str(uuid.uuid4()),
            "budget_id": budget["budget_id"],
        },
        headers=master_key_header,
    )
    assert refused.status_code == status.HTTP_404_NOT_FOUND, refused.text


def test_an_unknown_scope_type_is_refused_by_the_schema(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The ``Literal`` is what publishes the values and refuses the rest."""
    budget = client.post(_BUDGETS, json=_budget_body(), headers=master_key_header).json()

    refused = client.post(
        _CEILINGS,
        json={"scope_type": "galaxy", "scope_id": "x", "budget_id": budget["budget_id"]},
        headers=master_key_header,
    )
    assert refused.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT, refused.text


@pytest.mark.parametrize("blank", ["", "   ", "\t"])
def test_a_blank_provider_narrowing_is_refused(
    client: TestClient,
    master_key_header: dict[str, str],
    blank: str,
) -> None:
    """A ceiling narrowed to nothing would be created, listed, and never enforced.

    ``get_provider_ceilings`` matches ``provider_key_id == provider_instance OR IS
    NULL``, and a blank string is neither: it stores as a narrowed row under
    ``uq_scoped_budgets_scope_with_key`` and binds to no request ever. That is the
    same permissive-direction failure a scope naming nothing has, so it is refused
    at the schema rather than normalized, since folding it into null would quietly
    cap *more* than the caller asked for.
    """
    budget = client.post(_BUDGETS, json=_budget_body(), headers=master_key_header).json()

    refused = client.post(
        _CEILINGS,
        json={
            "scope_type": "organization",
            "scope_id": budget["organization_id"],
            "provider_key_id": blank,
            "budget_id": budget["budget_id"],
        },
        headers=master_key_header,
    )
    assert refused.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT, refused.text


def test_an_omitted_provider_narrowing_still_caps_every_provider(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """The other half of the rule above: absent is the aggregate cap, and stays so."""
    budget = client.post(_BUDGETS, json=_budget_body(), headers=master_key_header).json()

    created = client.post(
        _CEILINGS,
        json={
            "scope_type": "organization",
            "scope_id": budget["organization_id"],
            "budget_id": budget["budget_id"],
        },
        headers=master_key_header,
    )
    assert created.status_code == status.HTTP_201_CREATED, created.text
    assert created.json()["provider_key_id"] is None


def test_deleting_a_budget_a_ceiling_names_is_refused(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """RESTRICT, reported as a 409 saying what to go and change."""
    budget = client.post(_BUDGETS, json=_budget_body(), headers=master_key_header).json()
    client.post(
        _CEILINGS,
        json={
            "scope_type": "organization",
            "scope_id": budget["organization_id"],
            "budget_id": budget["budget_id"],
        },
        headers=master_key_header,
    )

    refused = client.delete(f"{_BUDGETS}/{budget['budget_id']}", headers=master_key_header)
    assert refused.status_code == status.HTTP_409_CONFLICT, refused.text
    assert "1 spend ceiling" in refused.json()["detail"]

    # And the list reports the hold, so the page can say so before trying.
    listed = client.get(_BUDGETS, headers=master_key_header).json()
    assert listed["data"][0]["ceiling_count"] == 1


def test_the_deployment_budget_list_is_not_this_one(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """A budget defined here is the organization's, and one defined there is not.

    The two surfaces share the table, so this pins the filter rather than
    assuming it: ``/api/v1/budgets`` sees everything, and this list sees only rows
    carrying the caller's organization.
    """
    deployment = client.post(f"{API_ROOT}/budgets", json={"name": "Deployment wide"}, headers=master_key_header)
    assert deployment.status_code == status.HTTP_200_OK, deployment.text
    tenant = client.post(_BUDGETS, json=_budget_body(), headers=master_key_header).json()

    scoped = client.get(_BUDGETS, headers=master_key_header).json()
    assert [row["budget_id"] for row in scoped["data"]] == [tenant["budget_id"]]

    everything = client.get(f"{API_ROOT}/budgets", headers=master_key_header).json()
    assert {row["budget_id"] for row in everything} == {
        deployment.json()["budget_id"],
        tenant["budget_id"],
    }
    # And each row says which it is, so the operator's assignment control can
    # withhold the one `POST /api/v1/users` would refuse.
    owners = {row["budget_id"]: row["organization_id"] for row in everything}
    assert owners[deployment.json()["budget_id"]] is None
    assert owners[tenant["budget_id"]] == tenant["organization_id"]


def test_a_ceiling_may_not_name_a_deployment_budget(
    client: TestClient,
    master_key_header: dict[str, str],
) -> None:
    """404, and the same 404 an id naming nothing gets.

    This is the rule that keeps the surface honest: a deployment budget is not
    the organization's to enforce with, because editing its figure afterwards
    would move a cap the deployment set.
    """
    deployment = client.post(f"{API_ROOT}/budgets", json={"name": "Deployment wide"}, headers=master_key_header).json()
    tenant = client.post(_BUDGETS, json=_budget_body(), headers=master_key_header).json()

    refused = client.post(
        _CEILINGS,
        json={
            "scope_type": "organization",
            "scope_id": tenant["organization_id"],
            "budget_id": deployment["budget_id"],
        },
        headers=master_key_header,
    )
    assert refused.status_code == status.HTTP_404_NOT_FOUND, refused.text


# =============================================================================
# Who may reach what
#
# At the service layer, because the API can only act as the deployment's one
# operator identity, which is a superuser and an owner everywhere.
# =============================================================================


async def _seeded[Row](db: AsyncSession, row: Row) -> Row:
    # A step that fails rolls the session back, which expires every attached row, so the tests hold detached ones.
    await db.commit()
    db.expunge(row)
    return row


async def _organization(db: AsyncSession, *, slug: str) -> Organization:
    organization = await OrganizationRepository(db).create_organization(
        name=slug.title(), slug=slug, created_by_user_id=None
    )
    return await _seeded(db, organization)


async def _member(db: AsyncSession, organization: Organization, *, role: str, full_name: str) -> User:
    user = await UserRepository(db).create_local_identity(
        full_name=full_name,
        active_organization_id=organization.id,
        is_superuser=False,
    )
    await OrganizationMemberRepository(db).create_membership(
        organization_id=organization.id,
        user_id=user.id,
        role=role,
    )
    return await _seeded(db, user)


async def _workspace(db: AsyncSession, organization: Organization, *, name: str, owner: User) -> Workspace:
    workspace = await WorkspaceRepository(db).create_workspace(
        name=name,
        organization_id=organization.id,
        created_by_user_id=owner.id,
    )
    await WorkspaceMemberRepository(db).create(workspace_id=workspace.id, user_id=owner.id, role="owner")
    return await _seeded(db, workspace)


def _create(**overrides: Any) -> OrganizationBudgetCreate:
    fields: dict[str, Any] = {"name": "Monthly", "max_budget": 100.0, "reset_alignment": "calendar_month"}
    fields.update(overrides)
    return OrganizationBudgetCreate(**fields)


def _service(async_db: AsyncSession) -> BudgetService:
    uow = UnitOfWork(async_db)
    return BudgetService(
        uow,
        BudgetRepositories.on(uow),
        OrganizationService(async_db, membership_listener=None),
        get_api_key_service(uow),
        WorkspaceAccess(
            async_db,
            OrganizationService(async_db, membership_listener=None),
        ),
        users=get_user_access(uow),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["owner", "admin"])
async def test_a_management_role_may_define_a_budget(async_db: AsyncSession, role: str) -> None:
    organization = await _organization(async_db, slug=f"acme-write-{role}")
    identity = await _member(async_db, organization, role=role, full_name=f"{role} person")

    created = await _service(async_db).create_organization_budget(user=identity, request=_create())

    assert created.organization_id == organization.id
    assert created.max_budget == 100.0


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["member", "viewer"])
async def test_a_non_management_role_may_not_define_a_budget(async_db: AsyncSession, role: str) -> None:
    organization = await _organization(async_db, slug=f"acme-refuse-{role}")
    identity = await _member(async_db, organization, role=role, full_name=f"{role} person")

    with pytest.raises(NotAuthorizedError):
        await _service(async_db).create_organization_budget(user=identity, request=_create())


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["member", "viewer"])
async def test_a_non_management_role_may_not_even_read_them(async_db: AsyncSession, role: str) -> None:
    """Stricter than the pricing overrides, and deliberately.

    The roles matrix puts Spend & budgets at Hidden for a member, where Model
    pricing is a read they get: a rate is what *you* are billed at, and a cap is
    a statement about what colleagues may spend.
    """
    organization = await _organization(async_db, slug=f"acme-read-{role}")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    reader = await _member(async_db, organization, role=role, full_name=f"{role} reader")
    service = _service(async_db)
    await service.create_organization_budget(user=owner, request=_create())

    with pytest.raises(NotAuthorizedError):
        await service.list_organization_budgets(user=reader)

    with pytest.raises(NotAuthorizedError):
        await service.list_organization_ceilings(user=reader)


@pytest.mark.asyncio
async def test_an_admin_may_not_reach_another_organizations_budget(async_db: AsyncSession) -> None:
    """The core cross-tenant rule on the budget half.

    Not found rather than forbidden: another tenant's row must be
    indistinguishable from one that was never created, or the response is an
    existence oracle over their spend configuration.
    """
    theirs = await _organization(async_db, slug="globex-budget")
    their_owner = await _member(async_db, theirs, role="owner", full_name="Their owner")
    mine = await _organization(async_db, slug="acme-budget")
    my_admin = await _member(async_db, mine, role="admin", full_name="My admin")
    service = _service(async_db)
    their_budget = await service.create_organization_budget(user=their_owner, request=_create())

    with pytest.raises(OrganizationBudgetNotFoundError):
        await service.update_organization_budget(
            user=my_admin,
            budget_id=their_budget.budget_id,
            request=OrganizationBudgetUpdate(max_budget=1.0),
        )

    with pytest.raises(OrganizationBudgetNotFoundError):
        await service.delete_organization_budget(user=my_admin, budget_id=their_budget.budget_id)

    # And it is not in their list either, which is the read half of the same rule.
    assert (await service.list_organization_budgets(user=my_admin)).count == 0


@pytest.mark.asyncio
async def test_an_admin_may_not_cap_another_organizations_workspace(async_db: AsyncSession) -> None:
    """The core cross-tenant rule on the ceilings half.

    A scope id travels as a bare uuid with nothing in it saying whose it is, so
    an unresolved one is the whole of the risk here.
    """
    theirs = await _organization(async_db, slug="globex-scope")
    their_owner = await _member(async_db, theirs, role="owner", full_name="Their owner")
    their_workspace = await _workspace(async_db, theirs, name="Theirs", owner=their_owner)
    mine = await _organization(async_db, slug="acme-scope")
    my_admin = await _member(async_db, mine, role="admin", full_name="My admin")
    service = _service(async_db)
    my_budget = await service.create_organization_budget(user=my_admin, request=_create())

    with pytest.raises(OrganizationScopeNotFoundError):
        await service.create_organization_ceiling(
            user=my_admin,
            request=OrganizationScopedBudgetCreate(
                scope_type="workspace",
                scope_id=str(their_workspace.id),
                budget_id=my_budget.budget_id,
            ),
        )


@pytest.mark.asyncio
async def test_every_scope_kind_resolves_to_its_organization(async_db: AsyncSession) -> None:
    """All five, because each resolves through a different table.

    A scope kind whose resolution is wrong in the permissive direction is a
    cross-tenant hole, and one wrong in the strict direction is a cap an admin
    cannot set. Both are worth one assertion each.
    """
    organization = await _organization(async_db, slug="acme-scopes")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, name="Engineering", owner=owner)
    membership = (
        (await async_db.execute(select(OrganizationMember).where(col(OrganizationMember.user_id) == owner.id)))
        .scalars()
        .first()
    )
    assert membership is not None
    workspace_member = (
        (await async_db.execute(select(WorkspaceMember).where(col(WorkspaceMember.workspace_id) == workspace.id)))
        .scalars()
        .first()
    )
    assert workspace_member is not None
    key = APIKey(id="sk-scope-test", key_hash="hash-scope-test", workspace_id=workspace.id)
    async_db.add(key)
    await async_db.flush()

    service = _service(async_db)
    scopes = {
        "organization": str(organization.id),
        "workspace": str(workspace.id),
        "org_member": str(membership.id),
        "workspace_member": str(workspace_member.id),
        "api_token": key.id,
    }
    for scope_type, scope_id in scopes.items():
        budget = await service.create_organization_budget(user=owner, request=_create(name=f"For {scope_type}"))
        created = await service.create_organization_ceiling(
            user=owner,
            request=OrganizationScopedBudgetCreate(
                scope_type=scope_type,  # type: ignore[arg-type]
                scope_id=scope_id,
                budget_id=budget.budget_id,
            ),
        )
        assert created.scope_type == scope_type
        assert created.manageable is True

    assert (await service.list_organization_ceilings(user=owner)).count == len(scopes)


@pytest.mark.asyncio
async def test_giving_a_cadence_to_a_budget_that_had_none_retimes_its_ceilings(async_db: AsyncSession) -> None:
    """The case that is an enforcement bug rather than a cosmetic one.

    ``_roll_expired_periods`` only ever updates a row whose ``period_end`` is not
    null, so a ceiling left with a NULL window under a periodic budget never rolls
    at all: it accumulates spend forever while this API reports the new cadence.
    """
    organization = await _organization(async_db, slug="acme-cadence-none")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = _service(async_db)
    budget = await service.create_organization_budget(
        user=owner,
        request=_create(name="No reset", reset_alignment=None, max_budget=50.0),
    )
    ceiling = await service.create_organization_ceiling(
        user=owner,
        request=OrganizationScopedBudgetCreate(
            scope_type="organization",
            scope_id=str(organization.id),
            budget_id=budget.budget_id,
        ),
    )
    assert ceiling.period_start is None
    assert ceiling.period_end is None

    await service.update_organization_budget(
        user=owner,
        budget_id=budget.budget_id,
        request=OrganizationBudgetUpdate(reset_alignment="calendar_month"),
    )

    retimed = (await service.list_organization_ceilings(user=owner)).data[0]
    assert retimed.period_start is not None
    assert retimed.period_end is not None
    assert retimed.reset_alignment == "calendar_month"


@pytest.mark.asyncio
async def test_taking_a_cadence_away_clears_the_window(async_db: AsyncSession) -> None:
    """The other direction, which would otherwise roll once at a stale boundary.

    A ceiling keeping an old ``period_end`` under a budget that no longer resets
    would zero its spend the moment that boundary passed, for no reason anyone
    could point at.
    """
    organization = await _organization(async_db, slug="acme-cadence-drop")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = _service(async_db)
    budget = await service.create_organization_budget(user=owner, request=_create())
    await service.create_organization_ceiling(
        user=owner,
        request=OrganizationScopedBudgetCreate(
            scope_type="organization",
            scope_id=str(organization.id),
            budget_id=budget.budget_id,
        ),
    )

    await service.update_organization_budget(
        user=owner,
        budget_id=budget.budget_id,
        request=OrganizationBudgetUpdate(reset_alignment=None),
    )

    cleared = (await service.list_organization_ceilings(user=owner)).data[0]
    assert cleared.period_start is None
    assert cleared.period_end is None


@pytest.mark.asyncio
async def test_retiming_keeps_the_spend_already_recorded(async_db: AsyncSession) -> None:
    """A cadence change is not a reset.

    Same rule repointing a ceiling at a different budget already follows: the
    window moves, the counters do not, so the allowance is held to a different
    figure from here on rather than handed back.
    """
    organization = await _organization(async_db, slug="acme-cadence-spend")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = _service(async_db)
    budget = await service.create_organization_budget(user=owner, request=_create())
    created = await service.create_organization_ceiling(
        user=owner,
        request=OrganizationScopedBudgetCreate(
            scope_type="organization",
            scope_id=str(organization.id),
            budget_id=budget.budget_id,
        ),
    )
    stored = await async_db.get(ScopedBudget, created.id)
    assert stored is not None
    stored.current_spend = Decimal("7.5")
    stored.reserved_spend = Decimal("1.25")
    await async_db.flush()

    await service.update_organization_budget(
        user=owner,
        budget_id=budget.budget_id,
        request=OrganizationBudgetUpdate(reset_alignment="calendar_day"),
    )

    kept = (await service.list_organization_ceilings(user=owner)).data[0]
    assert kept.current_spend == 7.5
    # Untouched, so a hold taken before the change still releases against the
    # counter it was taken from.
    assert kept.reserved_spend == 1.25


@pytest.mark.asyncio
async def test_a_change_that_is_not_the_cadence_leaves_the_window_alone(async_db: AsyncSession) -> None:
    """Renaming or repricing must not restart a period.

    Retiming on every update would throw away the part of the period a ceiling
    had already spent, every time somebody fixed a typo in a budget's name.
    """
    organization = await _organization(async_db, slug="acme-cadence-stable")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = _service(async_db)
    budget = await service.create_organization_budget(user=owner, request=_create())
    created = await service.create_organization_ceiling(
        user=owner,
        request=OrganizationScopedBudgetCreate(
            scope_type="organization",
            scope_id=str(organization.id),
            budget_id=budget.budget_id,
        ),
    )

    await service.update_organization_budget(
        user=owner,
        budget_id=budget.budget_id,
        request=OrganizationBudgetUpdate(name="Renamed", max_budget=999.0),
    )

    unchanged = (await service.list_organization_ceilings(user=owner)).data[0]
    assert unchanged.period_start == created.period_start
    assert unchanged.period_end == created.period_end
    # The figure did move, which is the whole point of naming a budget.
    assert unchanged.max_budget == 999.0


@pytest.mark.asyncio
async def test_a_ceiling_on_a_deployment_budget_is_listed_but_not_manageable(async_db: AsyncSession) -> None:
    """The state the otari-ai cutover leaves behind, described honestly.

    It writes ceilings naming budgets it shares across tenants by shape, so they
    carry no owner. Omitting them would let the page read as uncapped while the
    organization was in fact capped; reporting them as manageable would offer an
    edit the surface refuses.
    """
    organization = await _organization(async_db, slug="acme-migrated")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    deployment_budget = Budget(name="Shaped by the cutover", max_budget=None, budget_duration_sec=86_400)
    async_db.add(deployment_budget)
    await async_db.flush()
    async_db.add(
        ScopedBudget(
            scope_type="organization",
            scope_id=str(organization.id),
            budget_id=deployment_budget.budget_id,
        )
    )
    await async_db.flush()
    service = _service(async_db)

    listed = await service.list_organization_ceilings(user=owner)

    assert listed.count == 1
    assert listed.data[0].manageable is False
    # Its real figures, so the page is not lying about what binds.
    assert listed.data[0].budget_duration_sec == 86_400


@pytest.mark.asyncio
async def test_such_a_ceiling_can_be_moved_onto_the_organizations_own_budget(async_db: AsyncSession) -> None:
    """The way out of that state, per ceiling, without touching the shared budget.

    Repointing never edits the budget the ceiling used to name: enforcement reads
    through a budget, so editing one would silently re-cap every other ceiling
    naming it, possibly in another tenant.
    """
    organization = await _organization(async_db, slug="acme-repoint")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    deployment_budget = Budget(name="Shared", max_budget=None, budget_duration_sec=86_400)
    async_db.add(deployment_budget)
    await async_db.flush()
    ceiling = ScopedBudget(
        scope_type="organization",
        scope_id=str(organization.id),
        budget_id=deployment_budget.budget_id,
    )
    async_db.add(ceiling)
    await async_db.flush()
    service = _service(async_db)
    mine = await service.create_organization_budget(user=owner, request=_create())

    moved = await service.update_organization_ceiling(
        user=owner,
        ceiling_id=ceiling.id,
        request=OrganizationScopedBudgetUpdate(budget_id=mine.budget_id),
    )

    assert moved.manageable is True
    assert moved.max_budget == 100.0
    # The budget it stopped naming is untouched, still holding what it held.
    still_there = await async_db.get(Budget, deployment_budget.budget_id)
    assert still_there is not None
    assert still_there.budget_duration_sec == 86_400


@pytest.mark.asyncio
async def test_an_admin_may_not_repoint_a_ceiling_at_a_foreign_budget(async_db: AsyncSession) -> None:
    """The same rule on the update path, which is the one an attacker would try.

    Creating a ceiling checks the budget; so must repointing one, or the check is
    a formality that one extra request walks around.
    """
    theirs = await _organization(async_db, slug="globex-repoint")
    their_owner = await _member(async_db, theirs, role="owner", full_name="Their owner")
    mine = await _organization(async_db, slug="acme-repoint-refuse")
    my_owner = await _member(async_db, mine, role="owner", full_name="My owner")
    service = _service(async_db)
    their_budget = await service.create_organization_budget(user=their_owner, request=_create())
    my_budget = await service.create_organization_budget(user=my_owner, request=_create())
    ceiling = await service.create_organization_ceiling(
        user=my_owner,
        request=OrganizationScopedBudgetCreate(
            scope_type="organization",
            scope_id=str(mine.id),
            budget_id=my_budget.budget_id,
        ),
    )

    with pytest.raises(OrganizationBudgetNotFoundError):
        await service.update_organization_ceiling(
            user=my_owner,
            ceiling_id=ceiling.id,
            request=OrganizationScopedBudgetUpdate(budget_id=their_budget.budget_id),
        )


@pytest.mark.asyncio
async def test_an_admin_may_not_delete_another_organizations_ceiling(async_db: AsyncSession) -> None:
    theirs = await _organization(async_db, slug="globex-ceiling")
    their_owner = await _member(async_db, theirs, role="owner", full_name="Their owner")
    mine = await _organization(async_db, slug="acme-ceiling")
    my_admin = await _member(async_db, mine, role="admin", full_name="My admin")
    service = _service(async_db)
    their_budget = await service.create_organization_budget(user=their_owner, request=_create())
    theirs_ceiling = await service.create_organization_ceiling(
        user=their_owner,
        request=OrganizationScopedBudgetCreate(
            scope_type="organization",
            scope_id=str(theirs.id),
            budget_id=their_budget.budget_id,
        ),
    )

    with pytest.raises(OrganizationScopedBudgetNotFoundError):
        await service.delete_organization_ceiling(user=my_admin, ceiling_id=theirs_ceiling.id)

    with pytest.raises(OrganizationScopedBudgetNotFoundError):
        await service.update_organization_ceiling(
            user=my_admin,
            ceiling_id=theirs_ceiling.id,
            request=OrganizationScopedBudgetUpdate(name="mine now"),
        )

    # And it is not in their list, which is what the page would show.
    assert (await service.list_organization_ceilings(user=my_admin)).count == 0


@pytest.mark.asyncio
async def test_a_delete_is_refused_while_a_workspace_default_names_the_budget(async_db: AsyncSession) -> None:
    """The other RESTRICT holder, counted separately so the message can say which."""
    organization = await _organization(async_db, slug="acme-default-hold")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, name="Engineering", owner=owner)
    service = _service(async_db)
    budget = await service.create_organization_budget(user=owner, request=_create())
    async_db.add(WorkspaceBudgetDefault(workspace_id=workspace.id, budget_id=budget.budget_id))
    await async_db.flush()

    with pytest.raises(OrganizationBudgetInUseError, match="workspace member default"):
        await service.delete_organization_budget(user=owner, budget_id=budget.budget_id)


@pytest.mark.asyncio
async def test_a_concurrent_duplicate_ceiling_is_a_conflict_not_a_crash(
    async_db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The race the pre-check cannot close, translated rather than escaping as a 500.

    The pre-check is a read, so two creates can both pass it and one commit then
    loses to the partial unique index. Simulated deterministically by inserting
    the colliding row after the pre-check would have run and before the commit,
    which is the same ordering a concurrent writer produces.
    """
    organization = await _organization(async_db, slug="acme-race")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = _service(async_db)
    budget = await service.create_organization_budget(user=owner, request=_create())
    request = OrganizationScopedBudgetCreate(
        scope_type="organization",
        scope_id=str(organization.id),
        budget_id=budget.budget_id,
    )

    original = service._organization._require_no_existing_ceiling

    async def insert_the_winner(candidate: OrganizationScopedBudgetCreate) -> None:
        await original(candidate)
        # The competing writer, landing between the check and this call's commit.
        async_db.add(
            ScopedBudget(
                scope_type=candidate.scope_type,
                scope_id=candidate.scope_id,
                budget_id=candidate.budget_id,
            )
        )
        await async_db.flush()

    # Through `monkeypatch` rather than a bare assignment, which mypy refuses on
    # a bound method and which would leave the patch in place if the assertion
    # below raised.
    monkeypatch.setattr(service._organization, "_require_no_existing_ceiling", insert_the_winner)

    with pytest.raises(OrganizationScopedBudgetAlreadyExistsError):
        await service.create_organization_ceiling(user=owner, request=request)


@pytest.mark.asyncio
async def test_an_explicit_null_clears_the_cap_as_the_schema_says(async_db: AsyncSession) -> None:
    """The behavior the update model's description used to deny.

    Each field is tri-state on `model_fields_set`, so an explicit null is a value:
    it clears the cap back to uncapped rather than being ignored. The description
    said clearing was a delete, which is published in the OpenAPI schema and would
    have sent a client to the wrong endpoint.
    """
    organization = await _organization(async_db, slug="acme-clear-cap")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = _service(async_db)
    budget = await service.create_organization_budget(user=owner, request=_create(max_budget=100.0))
    assert budget.max_budget == 100.0

    cleared = await service.update_organization_budget(
        user=owner,
        budget_id=budget.budget_id,
        request=OrganizationBudgetUpdate(max_budget=None),
    )

    assert cleared.max_budget is None
    # And an omitted field is still left alone, which is what makes it a patch.
    renamed = await service.update_organization_budget(
        user=owner,
        budget_id=budget.budget_id,
        request=OrganizationBudgetUpdate(name="Uncapped"),
    )
    assert renamed.max_budget is None
    assert renamed.name == "Uncapped"


@pytest.mark.asyncio
async def test_a_delete_is_refused_while_a_gateway_user_holds_the_budget(async_db: AsyncSession) -> None:
    """The hold the assignment sites no longer create, and still have to refuse.

    Since otari#881 neither `/api/v1/users` site will point a gateway user at a
    tenant's budget, so a row in this shape was assigned before that. Seeded
    directly for the same reason. `Budget.users` is a plain relationship, so an
    unchecked delete does not fail on it: the ORM nulls the column out, and an
    admin who cannot see that table removes the operator's assignment with it.
    """
    organization = await _organization(async_db, slug="acme-user-hold")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = _service(async_db)
    budget = await service.create_organization_budget(user=owner, request=_create())
    async_db.add(ApiUser(user_id="capped-user", budget_id=budget.budget_id))
    await async_db.flush()

    with pytest.raises(OrganizationBudgetHeldElsewhereError):
        await service.delete_organization_budget(user=owner, budget_id=budget.budget_id)


@pytest.mark.asyncio
async def test_a_delete_clears_the_budget_reset_history(async_db: AsyncSession) -> None:
    """A reset record outlives the assignment that produced it, and goes with the budget.

    A user can detach after a reset, leaving no live `users.budget_id` while the
    `budget_reset_logs` row remains. Refusing on it would strand the budget: the
    deployment route will not delete a tenant's budget, so no one could.
    """
    organization = await _organization(async_db, slug="acme-reset-hold")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = _service(async_db)
    budget = await service.create_organization_budget(user=owner, request=_create())
    async_db.add(ApiUser(user_id="detached-user", budget_id=None))
    await async_db.flush()
    async_db.add(
        BudgetResetLog(
            user_id="detached-user",
            budget_id=budget.budget_id,
            previous_spend=Decimal("1.5"),
            reset_at=datetime.now(UTC),
        )
    )
    await async_db.flush()

    await service.delete_organization_budget(user=owner, budget_id=budget.budget_id)

    remaining = await async_db.execute(select(BudgetResetLog).where(BudgetResetLog.budget_id == budget.budget_id))
    assert remaining.all() == []


@pytest.mark.asyncio
async def test_a_scope_id_that_is_not_a_uuid_is_not_found_rather_than_a_crash(async_db: AsyncSession) -> None:
    """A typo and another tenant's row have to be the same answer, including a malformed id."""
    organization = await _organization(async_db, slug="acme-malformed")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = _service(async_db)
    budget = await service.create_organization_budget(user=owner, request=_create())

    with pytest.raises(OrganizationScopeNotFoundError):
        await service.create_organization_ceiling(
            user=owner,
            request=OrganizationScopedBudgetCreate(
                scope_type="workspace",
                scope_id="not-a-uuid",
                budget_id=budget.budget_id,
            ),
        )


@pytest.mark.asyncio
async def test_a_second_ceiling_narrowed_to_a_provider_is_allowed(async_db: AsyncSession) -> None:
    """Two axes, so one scope may hold an aggregate cap and a per-provider one.

    A request must pass every row that applies to it, which is why the aggregate
    and the narrowed row are separate ceilings rather than a conflict.
    """
    organization = await _organization(async_db, slug="acme-two-axes")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = _service(async_db)
    budget = await service.create_organization_budget(user=owner, request=_create())
    await service.create_organization_ceiling(
        user=owner,
        request=OrganizationScopedBudgetCreate(
            scope_type="organization",
            scope_id=str(organization.id),
            budget_id=budget.budget_id,
        ),
    )

    narrowed = await service.create_organization_ceiling(
        user=owner,
        request=OrganizationScopedBudgetCreate(
            scope_type="organization",
            scope_id=str(organization.id),
            provider_key_id="openai-eu",
            budget_id=budget.budget_id,
        ),
    )

    assert narrowed.provider_key_id == "openai-eu"
    assert (await service.list_organization_ceilings(user=owner)).count == 2

    with pytest.raises(OrganizationScopedBudgetAlreadyExistsError):
        await service.create_organization_ceiling(
            user=owner,
            request=OrganizationScopedBudgetCreate(
                scope_type="organization",
                scope_id=str(organization.id),
                provider_key_id="openai-eu",
                budget_id=budget.budget_id,
            ),
        )


@pytest.mark.asyncio
async def test_an_unknown_scope_type_reaching_the_service_is_a_validation_error(async_db: AsyncSession) -> None:
    """Unreachable through the routes, where the ``Literal`` refuses it first.

    Asserted because the service is importable on its own and a caller inside
    this process is not held to the request schema.
    """
    organization = await _organization(async_db, slug="acme-bad-scope")
    service = _service(async_db)

    with pytest.raises(TenancyValidationError):
        await service._organization._require_scope_in_organization(
            organization=organization,
            scope_type="galaxy",
            scope_id=str(organization.id),
        )


# =============================================================================
# The ceilings on the caller themselves
# =============================================================================


async def _join_workspace(db: AsyncSession, workspace: Workspace, user: User) -> uuid.UUID:
    membership = await WorkspaceMemberRepository(db).create(workspace_id=workspace.id, user_id=user.id, role="member")
    await db.commit()
    return membership.id


async def _organization_member_id(db: AsyncSession, organization: Organization, user: User) -> uuid.UUID:
    membership = await OrganizationMemberRepository(db).get_by_organization_and_user(organization.id, user.id)
    assert membership is not None
    return membership.id


async def _cap(service: BudgetService, owner: User, scope_type: str, scope_id: object) -> str:
    budget = await service.create_organization_budget(user=owner, request=_create(name=f"On {scope_type}"))
    ceiling = await service.create_organization_ceiling(
        user=owner,
        request=OrganizationScopedBudgetCreate(
            scope_type=scope_type,  # type: ignore[arg-type]
            scope_id=str(scope_id),
            budget_id=budget.budget_id,
        ),
    )
    return ceiling.id


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["member", "viewer"])
async def test_a_caller_reads_the_ceilings_on_themselves_and_nobody_elses(async_db: AsyncSession, role: str) -> None:
    """Their two person scopes, and none of the ceilings whose counters are someone else's spend too."""
    organization = await _organization(async_db, slug=f"acme-own-{role}")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    reader = await _member(async_db, organization, role=role, full_name="Reader")
    teammate = await _member(async_db, organization, role="member", full_name="Teammate")
    workspace = await _workspace(async_db, organization, name="Engineering", owner=owner)
    reader_in_workspace = await _join_workspace(async_db, workspace, reader)
    teammate_in_workspace = await _join_workspace(async_db, workspace, teammate)
    key = APIKey(id=f"sk-own-{role}", key_hash=f"hash-own-{role}", workspace_id=workspace.id)
    async_db.add(key)
    await async_db.commit()
    service = _service(async_db)

    mine = {
        await _cap(service, owner, "org_member", await _organization_member_id(async_db, organization, reader)),
        await _cap(service, owner, "workspace_member", reader_in_workspace),
    }
    await _cap(service, owner, "org_member", await _organization_member_id(async_db, organization, teammate))
    await _cap(service, owner, "workspace_member", teammate_in_workspace)
    await _cap(service, owner, "workspace", workspace.id)
    await _cap(service, owner, "organization", organization.id)
    await _cap(service, owner, "api_token", key.id)

    own = await service.list_own_ceilings(user=reader)

    assert {row.id for row in own.data} == mine
    assert own.count == len(mine)
    assert all(row.max_budget == 100.0 for row in own.data)
    # The ceiling's label and whether it is manageable are for whoever manages it.
    assert "name" not in own.data[0].model_dump()
    assert "manageable" not in own.data[0].model_dump()


@pytest.mark.asyncio
async def test_a_caller_with_no_limit_on_them_reads_none(async_db: AsyncSession) -> None:
    organization = await _organization(async_db, slug="acme-own-none")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    reader = await _member(async_db, organization, role="member", full_name="Reader")
    workspace = await _workspace(async_db, organization, name="Engineering", owner=owner)
    await _join_workspace(async_db, workspace, reader)
    service = _service(async_db)
    await _cap(service, owner, "workspace", workspace.id)

    own = await service.list_own_ceilings(user=reader)

    assert own.count == 0
    assert own.data == []


@pytest.mark.asyncio
async def test_a_caller_in_two_organizations_reads_only_the_active_ones(async_db: AsyncSession) -> None:
    """The organization comes from the caller's identity, so the other one's ceiling on them is not listed."""
    active = await _organization(async_db, slug="acme-own-active")
    other = await _organization(async_db, slug="globex-own-other")
    active_owner = await _member(async_db, active, role="owner", full_name="Active owner")
    other_owner = await _member(async_db, other, role="owner", full_name="Other owner")
    reader = await _member(async_db, active, role="member", full_name="Reader")
    await OrganizationMemberRepository(async_db).create_membership(
        organization_id=other.id, user_id=reader.id, role="member"
    )
    await async_db.commit()
    other_workspace = await _workspace(async_db, other, name="Theirs", owner=other_owner)
    reader_in_other = await _join_workspace(async_db, other_workspace, reader)
    service = _service(async_db)

    in_active = await _cap(service, active_owner, "org_member", await _organization_member_id(async_db, active, reader))
    await _cap(service, other_owner, "org_member", await _organization_member_id(async_db, other, reader))
    await _cap(service, other_owner, "workspace_member", reader_in_other)

    own = await service.list_own_ceilings(user=reader)

    assert [row.id for row in own.data] == [in_active]


@pytest.mark.asyncio
async def test_a_suspended_caller_reads_nothing(async_db: AsyncSession) -> None:
    organization = await _organization(async_db, slug="acme-own-suspended")
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    reader = await _member(async_db, organization, role="member", full_name="Reader")
    service = _service(async_db)
    await _cap(service, owner, "org_member", await _organization_member_id(async_db, organization, reader))
    membership = await OrganizationMemberRepository(async_db).get_by_organization_and_user(organization.id, reader.id)
    assert membership is not None
    membership.status = "suspended"
    await async_db.commit()

    with pytest.raises(NotAuthorizedError):
        await service.list_own_ceilings(user=reader)


def test_a_member_reads_their_own_ceilings_over_http(
    client: TestClient,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    """The route answers a member's session, while the organization's whole list still refuses it."""
    session = db_session_factory()
    try:
        organization_id = session.query(Organization).filter(col(Organization.slug) == "default").one().id
        user = User(email="own-limit@example.com", full_name="Ada", active_organization_id=organization_id)
        session.add(user)
        session.commit()
        session.refresh(user)
        membership = OrganizationMember(
            organization_id=organization_id, user_id=user.id, role="member", status="active"
        )
        session.add(membership)
        token = "otari-sess-own-limit"
        session.add(
            DashboardSession(
                token_hash=hash_session_token(token),
                user_id=user.id,
                created_at=datetime.now(UTC),
                expires_at=datetime.now(UTC) + timedelta(hours=12),
            )
        )
        session.commit()
        membership_id = str(membership.id)
    finally:
        session.close()
    budget = client.post(_BUDGETS, json=_budget_body(), headers=master_key_header).json()
    created = client.post(
        _CEILINGS,
        json={"scope_type": "org_member", "scope_id": membership_id, "budget_id": budget["budget_id"]},
        headers=master_key_header,
    )
    assert created.status_code == status.HTTP_201_CREATED, created.text

    client.cookies.set(SESSION_COOKIE_NAME, token)
    try:
        own = client.get(f"{_CEILINGS}/mine")
        everyone = client.get(_CEILINGS)
    finally:
        client.cookies.clear()

    assert own.status_code == status.HTTP_200_OK, own.text
    assert [row["id"] for row in own.json()["data"]] == [created.json()["id"]]
    assert everyone.status_code == status.HTTP_403_FORBIDDEN
    assert client.get(f"{_CEILINGS}/mine").status_code == status.HTTP_401_UNAUTHORIZED
