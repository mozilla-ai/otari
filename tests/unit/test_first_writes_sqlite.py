"""Check-then-write steps that SQLite's ``FOR UPDATE`` cannot serialize."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal

import pytest
import pytest_asyncio
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.core.config import GatewayConfig
from gateway.core.database import create_session, dispose_db, init_db, reset_db
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.guardrails_exceptions import (
    OrganizationGuardrailDefinitionLimitReachedError,
    OrganizationGuardrailLimitReachedError,
)
from gateway.models.guardrails import OrganizationGuardrail, OrganizationGuardrailDefinition
from gateway.models.tenancy import User, WorkspaceMember
from gateway.repositories.tenancy import (
    OrganizationGuardrailDefinitionRepository,
    OrganizationMemberRepository,
    OrganizationRepository,
    UserRepository,
)
from gateway.services.secret_box import generate_secret_key
from gateway.services.tenancy import organization_guardrail_definition_service as definition_service
from gateway.services.tenancy import organization_guardrail_runner as guardrail_runner
from gateway.services.tenancy import provisioning_service
from gateway.services.tenancy.organization_guardrail_definition_service import (
    MAX_DEFINITIONS_PER_ORGANIZATION,
    OrganizationGuardrailDefinitionCreate,
    OrganizationGuardrailDefinitionService,
)
from gateway.services.tenancy.organization_guardrail_service import (
    MAX_GUARDRAILS_PER_ORGANIZATION,
    OrganizationGuardrailCreate,
    OrganizationGuardrailService,
)
from gateway.services.tenancy.organization_service import OrganizationService

pytestmark = pytest.mark.asyncio

_RACERS = 3


class _QuietListener:
    async def member_joined(self, member: WorkspaceMember) -> None:
        return None


@pytest_asyncio.fixture
async def sqlite_database(tmp_path: Path) -> AsyncIterator[None]:
    reset_db()
    init_db(GatewayConfig(database_url=f"sqlite+aiosqlite:///{tmp_path / 'writes.db'}", auto_migrate=True))
    yield
    await dispose_db()


async def test_concurrent_first_boots_provision_one_operator(
    sqlite_database: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    none_marked = asyncio.Barrier(_RACERS)
    real = provisioning_service._refuse_to_shadow_existing_tenancy

    async def check_once_all_found_no_marker(db: AsyncSession) -> None:
        await real(db)
        await none_marked.wait()

    monkeypatch.setattr(provisioning_service, "_refuse_to_shadow_existing_tenancy", check_once_all_found_no_marker)

    async def attempt() -> object:
        async with create_session() as db:
            operator = await provisioning_service.ensure_bootstrap_identity(
                db,
                uow=UnitOfWork(db),
                membership_listener=_QuietListener(),  # type: ignore[arg-type]
            )
            return operator.id

    outcomes = await asyncio.gather(*(attempt() for _ in range(_RACERS)))

    assert len(set(outcomes)) == 1
    async with create_session() as db:
        operators = (
            await db.execute(select(func.count()).select_from(User).where(col(User.is_superuser)))
        ).scalar_one()
    assert operators == 1


async def test_concurrent_guardrail_mandates_stop_at_the_organizations_limit(
    sqlite_database: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with create_session() as db:
        organization = await OrganizationRepository(db).create_organization(
            name="Acme", slug="acme", created_by_user_id=None
        )
        owner = await UserRepository(db).create_local_identity(
            full_name="Owner", active_organization_id=organization.id
        )
        await OrganizationMemberRepository(db).create_membership(
            organization_id=organization.id, user_id=owner.id, role="owner"
        )
        for index in range(MAX_GUARDRAILS_PER_ORGANIZATION - 1):
            db.add(OrganizationGuardrail(organization_id=organization.id, profile=f"held-{index}", on=["input"]))
        await db.commit()
        owner_id = owner.id
    all_validated = asyncio.Barrier(_RACERS)
    real = OrganizationGuardrailService._require_workspaces_in_organization

    async def insert_after_all_validated(self: OrganizationGuardrailService, *args: object) -> object:
        await all_validated.wait()
        return await real(self, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(OrganizationGuardrailService, "_require_workspaces_in_organization", insert_after_all_validated)

    async def attempt(index: int) -> object:
        async with create_session() as db:
            user = await UserRepository(db).get(owner_id)
            assert user is not None
            request = OrganizationGuardrailCreate(profile=f"racer-{index}")
            return await OrganizationGuardrailService(db).create_guardrail(user=user, request=request)

    outcomes = await asyncio.gather(*(attempt(index) for index in range(_RACERS)), return_exceptions=True)

    refused = [outcome for outcome in outcomes if isinstance(outcome, OrganizationGuardrailLimitReachedError)]
    assert len(refused) == _RACERS - 1, outcomes
    async with create_session() as db:
        held = (await db.execute(select(func.count()).select_from(OrganizationGuardrail))).scalar_one()
    assert held == MAX_GUARDRAILS_PER_ORGANIZATION


def _definition_service(db: AsyncSession) -> OrganizationGuardrailDefinitionService:
    """With no build after the write, so no vendor client is constructed."""

    async def rebuild(*_args: object) -> Literal["pending"]:
        return "pending"

    uow = UnitOfWork(db)
    return OrganizationGuardrailDefinitionService(
        definitions=OrganizationGuardrailDefinitionRepository(uow),
        organizations=OrganizationService(db, membership_listener=None),
        uow=uow,
        build_state=guardrail_runner.build_state,
        build_refusal=guardrail_runner.build_refusal,
        rebuild=rebuild,
        handle=guardrail_runner.handle,
    )


def _create_definitions_together(monkeypatch: pytest.MonkeyPatch, racers: int) -> None:
    """Hold each create until every racer has passed the checks that precede the count."""
    all_validated = asyncio.Barrier(racers)
    real = definition_service._validate_argument_urls

    async def count_after_all_validated(arguments: dict[str, Any]) -> None:
        await real(arguments)
        await all_validated.wait()

    monkeypatch.setattr(definition_service, "_validate_argument_urls", count_after_all_validated)
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())


def _held_definitions(organization_id: uuid.UUID) -> list[OrganizationGuardrailDefinition]:
    return [
        OrganizationGuardrailDefinition(
            organization_id=organization_id, name=f"held-{index}", guardrail_name="lakera_guard", create_kwargs={}
        )
        for index in range(MAX_DEFINITIONS_PER_ORGANIZATION - 1)
    ]


def _definition_request(index: int) -> OrganizationGuardrailDefinitionCreate:
    return OrganizationGuardrailDefinitionCreate(
        name=f"racer-{index}", guardrail_name="lakera_guard", create_kwargs={"api_key": "lakera-key"}
    )


async def test_concurrent_guardrail_definitions_stop_at_the_organizations_limit(
    sqlite_database: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with create_session() as db:
        organization = await OrganizationRepository(db).create_organization(
            name="Acme", slug="acme", created_by_user_id=None
        )
        owner = await UserRepository(db).create_local_identity(
            full_name="Owner", active_organization_id=organization.id
        )
        await OrganizationMemberRepository(db).create_membership(
            organization_id=organization.id, user_id=owner.id, role="owner"
        )
        db.add_all(_held_definitions(organization.id))
        await db.commit()
        owner_id = owner.id
    _create_definitions_together(monkeypatch, _RACERS)

    async def attempt(index: int) -> object:
        async with create_session() as db:
            user = await UserRepository(db).get(owner_id)
            assert user is not None
            return await _definition_service(db).create_definition(user=user, request=_definition_request(index))

    outcomes = await asyncio.gather(*(attempt(index) for index in range(_RACERS)), return_exceptions=True)

    refused = [o for o in outcomes if isinstance(o, OrganizationGuardrailDefinitionLimitReachedError)]
    assert len(refused) == _RACERS - 1, outcomes
    async with create_session() as db:
        held = (await db.execute(select(func.count()).select_from(OrganizationGuardrailDefinition))).scalar_one()
    assert held == MAX_DEFINITIONS_PER_ORGANIZATION
