"""The offerings a workspace reserves for routing policies, stored and read back as admission reads them.

At the service layer, on a real database, because the rules that matter are
about identity over time: a grant follows a policy's id through a rename, dies
with the policy, and is never inherited by a new policy under the old name, a
user-scoped shadow, or another workspace.
"""

import uuid
from typing import Any

import pytest
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps.routing import get_policy_model_access_service
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.routing_exceptions import (
    DuplicateModelAccessChangeError,
    NotPolicyCandidateError,
    UnreadablePolicyError,
    WorkspacePolicyNotFoundError,
)
from gateway.models.routing import PolicyModelAccessGrant, PolicyModelAccessRule, PolicySpec, RoutingPolicy
from gateway.models.users import User as ApiUser
from gateway.repositories.tenancy import OrganizationRepository, WorkspaceRepository
from gateway.services.providers import HostedRegionIndex
from gateway.services.routing import PolicyModelAccessChange, PolicyModelAccessService

pytestmark = pytest.mark.asyncio

_RESERVED = "openai:gpt-4o-mini"
_FALLBACK = "openai:gpt-4o"
_OTHER = "anthropic:claude-3-5-haiku-latest"
_BUILD_SPEC: dict[str, Any] = {"select": [{"default": _RESERVED}], "on_failure": [_FALLBACK]}


async def _workspaces(db: AsyncSession) -> tuple[uuid.UUID, uuid.UUID]:
    organization = await OrganizationRepository(db).create_organization(
        name="Acme", slug=f"acme-{uuid.uuid4().hex[:8]}", created_by_user_id=None
    )
    workspaces = WorkspaceRepository(db)
    engineering = await workspaces.create_workspace(
        name="Engineering", organization_id=organization.id, created_by_user_id=None
    )
    research = await workspaces.create_workspace(
        name="Research", organization_id=organization.id, created_by_user_id=None
    )
    await db.commit()
    return engineering.id, research.id


async def _policy(
    db: AsyncSession, workspace_id: uuid.UUID, name: str, spec: dict[str, Any] = _BUILD_SPEC, user_id: str | None = None
) -> RoutingPolicy:
    policy = RoutingPolicy(name=name, spec=spec, workspace_id=workspace_id, user_id=user_id)
    db.add(policy)
    await db.commit()
    return policy


def _service(db: AsyncSession, config: GatewayConfig) -> PolicyModelAccessService:
    return get_policy_model_access_service(UnitOfWork(db), config)


def _reserve(*selectors: str) -> list[PolicyModelAccessChange]:
    return [PolicyModelAccessChange(selector=selector, access="policy_only") for selector in selectors]


async def test_management_shows_the_hosted_parent_reservation(
    async_db: AsyncSession, test_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    engineering, _ = await _workspaces(async_db)
    region = "openai@eu"
    target = f"{region}:gpt-4o-mini"
    config = test_config.model_copy(
        update={"providers": {**test_config.providers, region: {"provider_type": "openai"}}}
    )
    monkeypatch.setattr(HostedRegionIndex, "parent_of", staticmethod({region: "openai"}.get))
    await _policy(async_db, engineering, "build")
    await _policy(async_db, engineering, "regional", {"select": [{"default": target}]})
    service = _service(async_db, config)
    await service.set_policy_model_access(engineering, "build", _reserve(_RESERVED), actor="operator")

    (entry,) = await service.get_policy_model_access(engineering, "regional")
    assert entry.access == "policy_only"
    assert entry.canonical_selector == target
    assert entry.inherited_from == _RESERVED


async def test_a_workspace_with_no_rule_admits_everything(async_db: AsyncSession, test_config: GatewayConfig) -> None:
    engineering, _ = await _workspaces(async_db)

    access = await _service(async_db, test_config).load(engineering)

    assert not access.has_rules
    assert access.allows(_RESERVED)
    assert not access.is_restricted(_RESERVED)


async def test_a_reserved_offering_admits_only_its_granted_policy(
    async_db: AsyncSession, test_config: GatewayConfig
) -> None:
    engineering, _ = await _workspaces(async_db)
    await _policy(async_db, engineering, "build")
    await _policy(async_db, engineering, "other", {"select": [{"default": _RESERVED}]})
    service = _service(async_db, test_config)

    entries = await service.set_policy_model_access(engineering, "build", _reserve(_RESERVED), actor="test")

    assert [(entry.selector, entry.access, entry.allowed_policies) for entry in entries] == [
        (_RESERVED, "policy_only", ("build",)),
        (_FALLBACK, "direct", ()),
    ]
    access = await service.load(engineering)
    spec = PolicySpec.model_validate(_BUILD_SPEC)
    assert access.allows(_RESERVED, policy_name="build", policy_spec=spec)
    # A direct call, a call through another policy, a spec this build was not
    # granted under, and a user-scoped shadow of the name are all refused.
    assert not access.allows(_RESERVED)
    assert not access.allows(_RESERVED, policy_name="other", policy_spec=PolicySpec.model_validate(_BUILD_SPEC))
    assert not access.allows(_RESERVED, policy_name="build", policy_spec=None)
    assert not access.allows(
        _RESERVED, policy_name="build", policy_spec=PolicySpec.model_validate({"select": [{"default": _RESERVED}]})
    )
    assert not access.allows(_RESERVED, policy_name="build", policy_spec=spec, user_scoped=True)
    # The offering the policy did not reserve stays directly callable.
    assert access.allows(_FALLBACK)
    assert access.allowed_policy_names(_RESERVED) == ("build",)


async def test_a_reservation_is_one_workspaces_alone(async_db: AsyncSession, test_config: GatewayConfig) -> None:
    engineering, research = await _workspaces(async_db)
    await _policy(async_db, engineering, "build")
    research_build = await _policy(async_db, research, "build")
    service = _service(async_db, test_config)

    await service.set_policy_model_access(engineering, "build", _reserve(_RESERVED), actor="test")

    research_access = await service.load(research)
    assert research_access.allows(_RESERVED)
    # A grant row naming another workspace's policy joins nothing.
    rule = (
        await async_db.execute(select(PolicyModelAccessRule).where(PolicyModelAccessRule.workspace_id == engineering))
    ).scalar_one()
    async_db.add(PolicyModelAccessGrant(rule_id=rule.id, policy_id=research_build.id))
    await async_db.execute(delete(PolicyModelAccessGrant).where(PolicyModelAccessGrant.policy_id != research_build.id))
    await async_db.commit()
    engineering_access = await service.load(engineering)
    assert engineering_access.is_restricted(_RESERVED)
    assert not engineering_access.allows(
        _RESERVED, policy_name="build", policy_spec=PolicySpec.model_validate(_BUILD_SPEC)
    )


async def test_a_rename_keeps_the_grant(async_db: AsyncSession, test_config: GatewayConfig) -> None:
    engineering, _ = await _workspaces(async_db)
    policy = await _policy(async_db, engineering, "build")
    service = _service(async_db, test_config)
    await service.set_policy_model_access(engineering, "build", _reserve(_RESERVED), actor="test")

    policy.name = "build-v2"
    await async_db.commit()

    access = await service.load(engineering)
    spec = PolicySpec.model_validate(_BUILD_SPEC)
    assert access.allows(_RESERVED, policy_name="build-v2", policy_spec=spec)
    assert not access.allows(_RESERVED, policy_name="build", policy_spec=spec)


async def test_deleting_the_policy_leaves_the_offering_reachable_by_nothing(
    async_db: AsyncSession, test_config: GatewayConfig
) -> None:
    engineering, _ = await _workspaces(async_db)
    policy = await _policy(async_db, engineering, "build")
    service = _service(async_db, test_config)
    await service.set_policy_model_access(engineering, "build", _reserve(_RESERVED), actor="test")

    await async_db.delete(policy)
    await async_db.commit()
    access = await service.load(engineering)
    assert access.is_restricted(_RESERVED)
    assert not access.allows(_RESERVED)
    assert access.allowed_policy_names(_RESERVED) == ()

    # A new policy under the old name and spec is a new identity, so it inherits nothing.
    await _policy(async_db, engineering, "build")
    access = await service.load(engineering)
    assert not access.allows(_RESERVED, policy_name="build", policy_spec=PolicySpec.model_validate(_BUILD_SPEC))
    entries = await service.get_policy_model_access(engineering, "build")
    assert entries[0].access == "policy_only"
    assert entries[0].allowed_policies == ()


async def test_a_user_scoped_policy_is_never_the_granted_one(
    async_db: AsyncSession, test_config: GatewayConfig
) -> None:
    engineering, _ = await _workspaces(async_db)
    async_db.add(ApiUser(user_id="shadow-user"))
    await async_db.commit()
    await _policy(async_db, engineering, "shadow", user_id="shadow-user")
    service = _service(async_db, test_config)

    # Only a workspace-wide row answers to the name on this surface.
    with pytest.raises(WorkspacePolicyNotFoundError):
        await service.set_policy_model_access(engineering, "shadow", _reserve(_RESERVED), actor="test")

    # A user's shadow of a granted name, even with the same spec, is refused at admission.
    await _policy(async_db, engineering, "build")
    await _policy(async_db, engineering, "build", user_id="shadow-user")
    await service.set_policy_model_access(engineering, "build", _reserve(_RESERVED), actor="test")
    access = await service.load(engineering)
    spec = PolicySpec.model_validate(_BUILD_SPEC)
    assert not access.allows(_RESERVED, policy_name="build", policy_spec=spec, user_scoped=True)
    assert access.allows(_RESERVED, policy_name="build", policy_spec=spec)


async def test_a_second_policy_joins_the_grant_and_direct_releases_every_grant(
    async_db: AsyncSession, test_config: GatewayConfig
) -> None:
    engineering, _ = await _workspaces(async_db)
    await _policy(async_db, engineering, "build")
    await _policy(async_db, engineering, "review", {"select": [{"default": _RESERVED}]})
    service = _service(async_db, test_config)

    await service.set_policy_model_access(engineering, "build", _reserve(_RESERVED), actor="test")
    entries = await service.set_policy_model_access(engineering, "review", _reserve(_RESERVED), actor="test")
    assert entries[0].allowed_policies == ("build", "review")
    # Writing the same access twice changes nothing.
    await service.set_policy_model_access(engineering, "review", _reserve(_RESERVED), actor="test")

    entries = await service.set_policy_model_access(
        engineering, "review", [PolicyModelAccessChange(selector=_RESERVED, access="direct")], actor="test"
    )

    assert entries[0].access == "direct"
    access = await service.load(engineering)
    assert access.allows(_RESERVED)
    assert (await async_db.execute(select(PolicyModelAccessGrant))).first() is None


async def test_a_write_is_refused_whole_when_one_change_is_wrong(
    async_db: AsyncSession, test_config: GatewayConfig
) -> None:
    engineering, _ = await _workspaces(async_db)
    await _policy(async_db, engineering, "build")
    service = _service(async_db, test_config)

    with pytest.raises(NotPolicyCandidateError):
        await service.set_policy_model_access(engineering, "build", _reserve(_RESERVED, _OTHER), actor="test")
    with pytest.raises(DuplicateModelAccessChangeError):
        await service.set_policy_model_access(engineering, "build", _reserve(_RESERVED, _RESERVED), actor="test")
    with pytest.raises(WorkspacePolicyNotFoundError):
        await service.set_policy_model_access(engineering, "missing", _reserve(_RESERVED), actor="test")

    assert not (await service.load(engineering)).has_rules


async def test_a_candidate_may_be_named_as_the_policy_spells_it(
    async_db: AsyncSession, test_config: GatewayConfig
) -> None:
    engineering, _ = await _workspaces(async_db)
    await _policy(async_db, engineering, "build", {"select": [{"default": "openai/gpt-4o-mini"}]})
    service = _service(async_db, test_config)

    entries = await service.set_policy_model_access(engineering, "build", _reserve("openai/gpt-4o-mini"), actor="test")

    # Listed as the policy spells it, stored as the offering it resolves to.
    assert entries[0].selector == "openai/gpt-4o-mini"
    assert entries[0].access == "policy_only"
    access = await service.load(engineering)
    assert not access.allows("openai/gpt-4o-mini")
    assert not access.allows(_RESERVED)
    assert access.allows(
        _RESERVED,
        policy_name="build",
        policy_spec=PolicySpec.model_validate({"select": [{"default": "openai/gpt-4o-mini"}]}),
    )


async def test_an_unreadable_policy_is_refused_and_grants_nothing(
    async_db: AsyncSession, test_config: GatewayConfig
) -> None:
    engineering, _ = await _workspaces(async_db)
    policy = await _policy(async_db, engineering, "build")
    service = _service(async_db, test_config)
    await service.set_policy_model_access(engineering, "build", _reserve(_RESERVED), actor="test")

    policy.spec = {"select": [{"default": _RESERVED}], "unknown": True}
    await async_db.commit()

    with pytest.raises(UnreadablePolicyError):
        await service.get_policy_model_access(engineering, "build")
    access = await service.load(engineering)
    assert access.is_restricted(_RESERVED)
    assert access.allowed_policy_names(_RESERVED) == ()


async def test_a_reservation_the_policy_no_longer_declares_can_still_be_released(
    async_db: AsyncSession, test_config: GatewayConfig
) -> None:
    engineering, _ = await _workspaces(async_db)
    policy = await _policy(async_db, engineering, "build")
    service = _service(async_db, test_config)
    await service.set_policy_model_access(engineering, "build", _reserve(_RESERVED), actor="test")
    policy.spec = {"select": [{"default": _FALLBACK}]}
    await async_db.commit()

    entries = await service.get_policy_model_access(engineering, "build")

    # The stale grant reaches nothing, so the offering is reserved for no policy, and it is listed to be released.
    assert [(entry.selector, entry.access, entry.allowed_policies) for entry in entries] == [
        (_FALLBACK, "direct", ()),
        (_RESERVED, "policy_only", ()),
    ]
    with pytest.raises(NotPolicyCandidateError):
        await service.set_policy_model_access(engineering, "build", _reserve(_RESERVED), actor="test")
    released = await service.set_policy_model_access(
        engineering, "build", [PolicyModelAccessChange(selector=_RESERVED, access="direct")], actor="test"
    )
    assert [entry.selector for entry in released] == [_FALLBACK]
    assert (await service.load(engineering)).allows(_RESERVED)


async def test_reserving_a_candidate_another_policy_holds_keeps_it_closed_to_direct_calls(
    async_db: AsyncSession, test_config: GatewayConfig
) -> None:
    engineering, _ = await _workspaces(async_db)
    await _policy(async_db, engineering, "build")
    await _policy(async_db, engineering, "review", {"select": [{"default": _RESERVED}]})
    service = _service(async_db, test_config)
    await service.set_policy_model_access(engineering, "build", _reserve(_RESERVED), actor="test")

    # Omitted rows are left alone: the fallback is not touched by a write naming only the reserved model.
    entries = await service.set_policy_model_access(engineering, "review", _reserve(_RESERVED), actor="test")

    assert entries[0].allowed_policies == ("build", "review")
    access = await service.load(engineering)
    assert not access.allows(_RESERVED)
    assert access.allows(_FALLBACK)
