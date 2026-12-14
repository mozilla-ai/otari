"""What a workspace's model restrictions leave of the catalog a caller is shown.

The rule is dispatch's: an offering is reached directly or through a stored,
workspace-wide policy that holds a grant for it. These tests judge entries with a
stand-in for the stored restrictions, so what is under test is which entries the
catalog advertises and not how the restrictions are stored.
"""

import uuid
from typing import Any

import pytest

from gateway.core.config import GatewayConfig
from gateway.models.routing import PolicySpec
from gateway.services import merged_catalog_service
from gateway.services.merged_catalog_service import CatalogModelAccess, ModelObject, _without_unreachable

_WORKSPACE = uuid.uuid4()
_LUNA = "openai:gpt-6-luna"
_QWEN = "anthropic:qwen4-35b"
_OPEN = "openai:gpt-4o-mini"


class _Grants:
    """Restricted selectors, and the policy names a grant admits to each."""

    def __init__(self, grants: dict[str, set[str]]) -> None:
        self.grants = grants
        self.asked: list[tuple[str, str | None, PolicySpec | None]] = []

    def allows(self, selector: str, *, policy_name: str | None = None, policy_spec: PolicySpec | None = None) -> bool:
        self.asked.append((selector, policy_name, policy_spec))
        if selector not in self.grants:
            return True
        return policy_name is not None and policy_spec is not None and policy_name in self.grants[selector]


def _config() -> GatewayConfig:
    return GatewayConfig(
        database_url="sqlite:///unused.db",
        master_key="test-master-key",
        providers={
            "openai": {"api_key": "sk-test"},
            "openai-eu": {"api_key": "sk-test", "provider_type": "openai"},
            "anthropic": {"api_key": "sk-test"},
        },
    )


def _spec(default: str, *on_failure: str) -> PolicySpec:
    return PolicySpec.model_validate({"select": [{"default": default}], "on_failure": list(on_failure)})


def _entries(*ids: str) -> dict[str, ModelObject]:
    return {model_id: ModelObject(id=model_id, created=0, owned_by="test") for model_id in ids}


@pytest.fixture(autouse=True)
def _stored_workspace_policies(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """The policy names that are the workspace's stored, workspace-wide entries."""
    stored: set[str] = set()
    monkeypatch.setattr(
        merged_catalog_service, "is_workspace_policy", lambda _config, name, _user, *, workspace_id: name in stored
    )
    return stored


@pytest.fixture(autouse=True)
def _no_regions(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """The region instances and the provider each belongs to."""
    parents: dict[str, str] = {}

    class _Index:
        parent_of = staticmethod(parents.get)

    monkeypatch.setattr(merged_catalog_service, "HostedRegionIndex", _Index)
    return parents


def _judge(
    grants: _Grants,
    entries: dict[str, ModelObject],
    *,
    aliases: dict[str, str] | None = None,
    policies: dict[str, PolicySpec] | None = None,
    allowlist: list[str] | None = None,
) -> set[str]:
    kept = _without_unreachable(
        _config(),
        entries,
        CatalogModelAccess(grants=grants, workspace_id=_WORKSPACE),
        aliases={**(aliases or {})},
        policies=policies or {},
        caller_user_id=None,
        allowlist=allowlist,
    )
    return set(kept)


def test_a_restricted_offering_is_left_out_and_the_rest_stay() -> None:
    grants = _Grants({_LUNA: {"build"}})

    assert _judge(grants, _entries(_LUNA, _OPEN)) == {_OPEN}


def test_a_policy_with_a_grant_is_advertised_for_the_offering_it_reserves(
    _stored_workspace_policies: set[str],
) -> None:
    _stored_workspace_policies.add("build")
    grants = _Grants({_LUNA: {"build"}, _QWEN: {"build"}})
    spec = _spec(_LUNA, _QWEN)

    kept = _judge(grants, _entries(_LUNA, _QWEN, "build"), aliases={"build": _LUNA}, policies={"build": spec})

    assert kept == {"build"}
    # The grant is asked about with the policy as it is now, which is what ties it to this version of it.
    assert (_LUNA, "build", spec) in grants.asked


def test_a_policy_nobody_granted_is_not_advertised(_stored_workspace_policies: set[str]) -> None:
    _stored_workspace_policies.update({"build", "lonely"})
    grants = _Grants({_LUNA: {"build"}})

    kept = _judge(
        grants,
        _entries(_LUNA, "lonely", "mixed"),
        aliases={"lonely": _LUNA, "mixed": _LUNA},
        policies={"lonely": _spec(_LUNA), "mixed": _spec(_LUNA, _OPEN)},
    )

    # ``lonely`` reaches only the reserved offering, ``mixed`` can still fall back to one that is open.
    assert kept == {"mixed"}


def test_a_policy_outside_the_workspaces_stored_ones_takes_no_grant(_stored_workspace_policies: set[str]) -> None:
    """A policy of the same name from config.yml or the caller's own layer is a shadow, not the granted one."""
    grants = _Grants({_LUNA: {"build"}})

    kept = _judge(grants, _entries("build"), aliases={"build": _LUNA}, policies={"build": _spec(_LUNA)})

    assert kept == set()
    assert (_LUNA, None, None) in grants.asked


def test_an_alias_to_a_reserved_offering_is_not_advertised() -> None:
    grants = _Grants({_LUNA: {"build"}})

    kept = _judge(grants, _entries("shortcut", "open"), aliases={"shortcut": _LUNA, "open": _OPEN})

    assert kept == {"open"}


def test_an_alias_spelled_as_the_legacy_selector_is_judged_the_same() -> None:
    grants = _Grants({_LUNA: {"build"}})

    assert _judge(grants, _entries("old"), aliases={"old": "openai/gpt-6-luna"}) == set()


def test_a_legacy_spelling_of_an_offering_is_the_offering(_stored_workspace_policies: set[str]) -> None:
    grants = _Grants({_LUNA: {"build"}})

    assert _judge(grants, _entries("openai/gpt-6-luna", "openai/gpt-4o-mini")) == {"openai/gpt-4o-mini"}


def test_a_candidate_the_callers_allowlist_drops_does_not_make_the_policy_reachable(
    _stored_workspace_policies: set[str],
) -> None:
    """The grant is on the reserved candidate, which the key may not use; the open one is not what the grant is for."""
    _stored_workspace_policies.add("build")
    grants = _Grants({_LUNA: {"build"}})
    spec = _spec(_LUNA)

    kept = _judge(
        grants, _entries("build"), aliases={"build": _LUNA}, policies={"build": spec}, allowlist=["anthropic:*"]
    )

    assert kept == set()


def test_a_hosted_region_needs_its_parents_grant_as_well(
    _stored_workspace_policies: set[str], _no_regions: dict[str, str]
) -> None:
    _stored_workspace_policies.add("build")
    _no_regions["openai-eu"] = "openai"
    grants = _Grants({"openai:gpt-6-luna": {"build"}})
    entries = _entries("openai-eu:gpt-6-luna", "openai-eu:gpt-4o-mini", "build")

    kept = _judge(
        grants,
        entries,
        aliases={"build": "openai:gpt-6-luna"},
        policies={"build": _spec("openai-eu:gpt-6-luna")},
    )

    # The region's own selector is open, but its parent's is reserved: listed only through the policy.
    assert kept == {"openai-eu:gpt-4o-mini", "build"}


def test_a_candidate_that_resolves_to_nothing_is_not_a_route(_stored_workspace_policies: set[str]) -> None:
    _stored_workspace_policies.add("ghost")
    grants = _Grants({})

    kept = _judge(
        grants,
        _entries("ghost"),
        aliases={"ghost": "nowhere:model"},
        policies={"ghost": _spec("tinfoil:enclave-model")},
    )

    assert kept == set()


def test_no_restrictions_leave_every_entry(_stored_workspace_policies: set[str]) -> None:
    grants = _Grants({})
    entries: dict[str, Any] = _entries(_LUNA, _OPEN, "build", "shortcut")

    assert _judge(
        grants, entries, aliases={"build": _LUNA, "shortcut": _OPEN}, policies={"build": _spec(_LUNA)}
    ) == set(entries)
