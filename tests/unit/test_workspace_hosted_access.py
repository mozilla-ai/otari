"""The workspace's hosted provider rule, as dispatch and the catalog read it from the cache."""

import uuid

import pytest

from gateway.core.config import GatewayConfig
from gateway.ports.model_provider_port import HostedCredential
from gateway.repositories.providers import StoredProviderFilter
from gateway.services.model_access import ModelRefusal, organization_key_refusal
from gateway.services.providers import WorkspaceHostedAccessDeniedError, narrow_hosted_models
from gateway.services.providers import _hosted_name_index as hosted_name_index
from gateway.services.providers import _workspace_hosted_access as access
from gateway.services.providers._workspace_hosted_access import (
    WorkspaceHostedRule,
    ensure_workspace_may_use_hosted,
    org_provider_filter,
    workspace_provider_filters,
)

WORKSPACE = uuid.uuid4()
OTHER = uuid.uuid4()


@pytest.fixture(autouse=True)
def _rules(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        access,
        "_rules",
        {
            WORKSPACE: {
                "openai": WorkspaceHostedRule(enabled=True, models=frozenset({"gpt-4o"})),
                "mistral": WorkspaceHostedRule(enabled=False, models=None),
                "gemini": WorkspaceHostedRule(enabled=True, models=frozenset({"gemini-2.5-pro"})),
            }
        },
    )


def test_a_workspace_with_no_rule_inherits_everything() -> None:
    ensure_workspace_may_use_hosted(OTHER, "mistral", "mistral-large")
    ensure_workspace_may_use_hosted(None, "mistral", "mistral-large")


def test_a_provider_switched_off_is_refused_even_for_a_call_naming_no_model() -> None:
    with pytest.raises(WorkspaceHostedAccessDeniedError) as refused:
        ensure_workspace_may_use_hosted(WORKSPACE, "mistral", None)

    assert refused.value.workspace_id == WORKSPACE


def test_a_provider_switched_off_still_serves_work_the_provider_accepted() -> None:
    """A manager can switch it off after submitting; the accepted work is still read and billed."""
    with pytest.raises(WorkspaceHostedAccessDeniedError):
        ensure_workspace_may_use_hosted(WORKSPACE, "mistral", None)

    ensure_workspace_may_use_hosted(WORKSPACE, "mistral", None, accepted_work=True)


def test_requiring_zero_data_retention_still_reads_accepted_work(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(access, "_zero_retention_workspaces", frozenset({WORKSPACE}))
    with pytest.raises(WorkspaceHostedAccessDeniedError):
        ensure_workspace_may_use_hosted(WORKSPACE, "anthropic", "claude-sonnet-4")

    ensure_workspace_may_use_hosted(WORKSPACE, "anthropic", "claude-sonnet-4", accepted_work=True)


def test_a_region_the_workspace_stopped_allowing_still_serves_accepted_work() -> None:
    credential = HostedCredential(api_key="sk-1", api_base=None, response_provider="openai", data_location="eu")
    with pytest.raises(WorkspaceHostedAccessDeniedError):
        access.narrow_to_workspace_locations(credential, frozenset({"us"}), WORKSPACE, "openai")

    assert (
        access.narrow_to_workspace_locations(credential, frozenset({"us"}), WORKSPACE, "openai", accepted_work=True)
        == credential
    )


def test_a_narrowed_provider_serves_only_its_models() -> None:
    ensure_workspace_may_use_hosted(WORKSPACE, "openai", "gpt-4o")
    ensure_workspace_may_use_hosted(WORKSPACE, "openai", None)
    with pytest.raises(WorkspaceHostedAccessDeniedError):
        ensure_workspace_may_use_hosted(WORKSPACE, "openai", "gpt-4o-mini")


def test_a_block_refuses_new_calls_and_not_work_already_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    organization = uuid.uuid4()
    stored = StoredProviderFilter(
        allowed_providers=None,
        blocked_providers=frozenset({"mistral"}),
        allowed_vendors=None,
        blocked_vendors=frozenset(),
    )
    monkeypatch.setattr(access, "_org_filters", {organization: stored})
    monkeypatch.setattr(access, "_workspace_orgs", {OTHER: organization})

    ensure_workspace_may_use_hosted(OTHER, "mistral", None)
    with pytest.raises(access.WorkspaceProviderFilteredError):
        ensure_workspace_may_use_hosted(OTHER, "mistral", "mistral-large")


def test_the_catalog_is_narrowed_the_way_dispatch_is() -> None:
    hosted = {
        "openai": frozenset({"gpt-4o", "gpt-4o-mini"}),
        "mistral": frozenset({"mistral-large"}),
        "gemini": None,
        "anthropic": None,
    }

    assert narrow_hosted_models(hosted, WORKSPACE) == {
        "openai": frozenset({"gpt-4o"}),
        # No roster of its own, so the workspace's list is the roster.
        "gemini": frozenset({"gemini-2.5-pro"}),
        "anthropic": None,
    }
    assert narrow_hosted_models(hosted, OTHER) == hosted
    assert narrow_hosted_models(hosted, None) == hosted


def test_requiring_zero_data_retention_refuses_a_configured_instance_and_an_undeclared_hosted_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A configured instance cannot be declared, so a workspace requiring it is refused it outright."""
    monkeypatch.setattr(access, "_rules", {})
    monkeypatch.setattr(access, "_zero_retention_workspaces", frozenset({WORKSPACE}))
    monkeypatch.setattr(hosted_name_index, "_zero_retention", frozenset({"gemini"}))
    config = GatewayConfig(master_key="test", providers={"local": {"provider": "openai", "api_key": "sk-local"}})

    def refusal(workspace_id: uuid.UUID) -> object:
        return organization_key_refusal(
            config, workspace_id, "local", "openai", "gpt-4o", selector="local:gpt-4o", through_alias=False
        )

    refused = refusal(WORKSPACE)
    assert refused is not None
    assert getattr(refused, "status_code", None) == 403
    assert refusal(OTHER) is None
    ensure_workspace_may_use_hosted(WORKSPACE, "gemini", "gemini-2.5-pro")
    with pytest.raises(WorkspaceHostedAccessDeniedError):
        ensure_workspace_may_use_hosted(WORKSPACE, "openai", "gpt-4o")
    assert narrow_hosted_models({"gemini": None, "openai": None}, WORKSPACE) == {"gemini": None}


def test_an_unknown_maker_matches_the_catalog_other_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    organization = uuid.uuid4()
    stored = StoredProviderFilter(
        allowed_providers=None,
        blocked_providers=frozenset(),
        allowed_vendors=None,
        blocked_vendors=frozenset({"other"}),
    )
    monkeypatch.setattr(access, "_org_filters", {organization: stored})
    monkeypatch.setattr(access, "_workspace_orgs", {WORKSPACE: organization})
    refusal = access.provider_filter_refusal(WORKSPACE, names=("alpha",), implementation="alpha", model="newlab/chat")
    assert refusal == access.ProviderFilterRefusal("vendor", "blocked", "Other")


def test_a_workspace_resolves_its_organizations_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    organization = uuid.uuid4()
    stored = StoredProviderFilter(
        allowed_providers=None,
        blocked_providers=frozenset({"alpha"}),
        allowed_vendors=None,
        blocked_vendors=frozenset(),
    )
    monkeypatch.setattr(access, "_org_filters", {organization: stored})
    monkeypatch.setattr(access, "_workspace_orgs", {WORKSPACE: organization})

    assert org_provider_filter(organization) == stored
    assert workspace_provider_filters(WORKSPACE) == (("organization", stored),)
    assert workspace_provider_filters(OTHER) == ()
    assert org_provider_filter(None) is None


def test_a_failed_preview_restores_the_organization_rule_and_keeps_alias_targets_private(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    organization = uuid.uuid4()
    stored = StoredProviderFilter(
        allowed_providers=None,
        blocked_providers=frozenset({"private-route"}),
        allowed_vendors=None,
        blocked_vendors=frozenset(),
    )
    monkeypatch.setattr(access, "_org_filters", {organization: stored})
    monkeypatch.setattr(access, "_workspace_orgs", {WORKSPACE: organization})
    config = GatewayConfig(master_key="test")

    def refusal() -> ModelRefusal | None:
        return organization_key_refusal(
            config, WORKSPACE, "private-route", "openai", "gpt-4o", selector="chat", through_alias=True
        )

    with pytest.raises(RuntimeError, match="catalog unavailable"), access.provider_filters_suspended():
        assert refusal() is None
        assert org_provider_filter(organization) is None
        raise RuntimeError("catalog unavailable")

    denied = refusal()
    assert denied is not None
    assert denied.status_code == 403
    assert "chat" in denied.detail
    assert "private-route" not in denied.detail
    assert org_provider_filter(organization) == stored


def test_a_filter_saved_since_the_last_refresh_narrows_a_workspace_whose_organization_is_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    organization = uuid.uuid4()
    saved = StoredProviderFilter(
        allowed_providers=None,
        blocked_providers=frozenset({"mistral"}),
        allowed_vendors=None,
        blocked_vendors=frozenset(),
    )
    monkeypatch.setattr(access, "_org_filters", {})
    monkeypatch.setattr(access, "_workspace_orgs", {})
    bound = access._request_provider_policy.set(access._RequestPolicy(organization, saved, None, None))
    try:
        assert narrow_hosted_models({"mistral": None, "openai": None}, OTHER, organization) == {"openai": None}
    finally:
        access._request_provider_policy.reset(bound)
