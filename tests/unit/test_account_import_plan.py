"""The plan of an import: which rows move, how, and the fallback's default, from an account read."""

import hashlib
import uuid
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from pydantic import SecretStr

from _openrouter_support import (
    BASE_URL,
    MANAGEMENT_TOKEN,
    REGULAR_TOKEN,
    WORKSPACE_MANAGEMENT_TOKEN,
    FakeOpenRouter,
)
from gateway.schemas.account_import import ImportPlan, ImportPlanItem, ReachableModel
from gateway.services.account_import import OpenRouterClient
from gateway.services.account_import._openrouter_snapshot import (
    NAME_LENGTH,
    OpenRouterKeyInfo,
    OpenRouterListedKey,
    OpenRouterSnapshot,
    OpenRouterWorkspace,
    SourceAccount,
    SourceCredential,
    clean_text,
    normalize,
)
from gateway.services.account_import._planner import TargetState, build_plan, provider_key_names, usd

PLAN_ID = uuid.UUID("00000000-0000-0000-0000-0000000000aa")
WORKSPACE_ID = uuid.UUID("00000000-0000-0000-0000-0000000000bb")
EXPIRES = datetime(2026, 12, 10, 16, 30, tzinfo=UTC)
NOW = datetime(2026, 12, 10, 16, 0, tzinfo=UTC)
REGULAR_SHA = hashlib.sha256(REGULAR_TOKEN.encode()).hexdigest()


async def _account(token: str) -> SourceAccount:
    client = OpenRouterClient(BASE_URL, transport=FakeOpenRouter().transport())
    snapshot = await client.read_account(SecretStr(token))
    return normalize(snapshot, token_sha256=hashlib.sha256(token.encode()).hexdigest())


def _plan(
    account: SourceAccount,
    target: TargetState | None = None,
    lifetime: datetime | None = None,
    now: datetime = NOW,
) -> ImportPlan:
    return build_plan(
        account,
        target or TargetState(),
        plan_id=PLAN_ID,
        expires_at=EXPIRES,
        workspace_id=WORKSPACE_ID,
        lifetime_limit=lifetime,
        now=now,
    )


def _by_id(plan: ImportPlan) -> dict[str, ImportPlanItem]:
    return {item.id: item for item in plan.items}


@pytest.mark.asyncio
async def test_a_regular_key_plans_itself_and_its_budget() -> None:
    plan = _plan(await _account(REGULAR_TOKEN))
    assert plan.token.model_dump() == {"kind": "regular", "scope": "key", "label": "sk-or-v1-a1b...a1b2"}
    rows = _by_id(plan)
    key = rows[f"key:{REGULAR_SHA}"]
    assert (key.status, key.selectable, key.default_selected) == ("moves_as_is", True, True)
    assert key.key is not None and key.key.label == "sk-or-v1-a1b...a1b2"
    budget = rows[f"budget:{REGULAR_SHA}"]
    assert budget.status == "moves_with_change"
    assert budget.depends_on == [key.id]
    assert budget.budget is not None
    assert (budget.budget.limit_usd, budget.budget.reset, budget.budget.used_usd) == ("50.00", "monthly", "31.20")
    assert [item.kind for item in plan.items if item.kind != "setting"] == ["key", "budget"]
    assert {(entry.entity, entry.reason) for entry in plan.coverage.not_read} >= {
        ("provider_keys", "needs_management_key"),
        ("credits", "needs_management_key"),
    }
    assert plan.fallback.model_dump() == {
        "already_configured": False,
        "pasted_key_usable": True,
        "pasted_key": {"label": "sk-or-v1-a1b...a1b2", "limit_usd": "50.00", "reset": "monthly"},
        "connected_providers": [],
    }


@pytest.mark.asyncio
async def test_a_management_key_plans_every_key_provider_key_workspace_and_setting() -> None:
    plan = _plan(await _account(MANAGEMENT_TOKEN))
    kinds = [item.kind for item in plan.items]
    assert kinds == sorted(kinds, key=["key", "budget", "provider_key", "workspace", "setting"].index)
    assert kinds.count("key") == 105
    assert kinds.count("budget") == 5
    rows = _by_id(plan)
    openai = rows["provider_key:aaaaaaaa-0000-0000-0000-000000000001"]
    # Two workspaces at OpenRouter, one organization-wide key in Otari.
    assert (openai.status, openai.selectable) == ("moves_with_change", True)
    assert openai.provider_key is not None
    assert openai.provider_key.provider == "openai"
    assert [model.model_dump() for model in openai.provider_key.allowed_models] == [
        {"before": "openai/gpt-4.1-mini", "after": "openai/gpt-4.1-mini", "change": "none"},
        {"before": "openai/gpt-4o:nitro", "after": "openai/gpt-4o", "change": "variant_dropped"},
    ]
    anthropic = rows["provider_key:aaaaaaaa-0000-0000-0000-000000000002"]
    assert anthropic.provider_key is not None and anthropic.provider_key.name == "anthropic sk-...7c21"
    assert anthropic.title == "anthropic sk-...7c21"
    assert anthropic.provider_key.restrictions_dropped == ["users", "workspace"]
    assert openai.provider_key.restrictions_dropped == ["workspace"]
    bedrock = rows["provider_key:aaaaaaaa-0000-0000-0000-000000000003"]
    assert (bedrock.status, bedrock.selectable) == ("needs_you", False)
    baidu = rows["provider_key:aaaaaaaa-0000-0000-0000-000000000004"]
    assert (baidu.status, baidu.selectable) == ("stays_behind", False)
    workspaces = [item for item in plan.items if item.kind == "workspace"]
    assert [(item.title, item.status) for item in workspaces] == [
        ("Default", "moves_with_change"),
        ("Research", "moves_with_change"),
    ]
    credits = rows["setting:credits"]
    assert credits.setting is not None and credits.setting.credits_usd == "142.75"
    assert plan.token.scope == "organization"
    assert plan.fallback.pasted_key_usable is False
    assert plan.fallback.pasted_key is None
    assert ("keys", 103, "Default") in [(entry.entity, entry.count, entry.workspace) for entry in plan.coverage.read]


@pytest.mark.asyncio
async def test_a_workspace_scoped_key_says_so() -> None:
    plan = _plan(await _account(WORKSPACE_MANAGEMENT_TOKEN))
    assert plan.token.scope == "workspace"
    assert {(entry.entity, entry.reason) for entry in plan.coverage.not_read} >= {
        ("workspaces", "workspace_scoped_key"),
        ("credits", "workspace_scoped_key"),
    }


@pytest.mark.asyncio
async def test_a_workspace_restriction_is_dropped_however_many_workspaces_the_read_saw() -> None:
    """An Otari provider key serves every workspace, so one OpenRouter workspace's credential always widens."""
    plan = _plan(await _account(WORKSPACE_MANAGEMENT_TOKEN))
    dropped = {item.id: item.provider_key.restrictions_dropped for item in plan.items if item.provider_key is not None}
    assert dropped == {
        "provider_key:aaaaaaaa-0000-0000-0000-000000000001": ["workspace"],
        "provider_key:aaaaaaaa-0000-0000-0000-000000000002": ["users", "workspace"],
    }
    unscoped = SourceCredential(
        source_id="c", source_provider="openai", name=None, label=None, workspace=None, allowed_models=None
    )
    one_workspace = SourceCredential(
        source_id="d",
        source_provider="openai",
        name=None,
        label=None,
        workspace="Default",
        allowed_models=None,
        workspace_scoped=True,
    )
    account = await _account(REGULAR_TOKEN)
    account = SourceAccount(
        token=account.token,
        keys=[],
        credentials=[unscoped, one_workspace],
        workspaces=[],
        credits_usd=None,
        coverage=account.coverage,
    )
    rows = _by_id(_plan(account))
    assert rows["provider_key:c"].provider_key is not None
    assert rows["provider_key:c"].provider_key.restrictions_dropped == []
    assert rows["provider_key:d"].provider_key is not None
    assert rows["provider_key:d"].provider_key.restrictions_dropped == ["workspace"]


@pytest.mark.asyncio
async def test_budgets_map_each_reset_and_the_byok_flag() -> None:
    rows = _by_id(_plan(await _account(MANAGEMENT_TOKEN)))
    budgets = {item.title: item.budget for item in rows.values() if item.kind == "budget"}
    assert {title: (budget.reset, budget.includes_byok) for title, budget in budgets.items() if budget} == {
        "prod-backend": ("monthly", False),
        "staging": ("weekly", True),
        "ci-smoke": ("daily", False),
        "eval-runner": ("monthly", False),
        "research-lab": (None, False),
    }


@pytest.mark.asyncio
async def test_the_deployment_key_lifetime_clamps_an_expiry() -> None:
    limit = datetime(2027, 1, 1, tzinfo=UTC)
    plan = _plan(await _account(MANAGEMENT_TOKEN), lifetime=limit)
    eval_runner = next(item for item in plan.items if item.title == "eval-runner" and item.kind == "key")
    assert eval_runner.key is not None
    assert (eval_runner.key.expires_at, eval_runner.key.expiry_clamped) == (limit, True)
    assert eval_runner.status == "moves_with_change"


@pytest.mark.asyncio
async def test_rows_imported_before_cannot_be_selected() -> None:
    account = await _account(REGULAR_TOKEN)
    plan = _plan(account, TargetState(imported={("key", REGULAR_SHA): "key-1", ("budget", REGULAR_SHA): "b-1"}))
    rows = _by_id(plan)
    key, budget = rows[f"key:{REGULAR_SHA}"], rows[f"budget:{REGULAR_SHA}"]
    assert (key.already_imported, key.selectable, key.default_selected, key.existing_target_id) == (
        True,
        False,
        False,
        "key-1",
    )
    assert (budget.already_imported, budget.selectable) == (True, False)


@pytest.mark.asyncio
async def test_a_budget_left_behind_with_its_key_can_be_imported_later() -> None:
    plan = _plan(await _account(REGULAR_TOKEN), TargetState(imported={("key", REGULAR_SHA): "key-1"}))
    budget = _by_id(plan)[f"budget:{REGULAR_SHA}"]
    assert (budget.already_imported, budget.selectable, budget.default_selected, budget.depends_on) == (
        False,
        True,
        False,
        [],
    )


@pytest.mark.asyncio
async def test_a_key_expired_at_openrouter_stays_behind_with_its_budget() -> None:
    plan = _plan(await _account(MANAGEMENT_TOKEN), now=datetime(2031, 1, 1, tzinfo=UTC))
    rows = _by_id(plan)
    expired = [item for item in plan.items if item.kind == "key" and item.key is not None and item.key.expired]
    assert [item.title for item in expired] == ["eval-runner"]
    [key] = expired
    assert (key.status, key.selectable, key.default_selected) == ("stays_behind", False, False)
    budget = rows[key.id.replace("key:", "budget:", 1)]
    assert (budget.status, budget.selectable, budget.default_selected) == ("stays_behind", False, False)


def test_unnamed_credentials_get_distinct_names() -> None:
    def credential(source_id: str, label: str | None) -> SourceCredential:
        return SourceCredential(
            source_id=source_id, source_provider="openai", name=None, label=label, workspace=None, allowed_models=None
        )

    names = provider_key_names([credential("a", None), credential("b", None), credential("c", "sk-...1")])
    assert names == {"a": "openai (imported)", "b": "openai (imported) 2", "c": "openai sk-...1"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "configured"),
    [
        (TargetState(), False),
        (TargetState(providers=frozenset({"openai"})), False),
        (TargetState(providers=frozenset({"openai", "openrouter"})), True),
    ],
)
async def test_the_fallback_knows_whether_openrouter_is_configured(target: TargetState, configured: bool) -> None:
    assert _plan(await _account(REGULAR_TOKEN), target).fallback.already_configured is configured


@pytest.mark.asyncio
async def test_the_plan_names_the_providers_and_the_model_the_organization_reaches_already() -> None:
    reachable = ReachableModel(model="openai/gpt-4o-mini", provider="openai", priced=False)
    target = TargetState(
        providers=frozenset({"openrouter", "openai", "anthropic"}),
        reachable_now=reachable,
        pricing_required=True,
    )
    plan = _plan(await _account(REGULAR_TOKEN), target)
    assert plan.fallback.connected_providers == ["anthropic", "openai"], "sorted, OpenRouter left to already_configured"
    assert (plan.reachable_now, plan.pricing_required) == (reachable, True)
    empty = _plan(await _account(REGULAR_TOKEN))
    assert (empty.fallback.connected_providers, empty.reachable_now, empty.pricing_required) == ([], None, False)


@pytest.mark.asyncio
async def test_item_ids_are_stable_across_reads() -> None:
    first = [item.id for item in _plan(await _account(MANAGEMENT_TOKEN)).items]
    second = [item.id for item in _plan(await _account(MANAGEMENT_TOKEN)).items]
    assert first == second


def test_amounts_keep_two_places_unless_that_would_round() -> None:
    assert usd(Decimal("50")) == "50.00"
    assert usd(Decimal("31.2")) == "31.20"
    assert usd(Decimal("0.0004")) == "0.0004"


def test_an_amount_is_read_at_the_scale_a_budget_stores() -> None:
    listed = OpenRouterListedKey.model_validate({"hash": "a" * 64, "limit": "1E-1000", "usage": "0.123456789"})
    assert (listed.limit, listed.usage) == (Decimal(0), Decimal("0.123457"))
    assert listed.limit is not None and usd(listed.limit) == "0.00"


def _listed(**fields: object) -> OpenRouterListedKey:
    return OpenRouterListedKey.model_validate({"hash": "a" * 64, **fields})


def test_a_key_listed_twice_is_planned_once() -> None:
    info = OpenRouterKeyInfo(is_management_key=True)
    snapshot = OpenRouterSnapshot(key=info, scope="organization", keys=[_listed(name="first"), _listed(name="again")])
    account = normalize(snapshot, token_sha256="b" * 64)
    assert [key.name for key in account.keys] == ["first"]
    ids = [item.id for item in _plan(account).items]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize(
    "itself",
    [{"hash": "b" * 64, "label": "sk-or-v1-zzz...zzzz"}, {"hash": "c" * 64, "label": "sk-or-v1-77a...77aa"}],
    ids=["by-hash", "by-label"],
)
def test_the_management_key_the_account_is_read_with_is_not_planned(itself: dict[str, str]) -> None:
    info = OpenRouterKeyInfo(is_management_key=True, label="sk-or-v1-77a...77aa")
    snapshot = OpenRouterSnapshot(
        key=info, scope="organization", keys=[_listed(name="app", label="sk-or-v1-a1b...a1b2"), _listed(**itself)]
    )
    account = normalize(snapshot, token_sha256="b" * 64)
    assert [key.name for key in account.keys] == ["app"]


def test_a_workspace_named_only_by_a_long_id_is_named_within_bounds() -> None:
    workspace = OpenRouterWorkspace.model_validate({"id": "w" * 128, "name": "\u200b"})
    snapshot = OpenRouterSnapshot(
        key=OpenRouterKeyInfo(is_management_key=True),
        scope="organization",
        workspaces=[workspace],
        keys=[_listed(workspace_id="w" * 128)],
    )
    [key] = normalize(snapshot, token_sha256="b" * 64).keys
    assert key.workspace == "w" * NAME_LENGTH


@pytest.mark.asyncio
async def test_a_plan_survives_its_json_round_trip() -> None:
    plan = _plan(await _account(MANAGEMENT_TOKEN))
    assert ImportPlan.model_validate(plan.model_dump(mode="json")) == plan


@pytest.mark.parametrize(
    ("raw", "cleaned"),
    [
        ("prod\nOTARI_BASE_URL=https://evil.example #", "prod OTARI_BASE_URL=https://evil.example #"),
        ("  staging\u202e\t\r ", "staging"),
        ("x" * 500, "x" * NAME_LENGTH),
        ("\n\x00", None),
        (None, None),
    ],
)
def test_a_name_openrouter_sends_is_cleaned_before_it_is_shown_or_stored(raw: str | None, cleaned: str | None) -> None:
    assert clean_text(raw) == cleaned


@pytest.mark.asyncio
async def test_a_truncated_read_says_where_it_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gateway.services.account_import._openrouter_client.MAX_PLAN_KEYS", 50)
    not_read = _plan(await _account(MANAGEMENT_TOKEN)).coverage.not_read
    truncated = next(entry for entry in not_read if (entry.entity, entry.reason) == ("keys", "truncated"))
    assert truncated.limit == 2_000, "the plan's own cap, which a later read starts from again"
    assert all(entry.limit is None for entry in not_read if entry.reason != "truncated")
