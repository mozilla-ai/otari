"""The plan of what an import moves, from an account read and what the organization already holds. Pure."""

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import get_args

from gateway.schemas.account_import import (
    MAX_PLAN_KEYS,
    MAX_PLAN_PROVIDER_KEYS,
    MAX_PLAN_WORKSPACES,
    CoverageEntity,
    CoverageNotRead,
    CoverageRead,
    DroppedRestriction,
    FallbackDecision,
    ImportCoverage,
    ImportItemStatus,
    ImportPlan,
    ImportPlanItem,
    ImportTokenInfo,
    PastedKeyFacts,
    PlanBudget,
    PlanKey,
    PlanProviderKey,
    PlanSetting,
    PlanWorkspace,
    ReachableModel,
    StaysBehindTopic,
)
from gateway.services.account_import._byok_providers import map_byok_provider
from gateway.services.account_import._model_ids import OPENROUTER, translate_model_id
from gateway.services.account_import._openrouter_snapshot import SourceAccount, SourceCredential, SourceKey

KIND_KEY = "key"
KIND_BUDGET = "budget"
KIND_PROVIDER_KEY = "provider_key"
KIND_WORKSPACE = "workspace"
KIND_SETTING = "setting"

_TOPICS: tuple[StaysBehindTopic, ...] = get_args(StaysBehindTopic)
_CENT = Decimal("0.01")
_READ_LIMITS: dict[CoverageEntity, int] = {
    "keys": MAX_PLAN_KEYS,
    "provider_keys": MAX_PLAN_PROVIDER_KEYS,
    "workspaces": MAX_PLAN_WORKSPACES,
}


@dataclass(frozen=True)
class TargetState:
    """What the organization already holds that changes the plan."""

    imported: dict[tuple[str, str], str] = field(default_factory=dict)
    providers: frozenset[str] = frozenset()
    reachable_now: ReachableModel | None = None
    pricing_required: bool = False


def item_id(kind: str, source_id: str) -> str:
    """The id a plan row has in every plan of the same account."""
    return f"{kind}:{source_id}"


def split_item_id(value: str) -> tuple[str, str]:
    """The kind and source id an item id names."""
    kind, _, source_id = value.partition(":")
    return kind, source_id


def usd(amount: Decimal) -> str:
    """A dollar amount as a decimal string: two places unless that would round it."""
    if amount == amount.quantize(_CENT):
        return f"{amount.quantize(_CENT)}"
    return format(amount.normalize(), "f")


def _clamp(expires_at: datetime | None, limit: datetime | None) -> tuple[datetime | None, bool]:
    if limit is None or (expires_at is not None and expires_at <= limit):
        return expires_at, False
    return limit, True


def _key_rows(
    key: SourceKey, target: TargetState, lifetime_limit: datetime | None, now: datetime
) -> list[ImportPlanItem]:
    key_id = item_id(KIND_KEY, key.source_id)
    existing = target.imported.get((KIND_KEY, key.source_id))
    imported = (KIND_KEY, key.source_id) in target.imported
    expired = not imported and key.expires_at is not None and key.expires_at <= now
    expires_at, clamped = _clamp(key.expires_at, lifetime_limit)
    status: ImportItemStatus = "moves_with_change" if clamped and not imported else "moves_as_is"
    if expired:
        status = "stays_behind"
    rows = [
        ImportPlanItem(
            id=key_id,
            kind="key",
            status=status,
            title=key.name,
            source_workspace=key.workspace,
            selectable=not imported and not expired,
            default_selected=not imported and not expired,
            already_imported=imported,
            existing_target_id=existing,
            key=PlanKey(name=key.name, label=key.label, expires_at=expires_at, expiry_clamped=clamped, expired=expired),
        )
    ]
    if key.limit is not None:
        budget_imported = (KIND_BUDGET, key.source_id) in target.imported
        # A key imported without its budget leaves the budget to import later, onto that key.
        later = imported and not budget_imported
        rows.append(
            ImportPlanItem(
                id=item_id(KIND_BUDGET, key.source_id),
                kind="budget",
                status="stays_behind" if expired else "moves_with_change",
                title=key.name,
                source_workspace=key.workspace,
                selectable=not budget_imported and not expired,
                default_selected=not budget_imported and not expired and not later,
                depends_on=[] if later else [key_id],
                already_imported=budget_imported,
                existing_target_id=target.imported.get((KIND_BUDGET, key.source_id)),
                budget=PlanBudget(
                    key_item_id=key_id,
                    limit_usd=usd(key.limit),
                    reset=key.reset,
                    used_usd=usd(key.used) if key.used is not None else None,
                    includes_byok=key.includes_byok,
                ),
            )
        )
    return rows


def provider_key_names(credentials: list[SourceCredential]) -> dict[str, str]:
    """The Otari provider key name each BYOK credential gets, by source id: distinct for distinct credentials."""
    names: dict[str, str] = {}
    taken: set[str] = set()
    for credential in credentials:
        base = credential.name or (
            f"{credential.source_provider} {credential.label}"
            if credential.label
            else f"{credential.source_provider} (imported)"
        )
        name, n = base, 2
        while name.casefold() in taken:
            name, n = f"{base} {n}", n + 1
        taken.add(name.casefold())
        names[credential.source_id] = name
    return names


def _dropped(credential: SourceCredential) -> list[DroppedRestriction]:
    """What an Otari provider key, which serves every workspace of the organization, no longer limits."""
    dropped: list[DroppedRestriction] = []
    if credential.only_some_keys:
        dropped.append("api_keys")
    if credential.only_some_users:
        dropped.append("users")
    if credential.workspace_scoped:
        dropped.append("workspace")
    return dropped


def _provider_key_row(credential: SourceCredential, name: str, target: TargetState) -> ImportPlanItem:
    mapping = map_byok_provider(credential.source_provider)
    imported = (KIND_PROVIDER_KEY, credential.source_id) in target.imported
    dropped = _dropped(credential)
    status: ImportItemStatus
    if mapping.fit == "unsupported":
        status = "stays_behind"
    elif dropped and mapping.fit == "pasteable" and not imported:
        status = "moves_with_change"
    else:
        status = "needs_you"
    selectable = mapping.fit == "pasteable" and not imported
    return ImportPlanItem(
        id=item_id(KIND_PROVIDER_KEY, credential.source_id),
        kind="provider_key",
        status=status,
        title=name,
        source_workspace=credential.workspace,
        selectable=selectable,
        default_selected=selectable,
        already_imported=imported,
        existing_target_id=target.imported.get((KIND_PROVIDER_KEY, credential.source_id)),
        provider_key=PlanProviderKey(
            source_provider=credential.source_provider,
            provider=mapping.provider,
            fit=mapping.fit,
            name=name,
            label=credential.label,
            allowed_models=[translate_model_id(model) for model in credential.allowed_models or []],
            restrictions_dropped=dropped,
        ),
    )


def _fallback(account: SourceAccount, target: TargetState) -> FallbackDecision:
    token = account.token
    usable = token.kind == "regular"
    return FallbackDecision(
        already_configured=OPENROUTER in target.providers,
        pasted_key_usable=usable,
        pasted_key=PastedKeyFacts(
            label=token.label,
            limit_usd=usd(token.limit) if token.limit is not None else None,
            reset=token.reset,
        )
        if usable
        else None,
        connected_providers=sorted(target.providers - {OPENROUTER}),
    )


def build_plan(
    account: SourceAccount,
    target: TargetState,
    *,
    plan_id: uuid.UUID,
    expires_at: datetime,
    workspace_id: uuid.UUID,
    lifetime_limit: datetime | None,
    now: datetime,
) -> ImportPlan:
    """The plan for importing ``account`` into ``workspace_id``: keys, budgets, provider keys, workspaces, settings.

    A key that expired at the source by ``now`` stays behind.
    """
    keys = [row for key in account.keys for row in _key_rows(key, target, lifetime_limit, now)]
    items = [row for row in keys if row.kind == "key"]
    items += [row for row in keys if row.kind == "budget"]
    names = provider_key_names(account.credentials)
    items += [_provider_key_row(credential, names[credential.source_id], target) for credential in account.credentials]
    one_workspace = len(account.workspaces) <= 1
    items += [
        ImportPlanItem(
            id=item_id(KIND_WORKSPACE, workspace.source_id),
            kind="workspace",
            status="moves_as_is" if one_workspace else "moves_with_change",
            title=workspace.name,
            source_workspace=workspace.name,
            selectable=False,
            default_selected=False,
            workspace=PlanWorkspace(name=workspace.name, key_count=workspace.key_count),
        )
        for workspace in account.workspaces
    ]
    items += [
        ImportPlanItem(
            id=item_id(KIND_SETTING, topic),
            kind="setting",
            status="stays_behind",
            title=topic,
            selectable=False,
            default_selected=False,
            setting=PlanSetting(
                topic=topic,
                credits_usd=usd(account.credits_usd)
                if topic == "credits" and account.credits_usd is not None
                else None,
            ),
        )
        for topic in _TOPICS
    ]
    return ImportPlan(
        plan_id=plan_id,
        expires_at=expires_at,
        workspace_id=workspace_id,
        token=ImportTokenInfo(kind=account.token.kind, scope=account.token.scope, label=account.token.label),
        coverage=ImportCoverage(
            read=[
                CoverageRead(entity=entity, count=count, workspace=name)
                for entity, count, name in account.coverage.read
            ],
            not_read=[
                CoverageNotRead(
                    entity=entity, reason=reason, limit=_READ_LIMITS.get(entity) if reason == "truncated" else None
                )
                for entity, reason in account.coverage.not_read
            ],
        ),
        items=items,
        fallback=_fallback(account, target),
        reachable_now=target.reachable_now,
        pricing_required=target.pricing_required,
    )
