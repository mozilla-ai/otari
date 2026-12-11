"""The account-import use cases: read an OpenRouter account into a plan, check a key, apply a plan."""

import hashlib
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from any_llm import LLMProvider
from pydantic import SecretStr, ValidationError

from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions import TenancyError
from gateway.exceptions.account_import_exceptions import (
    AccountImportConflictError,
    ImportAlreadyAppliedError,
    ImportFallbackKeyInvalidError,
    ImportPlanNotFoundError,
    ImportSelectionInvalidError,
    ImportSourceKeyRejectedError,
)
from gateway.exceptions.organizations_exceptions import WorkspaceNotFoundError
from gateway.exceptions.providers_exceptions import OrgProviderKeyAlreadyExistsError
from gateway.log_config import logger
from gateway.models.account_import import RUN_FAILED, RUN_PLANNED
from gateway.models.budgets import ALIGN_DAY, ALIGN_MONTH, ALIGN_WEEK, ResetAlignment
from gateway.models.tenancy import Organization, User
from gateway.ports.api_key_format_port import ApiKeyFormatPort
from gateway.repositories.account_import import AccountImportRepositories, ImportedItem
from gateway.schemas.account_import import (
    CreatedImportedKey,
    FallbackResult,
    ImportItemResult,
    ImportPlan,
    ImportPlanItem,
    ImportResult,
    ImportRunOutcome,
    ImportTestCall,
    ItemOutcome,
    LimitReset,
    OpenRouterApplyRequest,
    OpenRouterKeyCheck,
    ReachableModel,
    RemainingItem,
)
from gateway.schemas.providers import OrgProviderKeyCreateRequest, OrgProviderKeyPublic
from gateway.services.account_import._model_ids import OPENROUTER, match_allowed_models
from gateway.services.account_import._openrouter_client import OpenRouterClient
from gateway.services.account_import._openrouter_snapshot import normalize, token_facts
from gateway.services.account_import._planner import (
    KIND_BUDGET,
    KIND_KEY,
    KIND_PROVIDER_KEY,
    TargetState,
    build_plan,
    split_item_id,
    usd,
)
from gateway.services.api_keys import ApiKeyService, ImportedKey
from gateway.services.budgets import BudgetService
from gateway.services.catalog import (
    catalog_models,
    current_selector_index,
    offering_input_rate,
    resolve_catalog_offerings,
)
from gateway.services.model_access import is_model_allowed, workspace_serves_target
from gateway.services.model_catalog_service import cached_models_dev_catalog
from gateway.services.provider_kwargs import claimed_target, org_key_slug_provider, serves_on_organization_key
from gateway.services.providers import OrgProviderModelService
from gateway.services.tenancy import OrganizationService, OrgProviderKeyService

SOURCE_OPENROUTER = "openrouter"
PLAN_LIFETIME = timedelta(minutes=30)
# Open plans an organization keeps; a new plan deletes the oldest beyond it.
MAX_OPEN_PLANS = 10
FALLBACK_KEY_NAME = "OpenRouter (imported)"
# How long testing pasted provider keys may take, so apply answers well inside a proxy's timeout.
PROVIDER_KEY_BUDGET_SECONDS = 30.0
_NAME_ATTEMPTS = 5
_RESET_ALIGNMENTS: dict[LimitReset | None, ResetAlignment | None] = {
    "daily": ALIGN_DAY,
    "weekly": ALIGN_WEEK,
    "monthly": ALIGN_MONTH,
    None: None,
}
# Cheap models an application moving off OpenRouter likely sends, spelled as it sends them.
_TEST_MODELS = (
    "openai/gpt-4o-mini",
    "openai/gpt-4.1-mini",
    "anthropic/claude-haiku-4.5",
    "google/gemini-2.5-flash",
)
_STORE_FAILED = "Otari could not store this key."
_EXPIRED = "This key expired at OpenRouter, so it was not imported."
_KEY_GONE = "The Otari key this limit was for no longer exists."
_ALREADY_CAPPED = "The Otari key already has a budget of its own."
_OUT_OF_TIME = "Otari ran out of time testing this key. Add it on the Providers page."
_NOT_RECORDED = "Otari stored this key but could not record it, so it removed it. Try again."
_NAME_TAKEN = "Every name this key could take is in use. Add it on the Providers page."
_PASTED_KEY_GONE = (
    "OpenRouter no longer accepts the key the plan was read with. Paste a separate key, or skip the fallback."
)
_MODELS_UNMATCHED = (
    "Otari could not match the models this key was limited to, so it did not store it. "
    "Add it on the Providers page and choose its models."
)


def _sha256(secret: SecretStr) -> str:
    return hashlib.sha256(secret.get_secret_value().encode()).hexdigest()


def _safe_message(exc: TenancyError) -> str:
    """A refusal's own message where it was written for the caller, and a generic one where it was not."""
    return exc.message if exc.status_code < 500 else _STORE_FAILED


@dataclass
class _ProviderKeyOutcome:
    item: ImportPlanItem
    outcome: ItemOutcome
    target_id: str | None = None
    message: str | None = None


class AccountImportService:
    """Read an account at another gateway into a plan, and apply a plan through the domains that own each entity.

    The pasted credential is used for the request that carries it and never stored or logged; a plan holds
    only OpenRouter's masked labels.
    """

    def __init__(
        self,
        uow: UnitOfWork,
        repositories: AccountImportRepositories,
        *,
        config: GatewayConfig,
        organizations: OrganizationService,
        api_keys: ApiKeyService,
        budgets: BudgetService,
        provider_models: OrgProviderModelService,
        org_provider_keys: OrgProviderKeyService,
        key_format: ApiKeyFormatPort,
        openrouter: OpenRouterClient,
        reindex: Callable[[], Awaitable[None]],
    ) -> None:
        self._uow = uow
        self._runs = repositories.runs
        self._items = repositories.items
        self._config = config
        self._organizations = organizations
        self._api_keys = api_keys
        self._budgets = budgets
        self._provider_models = provider_models
        self._org_provider_keys = org_provider_keys
        self._key_format = key_format
        self._openrouter = openrouter
        self._reindex = reindex

    async def _hold_workspace(self, user: User, organization: Organization, workspace_id: uuid.UUID) -> None:
        if await self._organizations.get_organization_id_for_workspace(workspace_id) != organization.id:
            raise WorkspaceNotFoundError(workspace_id)
        await self._organizations.hold_workspace_write_access(
            user=user, organization_id=organization.id, workspace_id=workspace_id, revoking=False
        )

    async def _openrouter_connected(self, organization_id: uuid.UUID) -> bool:
        """Whether the organization already calls OpenRouter with its own key in every workspace."""
        async with self._uow:
            return OPENROUTER in await self._org_provider_keys.get_byo_providers(organization_id=organization_id)

    async def plan_openrouter(self, *, user: User, workspace_id: uuid.UUID, token: SecretStr) -> ImportPlan:
        """Read the OpenRouter account ``token`` reaches and store the plan of importing it into ``workspace_id``.

        Only reads at OpenRouter. The token is not stored: the plan keeps its digest, and OpenRouter's masked labels.

        Raises:
            NotAuthorizedError: the caller does not manage the organization or cannot write to the workspace.
            WorkspaceNotFoundError: the workspace is not in the caller's organization.
            ImportSourceKeyRejectedError, ImportSourceRateLimitedError, ImportSourceUnavailableError: the read failed.
        """
        async with self._uow:
            organization = await self._organizations.require_organization_management_access(user=user)
            await self._hold_workspace(user, organization, workspace_id)
            organization_id = organization.id
        # Outside any block, so no connection or lock is held while OpenRouter answers.
        snapshot = await self._openrouter.read_account(token)
        token_sha256 = _sha256(token)
        account = normalize(snapshot, token_sha256=token_sha256)
        now = datetime.now(UTC)
        # A walk of the in-memory catalog, so it runs before the block rather than while a connection is held.
        route = _reachable_route(self._config, organization_id, workspace_id, [])
        async with self._uow:
            # Held from the trim to the insert, so concurrent plans cannot each find room under the cap.
            await self._organizations.hold_organization(organization_id)
            await self._runs.delete_stale_plans(now, organization_id, keep=MAX_OPEN_PLANS - 1)
            providers = await self._org_provider_keys.get_byo_providers(organization_id=organization_id)
            sources = [(KIND_KEY, key.source_id) for key in account.keys]
            sources += [(KIND_BUDGET, key.source_id) for key in account.keys]
            sources += [(KIND_PROVIDER_KEY, credential.source_id) for credential in account.credentials]
            imported = await self._forget_deleted_keys(
                organization_id, await self._items.imported_targets(organization_id, SOURCE_OPENROUTER, sources)
            )
            plan = build_plan(
                account,
                TargetState(
                    imported=imported,
                    providers=providers,
                    reachable_now=route.model if route is not None else None,
                    pricing_required=self._config.require_pricing,
                ),
                plan_id=uuid.uuid4(),
                expires_at=now + PLAN_LIFETIME,
                workspace_id=workspace_id,
                lifetime_limit=ApiKeyService.lifetime_limit(self._config, now),
                now=now,
            )
            await self._runs.add_plan(
                run_id=plan.plan_id,
                organization_id=organization_id,
                workspace_id=workspace_id,
                source=SOURCE_OPENROUTER,
                token_sha256=token_sha256,
                plan=plan.model_dump(mode="json"),
                created_by=user.id,
                created_at=now,
                expires_at=plan.expires_at,
            )
        logger.info(
            "Planned OpenRouter import %s: %d items, token kind %s", plan.plan_id, len(plan.items), plan.token.kind
        )
        return plan

    async def _forget_deleted_keys(
        self, organization_id: uuid.UUID, imported: dict[tuple[str, str], str]
    ) -> dict[tuple[str, str], str]:
        """``imported`` without the keys an earlier import created that were deleted since, nor their budgets.

        Their ledger rows go too, so a key deleted by mistake can be imported again.
        """
        key_ids = {target for (kind, _source), target in imported.items() if kind == KIND_KEY}
        live = await self._api_keys.key_names(key_ids, workspace_ids=None) if key_ids else {}
        gone = {source for (kind, source), target in imported.items() if kind == KIND_KEY and target not in live}
        stale = [(kind, source) for kind, source in imported if source in gone and kind in {KIND_KEY, KIND_BUDGET}]
        if stale:
            await self._items.forget(organization_id, SOURCE_OPENROUTER, stale)
        return {item: target for item, target in imported.items() if item not in stale}

    async def check_openrouter_key(self, *, user: User, token: SecretStr) -> OpenRouterKeyCheck:
        """What an OpenRouter key is, read with one ``GET /key``. Nothing is stored.

        Raises:
            NotAuthorizedError: the caller does not manage the organization.
            ImportSourceKeyRejectedError, ImportSourceRateLimitedError, ImportSourceUnavailableError: the read failed.
        """
        async with self._uow:
            await self._organizations.require_organization_management_access(user=user)
        facts = token_facts(await self._openrouter.read_key(token), "key")
        return OpenRouterKeyCheck(
            kind=facts.kind,
            label=facts.label,
            usable_for_fallback=facts.kind == "regular",
            limit_usd=usd(facts.limit) if facts.limit is not None else None,
            reset=facts.reset,
        )

    async def _load_plan(self, user: User, plan_id: uuid.UUID) -> tuple[uuid.UUID, ImportPlan, str]:
        """The stored plan, its organization, and the digest of the token it was read with."""
        now = datetime.now(UTC)
        async with self._uow:
            organization = await self._organizations.require_organization_management_access(user=user)
            run = await self._runs.get_for_org(plan_id, organization.id)
            if run is None:
                raise ImportPlanNotFoundError
            if run.status not in {RUN_PLANNED, RUN_FAILED}:
                raise ImportAlreadyAppliedError
            if run.expires_at <= now:
                raise ImportPlanNotFoundError
            try:
                plan = ImportPlan.model_validate(run.plan)
            except ValidationError:
                raise ImportPlanNotFoundError from None
            return organization.id, plan, run.token_sha256

    async def _hold_plan_organization(self, user: User, organization_id: uuid.UUID, workspace_id: uuid.UUID) -> None:
        """Re-check, inside the caller's block, that the caller manages the plan's organization and may write there."""
        organization = await self._organizations.require_organization_management_access(
            user=user, organization_id=organization_id
        )
        await self._hold_workspace(user, organization, workspace_id)

    async def apply_openrouter(self, *, user: User, request: OpenRouterApplyRequest) -> ImportResult:
        """Apply a stored plan: provider keys and the fallback first, then the selected keys and budgets.

        Never reads the account again; the fallback's key, pasted or dedicated, is checked with one ``GET /key``.
        Every write goes to the plan's organization, whatever the caller's active one is now.

        Each provider key is tested before it is stored and stored on its own, so one that fails is
        reported and nothing else is held back. The keys, their budgets and the run's outcome then
        commit in one block, last, so a key exists only when its secret is in the answer. If anything
        ends the apply before that block commits, the plan is released to be applied again.

        Raises:
            ImportPlanNotFoundError: no such plan in the caller's organization, or it expired.
            ImportAlreadyAppliedError: the plan was applied, or is being applied, already.
            ImportSelectionInvalidError, ImportFallbackKeyInvalidError: the request does not fit the plan.
            AccountImportConflictError: a concurrent import created one of the same items first.
        """
        organization_id, plan, token_sha256 = await self._load_plan(user, request.plan_id)
        selection = _validate_selection(plan, request)
        fallback_label = await self._validate_fallback(plan, request, token_sha256=token_sha256)
        async with self._uow:
            await self._hold_plan_organization(user, organization_id, plan.workspace_id)
            now = datetime.now(UTC)
            if not await self._runs.claim_for_apply(plan.plan_id, organization_id, now):
                # Gone or expired since it was loaded, as a newer plan's trim deletes it, or claimed by another apply.
                run = await self._runs.get_for_org(plan.plan_id, organization_id)
                if run is None or run.expires_at <= now:
                    raise ImportPlanNotFoundError
                raise ImportAlreadyAppliedError
        try:
            return await self._apply_claimed(user, organization_id, plan, selection, request, fallback_label)
        except BaseException:
            # Whatever ended it, cancellation included, the keys did not commit, so the plan may be applied again.
            await self._release(plan.plan_id, organization_id)
            raise

    async def _reload(self, user: User) -> None:
        """Read the caller again after a step that failed, rolling back first what a failed statement left aborted."""
        await self._uow.abandon()
        async with self._uow:
            await self._organizations.reload_identity(user)

    async def _release(self, run_id: uuid.UUID, organization_id: uuid.UUID) -> None:
        try:
            async with self._uow:
                await self._runs.release(run_id, organization_id)
        except DATABASE_ERRORS as exc:
            logger.warning("Releasing OpenRouter import %s failed: %s", run_id, describe_database_error(exc))

    async def _apply_claimed(
        self,
        user: User,
        organization_id: uuid.UUID,
        plan: ImportPlan,
        selection: "_Selection",
        request: OpenRouterApplyRequest,
        fallback_label: str | None,
    ) -> ImportResult:
        deadline = time.monotonic() + PROVIDER_KEY_BUDGET_SECONDS
        fallback = await self._apply_fallback(user, organization_id, request, fallback_label)
        if fallback.outcome == "failed":
            await self._reload(user)
        provider_outcomes: list[_ProviderKeyOutcome] = []
        for item in selection.provider_keys:
            if item.id in request.provider_key_secrets:
                outcome = await self._apply_provider_key(
                    user, organization_id, plan.plan_id, item, request.provider_key_secrets[item.id], deadline
                )
                if outcome.outcome == "failed":
                    await self._reload(user)
                provider_outcomes.append(outcome)

        async with self._uow:
            await self._hold_plan_organization(user, organization_id, plan.workspace_id)
            now = datetime.now(UTC)
            keys = [(item.id, item.key) for item in selection.keys if item.key is not None]
            live = [(item_id, key) for item_id, key in keys if key.expires_at is None or key.expires_at > now]
            allowlist = await self._api_keys.user_allowlist(str(user.id))
            minted = await self._api_keys.issue_imported_keys(
                user=user,
                workspace_id=plan.workspace_id,
                allowed_models=allowlist,
                keys=[
                    ImportedKey(
                        name=key.name,
                        expires_at=ApiKeyService.check_new_key_expiry(self._config, key.expires_at, created_at=now),
                        metadata={"imported_from": SOURCE_OPENROUTER, "source_label": key.label or ""},
                    )
                    for _item_id, key in live
                ],
                key_format=self._key_format,
            )
            created = {
                item_id: CreatedImportedKey(
                    item_id=item_id,
                    key_id=minted_key.key_id,
                    name=key.name,
                    secret=minted_key.secret,
                    key_prefix=minted_key.prefix,
                    key_suffix=minted_key.suffix,
                    replaces_label=key.label,
                    workspace_id=plan.workspace_id,
                )
                for (item_id, key), minted_key in zip(live, minted, strict=True)
            }
            results = [
                ImportItemResult(item_id=item_id, kind="key", outcome="created", target_id=created[item_id].key_id)
                if item_id in created
                else ImportItemResult(item_id=item_id, kind="key", outcome="skipped", message=_EXPIRED)
                for item_id, _key in keys
            ]
            by_id = {item.id: item for item in plan.items}
            results += [await self._apply_budget(organization_id, item, by_id, created) for item in selection.budgets]
            await self._items.record(
                run_id=plan.plan_id,
                organization_id=organization_id,
                source=SOURCE_OPENROUTER,
                items=[
                    ImportedItem(*split_item_id(entry.item_id), entry.target_id)
                    for entry in results
                    if entry.outcome == "created" and entry.target_id is not None
                ],
            )
            failed = (
                fallback.outcome == "failed"
                or any(entry.outcome == "failed" for entry in provider_outcomes)
                or any(entry.outcome == "failed" for entry in results)
            )
            status: ImportRunOutcome = "partially_applied" if failed else "applied"
            await self._runs.finish(plan.plan_id, organization_id, status, now)

        created_keys = list(created.values())
        stored = fallback.outcome == "created" or any(entry.outcome == "created" for entry in provider_outcomes)
        if stored or created_keys:
            # So the test call, and the application after it, reach every model by name right away.
            await self._reindex()
        results += [
            ImportItemResult(
                item_id=entry.item.id,
                kind="provider_key",
                outcome=entry.outcome,
                target_id=entry.target_id,
                message=entry.message,
            )
            for entry in provider_outcomes
        ]
        results += [
            ImportItemResult(item_id=item.id, kind="provider_key", outcome="skipped")
            for item in selection.provider_keys
            if item.id not in request.provider_key_secrets
        ]
        logger.info(
            "Applied OpenRouter import %s: %d keys, %d budgets, %d provider keys, fallback %s",
            plan.plan_id,
            len(created_keys),
            len(selection.budgets),
            sum(entry.outcome == "created" for entry in provider_outcomes),
            fallback.outcome,
        )
        return ImportResult(
            run_id=plan.plan_id,
            status=status,
            created_keys=created_keys,
            results=results,
            fallback=fallback,
            test=await self._test_call(user, organization_id, plan, created_keys, allowlist, provider_outcomes),
            remaining=_remaining(plan, selection, request, provider_outcomes, results),
        )

    async def _apply_budget(
        self,
        organization_id: uuid.UUID,
        item: ImportPlanItem,
        by_id: dict[str, ImportPlanItem],
        created: dict[str, CreatedImportedKey],
    ) -> ImportItemResult:
        """Cap the key a budget belongs to: the one this apply minted, or one an earlier import did."""
        assert item.budget is not None
        key_item = by_id[item.budget.key_item_id]
        minted = created.get(key_item.id)
        if minted is None and not key_item.already_imported:
            # Its key was selected but skipped, as an expired one is.
            return ImportItemResult(item_id=item.id, kind="budget", outcome="skipped", message=_EXPIRED)
        key_id = minted.key_id if minted is not None else key_item.existing_target_id
        if key_id is None or (minted is None and not await self._key_in_organization(key_id, organization_id)):
            return ImportItemResult(item_id=item.id, kind="budget", outcome="failed", message=_KEY_GONE)
        budget_id = await self._budgets.cap_imported_key(
            key_id=key_id,
            organization_id=organization_id,
            name=f"{item.title} (imported)",
            max_budget=Decimal(item.budget.limit_usd),
            reset_alignment=_RESET_ALIGNMENTS[item.budget.reset],
        )
        if budget_id is None:
            return ImportItemResult(item_id=item.id, kind="budget", outcome="failed", message=_ALREADY_CAPPED)
        if minted is not None:
            minted.budget_id = budget_id
        return ImportItemResult(item_id=item.id, kind="budget", outcome="created", target_id=budget_id)

    async def _key_in_organization(self, key_id: str, organization_id: uuid.UUID) -> bool:
        """Whether an earlier import's key still exists, in a workspace of ``organization_id``."""
        workspace_id = await self._api_keys.get_workspace_id_for_key(key_id)
        return (
            workspace_id is not None
            and await self._organizations.get_organization_id_for_workspace(workspace_id) == organization_id
        )

    async def _validate_fallback(
        self, plan: ImportPlan, request: OpenRouterApplyRequest, *, token_sha256: str
    ) -> str | None:
        """The label of the key the fallback will use, or None when it is off; checked before anything is written."""
        fallback = request.fallback
        if not fallback.enabled:
            return None
        if fallback.key_source is None or fallback.api_key is None:
            raise ImportFallbackKeyInvalidError("Choose the OpenRouter key the fallback uses.")
        if fallback.key_source == "pasted":
            if plan.token.kind != "regular":
                raise ImportFallbackKeyInvalidError(
                    "A management key cannot make completion calls. Use a dedicated OpenRouter key."
                )
            if _sha256(fallback.api_key) != token_sha256:
                raise ImportFallbackKeyInvalidError("This is not the key the plan was read with.")
            # Read again: the plan may be half an hour old, and OpenRouter lists its models to a revoked key too.
            try:
                await self._openrouter.read_key(fallback.api_key)
            except ImportSourceKeyRejectedError:
                raise ImportFallbackKeyInvalidError(_PASTED_KEY_GONE) from None
            return plan.token.label
        info = await self._openrouter.read_key(fallback.api_key)
        if info.is_management:
            raise ImportFallbackKeyInvalidError(
                "A management key cannot make completion calls. Use a regular OpenRouter key."
            )
        return token_facts(info, "key").label

    async def _apply_fallback(
        self, user: User, organization_id: uuid.UUID, request: OpenRouterApplyRequest, label: str | None
    ) -> FallbackResult:
        """Store the OpenRouter key the fallback uses, its models listed so their OpenRouter ids reach it."""
        api_key = request.fallback.api_key
        if not request.fallback.enabled or api_key is None:
            return FallbackResult(outcome="not_requested")
        if await self._openrouter_connected(organization_id):
            return FallbackResult(outcome="already_configured", label=label)
        check = await self._provider_models.check_credential(
            provider=OPENROUTER,
            api_key=api_key.get_secret_value(),
            timeout=self._config.model_discovery_timeout_seconds,
        )
        stored = await self._store_key(
            user,
            organization_id,
            provider=OPENROUTER,
            base_name=FALLBACK_KEY_NAME,
            secret=api_key,
            # OpenRouter lists its models to anyone, so an empty list is a listing that failed: unnarrowed.
            models=[model.id for model in check.models] or None,
            # A concurrent apply connected OpenRouter, or the name is an archived key's.
            stop=lambda: self._openrouter_connected(organization_id),
        )
        if stored is None:
            return FallbackResult(outcome="already_configured", label=label)
        if isinstance(stored, str):
            return FallbackResult(outcome="failed", label=label, message=stored)
        return FallbackResult(outcome="created", provider_key_id=str(stored.id), label=label)

    async def _store_key(
        self,
        user: User,
        organization_id: uuid.UUID,
        *,
        provider: str,
        base_name: str,
        secret: SecretStr,
        models: list[str] | None,
        stop: Callable[[], Awaitable[bool]] | None = None,
    ) -> OrgProviderKeyPublic | str | None:
        """Store a provider key under the first free name of ``base_name``.

        The key; or a message safe to show when it was not stored; or None when ``stop``, asked after a name
        conflict, answered True.
        """
        try:
            for name in _free_names(base_name):
                try:
                    return await self._provider_models.add_checked_key(
                        user=user,
                        organization_id=organization_id,
                        request=OrgProviderKeyCreateRequest(
                            provider=provider, name=name, api_key=secret.get_secret_value()
                        ),
                        models=models,
                    )
                except OrgProviderKeyAlreadyExistsError:
                    if stop is not None and await stop():
                        return None
        except TenancyError as exc:
            logger.warning("Storing an imported %s key failed: %s", provider, type(exc).__name__)
            return _safe_message(exc)
        except DATABASE_ERRORS as exc:
            logger.warning("Storing an imported %s key failed: %s", provider, describe_database_error(exc))
            return _STORE_FAILED
        return _NAME_TAKEN

    async def _apply_provider_key(
        self,
        user: User,
        organization_id: uuid.UUID,
        run_id: uuid.UUID,
        item: ImportPlanItem,
        secret: SecretStr,
        deadline: float,
    ) -> _ProviderKeyOutcome:
        """Test a pasted provider key, then store it under a free name with the models it was limited to.

        Recorded as soon as it is stored, so an apply that fails later finds it on the next try.
        """
        provider_key = item.provider_key
        assert provider_key is not None and provider_key.provider is not None
        provider = provider_key.provider
        _kind, source_id = split_item_id(item.id)
        async with self._uow:
            earlier = await self._items.imported_targets(
                organization_id, SOURCE_OPENROUTER, [(KIND_PROVIDER_KEY, source_id)]
            )
        if earlier:
            return _ProviderKeyOutcome(item, "already_imported", target_id=earlier[(KIND_PROVIDER_KEY, source_id)])
        remaining = deadline - time.monotonic()
        if remaining < 1:
            return _ProviderKeyOutcome(item, "failed", message=_OUT_OF_TIME)
        check = await self._provider_models.check_credential(
            provider=provider,
            api_key=secret.get_secret_value(),
            timeout=min(self._config.model_discovery_timeout_seconds, remaining),
        )
        if check.error is not None and not check.discovery_unsupported:
            return _ProviderKeyOutcome(item, "failed", message=f"The connection test failed: {check.error}")
        listed = [model.id for model in check.models]
        models: list[str] | None = listed or None
        if provider_key.allowed_models:
            models = (
                []
                if check.discovery_unsupported
                else match_allowed_models(
                    cached_models_dev_catalog(),
                    provider,
                    [model.after for model in provider_key.allowed_models],
                    listed,
                )
            )
            if not models:
                return _ProviderKeyOutcome(item, "failed", message=_MODELS_UNMATCHED)
        key = await self._store_key(
            user, organization_id, provider=provider, base_name=provider_key.name, secret=secret, models=models
        )
        if not isinstance(key, OrgProviderKeyPublic):
            return _ProviderKeyOutcome(item, "failed", message=key)
        try:
            # A savepoint, so a conflict leaves what the session loaded (the caller, the plan) usable.
            async with self._uow.savepoint():
                await self._items.record(
                    run_id=run_id,
                    organization_id=organization_id,
                    source=SOURCE_OPENROUTER,
                    items=[ImportedItem(KIND_PROVIDER_KEY, source_id, str(key.id))],
                )
        except AccountImportConflictError:
            logger.info("A concurrent import recorded provider key %s first", item.id)
            winner = await self._discard_duplicate(user, organization_id, key.id, source_id)
            return _ProviderKeyOutcome(item, "already_imported", target_id=winner)
        except DATABASE_ERRORS as exc:
            # Unrecorded, the key would be stored again under another name on the next try.
            logger.warning("Recording imported provider key %s failed: %s", item.id, describe_database_error(exc))
            await self._discard_duplicate(user, organization_id, key.id, source_id)
            return _ProviderKeyOutcome(item, "failed", message=_NOT_RECORDED)
        return _ProviderKeyOutcome(item, "created", target_id=str(key.id))

    async def _discard_duplicate(
        self, user: User, organization_id: uuid.UUID, key_id: uuid.UUID, source_id: str
    ) -> str | None:
        """Remove a provider key this apply stored, and return the id an earlier import recorded, if any."""
        try:
            await self._org_provider_keys.archive_key_for_user(
                user=user, key_id=key_id, organization_id=organization_id
            )
            await self._org_provider_keys.delete_key_for_user(user=user, key_id=key_id, organization_id=organization_id)
        except TenancyError as exc:
            logger.warning("Removing a duplicate imported provider key failed: %s", type(exc).__name__)
        except DATABASE_ERRORS as exc:
            logger.warning("Removing a duplicate imported provider key failed: %s", describe_database_error(exc))
        async with self._uow:
            earlier = await self._items.imported_targets(
                organization_id, SOURCE_OPENROUTER, [(KIND_PROVIDER_KEY, source_id)]
            )
        return earlier.get((KIND_PROVIDER_KEY, source_id))

    async def _test_call(
        self,
        user: User,
        organization_id: uuid.UUID,
        plan: ImportPlan,
        created_keys: list[CreatedImportedKey],
        created_allowlist: list[str] | None,
        providers: list[_ProviderKeyOutcome],
    ) -> ImportTestCall:
        """A key for a test call and a model the plan's workspace reaches, spelled as the application sends it.

        The first key this apply created, or else an active one an earlier import of the account created there,
        so an apply that only adds a route still gets its first call. Its secret is not in the answer, so that
        call goes through the caller's session, held to the caller's own model list. Runs after the apply
        committed, so a failed lookup costs the test call, never the answer.
        """
        pricing_required = self._config.require_pricing
        try:
            key_item_id = created_keys[0].item_id if created_keys else await self._earlier_key(plan)
            if key_item_id is None:
                return ImportTestCall(pricing_required=pricing_required)
            if created_keys:
                # The list the new keys were minted with, which a later edit of the owner's does not change.
                allowlist = created_allowlist
            else:
                async with self._uow:
                    allowlist = await self._api_keys.user_allowlist(str(user.id))
        except DATABASE_ERRORS as exc:
            logger.warning("Finding a key for the import's test call failed: %s", describe_database_error(exc))
            return ImportTestCall(pricing_required=pricing_required)
        preferred = [
            model
            for entry in providers
            if entry.outcome in {"created", "already_imported"} and entry.item.provider_key is not None
            for model in (translation.after for translation in entry.item.provider_key.allowed_models)
        ]
        reached = _reachable_route(self._config, organization_id, plan.workspace_id, preferred, allowlist, str(user.id))
        test = ImportTestCall(key_item_id=key_item_id, existing_key=not created_keys, pricing_required=pricing_required)
        if reached is None:
            return test
        return test.model_copy(
            update={
                "model": reached.model.model,
                "priced": reached.model.priced,
                "provider": reached.model.provider,
                "offering": reached.offering,
                "only_route": reached.only_route,
            }
        )

    async def _earlier_key(self, plan: ImportPlan) -> str | None:
        """The item id of the first key an earlier import of this account created in the plan's workspace."""
        earlier = {
            item.existing_target_id: item.id
            for item in plan.items
            if item.kind == "key" and item.already_imported and item.existing_target_id is not None
        }
        if not earlier:
            return None
        summaries = await self._api_keys.summaries_in_workspace(plan.workspace_id, list(earlier))
        active = {summary.id for summary in summaries if summary.is_active}
        return next((item_id for key_id, item_id in earlier.items() if key_id in active), None)


@dataclass(frozen=True)
class _Route:
    model: ReachableModel
    offering: str
    only_route: bool


def _reachable_route(
    config: GatewayConfig,
    organization_id: uuid.UUID,
    workspace_id: uuid.UUID,
    preferred: list[str],
    allowlist: list[str] | None = None,
    user_id: str | None = None,
) -> _Route | None:
    """A model a key in ``workspace_id`` reaches, ``preferred`` first, then common cheap ones, priced routes first.

    Each model's route is its first offering the key may take, judged by the gates dispatch applies: the key's
    model list (``allowlist``, None for none), and the workspace's, so a provider key that is not active in that
    workspace, or does not serve the model there, does not count. A name an alias or a static policy claims,
    ``user_id``'s own included, is passed over, because dispatch resolves it that way rather than through the catalog.
    """
    deployment = current_selector_index().full
    candidates = [
        (model, resolve_catalog_offerings(model, organization_id=organization_id))
        for model in [*preferred, *_TEST_MODELS]
    ]
    candidates += [(model.id, model.offerings) for model in catalog_models(organization_id=organization_id)]
    unpriced: _Route | None = None
    for model, resolved in candidates:
        if claimed_target(config, model, user_id, workspace_id) is not None:
            continue
        offerings = [
            offering
            for offering in resolved
            if is_model_allowed(allowlist, offering) and _workspace_reaches(config, workspace_id, offering, deployment)
        ]
        if not offerings:
            continue
        provider = offerings[0].partition(":")[0]
        priced = offering_input_rate(offerings[0], organization_id=organization_id) is not None
        route = _Route(
            ReachableModel(model=model, provider=provider, priced=priced),
            offering=offerings[0],
            only_route=len(offerings) == 1,
        )
        if priced:
            return route
        unpriced = unpriced or route
    return unpriced


def _workspace_reaches(
    config: GatewayConfig, workspace_id: uuid.UUID, offering: str, deployment: frozenset[str]
) -> bool:
    """Whether a key in ``workspace_id`` reaches ``offering``: the workspace's gates let it, and a credential serves it.

    The deployment's own offerings and configured instances carry their credential; an organization's carry one
    only in a workspace where its key is active.
    """
    if not workspace_serves_target(config, workspace_id, offering):
        return False
    instance = offering.partition(":")[0]
    if offering in deployment or instance in config.providers:
        return True
    if org_key_slug_provider(instance, workspace_id) is not None:
        return True
    try:
        provider = LLMProvider(instance)
    except ValueError:
        return False
    return serves_on_organization_key(config, instance, provider, workspace_id=workspace_id)


def _free_names(name: str) -> list[str]:
    """``name``, then the names a key of the same provider takes when an unrelated key holds it."""
    return [name, *(f"{name} {n}" for n in range(2, _NAME_ATTEMPTS + 1))]


@dataclass(frozen=True)
class _Selection:
    keys: list[ImportPlanItem]
    budgets: list[ImportPlanItem]
    provider_keys: list[ImportPlanItem]


def _validate_selection(plan: ImportPlan, request: OpenRouterApplyRequest) -> _Selection:
    """The selected rows, in plan order, once checked against the plan.

    Raises:
        ImportSelectionInvalidError: a row the plan does not hold or cannot apply, a budget without its key,
            a secret for a row that is not a selected pasteable provider key, a secret for a provider key whose
            dropped restrictions were not acknowledged, or an acknowledgement for a row that is no provider key.
    """
    by_id = {item.id: item for item in plan.items}
    selected = set(request.selected_item_ids)
    for chosen in selected:
        item = by_id.get(chosen)
        if item is None:
            raise ImportSelectionInvalidError("The selection names a row this plan does not hold.")
        if not item.selectable:
            raise ImportSelectionInvalidError(f"{item.title} cannot be imported.")
        missing = [dependency for dependency in item.depends_on if dependency not in selected]
        if missing:
            raise ImportSelectionInvalidError(f"{item.title} needs its key selected too.")
    for secret_for in request.provider_key_secrets:
        item = by_id.get(secret_for)
        if (
            item is None
            or secret_for not in selected
            or item.provider_key is None
            or item.provider_key.fit != "pasteable"
        ):
            raise ImportSelectionInvalidError("A pasted secret names a row that is not a selected provider key.")
        if item.provider_key.restrictions_dropped and secret_for not in request.acknowledged_restrictions:
            raise ImportSelectionInvalidError(
                f"Confirm that {item.title} may serve every workspace in your Otari organization."
            )
    for acknowledged in request.acknowledged_restrictions:
        item = by_id.get(acknowledged)
        if item is None or item.provider_key is None:
            raise ImportSelectionInvalidError("An acknowledgement names a row that is not a provider key.")
    chosen_items = [item for item in plan.items if item.id in selected]
    return _Selection(
        keys=[item for item in chosen_items if item.kind == "key"],
        budgets=[item for item in chosen_items if item.kind == "budget"],
        provider_keys=[item for item in chosen_items if item.kind == "provider_key"],
    )


def _remaining(
    plan: ImportPlan,
    selection: _Selection,
    request: OpenRouterApplyRequest,
    providers: list[_ProviderKeyOutcome],
    results: list[ImportItemResult],
) -> list[RemainingItem]:
    titles = {item.id: item.title for item in plan.items}
    remaining = [
        RemainingItem(item_id=item.id, kind="provider_key", title=item.title, reason="secret_not_provided")
        for item in selection.provider_keys
        if item.id not in request.provider_key_secrets
    ]
    remaining += [
        RemainingItem(item_id=entry.item.id, kind="provider_key", title=entry.item.title, reason="failed")
        for entry in providers
        if entry.outcome == "failed"
    ]
    remaining += [
        RemainingItem(item_id=entry.item_id, kind="budget", title=titles[entry.item_id], reason="failed")
        for entry in results
        if entry.kind == "budget" and entry.outcome == "failed"
    ]
    remaining += [
        RemainingItem(item_id=item.id, kind="provider_key", title=item.title, reason="needs_settings")
        for item in plan.items
        if item.provider_key is not None and item.provider_key.fit == "needs_settings" and not item.already_imported
    ]
    return remaining
