import uuid
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, NamedTuple

from gateway.auth.models import hash_key, key_suffix
from gateway.core.config import GatewayConfig
from gateway.core.settings.api_keys import ApiKeyConfig, https_url_problem
from gateway.core.settings.tools import ToolKind
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.api_keys_exceptions import (
    AppKeyOwnerInactiveError,
    FederationIssuerInvalidError,
    FederationIssuerNotAllowedError,
    FederationRuleExistsError,
    FederationRuleLimitError,
    FederationRuleNotFoundError,
    KeyEnableRefusedError,
    KeyExpiryPastLimitError,
)
from gateway.log_config import logger
from gateway.models.api_keys import MAX_FEDERATION_RULES_PER_KEY, APIKey
from gateway.models.tenancy import User
from gateway.ports.api_key_format_port import ApiKeyFormatPort
from gateway.repositories.api_keys import ApiKeyRepositories
from gateway.schemas.api_keys import FederationRuleCreate, FederationRulePublic
from gateway.services.api_keys._declared import apply_declared_key, declared_key_to_write
from gateway.services.model_access import (
    KEY_MODELS_EXCEED_USER_DETAIL,
    KEY_TOOLS_EXCEED_USER_DETAIL,
    effective_tool_allowlist,
    is_allowlist_subset,
    is_model_allowed,
    is_tool_allowed,
    tool_not_allowed_detail,
    tools_within_user,
    validate_allowed_models,
    validate_allowed_tools,
)
from gateway.services.organizations import AccessLists, UserAccess
from gateway.types.key_scope import KeyScope, KeyScopeSet


def _utc_clock(moment: datetime) -> datetime:
    """SQLite stores a datetime's wall clock only, so an offset-less moment is read as UTC."""
    return moment.astimezone(UTC) if moment.tzinfo else moment.replace(tzinfo=UTC)


def _at_utc(moment: datetime | None) -> datetime | None:
    return None if moment is None else _utc_clock(moment)


def _lifetime_limit(created_at: datetime, days: int) -> datetime:
    return _utc_clock(created_at) + timedelta(days=days)


class KeySummary(NamedTuple):
    id: str
    name: str | None
    user_id: str | None
    is_active: bool


class KeyModels(NamedTuple):
    """A usable key's user, and the models it may call: None for all of them."""

    user_id: str
    allowed_models: list[str] | None


class ApiKeyService:
    def __init__(self, uow: UnitOfWork, repositories: ApiKeyRepositories, *, users: UserAccess) -> None:
        self._uow = uow
        self._keys = repositories.keys
        self._federation_rules = repositories.federation_rules
        self._users = users

    async def revoke_in_workspaces(self, workspace_ids: Collection[uuid.UUID]) -> None:
        async with self._uow:
            await self._keys.revoke_in_workspaces(workspace_ids)

    async def key(self, key_id: str) -> APIKey | None:
        async with self._uow:
            return await self._keys.get(key_id)

    async def get_workspace_id_for_key(self, key_id: str) -> uuid.UUID | None:
        return await self._keys.get_workspace_id_for_key(key_id)

    @staticmethod
    def lifetime_limit(config: GatewayConfig, created_at: datetime) -> datetime | None:
        days = config.max_api_key_lifetime_days
        return None if days is None else _lifetime_limit(created_at, days)

    @staticmethod
    def check_new_key_expiry(
        config: GatewayConfig, requested: datetime | None, *, created_at: datetime
    ) -> datetime | None:
        requested = _at_utc(requested)
        days = config.max_api_key_lifetime_days
        if days is None:
            return requested
        limit = _lifetime_limit(created_at, days)
        if requested is None or requested > limit:
            raise KeyExpiryPastLimitError(days, limit)
        return requested

    @staticmethod
    def check_expiry_update(config: GatewayConfig, key: APIKey, requested: datetime | None) -> datetime | None:
        """A key past its limit may only move its expiry earlier, and a key with an expiry cannot
        have it cleared.
        """
        requested = _at_utc(requested)
        days = config.max_api_key_lifetime_days
        current = _at_utc(key.expires_at)
        if days is None or (requested is None and current is None):
            return requested
        if current is None:
            latest = _lifetime_limit(datetime.now(UTC), days)
            if requested is not None and requested > latest:
                raise KeyExpiryPastLimitError(days, latest, bound="now")
            return requested
        limit = _lifetime_limit(key.created_at, days)
        latest = max(limit, current)
        if requested is None or requested > latest:
            raise KeyExpiryPastLimitError(days, latest, bound="held" if latest > limit else "creation")
        return requested

    async def owner_holds_any_key(self, user_id: uuid.UUID) -> bool:
        return await self._keys.owner_holds_any(str(user_id))

    async def issue_app_key(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        client_id: str,
        app_name: str,
        scopes: Iterable[KeyScope],
        key_format: ApiKeyFormatPort,
        expires_at: datetime | None = None,
        accept_client_user: bool = False,
    ) -> tuple[str, str]:
        held = KeyScopeSet.checked(scopes, is_service_key=False).member_grantable()
        if not await self._users.ensure_app_key_owner(str(user.id), user.full_name or user.email or "OAuth app user"):
            raise AppKeyOwnerInactiveError
        key = key_format.mint()
        key_id = str(uuid.uuid4())
        await self._keys.issue_app_key(
            key_id=key_id,
            key_hash=hash_key(key),
            prefix=key_format.fingerprint(key),
            suffix=key_suffix(key),
            name=f"{app_name} (OAuth)",
            user_id=str(user.id),
            workspace_id=workspace_id,
            client_id=client_id,
            scopes=held,
            expires_at=expires_at,
            # Only ever an explicit "accept": an app that does not ask inherits the deployment's setting.
            reject_user_mismatch=False if accept_client_user else None,
        )
        return key, key_id

    async def revoke_key_by_token(self, token: str) -> None:
        async with self._uow:
            await self._keys.revoke_by_hash(hash_key(token))

    async def get_key_ids_in_workspaces(self, workspace_ids: Sequence[uuid.UUID]) -> list[str]:
        return await self._keys.get_key_ids_in_workspaces(workspace_ids)

    async def key_names(
        self, key_ids: Collection[str], *, workspace_ids: Collection[uuid.UUID] | None
    ) -> dict[str, str | None]:
        async with self._uow:
            return await self._keys.names_by_id(key_ids, workspace_ids=workspace_ids)

    async def summaries_in_workspace(
        self, workspace_id: uuid.UUID, key_ids: Collection[str] | None = None
    ) -> list[KeySummary]:
        async with self._uow:
            rows = await self._keys.summaries_in_workspace(workspace_id, key_ids)
        return [KeySummary(*row) for row in rows]

    async def models_of_keys_holding(self, workspace_id: uuid.UUID, scopes: Collection[KeyScope]) -> list[KeyModels]:
        """Every key of the workspace that works now and holds all these scopes."""
        async with self._uow:
            keys = [
                (user_id, models)
                for user_id, models, held in await self._keys.usable_in_workspace(workspace_id, datetime.now(UTC))
                if all(scope in held for scope in scopes)
            ]
            users = await self._users.usable_lists({user_id for user_id, _models in keys})
        return [
            KeyModels(user_id, users[user_id].models if models is None else models)
            for user_id, models in keys
            if user_id in users
        ]

    async def owners_in_workspace(self, workspace_id: uuid.UUID, user_ids: Collection[str]) -> set[str]:
        async with self._uow:
            return await self._keys.owners_in_workspace(workspace_id, user_ids)

    async def keys_defaulting_end_users_to(self, budget_id: str) -> list[str]:
        return await self._keys.names_defaulting_end_users_to(budget_id)

    async def forget_end_user_budget(self, budget_id: str) -> None:
        await self._keys.remove_end_user_budget(budget_id)

    async def apply_declared_key(
        self,
        config_name: str,
        spec: ApiKeyConfig,
        *,
        owner: str,
        declared_names: Collection[str],
        end_user_budget_ids: list[str] | None,
        workspace_id: uuid.UUID,
        fingerprint: Callable[[str], str],
    ) -> tuple[str, bool]:
        return await apply_declared_key(
            self._keys,
            config_name,
            spec,
            owner=owner,
            declared_names=declared_names,
            end_user_budget_ids=end_user_budget_ids,
            workspace_id=workspace_id,
            fingerprint=fingerprint,
        )

    async def declared_key_to_write(self, config_name: str, spec: ApiKeyConfig) -> APIKey | None:
        return await declared_key_to_write(self._keys, config_name, spec)

    async def release_undeclared_keys(self, declared_names: Collection[str]) -> list[str]:
        return await self._keys.release_config_names(declared_names)

    async def add_federation_rule(
        self,
        api_key_id: str,
        rule: FederationRuleCreate,
        *,
        allowed_issuers: Collection[str],
        member_managed: bool = False,
    ) -> FederationRulePublic:
        """Members' rules are left out of the ambiguity check, so a member cannot block an
        operator's rule.
        """
        if member_managed:
            problem = https_url_problem(rule.issuer)
            if problem is not None:
                raise FederationIssuerInvalidError(rule.issuer, problem)
        elif rule.issuer not in allowed_issuers:
            raise FederationIssuerNotAllowedError(rule.issuer)
        async with self._uow:
            if await self._federation_rules.count_for_key(api_key_id) >= MAX_FEDERATION_RULES_PER_KEY:
                raise FederationRuleLimitError(MAX_FEDERATION_RULES_PER_KEY)
            find = (
                self._federation_rules.find_member_rule if member_managed else self._federation_rules.find_conflicting
            )
            existing = await find(
                api_key_id=api_key_id,
                issuer=rule.issuer,
                audience=rule.audience,
                subject=rule.subject,
                email=rule.email,
            )
            if existing is not None:
                raise FederationRuleExistsError
            row = await self._federation_rules.add(
                rule_id=str(uuid.uuid4()),
                api_key_id=api_key_id,
                issuer=rule.issuer,
                audience=rule.audience,
                subject=rule.subject,
                email=rule.email,
                member_managed=member_managed,
            )
            return FederationRulePublic.from_model(row)

    async def list_federation_rules(self, api_key_id: str) -> list[FederationRulePublic]:
        async with self._uow:
            rows = await self._federation_rules.list_for_key(api_key_id)
            return [FederationRulePublic.from_model(row) for row in rows]

    async def delete_federation_rule(self, api_key_id: str, rule_id: str) -> None:
        async with self._uow:
            row = await self._federation_rules.get_for_key(api_key_id, rule_id)
            if row is None:
                raise FederationRuleNotFoundError(rule_id)
            await self._federation_rules.delete(row)

    async def update_owned(
        self,
        config: GatewayConfig,
        key: APIKey,
        changes: Mapping[str, Any],
        *,
        owner_id: str,
        organization_id: uuid.UUID | None = None,
        key_slugs: Collection[str] = (),
    ) -> None:
        """Re-reads the key under its row lock, so an operator's later switch-off or narrowing is
        kept rather than written over.
        """
        async with self._uow:
            await self._keys.reload_locked(key)
            if changes.get("is_active") is True and key.disabled_reason is not None:
                raise KeyEnableRefusedError(key.disabled_reason)
            if "scopes" in changes:
                changes["scopes"].member_grantable(key.scopes)
            if "expires_at" in changes:
                changes = {**changes, "expires_at": self.check_expiry_update(config, key, changes["expires_at"])}
            stored = AccessLists(key.allowed_models, key.allowed_tools)
            access = await self.check_access_lists(
                config,
                AccessLists(changes.get("allowed_models", stored.models), changes.get("allowed_tools", stored.tools)),
                stored=stored,
                owner_id=owner_id,
                workspace_id=key.workspace_id,
                organization_id=organization_id,
                key_slugs=key_slugs,
            )
            for column, value in changes.items():
                setattr(key, column, value)
            key.allowed_models = access.models
            key.allowed_tools = access.tools

    async def check_access_lists(
        self,
        config: GatewayConfig,
        requested: AccessLists,
        *,
        stored: AccessLists,
        owner_id: str | None,
        workspace_id: uuid.UUID | None = None,
        organization_id: uuid.UUID | None = None,
        key_slugs: Collection[str] = (),
    ) -> AccessLists:
        """A list sent back unchanged is not rechecked, so a tool deleted since does not refuse an
        unrelated edit.
        """
        models_changed = requested.models != stored.models
        tools_changed = requested.tools != stored.tools
        owner = None
        if owner_id is not None and (models_changed or tools_changed):
            async with self._uow:
                owner = await self._users.lists(owner_id)
        checked = AccessLists(
            validate_allowed_models(
                config,
                requested.models,
                workspace_id=workspace_id,
                organization_id=organization_id,
                within=owner.models if owner is not None else None,
                key_slugs=key_slugs,
            )
            if models_changed
            else stored.models,
            validate_allowed_tools(config, requested.tools) if tools_changed else stored.tools,
        )
        if owner is None:
            return checked
        tool_keys = config.legacy_search_tool_keys()
        if models_changed and not is_allowlist_subset(checked.models, owner.models, tool_keys=tool_keys):
            raise ValueError(KEY_MODELS_EXCEED_USER_DETAIL)
        if tools_changed and not tools_within_user(
            config, checked.tools, user_tools=owner.tools, user_models=owner.models
        ):
            raise ValueError(KEY_TOOLS_EXCEED_USER_DETAIL)
        return checked

    async def tool_refusal(
        self, config: GatewayConfig, api_key: APIKey | None, *, kind: ToolKind, provider: str, tool: str
    ) -> str | None:
        if api_key is None:
            return None
        allowed, owner = await self._tool_access(config, api_key)
        if is_tool_allowed(allowed, tool):
            return None
        legacy_models: list[list[str]] = []
        if api_key.allowed_tools is None and owner.tools is None:
            legacy_models = [models for models in (api_key.allowed_models, owner.models) if models is not None]
        return tool_not_allowed_detail(tool, f"{provider}:{tool}", legacy_models, kind=kind)

    async def tool_allowlist(self, config: GatewayConfig, api_key: APIKey) -> list[str] | None:
        allowed, _owner = await self._tool_access(config, api_key)
        return allowed

    async def _tool_access(self, config: GatewayConfig, api_key: APIKey) -> tuple[list[str] | None, AccessLists]:
        owner = AccessLists(None, None)
        if api_key.allowed_tools is None and api_key.user_id is not None:
            async with self._uow:
                owner = await self._users.lists(api_key.user_id) or owner
        allowed = effective_tool_allowlist(
            config,
            key_tools=api_key.allowed_tools,
            key_models=api_key.allowed_models,
            user_tools=owner.tools,
            user_models=owner.models,
        )
        return allowed, owner

    async def pin_before_user_grant(
        self, config: GatewayConfig, user_id: str, *, before: AccessLists, user_tools: list[str] | None
    ) -> None:
        """Pinned first: once the user has ``user_tools``, a key reading tools off its model list
        would inherit them and widen.
        """
        if before.tools is not None or user_tools is None:
            return
        async with self._uow:
            for key in await self._keys.keys_reading_tools_off_models(user_id):
                current = effective_tool_allowlist(
                    config, key_tools=None, key_models=key.allowed_models, user_tools=None, user_models=before.models
                )
                key.allowed_tools = [name for name in current or [] if is_tool_allowed(user_tools, name)]

    async def warn_about_legacy_tool_grants(self, config: GatewayConfig) -> None:
        legacy = config.legacy_search_tool_keys()
        if not legacy:
            return
        named: set[str] = set()
        wildcard_only: set[str] = set()

        def grants(lists: Iterable[AccessLists]) -> int:
            count = 0
            for access in lists:
                if access.tools is not None or not access.models:
                    continue
                hit = legacy.intersection(access.models)
                wildcard_only.update(key for key in legacy - hit if is_model_allowed(access.models, key))
                if hit:
                    named.update(hit)
                    count += 1
            return count

        async with self._uow:
            users = await self._users.live_lists()
            key_lists = await self._keys.access_lists()
        users_with_tools = {user_id for user_id, access in users.items() if access.tools is not None}
        keys = grants(
            AccessLists(models, tools) for user_id, models, tools in key_lists if user_id not in users_with_tools
        )
        user_count = grants(users.values())
        message: list[str] = []
        if keys or user_count:
            message.append(
                f"{keys} API key(s) and {user_count} user(s) grant search tools through allowed_models entries "
                f"({', '.join(sorted(named))}). These still work but are deprecated: name the tools in allowed_tools "
                "instead."
            )
        if wildcard_only:
            message.append(
                "Search tools some keys or users reached only through an allowed_models wildcard "
                f"({', '.join(sorted(wildcard_only))}) are no longer granted that way; name them in allowed_tools."
            )
        if message:
            logger.warning(" ".join(message))
