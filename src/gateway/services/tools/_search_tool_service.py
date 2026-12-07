"""The search and fetch instances an operator stores through the dashboard.

Each use case reads or writes the ``search_tool_credentials`` rows in a block
of its own, then hands what it read to this worker's overlay
(``_search_tool_overlay``). The request path reads the config's instance maps
synchronously, so a write takes effect at once on the worker that served it,
and on the others within the refresh interval.
"""

import uuid
from collections.abc import Awaitable, Callable, Mapping
from decimal import Decimal
from typing import Any, NamedTuple, Protocol

from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.settings.tools import (
    BUILTIN_FETCH,
    BUILTIN_FETCH_PROVIDER,
    ToolInstance,
    ToolKind,
    normalized_fetch_tool,
)
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.tools_exceptions import (
    SearchToolAlreadyStoredError,
    SearchToolChangedError,
    SearchToolKeyUnstorableError,
    SearchToolOptionsUnreadableError,
    StoredSearchToolNotFoundError,
)
from gateway.log_config import logger
from gateway.models.secret_fields import restore_is_unsafe, restore_redacted_values
from gateway.models.tools import SearchToolCredential
from gateway.repositories.tools import SearchToolConflict, SearchToolRepository
from gateway.schemas.tools import (
    ConfigSearchToolSchema,
    CreatedSearchToolSchema,
    CreateSearchToolRequest,
    ListedSearchToolSchema,
    ReencryptSearchToolsResponse,
    SearchToolCatalogEntry,
    SearchToolCatalogResponse,
    SearchToolsResponse,
    SearchToolTestRequest,
    StoredSearchToolSchema,
    ToolPriceSource,
    UpdateSearchToolRequest,
)
from gateway.services.model_access import is_tool_allowed
from gateway.services.runtime_settings_service import SettingValue
from gateway.services.secret_box import (
    SecretBoxUnavailableError,
    SecretDecryptionError,
    decrypt_mapping,
    decrypt_secret,
    encrypt_mapping,
    encrypt_secret,
    readable_mapping,
)
from gateway.services.tool_settings_service import WEB_SEARCH_DEFAULT_TOOL, apply_override
from gateway.services.tools._search_tool_connection import instance_to_test, unsaved_instance_to_test
from gateway.services.tools._search_tool_overlay import (
    apply_at_startup,
    apply_stored_rows,
    apply_stored_tools,
    config_file_tools,
    record_read_settings,
    report_startup,
    reset_search_tool_cache,
    stored_tool_names,
)
from gateway.services.tools._search_tool_writes import (
    blank_api_key_problem,
    check_kind_unchanged,
    check_tool_entry,
    check_tool_name_is_free,
    check_tool_write,
    default_to_pin,
)
from gateway.services.tools._web_search import (
    direct_search_rate_key,
    servable_direct_search_instances,
    unnamed_direct_search_tool,
)
from gateway.types.tool_charges import RateKey, instance_rate_key

# The runtime tool settings as stored, every valid one.
ReadToolSettings = Callable[[], Awaitable[dict[str, SettingValue]]]
# Validate one runtime tool setting and stage it in the caller's transaction; returns the normalized value.
StageToolSetting = Callable[[str, SettingValue], Awaitable[SettingValue]]


class ToolRateInForce(NamedTuple):
    """The rate one call of a search or fetch tool settles at on the deployment's own account."""

    #: USD per call.
    unit_rate: Decimal
    #: The rate is stored under the tool's old ``<provider>:<name>`` key.
    under_old_key: bool


# The rate in force for an instance's rate key, or None when no row prices it: the organization's override
# when one is named and has one, else the deployment's price list.
ReadToolRate = Callable[[RateKey, uuid.UUID | None], Awaitable[ToolRateInForce | None]]


class SearchCatalogCaller(Protocol):
    """An API key reading the search tool catalog: what its workspace and its own lists let it name."""

    async def web_search_allowed(self) -> bool:
        """Whether the key's workspace allows web search."""
        ...

    async def tool_allowlist(self) -> list[str] | None:
        """The search tools the key may name, as a direct search decides; ``None`` for every one."""
        ...


def _listed_fetch_tool(entry: Mapping[str, Any]) -> str | None:
    """A ``config.yml`` search entry's ``fetch_tool`` as the instance reads it."""
    fetch_tool = entry.get("fetch_tool")
    return (normalized_fetch_tool(fetch_tool) or None) if isinstance(fetch_tool, str) else None


def _encrypted_key(api_key: str | None) -> tuple[str | None, str | None]:
    """The ciphertext and last four characters to store for ``api_key``, or two Nones to clear it.

    Raises:
        SearchToolKeyUnstorableError: ``OTARI_SECRET_KEY`` is missing or invalid.
    """
    if not api_key:
        return None, None
    try:
        return encrypt_secret(api_key), api_key[-4:]
    except SecretBoxUnavailableError as exc:
        raise SearchToolKeyUnstorableError(str(exc)) from None


def _resealed(ciphertext: str | None) -> str | None:
    """The same secret sealed again under the primary key. Nothing stays nothing."""
    return None if ciphertext is None else encrypt_secret(decrypt_secret(ciphertext))


def _is_decryptable(row: SearchToolCredential) -> bool:
    """Whether the row's stored secrets can be read with the current OTARI_SECRET_KEY."""
    try:
        if row.encrypted_api_key:
            decrypt_secret(row.encrypted_api_key)
        decrypt_mapping(row.encrypted_options)
    except (SecretBoxUnavailableError, SecretDecryptionError):
        return False
    return True


def _encrypted_options(options: dict[str, Any] | None) -> str | None:
    """The ciphertext to store for ``options``, or None to clear them.

    Raises:
        SearchToolKeyUnstorableError: ``OTARI_SECRET_KEY`` is missing or invalid.
    """
    try:
        return encrypt_mapping(options or None)
    except SecretBoxUnavailableError as exc:
        raise SearchToolKeyUnstorableError(str(exc)) from None


class SearchToolService:
    """Configure the deployment's stored search and fetch instances, and keep this worker's overlay of them."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        config: GatewayConfig,
        tools: SearchToolRepository,
        read_settings: ReadToolSettings,
        stage_setting: StageToolSetting,
        read_rate: ReadToolRate,
    ) -> None:
        """Bind the unit of work and the collaborators this service composes.

        ``read_settings`` and ``stage_setting`` reach the runtime tool settings,
        and ``read_rate`` the price list, whose modules take the session: the
        builder binds them to the session ``uow`` runs on, so they read and
        write inside this service's blocks.
        """
        self.uow = uow
        self.config = config
        self.tools = tools
        self.read_settings = read_settings
        self.stage_setting = stage_setting
        self.read_rate = read_rate

    async def list_tools(self, kind: ToolKind) -> SearchToolsResponse:
        """Every stored instance of ``kind`` beside every config-file one, ``builtin_fetch`` first among fetch ones."""
        from_config = config_file_tools(self.config, kind)
        async with self.uow:
            stored = await self.tools.list_by_kind(kind)
            # One price lookup per tool: the price list resolves one tool's rate
            # keys per call, and a deployment lists a handful of tools.
            listed: list[ListedSearchToolSchema] = []
            for row in stored:
                per_call, source = await self._price(kind, row.name, row.provider, set_in_config=False)
                listed.append(
                    ListedSearchToolSchema.from_model(
                        row,
                        options=readable_mapping(row.encrypted_options),
                        decryptable=_is_decryptable(row),
                        shadows_config=row.name in from_config,
                        price_per_call=per_call,
                        price_source=source,
                    )
                )
            stored_names = {row.name for row in stored}
            configured: list[ConfigSearchToolSchema] = []
            if kind == "fetch":
                per_call, source = await self._price(kind, BUILTIN_FETCH, BUILTIN_FETCH_PROVIDER, set_in_config=False)
                configured.append(
                    ConfigSearchToolSchema(
                        name=BUILTIN_FETCH,
                        kind=kind,
                        provider=BUILTIN_FETCH_PROVIDER,
                        has_api_key=False,
                        price_per_call=per_call,
                        price_source=source,
                    )
                )
            for name, entry in sorted(from_config.items()):
                provider = str(entry.get("provider") or name)
                shadowed = name in stored_names
                # A start writes the price_per_call of an entry no stored tool shadows.
                set_in_config = not shadowed and entry.get("price_per_call") is not None
                per_call, source = await self._price(kind, name, provider, set_in_config=set_in_config)
                configured.append(
                    ConfigSearchToolSchema(
                        name=name,
                        kind=kind,
                        provider=provider,
                        fetch_tool=_listed_fetch_tool(entry) if kind == "search" else None,
                        api_base=entry.get("api_base"),
                        has_api_key=bool(entry.get("api_key")),
                        shadowed=shadowed,
                        price_per_call=per_call,
                        price_source=source,
                    )
                )
        return SearchToolsResponse(stored=listed, config=configured)

    async def catalog(
        self, organization_id: uuid.UUID | None, caller: SearchCatalogCaller | None, *, skip: int, limit: int
    ) -> SearchToolCatalogResponse:
        """The page of search tools ``caller`` may name in a direct search, each priced for ``organization_id``.

        ``caller`` is ``None`` for the master key or a dashboard session, which see the deployment's list.
        An API key sees nothing when its workspace has web search off, and otherwise only the tools a
        direct search would not refuse it with ``403``.
        """
        servable = servable_direct_search_instances(self.config)
        if caller is not None:
            if not await caller.web_search_allowed():
                return SearchToolCatalogResponse(data=[])
            allowlist = await caller.tool_allowlist()
            servable = [instance for instance in servable if is_tool_allowed(allowlist, instance.name)]
        default = unnamed_direct_search_tool(self.config)
        entries: list[SearchToolCatalogEntry] = []
        async with self.uow:
            for instance in servable[skip : skip + limit]:
                rate = await self.read_rate(direct_search_rate_key(self.config, instance.name), organization_id)
                entries.append(
                    SearchToolCatalogEntry(
                        id=instance.name,
                        provider=instance.provider,
                        label=instance.provider.capitalize(),
                        price_per_call=float(rate.unit_rate) if rate is not None else None,
                        default=instance.name == default,
                    )
                )
        return SearchToolCatalogResponse(data=entries)

    async def create(self, request: CreateSearchToolRequest) -> CreatedSearchToolSchema:
        """Store a search or fetch instance, pinning the in-loop default first when it adds a second one.

        Raises:
            SearchToolRefusedError: the instance rules refuse the instance.
            SearchToolAlreadyStoredError: a stored instance has the name, or another create won a race.
            SearchToolKeyUnstorableError: a key came without a usable ``OTARI_SECRET_KEY``.
        """
        name = request.name.strip()
        kind = request.kind
        entry = request.to_entry()
        check_tool_entry(name, entry, kind=kind, inherited_api_base=self.config.web_search_url)
        async with self.uow:
            # Another replica may have stored an instance this one would clash with or
            # name, or the default setting the pin below reads.
            await self._reload_stored_tools()
            check_tool_write(
                self.config,
                name,
                entry,
                kind=kind,
                sets_name=True,
                sets_options=request.options is not None,
                sets_fetch_tool=True,
            )
            check_tool_name_is_free(self.config, name, kind)
            conflict = f"A stored {kind} tool '{name}' already exists; use PATCH to update it."
            if await self.tools.get(name) is not None:
                raise SearchToolAlreadyStoredError(conflict)
            pinned = default_to_pin(self.config, name, stored_names=stored_tool_names()) if kind == "search" else None
            if pinned is not None:
                # The default's row can collide too, with another create pinning at the same time.
                conflict = (
                    f"'{name}' was not stored: a stored tool of that name exists, or another create changed the "
                    "search instances at the same time. Reload and retry."
                )
                # Staged before the row, so the row's flush writes both and a
                # collision on either is this create's one conflict.
                await self.stage_setting(WEB_SEARCH_DEFAULT_TOOL, pinned.name)
            encrypted_api_key, last4 = _encrypted_key(request.api_key)
            try:
                row = await self.tools.insert(
                    name=name,
                    kind=kind,
                    provider=request.provider,
                    fetch_tool=entry["fetch_tool"],
                    api_base=request.api_base,
                    timeout_seconds=request.timeout,
                    encrypted_options=_encrypted_options(restore_redacted_values(request.options, None)),
                    encrypted_api_key=encrypted_api_key,
                    last4=last4,
                )
            except SearchToolConflict:
                raise SearchToolAlreadyStoredError(conflict) from None
        if pinned is not None:
            apply_override(self.config, WEB_SEARCH_DEFAULT_TOOL, pinned.name)
            logger.info("Set web_search_default_tool to '%s' before adding a second search instance", pinned.name)
        shadows_config = name in config_file_tools(self.config, kind)
        if shadows_config:
            logger.warning(
                "Stored %s tool '%s' shadows the config.yml entry of the same name; the stored entry now wins.",
                kind,
                name,
            )
        await self._apply_write(f"writing '{name}'")
        return CreatedSearchToolSchema(
            **row.to_public_dict(readable_mapping(row.encrypted_options)),
            shadows_config=shadows_config,
            pinned_web_search_default_tool=pinned.name if pinned is not None else None,
            notice=pinned.notice if pinned is not None else None,
        )

    async def update(self, name: str, request: UpdateSearchToolRequest) -> StoredSearchToolSchema:
        """Update a stored instance under a row lock: an omitted field is kept, an explicit ``null`` clears it.

        Raises:
            StoredSearchToolNotFoundError: no stored instance has the name.
            SearchToolChangedError: ``expected_updated_at`` is not the stored version.
            SearchToolRefusedError: the instance rules refuse the result, or a change of kind.
            SearchToolKeyUnstorableError: a key came without a usable ``OTARI_SECRET_KEY``.
        """
        async with self.uow:
            existing = await self.tools.get_for_update(name)
            if existing is None:
                raise StoredSearchToolNotFoundError(f"No stored search tool '{name}'.")
            kind: ToolKind = "fetch" if existing.kind == "fetch" else "search"
            check_kind_unchanged(name, kind, request.kind)
            if request.expected_updated_at is not None:
                current = existing.updated_at.isoformat() if existing.updated_at else None
                if current != request.expected_updated_at:
                    raise SearchToolChangedError()

            # Distinguish "field omitted" (keep) from "field set to null" (clear), then
            # validate the instance as it will be after the patch.
            sent = request.model_fields_set
            stored_options = readable_mapping(existing.encrypted_options)
            fetch_tool = normalized_fetch_tool(request.fetch_tool) if request.fetch_tool is not None else None
            # An explicit null provider is meaningless (the column is non-null), so it
            # keeps the stored provider.
            sets_provider = "provider" in sent and bool(request.provider)
            merged: dict[str, Any] = {
                "provider": request.provider if sets_provider else existing.provider,
                "fetch_tool": fetch_tool if "fetch_tool" in sent else existing.fetch_tool,
                "api_base": request.api_base if "api_base" in sent else existing.api_base,
                "timeout": request.timeout if "timeout" in sent else existing.timeout_seconds,
                "options": request.options if "options" in sent else stored_options,
                # Only presence matters to the validator, and the stored key is never
                # decrypted here just to re-validate it.
                "api_key": request.api_key if "api_key" in sent else existing.encrypted_api_key,
            }
            check_tool_entry(name, merged, kind=kind, inherited_api_base=self.config.web_search_url)
            sets_fetch_tool = "fetch_tool" in sent
            if sets_fetch_tool and merged["fetch_tool"] is not None:
                # The fetch instance it names may have been stored through another replica.
                apply_stored_rows(self.config, await self.tools.list_committed())
            check_tool_write(
                self.config,
                name,
                merged,
                kind=kind,
                sets_name=False,
                sets_options="options" in sent or merged["provider"] != existing.provider,
                sets_fetch_tool=sets_fetch_tool,
            )

            changes: dict[str, Any] = {}
            if sets_provider:
                changes["provider"] = request.provider
            if sets_fetch_tool:
                changes["fetch_tool"] = merged["fetch_tool"]
            if "api_base" in sent:
                changes["api_base"] = request.api_base
            if "timeout" in sent:
                changes["timeout_seconds"] = request.timeout
            if "options" in sent:
                # A value echoed back as the mask keeps the stored one.
                if restore_is_unsafe(stored_options, request.options, sealed=existing.encrypted_options is not None):
                    raise SearchToolOptionsUnreadableError
                stored_options = restore_redacted_values(request.options, stored_options) or None
                changes["encrypted_options"] = _encrypted_options(stored_options)
            if "api_key" in sent:
                changes["encrypted_api_key"], changes["last4"] = _encrypted_key(request.api_key)
            row = await self.tools.update(existing, changes)
        await self._apply_write(f"writing '{name}'")
        return StoredSearchToolSchema.from_model(
            row, options=stored_options, shadows_config=name in config_file_tools(self.config, kind)
        )

    async def delete(self, name: str) -> None:
        """Delete a stored instance. A config-file one, or ``builtin_fetch``, cannot be deleted here.

        Raises:
            StoredSearchToolNotFoundError: no stored instance has the name.
        """
        async with self.uow:
            row = await self.tools.get(name)
            if row is None:
                raise StoredSearchToolNotFoundError(self._not_stored(name))
            await self.tools.delete(row)
        await self._apply_write(f"writing '{name}'")

    async def reencrypt(self) -> ReencryptSearchToolsResponse:
        """Re-encrypt every stored secret with the current primary OTARI_SECRET_KEY.

        Both the key and the provider options, because a rotation that left
        either behind would break the row once the retired key is dropped.

        A secret the configured key set cannot decrypt is left untouched and
        counted as unreadable. A row an edit changed mid-rotation is counted as
        skipped: whoever wrote it already encrypted it with the primary key.

        Raises:
            SearchToolKeyUnstorableError: ``OTARI_SECRET_KEY`` is missing or invalid.
        """
        reencrypted = 0
        unreadable = 0
        skipped = 0
        async with self.uow:
            try:
                for row in await self.tools.list_encrypted():
                    expected = (row.encrypted_api_key, row.encrypted_options)
                    try:
                        replacement = (_resealed(expected[0]), _resealed(expected[1]))
                    except SecretDecryptionError:
                        unreadable += 1
                        continue
                    if await self.tools.swap_ciphertexts(row.name, expected=expected, replacement=replacement):
                        reencrypted += 1
                    else:
                        skipped += 1
            except SecretBoxUnavailableError as exc:
                raise SearchToolKeyUnstorableError(str(exc)) from None
        await self._apply_write("re-encrypting keys")
        return ReencryptSearchToolsResponse(reencrypted=reencrypted, unreadable=unreadable, skipped=skipped)

    async def refresh_rows(self) -> set[str]:
        """Reload the stored rows, apply them, and return shadowed names.

        The rows only. A write to the tool settings reloads them to check a default
        against, and must not re-apply the stored settings it is about to replace.
        """
        async with self.uow:
            rows = await self.tools.list_committed()
        return apply_stored_rows(self.config, rows)

    async def refresh(self) -> set[str]:
        """Reload the stored rows and the runtime tool settings, apply both, and return shadowed names."""
        async with self.uow:
            return await self._reload_stored_tools()

    def refuse_blank_api_keys(self) -> None:
        """Refuse to start on a configured search or fetch tool whose ``api_key`` came out blank.

        Run at boot before the stored tools load, so only config-file entries
        are read, as a write through the API is refused the same way.

        Raises:
            ValueError: every such tool, by name.
        """
        configured: tuple[tuple[ToolKind, Mapping[str, Any]], ...] = (
            ("search", self.config.search_tools),
            ("fetch", self.config.fetch_tools),
        )
        problems = [
            problem
            for kind, tools in configured
            for name, entry in tools.items()
            if isinstance(entry, Mapping) and (problem := blank_api_key_problem(kind, name, entry))
        ]
        if problems:
            raise ValueError("; ".join(problems))

    async def load_at_startup(self) -> bool:
        """Prime the overlay so the first request does not race the first refresh, and return whether it did.

        A failure here is logged and the start goes on: stored tools are an
        addition to the config ones, and a gateway that serves every config-file
        search tool is better than one that refuses to start because a
        credential load failed.
        """
        reset_search_tool_cache()
        try:
            async with self.uow:
                rows = await self.tools.list_committed()
                overrides = await self.read_settings()
            shadowed = apply_at_startup(self.config, rows)
            record_read_settings(overrides)
        except DATABASE_ERRORS as exc:
            # By class only: a database error's message can carry the row it read.
            logger.error(
                "Failed to load stored search tools (%s); continuing with config search tools only",
                describe_database_error(exc),
            )
            report_startup(self.config, set())
            return False
        except Exception:
            logger.exception("Failed to load stored search tools; continuing with config search tools only")
            report_startup(self.config, set())
            return False
        report_startup(self.config, shadowed)
        return True

    async def instance_to_test(self, name: str) -> tuple[ToolInstance, Mapping[str, Any]]:
        """The configured or stored instance called ``name``, after reloading the rows another replica may have stored.

        Raises:
            SearchToolNotFoundError: no instance has the name.
        """
        try:
            await self.refresh_rows()
        except DATABASE_ERRORS:
            logger.warning("Search tool overlay refresh failed before testing '%s'; testing the loaded one", name)
        return instance_to_test(self.config, name)

    def unsaved_instance_to_test(self, request: SearchToolTestRequest) -> tuple[ToolInstance, Mapping[str, Any]]:
        """The instance a create request describes, held to the create's checks against the instances loaded here.

        Raises:
            SearchToolRefusedError: the create's checks refuse it.
        """
        entry = request.to_entry()
        return unsaved_instance_to_test(self.config, request.name.strip(), entry, kind=request.kind), entry

    async def _price(
        self, kind: ToolKind, name: str, provider: str, *, set_in_config: bool
    ) -> tuple[float | None, ToolPriceSource]:
        """What one call of a tool costs on the deployment's own account in USD, and which row says so.

        ``set_in_config`` marks a tool whose own row each start writes from its ``price_per_call``.
        """
        rate = await self.read_rate(instance_rate_key(kind, name, provider), None)
        if rate is None:
            return None, "none"
        if rate.under_old_key:
            return float(rate.unit_rate), "old_key"
        return float(rate.unit_rate), "config" if set_in_config else "own"

    async def _reload_stored_tools(self) -> set[str]:
        """Read the stored rows and the runtime tool settings, apply both, and return shadowed names.

        Runs in the caller's block, so both are read in one transaction, the rows
        first: a create that adds a second search instance stores the default
        naming the first in the same commit, so a read between the two statements
        gets at worst that default with the rows before the create, never the
        second row without the default.
        """
        rows = await self.tools.list_committed()
        return apply_stored_tools(self.config, rows, await self.read_settings())

    async def _apply_write(self, what: str) -> None:
        """Make a committed change take effect on this worker.

        The write is already committed, so a refresh failure is logged and the
        call succeeds; other workers converge within the refresh interval.
        """
        try:
            await self.refresh_rows()
        except DATABASE_ERRORS:
            logger.warning("Search tool overlay refresh failed after %s; converges within TTL", what)

    def _not_stored(self, name: str) -> str:
        """Why no stored instance called ``name`` can be deleted, naming the one the API cannot change."""
        if name in config_file_tools(self.config, "search"):
            return f"Search tool '{name}' is defined in the config file and cannot be deleted through the API."
        if name in config_file_tools(self.config, "fetch"):
            return f"Fetch tool '{name}' is defined in the config file and cannot be deleted through the API."
        if name == BUILTIN_FETCH:
            return f"{BUILTIN_FETCH}, the built-in fetcher, always exists and cannot be deleted."
        return f"No stored search tool '{name}'."
