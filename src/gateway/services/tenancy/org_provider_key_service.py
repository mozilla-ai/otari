"""A process-wide cache refreshed on a TTL and on write because dispatch is synchronous with no
session; keyed by (workspace_id, provider).
"""

import asyncio
import re
import uuid
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from any_llm import LLMProvider
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

from gateway.core.config import PROVIDER_TYPE_ALIASES, RESERVED_PROVIDER_INSTANCE_NAMES, GatewayConfig
from gateway.core.database import create_session
from gateway.core.provider_params import (
    TENANT_ENDPOINT_PROVIDERS,
    TENANT_UNSERVABLE_PROVIDERS,
    tenant_client_args,
    tenant_client_args_allowed,
    unshaped_client_args,
)
from gateway.exceptions.providers_exceptions import (
    OrgDefaultProviderKeyConflictError,
    OrgProviderKeyAlreadyExistsError,
    OrgProviderKeyArchivedError,
    OrgProviderKeyClientArgsRefusedError,
    OrgProviderKeyClientArgsUnreadableError,
    OrgProviderKeyClientArgsUnshapedError,
    OrgProviderKeyCredentialRequiredError,
    OrgProviderKeyDisabledForWorkspaceError,
    OrgProviderKeyEndpointAuthRefusedError,
    OrgProviderKeyInvalidSlugError,
    OrgProviderKeyModelPrefixedError,
    OrgProviderKeyNameRequiredError,
    OrgProviderKeyNotArchivedError,
    OrgProviderKeyNotFoundError,
    OrgProviderKeySlugTakenError,
    OrgProviderKeyUnknownProviderError,
    OrgProviderKeyUnsafeApiBaseError,
    WorkspaceProviderKeyOverrideConflictError,
)
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.log_config import logger
from gateway.models.provider_keys import (
    OrgProviderKey,
    WorkspaceProviderKeyOverride,
    WorkspaceProviderModelRestriction,
)
from gateway.models.secret_fields import restore_is_unsafe, restore_redacted_values, stored_secrets_survive
from gateway.models.tenancy import User, Workspace
from gateway.repositories.providers import OrgProviderKeyModelRepository
from gateway.repositories.tenancy import (
    Candidate,
    KeyCiphertexts,
    OrgProviderKeyRepository,
    WorkspaceProviderKeyOverrideRepository,
    WorkspaceProviderModelRestrictionRepository,
    WorkspaceRepository,
    resolve_active_key,
)
from gateway.schemas.providers import (
    EndpointAuthRequest,
    OrgProviderKeyCreateRequest,
    OrgProviderKeyPublic,
    OrgProviderKeysPublic,
    OrgProviderKeysReencryptPublic,
    OrgProviderKeyUpdateRequest,
    WorkspaceProviderKeyOverridePublic,
    WorkspaceProviderKeyOverrideRequest,
    WorkspaceProviderKeyOverridesPublic,
    WorkspaceProviderModelRestrictionsPublic,
)
from gateway.services.secret_box import (
    SecretBoxUnavailableError,
    SecretDecryptionError,
    decrypt_mapping,
    decrypt_secret,
    encrypt_mapping,
    encrypt_secret,
    readable_mapping,
    reencrypted,
)
from gateway.services.tenancy import authorization
from gateway.services.tenancy.organization_service import OrganizationService
from gateway.services.web_retrieval_network import RetrievalTargetError, validate_retrieval_target
from gateway.types.endpoint_auth import (
    ENDPOINT_AUTH_HEADERS_KEY,
    EndpointAuth,
    UnreadableEndpointAuthError,
    endpoint_auth_columns,
)

ORG_PROVIDER_CACHE_TTL_SECONDS = 30.0


@dataclass(frozen=True)
class KeyOffer:
    key_name: str
    offered: dict[str, bool] | None
    restricted: frozenset[str] | None = None
    """The workspace's own restriction, apart from which models are switched on."""


_org_cache: dict[tuple[uuid.UUID, str], dict[str, Any]] = {}
_org_model_restrictions: dict[tuple[uuid.UUID, str], list[str]] = {}
_org_key_offers: dict[tuple[uuid.UUID, str], KeyOffer] = {}
_org_key_zero_retention: dict[tuple[uuid.UUID, str], bool] = {}
_org_slug_providers: dict[tuple[uuid.UUID, str], str] = {}


class UnservableEndpointError(ValueError): ...


def client_args_of(key: OrgProviderKey) -> dict[str, Any] | None:
    return decrypt_mapping(key.encrypted_client_args)


def _row_to_entry(key: OrgProviderKey) -> dict[str, Any]:
    """A key stored before the write checks existed is held to them here: disallowed ``client_args``
    are dropped and other violations refuse the key.
    """
    if key.provider in TENANT_UNSERVABLE_PROVIDERS:
        raise UnservableEndpointError(f"a {key.provider} key cannot carry a credential of its own")
    entry: dict[str, Any] = {}
    if key.api_base:
        if key.provider not in TENANT_ENDPOINT_PROVIDERS:
            raise UnservableEndpointError(f"a {key.provider} key cannot be served on a custom api_base")
        entry["api_base"] = key.api_base
    client_args = tenant_client_args(key.provider, client_args_of(key))
    if unshaped_client_args(key.provider, client_args):
        raise UnservableEndpointError(f"a {key.provider} key's place name is not shaped like a place")
    if client_args:
        entry["client_args"] = client_args
    if key.encrypted_api_key:
        entry["api_key"] = decrypt_secret(key.encrypted_api_key)
    if headers := endpoint_auth_headers(key):
        entry[ENDPOINT_AUTH_HEADERS_KEY] = headers
    return entry


def endpoint_auth_headers(key: OrgProviderKey) -> dict[str, str]:
    """Every path that reaches the key's address must ask here, so none dials without the credential
    the key holds.
    """
    if (auth := key.endpoint_auth) is None:
        return {}
    if (reason := auth.refused_reason(api_base=key.api_base)) is not None:
        raise UnservableEndpointError(reason)
    return auth.headers(secret=decrypt_secret(auth.encrypted_secret))


def key_is_usable(key: OrgProviderKey) -> bool:
    """Single source for what a tenant may reach: dispatch skips unusable keys, so anything
    reporting reachability must too, or the catalog advertises models that then fail.
    """
    try:
        _row_to_entry(key)
    except (SecretBoxUnavailableError, SecretDecryptionError, UnservableEndpointError, UnreadableEndpointAuthError):
        return False
    return True


def has_credential(key: OrgProviderKey) -> bool:
    return (key.encrypted_api_key is not None or bool(key.api_base)) and key_is_usable(key)


def cached_org_provider_kwargs(workspace_id: uuid.UUID, provider: str) -> dict[str, Any] | None:
    entry = _org_cache.get((workspace_id, provider))
    return dict(entry) if entry is not None else None


def cached_org_key_offer(workspace_id: uuid.UUID, provider: str) -> KeyOffer | None:
    return _org_key_offers.get((workspace_id, provider))


def cached_org_model_restriction(workspace_id: uuid.UUID, provider: str) -> list[str] | None:
    """Tightening an allow-list takes up to `ORG_PROVIDER_CACHE_TTL_SECONDS` to reach other workers,
    and a refresh between reads can pair mismatched lists.
    """
    return _org_model_restrictions.get((workspace_id, provider))


def cached_org_key_zero_data_retention(workspace_id: uuid.UUID, provider: str) -> bool:
    return _org_key_zero_retention.get((workspace_id, provider), False)


def cached_org_slug_provider(workspace_id: uuid.UUID, slug: str) -> str | None:
    return _org_slug_providers.get((workspace_id, slug))


def reset_org_provider_cache() -> None:
    _org_cache.clear()
    _org_model_restrictions.clear()
    _org_key_offers.clear()
    _org_key_zero_retention.clear()
    _org_slug_providers.clear()


async def refresh_org_provider_cache(db: AsyncSession) -> None:
    workspace_orgs = (await db.execute(select(col(Workspace.id), col(Workspace.organization_id)))).all()
    keys = (
        (
            await db.execute(
                select(OrgProviderKey)
                .where(col(OrgProviderKey.archived_at).is_(None))
                .order_by(col(OrgProviderKey.created_at), col(OrgProviderKey.id))
            )
        )
        .scalars()
        .all()
    )
    overrides = (await db.execute(select(WorkspaceProviderKeyOverride))).scalars().all()
    restrictions = (await db.execute(select(WorkspaceProviderModelRestriction))).scalars().all()
    keys_by_org_provider: dict[tuple[uuid.UUID, str], list[OrgProviderKey]] = defaultdict(list)
    providers_by_org: dict[uuid.UUID, set[str]] = defaultdict(set)
    for key in keys:
        keys_by_org_provider[(key.organization_id, key.selector_prefix)].append(key)
        providers_by_org[key.organization_id].add(key.selector_prefix)

    override_by_workspace_key = {(o.workspace_id, o.org_provider_key_id): o for o in overrides}

    models_by_workspace_key: dict[tuple[uuid.UUID, uuid.UUID], list[str]] = defaultdict(list)
    for restriction in restrictions:
        models_by_workspace_key[(restriction.workspace_id, restriction.org_provider_key_id)].append(restriction.model)

    # Keyed on every key that offers a row, not only those offering a served row: a key whose models
    # are all switched off must read as an empty allow-list, not an absent one.
    offered_by_key = await OrgProviderKeyModelRepository(db).offered_models_for_keys([key.id for key in keys])
    enabled_models_by_key = {
        key_id: [model for model, enabled in models.items() if enabled] for key_id, models in offered_by_key.items()
    }

    new_cache: dict[tuple[uuid.UUID, str], dict[str, Any]] = {}
    new_restrictions: dict[tuple[uuid.UUID, str], list[str]] = {}
    new_offers: dict[tuple[uuid.UUID, str], KeyOffer] = {}
    new_zero_retention: dict[tuple[uuid.UUID, str], bool] = {}
    new_slug_providers: dict[tuple[uuid.UUID, str], str] = {}
    for workspace_id, organization_id in workspace_orgs:
        for provider in providers_by_org.get(organization_id, ()):
            candidates: list[Candidate] = [
                (key, override_by_workspace_key.get((workspace_id, key.id)))
                for key in keys_by_org_provider[(organization_id, provider)]
            ]
            active = resolve_active_key(candidates)
            if active is None:
                continue
            try:
                new_cache[(workspace_id, provider)] = _row_to_entry(active)
            except (UnservableEndpointError, UnreadableEndpointAuthError) as exc:
                logger.warning(
                    "Skipping organization provider key '%s' (%s) for workspace %s: %s.",
                    active.name,
                    provider,
                    workspace_id,
                    exc,
                )
                continue
            except (SecretBoxUnavailableError, SecretDecryptionError):
                logger.warning(
                    "Skipping organization provider key '%s' (%s) for workspace %s: "
                    "its API key could not be decrypted (check OTARI_SECRET_KEY).",
                    active.name,
                    provider,
                    workspace_id,
                )
                continue
            new_zero_retention[(workspace_id, provider)] = active.zero_data_retention
            if active.slug is not None:
                new_slug_providers[(workspace_id, provider)] = active.provider
            # An entry is stored when either narrowing exists, including when empty: omitting it
            # would read as unrestricted.
            restricted = models_by_workspace_key.get((workspace_id, active.id))
            offered = enabled_models_by_key.get(active.id)
            if offered is None and restricted is None:
                continue
            new_offers[(workspace_id, provider)] = KeyOffer(
                key_name=active.name,
                offered=offered_by_key.get(active.id),
                restricted=None if restricted is None else frozenset(restricted),
            )
            if offered is None:
                new_restrictions[(workspace_id, provider)] = list(restricted or ())
            elif restricted is None:
                new_restrictions[(workspace_id, provider)] = list(offered)
            else:
                new_restrictions[(workspace_id, provider)] = sorted(set(offered) & set(restricted))

    _org_cache.clear()
    _org_cache.update(new_cache)
    _org_model_restrictions.clear()
    _org_model_restrictions.update(new_restrictions)
    _org_key_offers.clear()
    _org_key_offers.update(new_offers)
    _org_key_zero_retention.clear()
    _org_key_zero_retention.update(new_zero_retention)
    _org_slug_providers.clear()
    _org_slug_providers.update(new_slug_providers)


async def load_org_provider_keys_at_startup(db: AsyncSession) -> None:
    reset_org_provider_cache()
    try:
        await refresh_org_provider_cache(db)
    except Exception:
        logger.exception("Failed to load organization provider keys; continuing with none cached")
        return
    if _org_cache:
        logger.info("Loaded %d organization-scoped provider key overlay entr(y/ies)", len(_org_cache))


async def run_org_provider_refresher(interval: float = ORG_PROVIDER_CACHE_TTL_SECONDS) -> None:
    while True:
        await asyncio.sleep(interval)
        try:
            async with create_session() as db:
                await refresh_org_provider_cache(db)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Organization provider key refresh failed; retrying in %ss", interval, exc_info=True)


def _encrypt_secret_for_storage(secret: str | None) -> tuple[str | None, str | None]:
    """Callers must not log the plaintext they pass."""
    if not secret:
        return None, None
    try:
        return encrypt_secret(secret), secret[-4:]
    except SecretBoxUnavailableError:
        raise SecretBoxUnavailableTenancyError from None


def _encrypt_client_args(client_args: dict[str, Any] | None) -> str | None:
    try:
        return encrypt_mapping(client_args or None)
    except SecretBoxUnavailableError:
        raise SecretBoxUnavailableTenancyError from None


def _endpoint_auth_for_storage(sent: EndpointAuthRequest | None, *, stored: EndpointAuth | None) -> EndpointAuth | None:
    """An editor is only shown the last four characters, so a credential resubmitted without its
    value keeps the held one.
    """
    if sent is None:
        return None
    held = (stored.encrypted_secret, stored.last4) if stored is not None else (None, None)
    encrypted, last4 = _encrypt_secret_for_storage(sent.secret) if sent.secret else held
    if encrypted is None or last4 is None:
        raise OrgProviderKeyEndpointAuthRefusedError("an endpoint credential with no value")
    return EndpointAuth(
        method=sent.method,
        header_name=sent.header_name,
        encrypted_secret=encrypted,
        last4=last4,
        expires_at=sent.expires_at,
    )


def _endpoint_secret_survives(held: bool, submitted: EndpointAuthRequest | None, *, sent: bool) -> bool:
    if not held:
        return False
    if not sent:
        return True
    return submitted is not None and not submitted.secret


def _credentials_that_follow(*, api_key: bool, client_args: bool, endpoint: bool) -> list[str]:
    return [
        name
        for name, follows in (
            ("api_key", api_key),
            ("any hidden client_args credential", client_args),
            ("the endpoint credential", endpoint),
        )
        if follows
    ]


def _stored_endpoint_auth(key: OrgProviderKey) -> EndpointAuth | None:
    """An edit decides what the row holds next, so an unreadable credential is refused rather than
    cleared or written over.
    """
    try:
        return key.endpoint_auth
    except UnreadableEndpointAuthError as exc:
        raise OrgProviderKeyEndpointAuthRefusedError(str(exc)) from exc


def _gate_endpoint_auth(auth: EndpointAuth | None, *, api_base: str | None, stored: EndpointAuth | None) -> None:
    if auth is None:
        return
    expiry = auth.refused_expiry_reason(now=datetime.now(UTC)) if auth != stored else None
    for reason in (auth.refused_reason(api_base=api_base), expiry):
        if reason is not None:
            raise OrgProviderKeyEndpointAuthRefusedError(reason)


def _validated_provider(provider: str) -> str:
    """Stored verbatim and used as the dispatch cache key, so an unknown or unaliased name is
    refused; aliases resolve to the canonical value.
    """
    trimmed = provider.strip()
    canonical = PROVIDER_TYPE_ALIASES.get(trimmed, trimmed)
    try:
        return LLMProvider(canonical).value
    except ValueError:
        raise OrgProviderKeyUnknownProviderError(trimmed) from None


def _validated_name(name: str | None) -> str:
    """Nullable in the request but NOT NULL in the table; an explicit null would surface as a 409
    naming a key called "None".
    """
    trimmed = (name or "").strip()
    if not trimmed:
        raise OrgProviderKeyNameRequiredError
    return trimmed


_SLUG_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_PROVIDER_NAMES = frozenset(
    {provider.value for provider in LLMProvider} | set(PROVIDER_TYPE_ALIASES) | RESERVED_PROVIDER_INSTANCE_NAMES
)


def slug_from_name(name: str) -> str:
    return re.sub(r"[^a-z0-9._-]+", "-", name.strip().lower()).strip("-._")[:64]


def _slug_problem(slug: str, config: GatewayConfig | None) -> str | None:
    """Configured instances resolve before organization keys and a hosted provider's name resolves
    as the deployment's credential, so such slugs are refused.
    """
    if not _SLUG_PATTERN.fullmatch(slug):
        return (
            "A slug uses lowercase letters, digits, '.', '_' and '-', starts with a letter or digit, "
            "and is at most 64 characters"
        )
    if slug in _PROVIDER_NAMES:
        return f"'{slug}' names a provider, so it cannot name a key"
    if config is not None and (slug in config.providers or slug in (config._provider_baseline or {})):
        return f"'{slug}' is a configured provider instance, so it cannot name a key"
    # Imported here: the providers package imports this module through model discovery.
    from gateway.services.providers import hosted_implementation

    if hosted_implementation(slug) is not None:
        return f"'{slug}' names a hosted provider, so it cannot name a key"
    return None


async def _gate_api_base(provider: str, api_base: str | None) -> None:
    """A tenant chose it, so ``provider_allow_private_hosts`` does not apply; dispatch checks the
    address again on every request and connects to the one it checked.
    """
    if not api_base:
        return
    if provider not in TENANT_ENDPOINT_PROVIDERS:
        raise OrgProviderKeyUnsafeApiBaseError(f"A {provider} key cannot take a custom api_base")
    try:
        await validate_retrieval_target(api_base)
    except RetrievalTargetError as exc:
        raise OrgProviderKeyUnsafeApiBaseError(
            f"api_base must reach a public address: {exc}. A model server the deployment runs on a "
            "private address is added as a hosted provider instead."
        ) from None


def _check_client_args(provider: str, client_args: dict[str, Any] | None) -> dict[str, Any]:
    """A place name the provider's SDK concatenates into its address is held to the shape of a
    place, so the deployment's credential reaches only the provider.
    """
    args = dict(client_args or {})
    refused = sorted(set(args) - tenant_client_args_allowed(provider))
    if refused:
        raise OrgProviderKeyClientArgsRefusedError(provider, refused, sorted(tenant_client_args_allowed(provider)))
    unshaped = unshaped_client_args(provider, args)
    if unshaped:
        raise OrgProviderKeyClientArgsUnshapedError(provider, unshaped)
    return args


class OrgProviderKeyService:
    def __init__(self, db: AsyncSession, config: GatewayConfig | None = None):
        self.db = db
        self.config = config
        self.keys = OrgProviderKeyRepository(db)
        self.overrides = WorkspaceProviderKeyOverrideRepository(db)
        self.restrictions = WorkspaceProviderModelRestrictionRepository(db)
        self.workspaces = WorkspaceRepository(db)
        self.organizations = OrganizationService(db, membership_listener=None)

    async def forget_secrets(
        self, organization_ids: Collection[uuid.UUID], workspace_ids: Collection[uuid.UUID]
    ) -> None:
        await self.keys.forget_secrets(organization_ids, workspace_ids)

    async def reencrypt(self) -> OrgProviderKeysReencryptPublic:
        rotated = unreadable = skipped = 0
        for key in await self.keys.list_encrypted():
            expected = KeyCiphertexts.of(key)
            try:
                replacement = expected.mapped(reencrypted)
            except SecretDecryptionError:
                unreadable += 1
                continue
            except SecretBoxUnavailableError:
                raise SecretBoxUnavailableTenancyError("organization provider credentials") from None
            if await self.keys.swap_ciphertexts(key.id, expected=expected, replacement=replacement):
                rotated += 1
            else:
                skipped += 1
        await self.db.commit()
        return OrgProviderKeysReencryptPublic(reencrypted=rotated, unreadable=unreadable, skipped=skipped)

    async def list_keys_for_user(
        self,
        *,
        user: User,
        include_archived: bool = False,
        skip: int = 0,
        limit: int = 100,
    ) -> OrgProviderKeysPublic:
        """Owners and admins only, because a row shows provider, endpoint and credential last four;
        ``count`` is total matches, not page size.
        """
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(user=user, organization=organization)
        rows, count = await self.keys.list_for_organization(
            organization.id, include_archived=include_archived, skip=skip, limit=limit
        )
        return OrgProviderKeysPublic(data=await self._public_rows(rows), count=count)

    async def _public_rows(self, rows: Sequence[OrgProviderKey]) -> list[OrgProviderKeyPublic]:
        counts = await OrgProviderKeyModelRepository(self.db).offer_counts_for_keys([row.id for row in rows])
        now = datetime.now(UTC)
        return [
            OrgProviderKeyPublic.from_row(
                row,
                client_args=readable_mapping(row.encrypted_client_args),
                usable=key_is_usable(row),
                now=now,
                offered_count=counts.get(row.id, (0, 0))[0],
                serving_count=counts.get(row.id, (0, 0))[1],
            )
            for row in rows
        ]

    async def _public_row(self, row: OrgProviderKey) -> OrgProviderKeyPublic:
        return (await self._public_rows([row]))[0]

    async def create_key_for_user(
        self,
        *,
        user: User,
        request: OrgProviderKeyCreateRequest,
    ) -> OrgProviderKeyPublic:
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(user=user, organization=organization)

        provider = _validated_provider(request.provider)
        name = _validated_name(request.name)
        await _gate_api_base(provider, request.api_base)
        client_args = _check_client_args(provider, request.client_args)
        endpoint_auth = _endpoint_auth_for_storage(request.endpoint_auth, stored=None)
        _gate_endpoint_auth(endpoint_auth, api_base=request.api_base, stored=None)
        slug = await self._slug_for(
            organization.id, request.slug, name=name, provider=provider, api_base=request.api_base
        )

        if (
            await self.keys.get_by_org_provider_name(organization_id=organization.id, provider=provider, name=name)
            is not None
        ):
            raise OrgProviderKeyAlreadyExistsError(provider, name)

        encrypted_api_key, last4 = _encrypt_secret_for_storage(request.api_key)
        try:
            key = await self.keys.create_key(
                organization_id=organization.id,
                provider=provider,
                name=name,
                slug=slug,
                encrypted_api_key=encrypted_api_key,
                last4=last4,
                api_base=request.api_base,
                encrypted_client_args=_encrypt_client_args(client_args),
                zero_data_retention=request.zero_data_retention,
                endpoint_auth=endpoint_auth,
            )
            await self.db.commit()
        except IntegrityError:
            # The unique constraints, not the pre-checks, decide the race with the insert. The id is
            # read first because the rollback expires the organization.
            organization_id = organization.id
            await self.db.rollback()
            if slug is not None and await self.keys.get_by_org_slug(organization_id, slug) is not None:
                raise OrgProviderKeySlugTakenError(slug) from None
            raise OrgProviderKeyAlreadyExistsError(provider, name) from None

        await refresh_org_provider_cache(self.db)
        return await self._public_row(key)

    async def _slug_for(
        self, organization_id: uuid.UUID, requested: str | None, *, name: str, provider: str, api_base: str | None
    ) -> str | None:
        """A requested slug is taken as given or refused; one derived from the name steps around a
        provider's name and a slug already taken.
        """
        if not api_base:
            if requested:
                raise OrgProviderKeyInvalidSlugError("Only a key with a custom base URL takes a slug")
            return None
        if requested:
            slug = requested.strip()
            if (problem := _slug_problem(slug, self.config)) is not None:
                raise OrgProviderKeyInvalidSlugError(problem)
            if await self.keys.get_by_org_slug(organization_id, slug) is not None:
                raise OrgProviderKeySlugTakenError(slug)
            return slug
        # Short enough that "-custom" and a number still fit a slug's 64 characters.
        base = slug_from_name(name)[:52] or provider
        if _slug_problem(base, self.config) is not None:
            base = f"{base}-custom"
        slug, n = base, 2
        while (
            _slug_problem(slug, self.config) is not None
            or await self.keys.get_by_org_slug(organization_id, slug) is not None
        ):
            slug, n = f"{base}-{n}", n + 1
        return slug

    async def update_key_for_user(
        self,
        *,
        user: User,
        key_id: uuid.UUID,
        request: OrgProviderKeyUpdateRequest,
    ) -> OrgProviderKeyPublic:
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(user=user, organization=organization)

        key = await self.keys.get_in_organization(key_id, organization.id)
        if key is None:
            raise OrgProviderKeyNotFoundError(key_id)
        if key.archived_at is not None:
            raise OrgProviderKeyArchivedError(key_id)

        update_data = request.model_dump(exclude_unset=True)
        if update_data.get("zero_data_retention", False) is None:
            del update_data["zero_data_retention"]
        if "name" in update_data:
            new_name = _validated_name(update_data["name"])
            update_data["name"] = new_name
            if new_name != key.name:
                if (
                    await self.keys.get_by_org_provider_name(
                        organization_id=organization.id, provider=key.provider, name=new_name
                    )
                    is not None
                ):
                    raise OrgProviderKeyAlreadyExistsError(key.provider, new_name)
        # The slug and the custom endpoint are set together at creation: changing one later would
        # move the key's rates and requests to a new name.
        if "api_base" in update_data:
            if key.slug is not None and not update_data["api_base"]:
                raise OrgProviderKeyInvalidSlugError(
                    f"'{key.slug}' names a key with its own endpoint, so it keeps a base URL"
                )
            if key.slug is None and not key.api_base and update_data["api_base"]:
                raise OrgProviderKeyInvalidSlugError(
                    "A key for the provider's own endpoint cannot move to another; add a key for that endpoint"
                )
        if "api_base" in update_data:
            await _gate_api_base(key.provider, update_data["api_base"])
            if update_data["api_base"] and update_data["api_base"] != key.api_base:
                stored_args_follow = stored_secrets_survive(
                    readable_mapping(key.encrypted_client_args),
                    update_data.get("client_args"),
                    sent="client_args" in update_data,
                )
                endpoint_secret_follows = _endpoint_secret_survives(
                    key.encrypted_endpoint_auth_secret is not None,
                    request.endpoint_auth,
                    sent="endpoint_auth" in update_data,
                )
                following = _credentials_that_follow(
                    api_key=key.encrypted_api_key is not None and "api_key" not in update_data,
                    client_args=stored_args_follow,
                    endpoint=endpoint_secret_follows,
                )
                if following:
                    raise OrgProviderKeyCredentialRequiredError(following)
        if "client_args" in update_data:
            # ``from_row`` masks credential-shaped entries, so a resubmitted mask keeps the stored
            # value.
            stored_client_args = readable_mapping(key.encrypted_client_args)
            if restore_is_unsafe(
                stored_client_args, update_data["client_args"], sealed=key.encrypted_client_args is not None
            ):
                raise OrgProviderKeyClientArgsUnreadableError
            client_args = restore_redacted_values(update_data.pop("client_args"), stored_client_args)
            client_args = _check_client_args(key.provider, client_args)
            update_data["encrypted_client_args"] = _encrypt_client_args(client_args)
        if "endpoint_auth" in update_data:
            update_data.pop("endpoint_auth")
            sent = request.endpoint_auth
            keeps_stored_value = sent is not None and not sent.secret
            stored = _stored_endpoint_auth(key) if keeps_stored_value else None
            auth = _endpoint_auth_for_storage(sent, stored=stored)
            _gate_endpoint_auth(auth, api_base=update_data.get("api_base", key.api_base), stored=stored)
            update_data.update(endpoint_auth_columns(auth))
        elif "api_base" in update_data:
            held = _stored_endpoint_auth(key)
            _gate_endpoint_auth(held, api_base=update_data["api_base"], stored=held)
        if "api_key" in update_data:
            encrypted_api_key, last4 = _encrypt_secret_for_storage(update_data.pop("api_key"))
            update_data["encrypted_api_key"] = encrypted_api_key
            update_data["last4"] = last4

        # Read before the write because the rollback expires the row.
        provider = key.provider
        conflict_name = str(update_data.get("name", key.name))
        try:
            updated = await self.keys.update_key(key, update_data)
            await self.db.commit()
        except IntegrityError:
            await self.db.rollback()
            raise OrgProviderKeyAlreadyExistsError(provider, conflict_name) from None

        await refresh_org_provider_cache(self.db)
        return await self._public_row(updated)

    async def archive_key_for_user(self, *, user: User, key_id: uuid.UUID) -> OrgProviderKeyPublic:
        """Clears ``is_org_default`` so an archived default does not silently become the default
        again on restore.
        """
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(user=user, organization=organization)

        key = await self.keys.get_in_organization(key_id, organization.id)
        if key is None:
            raise OrgProviderKeyNotFoundError(key_id)

        updated = await self.keys.update_key(key, {"archived_at": datetime.now(UTC), "is_org_default": False})
        await self.db.commit()
        await refresh_org_provider_cache(self.db)
        return await self._public_row(updated)

    async def restore_key_for_user(self, *, user: User, key_id: uuid.UUID) -> OrgProviderKeyPublic:
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(user=user, organization=organization)

        key = await self.keys.get_in_organization(key_id, organization.id)
        if key is None:
            raise OrgProviderKeyNotFoundError(key_id)

        updated = await self.keys.update_key(key, {"archived_at": None})
        await self.db.commit()
        await refresh_org_provider_cache(self.db)
        return await self._public_row(updated)

    async def delete_key_for_user(self, *, user: User, key_id: uuid.UUID) -> None:
        """Permanently delete an archived key. Organization owners and admins only.

        Overrides and model restrictions naming it ride the database cascade.
        """
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(user=user, organization=organization)

        key = await self.keys.get_in_organization(key_id, organization.id)
        if key is None:
            raise OrgProviderKeyNotFoundError(key_id)
        if key.archived_at is None:
            raise OrgProviderKeyNotArchivedError(key_id)

        await self.keys.delete_key(key)
        await self.db.commit()
        await refresh_org_provider_cache(self.db)

    async def set_org_default_for_user(self, *, user: User, key_id: uuid.UUID) -> OrgProviderKeyPublic:
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(user=user, organization=organization)

        key = await self.keys.get_in_organization(key_id, organization.id)
        if key is None:
            raise OrgProviderKeyNotFoundError(key_id)
        if key.archived_at is not None:
            raise OrgProviderKeyArchivedError(key_id)
        if key.slug is not None:
            raise OrgProviderKeyInvalidSlugError(
                f"'{key.slug}' names this key alone, so it is not a default for {key.provider}"
            )

        provider = key.provider
        try:
            updated = await self.keys.set_org_default(key)
            await self.db.commit()
        except IntegrityError:
            await self.db.rollback()
            raise OrgDefaultProviderKeyConflictError(provider) from None

        await refresh_org_provider_cache(self.db)
        return await self._public_row(updated)

    async def unset_org_default_for_user(self, *, user: User, key_id: uuid.UUID) -> OrgProviderKeyPublic:
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(user=user, organization=organization)

        key = await self.keys.get_in_organization(key_id, organization.id)
        if key is None:
            raise OrgProviderKeyNotFoundError(key_id)
        if not key.is_org_default:
            return await self._public_row(key)

        updated = await self.keys.update_key(key, {"is_org_default": False})
        await self.db.commit()
        await refresh_org_provider_cache(self.db)
        return await self._public_row(updated)

    async def list_effective_keys_for_workspace(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
    ) -> WorkspaceProviderKeyOverridesPublic:
        workspace = await authorization.resolve_visible_workspace(
            self.db, user=user, workspace_id=workspace_id, organizations=self.organizations
        )
        candidates = await self.overrides.all_candidates(
            organization_id=workspace.organization_id, workspace_id=workspace.id
        )

        by_provider: dict[str, list[Candidate]] = defaultdict(list)
        for key, override in candidates:
            by_provider[key.selector_prefix].append((key, override))
        effective_ids = {
            active.id for group in by_provider.values() if (active := resolve_active_key(group)) is not None
        }
        restrictions = await self.restrictions.list_for_workspace_keys(
            [(workspace.id, key.id) for key, _ in candidates]
        )

        return WorkspaceProviderKeyOverridesPublic(
            data=[
                WorkspaceProviderKeyOverridePublic(
                    workspace_id=workspace.id,
                    org_provider_key_id=key.id,
                    is_default=override.is_default if override else False,
                    disabled=override.disabled if override else False,
                    is_effective_default=key.id in effective_ids,
                    is_effective_enabled=not (override.disabled if override else False),
                    # The override flags say nothing about whether the credential can be read;
                    # without this the catalog withholds the provider while the key reads as
                    # enabled.
                    usable=key_is_usable(key),
                    allowed_models=restrictions.get((workspace.id, key.id), []),
                    zero_data_retention=key.zero_data_retention,
                )
                for key, override in candidates
            ]
        )

    async def set_workspace_override_for_user(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        key_id: uuid.UUID,
        request: WorkspaceProviderKeyOverrideRequest,
    ) -> WorkspaceProviderKeyOverridePublic:
        """Tri-state: an omitted flag is unchanged, setting one lets the other auto-resolve, both
        true is refused, and both false deletes the row.
        """
        workspace = await authorization.resolve_visible_workspace(
            self.db, user=user, workspace_id=workspace_id, organizations=self.organizations
        )
        await authorization.require_workspace_management_access(
            self.db, user=user, workspace=workspace, organizations=self.organizations
        )

        key = await self.keys.get_in_organization(key_id, workspace.organization_id)
        if key is None:
            raise OrgProviderKeyNotFoundError(key_id)

        # Serializes read-decide-write: no unique index spans the variable set of override rows a
        # pin can land in, so concurrent pins would miss each other's clear.
        await WorkspaceRepository(self.db).lock(workspace.id)

        existing = await self.overrides.get(workspace_id=workspace.id, org_provider_key_id=key.id)
        current_default = existing.is_default if existing else False
        current_disabled = existing.disabled if existing else False
        new_default = request.is_default if request.is_default is not None else current_default
        new_disabled = request.disabled if request.disabled is not None else current_disabled

        if new_default and new_disabled:
            if request.is_default and request.disabled is None:
                new_disabled = False
            elif request.disabled and request.is_default is None:
                new_default = False
            else:
                raise WorkspaceProviderKeyOverrideConflictError

        if new_default:
            await self.overrides.clear_workspace_pinned_default(
                workspace_id=workspace.id,
                organization_id=workspace.organization_id,
                provider=key.provider,
                except_key_id=key.id,
                slug=key.slug,
            )

        if not new_default and not new_disabled:
            if existing is not None:
                await self.overrides.delete(existing)
            result_default, result_disabled = False, False
        elif existing is not None:
            updated = await self.overrides.update(existing, is_default=new_default, disabled=new_disabled)
            result_default, result_disabled = updated.is_default, updated.disabled
        else:
            created = await self.overrides.create(
                workspace_id=workspace.id,
                organization_id=workspace.organization_id,
                org_provider_key_id=key.id,
                is_default=new_default,
                disabled=new_disabled,
            )
            result_default, result_disabled = created.is_default, created.disabled

        if new_disabled and not current_disabled:
            await self.restrictions.delete_for_workspace_key(workspace_id=workspace.id, org_provider_key_id=key.id)

        await self.db.commit()
        await refresh_org_provider_cache(self.db)

        candidates = await self.overrides.candidates_for_provider(
            organization_id=workspace.organization_id,
            provider=key.provider,
            workspace_id=workspace.id,
            slug=key.slug,
        )
        active = resolve_active_key(candidates)
        allowed_models = await self.restrictions.list_for_workspace_key(
            workspace_id=workspace.id, org_provider_key_id=key.id
        )
        return WorkspaceProviderKeyOverridePublic(
            workspace_id=workspace.id,
            org_provider_key_id=key.id,
            is_default=result_default,
            disabled=result_disabled,
            is_effective_default=active is not None and active.id == key.id,
            is_effective_enabled=not result_disabled,
            usable=key_is_usable(key),
            allowed_models=allowed_models,
            zero_data_retention=key.zero_data_retention,
        )

    async def reset_workspace_override_for_user(
        self, *, user: User, workspace_id: uuid.UUID, key_id: uuid.UUID
    ) -> None:
        workspace = await authorization.resolve_visible_workspace(
            self.db, user=user, workspace_id=workspace_id, organizations=self.organizations
        )
        await authorization.require_workspace_management_access(
            self.db, user=user, workspace=workspace, organizations=self.organizations
        )

        key = await self.keys.get_in_organization(key_id, workspace.organization_id)
        if key is None:
            raise OrgProviderKeyNotFoundError(key_id)

        existing = await self.overrides.get(workspace_id=workspace.id, org_provider_key_id=key.id)
        if existing is None:
            return
        await self.overrides.delete(existing)
        await self.db.commit()
        await refresh_org_provider_cache(self.db)

    async def list_model_restrictions_for_user(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        key_id: uuid.UUID,
    ) -> WorkspaceProviderModelRestrictionsPublic:
        workspace = await authorization.resolve_visible_workspace(
            self.db, user=user, workspace_id=workspace_id, organizations=self.organizations
        )
        key = await self.keys.get_in_organization(key_id, workspace.organization_id)
        if key is None:
            raise OrgProviderKeyNotFoundError(key_id)
        models = await self.restrictions.list_for_workspace_key(workspace_id=workspace.id, org_provider_key_id=key.id)
        return WorkspaceProviderModelRestrictionsPublic(models=models)

    async def add_model_restriction_for_user(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        key_id: uuid.UUID,
        model: str,
    ) -> None:
        workspace = await authorization.resolve_visible_workspace(
            self.db, user=user, workspace_id=workspace_id, organizations=self.organizations
        )
        await authorization.require_workspace_management_access(
            self.db, user=user, workspace=workspace, organizations=self.organizations
        )

        key = await self.keys.get_in_organization(key_id, workspace.organization_id)
        if key is None:
            raise OrgProviderKeyNotFoundError(key_id)

        override = await self.overrides.get(workspace_id=workspace.id, org_provider_key_id=key.id)
        if override is not None and override.disabled:
            raise OrgProviderKeyDisabledForWorkspaceError

        prefix = key.selector_prefix
        # A model's own name may start the same way, which the key's model list settles.
        if (
            model.startswith(f"{prefix}:")
            and await OrgProviderKeyModelRepository(self.db).get_by_model(key.id, model) is None
        ):
            raise OrgProviderKeyModelPrefixedError(model, prefix)

        if await self.restrictions.get(workspace_id=workspace.id, org_provider_key_id=key.id, model=model) is None:
            await self.restrictions.add(
                workspace_id=workspace.id,
                organization_id=workspace.organization_id,
                org_provider_key_id=key.id,
                model=model,
            )
            await self.db.commit()
            await refresh_org_provider_cache(self.db)

    async def remove_model_restriction_for_user(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        key_id: uuid.UUID,
        model: str,
    ) -> None:
        workspace = await authorization.resolve_visible_workspace(
            self.db, user=user, workspace_id=workspace_id, organizations=self.organizations
        )
        await authorization.require_workspace_management_access(
            self.db, user=user, workspace=workspace, organizations=self.organizations
        )

        key = await self.keys.get_in_organization(key_id, workspace.organization_id)
        if key is None:
            raise OrgProviderKeyNotFoundError(key_id)

        restriction = await self.restrictions.get(workspace_id=workspace.id, org_provider_key_id=key.id, model=model)
        if restriction is not None:
            await self.restrictions.remove(restriction)
            await self.db.commit()
            await refresh_org_provider_cache(self.db)

    async def get_active_keys(
        self,
        *,
        organization_id: uuid.UUID,
        workspace_ids: list[uuid.UUID],
    ) -> dict[uuid.UUID, dict[str, OrgProviderKey]]:
        """An active key may not decrypt, so check it before relying on it."""
        candidates = await self.overrides.candidates_for_workspaces(
            organization_id=organization_id, workspace_ids=workspace_ids
        )
        active: dict[uuid.UUID, dict[str, OrgProviderKey]] = {}
        for workspace_id, rows in candidates.items():
            by_provider: dict[str, list[Candidate]] = defaultdict(list)
            for key, override in rows:
                by_provider[key.selector_prefix].append((key, override))
            active[workspace_id] = {
                provider: chosen
                for provider, group in by_provider.items()
                if (chosen := resolve_active_key(group)) is not None
            }
        return active

    async def slug_providers(self, organization_id: uuid.UUID) -> dict[str, str]:
        return {
            key.slug: key.provider for key in await self.keys.list_live_keys(organization_id) if key.slug is not None
        }

    async def key_names(self, organization_id: uuid.UUID) -> dict[str, str | None]:
        """Each selector prefix a live key answers to, with that key's name. A provider type reached
        by several keys without a slug names none of them.
        """
        by_prefix: dict[str, list[str]] = defaultdict(list)
        for key in await self.keys.list_live_keys(organization_id):
            by_prefix[key.selector_prefix].append(key.name)
        return {prefix: names[0] if len(names) == 1 else None for prefix, names in by_prefix.items()}

    async def filter_key_names(self, organization_id: uuid.UUID) -> dict[uuid.UUID, tuple[str, ...]]:
        """The names a provider list matches each live key by: its selector prefix and its type."""
        return {
            key.id: tuple(dict.fromkeys((key.selector_prefix.lower(), key.provider.lower())))
            for key in await self.keys.list_live_keys(organization_id)
        }

    async def get_workspace_byo_providers(self, *, workspace_id: uuid.UUID) -> frozenset[str]:
        """Narrowed as dispatch is: only a key active in that workspace and holding a credential,
        the one case where dispatch never asks the hosted port.
        """
        workspace = await self.workspaces.get(workspace_id)
        if workspace is None or workspace.organization_id is None:
            return frozenset()
        active = await self.get_active_keys(organization_id=workspace.organization_id, workspace_ids=[workspace_id])
        return frozenset(provider for provider, key in active.get(workspace_id, {}).items() if has_credential(key))

    async def get_byo_providers(self, *, organization_id: uuid.UUID) -> frozenset[str]:
        keys = await self.keys.list_live_keys(organization_id)
        credentialed = {key.id: key.selector_prefix for key in keys if has_credential(key)}
        workspace_ids = await self.workspaces.get_ids_by_organization(organization_id)
        if not workspace_ids:
            return frozenset(credentialed.values())
        active = await self.get_active_keys(organization_id=organization_id, workspace_ids=workspace_ids)
        return frozenset(
            provider
            for provider in set(credentialed.values())
            if all(
                (chosen := active[workspace_id].get(provider)) is not None and chosen.id in credentialed
                for workspace_id in workspace_ids
            )
        )

    async def get_zero_data_retention_providers(self, *, organization_id: uuid.UUID) -> frozenset[str]:
        """Every usable key must qualify, not any, because which key serves a workspace depends on
        defaults and overrides.
        """
        by_provider: dict[str, list[OrgProviderKey]] = defaultdict(list)
        for key in await self.keys.list_live_keys(organization_id):
            by_provider[key.selector_prefix].append(key)
        return frozenset(
            provider
            for provider, keys in by_provider.items()
            if any(key.zero_data_retention for key in keys)
            and not any(has_credential(key) for key in keys if not key.zero_data_retention)
            and any(has_credential(key) for key in keys if key.zero_data_retention)
        )


__all__ = [
    "ORG_PROVIDER_CACHE_TTL_SECONDS",
    "OrgProviderKeyService",
    "cached_org_key_zero_data_retention",
    "cached_org_model_restriction",
    "cached_org_provider_kwargs",
    "has_credential",
    "load_org_provider_keys_at_startup",
    "refresh_org_provider_cache",
    "reset_org_provider_cache",
    "run_org_provider_refresher",
]
