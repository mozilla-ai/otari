"""Organization-scoped provider keys: CRUD, defaults, overrides, and the dispatch overlay.

Decided at otari-ai#1748: `org_provider_keys` and its two override
tables are the source of truth for organization-scoped BYO provider
credentials (see `gateway.models.provider_keys`). They are disjoint by
construction from the instance-keyed, deployment-global `config.providers`
(see `services/provider_kwargs.py`), not layered on top of them.

**Authorization and CRUD** follow `organization_service.py`/
`workspace_service.py`'s conventions exactly: a `*_for_user` method resolves
the caller's organization or workspace and its own management-role check
before touching a row, and every route stays thin. Workspace resolution and
the workspace-management check both go through `services.tenancy.authorization`
directly (`resolve_visible_workspace`, `require_workspace_management_access`)
rather than through `WorkspaceService`, the same shared entry point
`WorkspaceAccess` wraps and `WorkspaceService` itself delegates
to internally. Reading is open to any active member; every mutation on the
organization surface needs an organization owner/admin, and every mutation on
a workspace's override or model restrictions needs an organization
owner/admin *or* an owner/admin of that workspace.

**The dispatch overlay** is a module-global, process-wide cache refreshed on
a TTL and immediately on write, because the completion dispatch path is
synchronous and holds no database session (see `services/provider_kwargs.py`).
It keys by `(workspace_id, provider)`, because a workspace resolves to a *different*
key depending on that workspace's own pin, its organization's default, and
its organization's oldest key, in that order (`resolve_active_key`). One
global refresh reloads every organization in one pass rather than one query
per organization, per otari-ai#1748's second sub-question: the expected row
count (provider keys across a whole self-hosted deployment) stays small
enough that sharding the refresh by organization would add complexity for no
benefit.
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
from gateway.core.database import DATABASE_ERRORS, create_session, describe_database_error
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
    """What the active key offers, for explaining a refusal."""

    key_name: str
    offered: dict[str, bool] | None


# Every cache below is keyed on (workspace_id, prefix), where the prefix is the
# key's ``selector_prefix``: its slug, or its provider for a key without one.

# (workspace_id, prefix) -> decrypted overlay entry, shaped like a
# config.providers value (api_key, api_base, client_args).
_org_cache: dict[tuple[uuid.UUID, str], dict[str, Any]] = {}
# (workspace_id, provider) -> the active key's model allow-list for that
# workspace. Absent = unrestricted (either no restriction rows exist, or no
# key resolved at all); present-and-empty is unreachable (an empty
# restriction set is stored as "no rows", not a row-less deny-all).
_org_model_restrictions: dict[tuple[uuid.UUID, str], list[str]] = {}
# (workspace_id, provider) -> the active key's name and every model offered on
# it with its serving switch (``None`` when the key offers no rows), so a
# refusal can say which of the two narrowings turned the model away.
_org_key_offers: dict[tuple[uuid.UUID, str], KeyOffer] = {}
# (workspace_id, provider) -> whether the active key is declared zero data retention.
_org_key_zero_retention: dict[tuple[uuid.UUID, str], bool] = {}
# (workspace_id, slug) -> the provider type of the key that slug names.
_org_slug_providers: dict[tuple[uuid.UUID, str], str] = {}


class UnservableEndpointError(ValueError):
    """A stored key names an endpoint, or a credential for one, that cannot be served as stored."""


def client_args_of(key: OrgProviderKey) -> dict[str, Any] | None:
    """The key's stored SDK client extras, or None when it holds none.

    Raises the errors :func:`decrypt_mapping` does, so a caller that reports on
    a key rather than serving one decides what an unreadable row means.
    """
    return decrypt_mapping(key.encrypted_client_args)


def _row_to_entry(key: OrgProviderKey) -> dict[str, Any]:
    """Build a config.providers-shaped overlay entry from a stored key.

    A key stored before the write checks below existed is held to them here:
    ``client_args`` outside the provider's allow-list are dropped, and an
    ``api_base`` on a provider that cannot be pinned, or an endpoint credential
    a key may not carry, refuses the key, as does a provider in
    ``TENANT_UNSERVABLE_PROVIDERS``. The credential's expiry is not read:
    it is a rotation date, and the endpoint answers for the credential itself.

    Raises ``SecretBoxUnavailableError`` / ``SecretDecryptionError`` when the
    key cannot be decrypted, ``UnservableEndpointError`` for a credential the
    key may not carry, and ``UnreadableEndpointAuthError`` for one this build
    cannot assemble; the caller decides whether to skip it.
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
    """The headers this key's endpoint credential adds to every request to its address.

    Empty where the key carries no endpoint credential. Every path that reaches
    the address asks here, so none of them can dial without a credential the
    key holds.

    Raises:
        UnservableEndpointError: The key may not carry the credential it holds.
        UnreadableEndpointAuthError: The row holds one this build cannot
            assemble into headers.
        SecretBoxUnavailableError: No secret key is configured.
        SecretDecryptionError: The stored value will not decrypt under the
            configured secret key.
    """
    if (auth := key.endpoint_auth) is None:
        return {}
    if (reason := auth.refused_reason(api_base=key.api_base)) is not None:
        raise UnservableEndpointError(reason)
    return auth.headers(secret=decrypt_secret(auth.encrypted_secret))


def key_is_usable(key: OrgProviderKey) -> bool:
    """Whether this key can actually supply a credential on this deployment.

    False where the row cannot be served as stored: its secret will not decrypt
    (no ``OTARI_SECRET_KEY``, or the wrong one), its provider cannot take a
    custom address, or its endpoint credential may not be carried or cannot be
    read. The dispatch-path cache skips every one of those, so anything that
    reports what a tenant may *reach* has to skip them too, or the catalog
    advertises models every request through that provider then fails on.
    Single-sourced here so the two answers cannot drift.
    """
    try:
        _row_to_entry(key)
    except (SecretBoxUnavailableError, SecretDecryptionError, UnservableEndpointError, UnreadableEndpointAuthError):
        return False
    return True


def has_credential(key: OrgProviderKey) -> bool:
    """Whether this key holds an API key or a base URL, and its secret decrypts."""
    return (key.encrypted_api_key is not None or bool(key.api_base)) and key_is_usable(key)


def cached_org_provider_kwargs(workspace_id: uuid.UUID, provider: str) -> dict[str, Any] | None:
    """The decrypted overlay entry this worker last loaded for this workspace+provider, if any."""
    entry = _org_cache.get((workspace_id, provider))
    return dict(entry) if entry is not None else None


def cached_org_key_offer(workspace_id: uuid.UUID, provider: str) -> KeyOffer | None:
    """The active key's name and offered switches for this workspace+provider, if the overlay narrowed it.

    Present exactly when :func:`cached_org_model_restriction` is, so a refusal
    that list produced can be explained from the same refresh.
    """
    return _org_key_offers.get((workspace_id, provider))


def cached_org_model_restriction(workspace_id: uuid.UUID, provider: str) -> list[str] | None:
    """The active key's model allow-list for this workspace+provider, or ``None`` if unrestricted.

    Same convention `services.model_access.is_model_allowed` already uses for
    a caller's own allow-list: ``None`` means every model is permitted, a
    (non-empty) list narrows it. A workspace that has never restricted this
    key's models, or for which no organization-scoped key resolved at all,
    reads as ``None`` either way; the caller only reaches this when it
    already knows a key resolved (see `provider_kwargs.cached_org_provider_kwargs`).

    This is an access-control input, not only a credential cache: tightening
    an allow-list takes up to `ORG_PROVIDER_CACHE_TTL_SECONDS` to reach a
    sibling worker or replica, which keeps serving the wider list until its
    own refresh runs. The credential (`cached_org_provider_kwargs`) and the
    allow-list are also two separate reads on the request path with no shared
    snapshot between them, so a refresh landing in between can pair one key's
    credential with a different key's (now-current) list for one request.
    Neither is unbounded (the TTL caps the staleness window, and the pairing
    mismatch is one request, not a standing state), but a caller relying on a
    just-narrowed allow-list to take effect everywhere, immediately, is
    relying on a guarantee this cache does not make.
    """
    return _org_model_restrictions.get((workspace_id, provider))


def cached_org_key_zero_data_retention(workspace_id: uuid.UUID, provider: str) -> bool:
    """Whether the key this worker last resolved for the workspace and provider is declared zero data retention.

    False where no key resolved, which is the answer a caller asking whether
    the key may serve a workspace that requires it wants.
    """
    return _org_key_zero_retention.get((workspace_id, provider), False)


def cached_org_slug_provider(workspace_id: uuid.UUID, slug: str) -> str | None:
    """The provider type of the key ``slug`` names in this workspace, or ``None`` if it names none."""
    return _org_slug_providers.get((workspace_id, slug))


def reset_org_provider_cache() -> None:
    """Drop the overlay cache so the next load starts clean (startup, tests)."""
    _org_cache.clear()
    _org_model_restrictions.clear()
    _org_key_offers.clear()
    _org_key_zero_retention.clear()
    _org_slug_providers.clear()


async def refresh_org_provider_cache(db: AsyncSession) -> None:
    """Reload every organization's effective key per (workspace, provider) in one pass.

    Five queries total, independent of how many organizations or workspaces
    exist: every workspace's organization, every non-archived key, every
    override, every model restriction, and every offered model. The precedence tiers
    (`resolve_active_key`) are then applied in Python once per (workspace,
    provider) pair that actually has a key, not once per workspace times
    every provider that exists anywhere.
    """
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

    # Asked for the live keys only, and keyed on every key that offers a row
    # rather than on the ones offering a *served* row: a key whose every model is
    # switched off has to read as an empty allow-list, not an absent one. The
    # repository is what draws that distinction; see its docstring.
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
            # Two narrowings, and neither may widen the other. The workspace's
            # own restriction is what it was; the organization's offered models
            # are the serving switches on this key. An entry is stored when
            # either exists, **including when the result is empty**: an
            # organization that switched every model off serves none, and
            # omitting the entry would read as unrestricted.
            restricted = models_by_workspace_key.get((workspace_id, active.id))
            offered = enabled_models_by_key.get(active.id)
            if offered is None and restricted is None:
                continue
            new_offers[(workspace_id, provider)] = KeyOffer(key_name=active.name, offered=offered_by_key.get(active.id))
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
    """Prime the overlay so the first request does not race the first refresh.

    A failure here is logged rather than raised: organization provider keys
    are additive to config.yml providers, and a gateway that
    boots with none cached is better than one that refuses to start because a
    credential load failed.
    """
    reset_org_provider_cache()
    try:
        await refresh_org_provider_cache(db)
    except Exception:
        logger.exception("Failed to load organization provider keys; continuing with none cached")
        return
    if _org_cache:
        logger.info("Loaded %d organization-scoped provider key overlay entr(y/ies)", len(_org_cache))


async def run_org_provider_refresher(interval: float = ORG_PROVIDER_CACHE_TTL_SECONDS) -> None:
    """Reload the organization provider key overlay forever so other writers' changes arrive.

    A write refreshes the worker that served it; this covers sibling workers
    and other replicas, which converge within ``interval``. Every error is
    swallowed and retried on the next tick so a database blip cannot kill the
    refresher and freeze the overlay. Cancelled at shutdown.
    """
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
    """Encrypt a plaintext secret for storage with its last four characters, or clear it.

    NOTE: Callers must not log the plaintext they pass.
    """
    if not secret:
        return None, None
    try:
        return encrypt_secret(secret), secret[-4:]
    except SecretBoxUnavailableError:
        raise SecretBoxUnavailableTenancyError from None


def _encrypt_client_args(client_args: dict[str, Any] | None) -> str | None:
    """Encrypt a key's client extras for storage. Nothing to store stays None."""
    try:
        return encrypt_mapping(client_args or None)
    except SecretBoxUnavailableError:
        raise SecretBoxUnavailableTenancyError from None


def _endpoint_auth_for_storage(sent: EndpointAuthRequest | None, *, stored: EndpointAuth | None) -> EndpointAuth | None:
    """The endpoint credential to store, or None where the request carries none.

    An editor is only ever shown the last four characters, so a credential
    resubmitted without its value keeps the value already held.

    Raises:
        OrgProviderKeyEndpointAuthRefusedError: A credential set for the first
            time was sent with no value, so there is none held to keep.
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
    """Whether a key's stored endpoint credential would follow it to another base URL.

    A request that removes the credential, or supplies a new value for it,
    carries nothing across. One that leaves the field out, or sends it without a
    value, keeps what is stored. ``held`` is whether a value is stored at all,
    which a row holds whether or not this build can read it.
    """
    if not held:
        return False
    if not sent:
        return True
    return submitted is not None and not submitted.secret


def _credentials_that_follow(*, api_key: bool, client_args: bool, endpoint: bool) -> list[str]:
    """The credentials a key would carry to a new base URL, named for the caller that must resend them."""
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
    """The credential this key holds, or None where it holds none.

    Raises:
        OrgProviderKeyEndpointAuthRefusedError: The key holds a credential this
            build cannot read. An edit decides what the row holds next, so one
            that cannot be read is refused rather than cleared or written over.
    """
    try:
        return key.endpoint_auth
    except UnreadableEndpointAuthError as exc:
        raise OrgProviderKeyEndpointAuthRefusedError(str(exc)) from exc


def _gate_endpoint_auth(auth: EndpointAuth | None, *, api_base: str | None, stored: EndpointAuth | None) -> None:
    """Refuse an endpoint credential a key may not carry, or a rotation date it may not take.

    The rotation date is held to the future only where the request changes the
    credential. A date already stored is a state the key reports, so an edit
    that leaves the credential alone is refused nothing on its account, while
    one that rotates the value has to say when the new value expires.
    """
    if auth is None:
        return
    expiry = auth.refused_expiry_reason(now=datetime.now(UTC)) if auth != stored else None
    for reason in (auth.refused_reason(api_base=api_base), expiry):
        if reason is not None:
            raise OrgProviderKeyEndpointAuthRefusedError(reason)


def _validated_provider(provider: str) -> str:
    """Normalize and validate a provider name against any-llm's known implementations.

    ``OrgProviderKey.provider`` is stored verbatim and is exactly the string
    ``refresh_org_provider_cache`` keys its cache on, matched at dispatch
    against a resolved selector's ``LLMProvider.value``. Left unguarded, a
    typo, unexpected casing, or an unaliased name (``"OpenAI"``,
    ``"azure-openai"``, trailing whitespace) is accepted with a 201 and then
    never resolves at dispatch, with no error at either point. Accepts
    ``PROVIDER_TYPE_ALIASES`` too, so an aliased name still resolves; the
    canonical value is what gets stored, not the alias, so the cache key
    always matches what dispatch resolves to.
    """
    trimmed = provider.strip()
    canonical = PROVIDER_TYPE_ALIASES.get(trimmed, trimmed)
    try:
        return LLMProvider(canonical).value
    except ValueError:
        raise OrgProviderKeyUnknownProviderError(trimmed) from None


def _validated_name(name: str | None) -> str:
    """Reject a null or blank key name, the same guard `WorkspaceService` applies to a workspace name.

    ``OrgProviderKeyUpdateRequest.name`` is nullable so a client can send an
    explicit ``null``; ``OrgProviderKey.name`` is NOT NULL. Left unguarded, an
    explicit ``null`` (or a whitespace-only string) reaches the database as an
    integrity error that the surrounding duplicate-name handling then reports
    as a 409 naming a key called "None", rather than the 400 this is.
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
    """A slug suggested by a key's display name: ``"Synthetic EU"`` becomes ``synthetic-eu``."""
    return re.sub(r"[^a-z0-9._-]+", "-", name.strip().lower()).strip("-._")[:64]


def _slug_problem(slug: str, config: GatewayConfig | None) -> str | None:
    """Why a selector could not name a key by ``slug``, or ``None`` when it could.

    A provider's own name would be shadowed by, or shadow, that provider, a
    configured instance is resolved before any organization's key is, and a
    hosted provider's name is resolved as the deployment's credential rather than
    the key's.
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
    """Refuse an ``api_base`` that does not reach public addresses alone, or that its provider cannot be pinned to.

    A tenant chose it, so ``provider_allow_private_hosts`` does not apply.
    Dispatch checks the address again on every request and connects to the
    one it checked (``provider_kwargs.get_provider_kwargs``). An empty or
    absent ``api_base`` is the provider's own endpoint, not a URL.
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
    """Refuse ``client_args`` naming anything outside the provider's allow-list (``core/provider_params.py``).

    A place name the provider's SDK concatenates into the address it calls is
    also held to the shape of a place, so the deployment's credential reaches
    the provider and nowhere else. Returns ``client_args`` once it passes.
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
    """Business logic for the organization provider key surface."""

    def __init__(self, db: AsyncSession, config: GatewayConfig | None = None):
        self.db = db
        self.config = config
        self.keys = OrgProviderKeyRepository(db)
        self.overrides = WorkspaceProviderKeyOverrideRepository(db)
        self.restrictions = WorkspaceProviderModelRestrictionRepository(db)
        self.workspaces = WorkspaceRepository(db)
        self.organizations = OrganizationService(db, membership_listener=None)

    # ------------------------------------------------------------------
    # Organization-scoped keys
    # ------------------------------------------------------------------

    async def forget_secrets(
        self, organization_ids: Collection[uuid.UUID], workspace_ids: Collection[uuid.UUID]
    ) -> None:
        """Stage clearing these organizations' provider keys and client arguments, for the caller's transaction."""
        await self.keys.forget_secrets(organization_ids, workspace_ids)

    async def reencrypt(self) -> OrgProviderKeysReencryptPublic:
        """Encrypt every stored credential again under the primary ``OTARI_SECRET_KEY``.

        Covers all three of a key's encrypted values: the provider API key, the
        stored client arguments and the endpoint credential. A key holding one
        no configured secret reads is left as it is in full, because a key with
        one unreadable value serves nothing until it is re-entered whole, and
        writing the readable part would report the key as rotated. One edited
        while this ran is skipped, because its writer already encrypted it
        under the primary secret.

        Deployment-wide rather than scoped to one organization: the secret
        seals every tenant's rows, so rotating it is the operator's step and
        there is no organization that owns it.

        Raises:
            SecretBoxUnavailableTenancyError: No usable ``OTARI_SECRET_KEY``.
        """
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
        """List the caller's organization's keys. Organization owners and admins only.

        Gated like every write on this surface, not open to the wider
        membership: a row names the provider, the endpoint and the credential's
        last four, which the roles matrix keeps out of a plain member's sight
        (otari-ai#1944). One audience for the whole surface is also what lets
        `OrgProviderKeyPublic.from_row` serialize ``client_args`` for every caller.
        ``count`` is the total matching rows, not the page size, so a caller
        can page correctly (mirrors ``WorkspaceService.list_workspaces``).
        """
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(user=user, organization=organization)
        rows, count = await self.keys.list_for_organization(
            organization.id, include_archived=include_archived, skip=skip, limit=limit
        )
        return OrgProviderKeysPublic(data=await self._public_rows(rows), count=count)

    async def _public_rows(self, rows: Sequence[OrgProviderKey]) -> list[OrgProviderKeyPublic]:
        """The API shape of several keys, with their offered and serving counts read in one query."""
        counts = await OrgProviderKeyModelRepository(self.db).offer_counts_for_keys([row.id for row in rows])
        # One reading for the whole page, so two rows cannot report their
        # credentials against different clocks.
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
        organization_id: uuid.UUID | None = None,
        archived: bool = False,
    ) -> OrgProviderKeyPublic:
        """Create a key in the caller's organization, or in ``organization_id``. Organization owners and admins only.

        ``archived`` creates it serving nothing, for a caller that restores it once the rest of it is written.
        """
        organization = await self.organizations.require_organization_management_access(
            user=user, organization_id=organization_id
        )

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
            # The answer is built before the commit, so a failed read undoes the write rather than hiding it.
            async with self.db.begin_nested():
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
                    archived_at=datetime.now(UTC) if archived else None,
                )
                public = await self._public_row(key)
            await self.db.commit()
        except IntegrityError:
            # The pre-checks above race the insert; the unique constraints are
            # what actually decide, as elsewhere in this slice. The id is read
            # first because the rollback expires the organization.
            organization_id = organization.id
            await self.db.rollback()
            if slug is not None and await self.keys.get_by_org_slug(organization_id, slug) is not None:
                raise OrgProviderKeySlugTakenError(slug) from None
            raise OrgProviderKeyAlreadyExistsError(provider, name) from None

        await self._reload_overlay_after_commit()
        return public

    async def _reload_overlay_after_commit(self) -> None:
        """Reload this worker's overlay once a write committed.

        A failure is logged, not raised: the write is durable, the refresher's next tick reloads it, and a
        caller told otherwise would store the key again. The savepoint keeps the session, and what it
        loaded, usable after the failed statement.
        """
        try:
            async with self.db.begin_nested():
                await refresh_org_provider_cache(self.db)
        except DATABASE_ERRORS as exc:
            logger.warning("Reloading the provider key overlay after a write failed: %s", describe_database_error(exc))

    async def _slug_for(
        self, organization_id: uuid.UUID, requested: str | None, *, name: str, provider: str, api_base: str | None
    ) -> str | None:
        """The slug a key is created with: only a key with a custom endpoint has one.

        One asked for is taken as it is or refused. One made from the name steps
        around a provider's name and a slug already taken, as the migration did.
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
        base = slug_from_name(name)[:56] or provider
        if _slug_problem(base, self.config) is not None:
            base = f"{base}-custom"
        slug, n = base, 2
        while await self.keys.get_by_org_slug(organization_id, slug) is not None:
            slug, n = f"{base}-{n}", n + 1
        return slug

    async def update_key_for_user(
        self,
        *,
        user: User,
        key_id: uuid.UUID,
        request: OrgProviderKeyUpdateRequest,
    ) -> OrgProviderKeyPublic:
        """Change a key's name, credential, base URL, or client args. Organization owners and admins only."""
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(user=user, organization=organization)

        key = await self.keys.get_in_organization(key_id, organization.id)
        if key is None:
            raise OrgProviderKeyNotFoundError(key_id)
        if key.archived_at is not None:
            raise OrgProviderKeyArchivedError(key_id)

        update_data = request.model_dump(exclude_unset=True)
        # A declaration is true or false; an explicit null changes nothing.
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
        # The slug and the custom endpoint come together, at creation: a key
        # gaining one would move its rates and its requests to a new name, and
        # one losing it would leave a name nothing but the provider's default serves.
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
            # ``from_row`` masks a credential-shaped entry, so an editor
            # resubmitting the whole object sends the mask for the entries it was
            # never shown; those keep their stored value.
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
            # Read only what the write needs. A credential sent whole replaces
            # what is held, and one being removed discards it, so neither is
            # refused because this build cannot read what the row held.
            keeps_stored_value = sent is not None and not sent.secret
            stored = _stored_endpoint_auth(key) if keeps_stored_value else None
            auth = _endpoint_auth_for_storage(sent, stored=stored)
            _gate_endpoint_auth(auth, api_base=update_data.get("api_base", key.api_base), stored=stored)
            update_data.update(endpoint_auth_columns(auth))
        elif "api_base" in update_data:
            # Moving the address re-gates the credential already stored. A
            # field the request does not name is not written.
            held = _stored_endpoint_auth(key)
            _gate_endpoint_auth(held, api_base=update_data["api_base"], stored=held)
        if "api_key" in update_data:
            encrypted_api_key, last4 = _encrypt_secret_for_storage(update_data.pop("api_key"))
            update_data["encrypted_api_key"] = encrypted_api_key
            update_data["last4"] = last4

        # Read before the write, because the rollback expires the row.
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

    async def archive_key_for_user(
        self, *, user: User, key_id: uuid.UUID, organization_id: uuid.UUID | None = None
    ) -> OrgProviderKeyPublic:
        """Archive a key of the caller's organization, or of ``organization_id``. Organization owners and admins only.

        Clears ``is_org_default`` at the same time: an archived key that was
        the default would otherwise silently become the default again on
        restore, with no re-election having happened.
        """
        organization = await self.organizations.require_organization_management_access(
            user=user, organization_id=organization_id
        )
        key = await self.keys.get_in_organization(key_id, organization.id)
        if key is None:
            raise OrgProviderKeyNotFoundError(key_id)

        updated = await self.keys.update_key(key, {"archived_at": datetime.now(UTC), "is_org_default": False})
        await self.db.commit()
        await refresh_org_provider_cache(self.db)
        return await self._public_row(updated)

    async def restore_key_for_user(
        self, *, user: User, key_id: uuid.UUID, organization_id: uuid.UUID | None = None
    ) -> OrgProviderKeyPublic:
        """Restore an archived key of the caller's organization, or of ``organization_id``. Owners and admins only."""
        organization = await self.organizations.require_organization_management_access(
            user=user, organization_id=organization_id
        )
        key = await self.keys.get_in_organization(key_id, organization.id)
        if key is None:
            raise OrgProviderKeyNotFoundError(key_id)

        # The answer is built before the commit, so a failed read undoes the restore rather than hiding it.
        async with self.db.begin_nested():
            public = await self._public_row(await self.keys.update_key(key, {"archived_at": None}))
        await self.db.commit()
        await self._reload_overlay_after_commit()
        return public

    async def delete_key_for_user(
        self, *, user: User, key_id: uuid.UUID, organization_id: uuid.UUID | None = None
    ) -> None:
        """Permanently delete an archived key of the caller's organization, or of ``organization_id``.

        Organization owners and admins only. Overrides and model restrictions naming it ride the database cascade.
        """
        organization = await self.organizations.require_organization_management_access(
            user=user, organization_id=organization_id
        )
        key = await self.keys.get_in_organization(key_id, organization.id)
        if key is None:
            raise OrgProviderKeyNotFoundError(key_id)
        if key.archived_at is None:
            raise OrgProviderKeyNotArchivedError(key_id)

        await self.keys.delete_key(key)
        await self.db.commit()
        await refresh_org_provider_cache(self.db)

    async def set_org_default_for_user(self, *, user: User, key_id: uuid.UUID) -> OrgProviderKeyPublic:
        """Make a key the organization's default for its provider. Organization owners and admins only."""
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
        """Stop a key being the organization's default for its provider. Organization owners and admins only."""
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

    # ------------------------------------------------------------------
    # Workspace overrides
    # ------------------------------------------------------------------

    async def list_effective_keys_for_workspace(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
    ) -> WorkspaceProviderKeyOverridesPublic:
        """The effective view of every key visible to a workspace. Any member of the workspace may read it."""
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
        # One query for every key's allow-list rather than one per key: the
        # response carries the narrowing beside the flags, so a caller reading
        # a workspace's departures reads them all at once.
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
                    # The override flags say what this workspace chose; they say
                    # nothing about whether the credential behind the key can be
                    # read. Without this a key the deployment cannot decrypt
                    # reads here as enabled and in use while the catalog withholds
                    # its provider, so the two surfaces disagree with no way to
                    # tell from this one.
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
        """Pin or disable a key for one workspace.

        Tri-state: an omitted field leaves that flag unchanged. Sending one
        flag lets the other auto-resolve when they would otherwise conflict
        (pinning re-enables a disabled key, disabling un-pins a pinned one);
        sending both explicitly true is refused. Both flags false, whether
        merged or explicit, deletes the override row rather than storing a
        no-op: absence of a row already means full inheritance.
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

        # Serializes the whole read-decide-write sequence below: two admins
        # concurrently pinning two different keys for the same workspace and
        # provider both have to see each other's clear, since no unique index
        # spans the variable set of override rows a "pin" can land in (unlike
        # `set_org_default`, which is a single row the partial unique index
        # already arbitrates).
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
        # Read back rather than derived from the flags: disabling deletes the
        # allow-list and pinning keeps it, and the row this returns is what the
        # dashboard renders, so it has to say which happened.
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
        """Remove a workspace's override, reverting to full inheritance. Idempotent."""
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

    # ------------------------------------------------------------------
    # Model restrictions
    # ------------------------------------------------------------------

    async def list_model_restrictions_for_user(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        key_id: uuid.UUID,
    ) -> WorkspaceProviderModelRestrictionsPublic:
        """List a workspace's model allow-list for a key. Empty means every model is allowed."""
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
        """Narrow a workspace's allow-list for a key to include one more model. Idempotent."""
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
        """Remove one model from a workspace's allow-list for a key. Idempotent."""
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
        """Returns each workspace's active key for each selector prefix: a key's slug, or its provider.

        NOTE: an active key may not decrypt, so check it before relying on it.
        """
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
        """The organization's key slugs, each mapped to the provider type of the key it names."""
        return {
            key.slug: key.provider for key in await self.keys.list_live_keys(organization_id) if key.slug is not None
        }

    async def get_workspace_byo_providers(self, *, workspace_id: uuid.UUID) -> frozenset[str]:
        """Returns the providers one workspace calls on a key of its own.

        Narrowed exactly as dispatch is: the key active in that workspace,
        holding a credential, which is the one condition under which dispatch
        never asks the hosted port. A key the organization holds in another
        workspace does not count.
        """
        workspace = await self.workspaces.get(workspace_id)
        if workspace is None or workspace.organization_id is None:
            return frozenset()
        active = await self.get_active_keys(organization_id=workspace.organization_id, workspace_ids=[workspace_id])
        return frozenset(provider for provider, key in active.get(workspace_id, {}).items() if has_credential(key))

    async def get_byo_providers(self, *, organization_id: uuid.UUID) -> frozenset[str]:
        """Returns the selector prefixes that every workspace in the organization calls with its own key.

        A prefix is a provider, or the slug of a key with a custom endpoint.

        An organization with no workspaces counts every provider it holds a key with a credential for.
        """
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
        """Returns the providers whose every usable key in the organization declares zero data retention.

        Every key rather than any: which key serves a workspace depends on its
        defaults and overrides, so one undeclared key means a request may go
        out on an account that keeps data. A key with no credential serves
        nothing and does not count. Checking one costs a decryption, so a
        provider with no declared key is never checked, and the checks stop
        at the first answer.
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
