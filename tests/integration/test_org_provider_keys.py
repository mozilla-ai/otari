"""Integration tests for organization-scoped provider keys against a real DB.

Exercises the `org_provider_keys` / `workspace_provider_key_overrides` /
`workspace_provider_model_restrictions` migration, encryption at rest,
`set_org_default`, workspace override inheritance, model restrictions, the
dispatch-path overlay, and the tenancy authorization rules, at the service
layer (see `test_tenancy_authorization.py`'s module docstring for why: the
routes can only ever act as the one bootstrap operator, who is always an
owner, so the rules that matter most are only reachable by building
identities at whatever role a case needs).
"""

import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import col

from gateway.core.config import GatewayConfig
from gateway.core.database import _to_async_url
from gateway.exceptions.organizations_exceptions import NotAuthorizedError, WorkspaceNotFoundError
from gateway.exceptions.providers_exceptions import (
    OrgDefaultProviderKeyConflictError,
    OrgProviderKeyAlreadyExistsError,
    OrgProviderKeyArchivedError,
    OrgProviderKeyClientArgsRefusedError,
    OrgProviderKeyCredentialRequiredError,
    OrgProviderKeyDisabledForWorkspaceError,
    OrgProviderKeyEndpointAuthRefusedError,
    OrgProviderKeyInvalidSlugError,
    OrgProviderKeyNotArchivedError,
    OrgProviderKeyNotFoundError,
    OrgProviderKeyUnsafeApiBaseError,
    WorkspaceProviderKeyOverrideConflictError,
)
from gateway.models.provider_keys import (
    OrgProviderKey,
)
from gateway.models.tenancy import Organization, User, Workspace
from gateway.repositories.tenancy import (
    OrganizationMemberRepository,
    OrganizationRepository,
    OrgProviderKeyRepository,
    UserRepository,
    WorkspaceMemberRepository,
    WorkspaceProviderKeyOverrideRepository,
    WorkspaceRepository,
)
from gateway.schemas.providers import (
    EndpointAuthRequest,
    OrgProviderKeyCreateRequest,
    OrgProviderKeyPublic,
    OrgProviderKeyUpdateRequest,
    WorkspaceProviderKeyOverrideRequest,
)
from gateway.services.provider_kwargs import resolve_provider_selector, settle_configured_providers
from gateway.services.secret_box import encrypt_secret, generate_secret_key
from gateway.services.tenancy import OrgProviderKeyService
from gateway.services.tenancy.org_provider_key_service import (
    cached_org_model_restriction,
    refresh_org_provider_cache,
    reset_org_provider_cache,
)
from gateway.types.endpoint_auth import EndpointAuthMethod

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("public_dns")]


async def _organization(db: AsyncSession, *, slug: str = "acme") -> Organization:
    return await OrganizationRepository(db).create_organization(name=slug.title(), slug=slug, created_by_user_id=None)


async def _member(db: AsyncSession, organization: Organization, *, role: str, full_name: str) -> User:
    user = await UserRepository(db).create_local_identity(
        full_name=full_name,
        active_organization_id=organization.id,
    )
    await OrganizationMemberRepository(db).create_membership(
        organization_id=organization.id, user_id=user.id, role=role
    )
    return user


async def _workspace(
    db: AsyncSession, organization: Organization, *, name: str = "Default", owner: User | None = None
) -> Workspace:
    workspace = await WorkspaceRepository(db).create_workspace(
        name=name, organization_id=organization.id, created_by_user_id=owner.id if owner else None
    )
    if owner is not None:
        await WorkspaceMemberRepository(db).create(workspace_id=workspace.id, user_id=owner.id, role="owner")
    return workspace


@pytest.fixture(autouse=True)
def _secret_key_and_clean_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    reset_org_provider_cache()
    yield
    reset_org_provider_cache()


def _create_request(
    *, provider: str = "openai", name: str = "primary", api_key: str | None = "sk-live-1234"
) -> OrgProviderKeyCreateRequest:
    return OrgProviderKeyCreateRequest(provider=provider, name=name, api_key=api_key)


@asynccontextmanager
async def _committed_session(postgres_url: str) -> AsyncIterator[AsyncSession]:
    """A session of its own, for rows a test needs committed before another session acts."""
    url, connect_args = _to_async_url(postgres_url)
    engine = create_async_engine(url, connect_args=connect_args, pool_pre_ping=True)
    try:
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            yield session
            await session.close()
    finally:
        await engine.dispose()


# --------------------------------------------------------------------------- #
# CRUD
# --------------------------------------------------------------------------- #


async def test_crud_round_trip(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)

    created = await service.create_key_for_user(user=owner, request=_create_request())
    assert created.last4 == "1234"
    assert created.is_org_default is False

    listed = await service.list_keys_for_user(user=owner)
    assert [k.id for k in listed.data] == [created.id]

    updated = await service.update_key_for_user(
        user=owner, key_id=created.id, request=OrgProviderKeyUpdateRequest(name="renamed")
    )
    assert updated.name == "renamed"
    assert updated.last4 == "1234", "omitted api_key is left in place"

    archived = await service.archive_key_for_user(user=owner, key_id=created.id)
    assert archived.archived_at is not None

    restored = await service.restore_key_for_user(user=owner, key_id=created.id)
    assert restored.archived_at is None

    await service.archive_key_for_user(user=owner, key_id=created.id)
    await service.delete_key_for_user(user=owner, key_id=created.id)
    assert (await service.list_keys_for_user(user=owner, include_archived=True)).count == 0


async def test_moving_a_key_to_another_host_needs_its_credentials_again(async_db: AsyncSession) -> None:
    """The next call sends what the key holds to the new base URL, and an admin only ever reads ``last4``."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)
    created = await service.create_key_for_user(
        user=owner,
        request=OrgProviderKeyCreateRequest(
            provider="openai",
            name="primary",
            api_key="sk-live-1234",
            api_base="https://proxy/v1",
        ),
    )

    async def update(**fields: Any) -> OrgProviderKeyPublic:
        return await service.update_key_for_user(
            user=owner, key_id=created.id, request=OrgProviderKeyUpdateRequest(**fields)
        )

    for refused in ({"api_base": "https://elsewhere/v1"},):
        with pytest.raises(OrgProviderKeyCredentialRequiredError):
            await update(**refused)

    assert (await update(api_base="https://proxy/v1", name="same host")).api_base == "https://proxy/v1"
    moved = await update(api_base="https://elsewhere/v1", api_key="sk-live-5678")
    assert (moved.api_base, moved.last4) == ("https://elsewhere/v1", "5678")
    with pytest.raises(OrgProviderKeyInvalidSlugError):
        # A key named by its own prefix keeps an endpoint for that prefix to name.
        await update(api_base=None)


async def _key_with_endpoint_auth(service: OrgProviderKeyService, owner: User) -> OrgProviderKeyPublic:
    """A key carrying a whole endpoint credential."""
    created = await service.create_key_for_user(
        user=owner,
        request=OrgProviderKeyCreateRequest(
            provider="openai",
            name="primary",
            api_key="sk-live-1234",
            api_base="https://proxy/v1",
            endpoint_auth=EndpointAuthRequest(
                method=EndpointAuthMethod.STATIC_HEADER,
                header_name="Fastly-Key",
                secret="edge-secret",
                expires_at=datetime.now(UTC) + timedelta(days=30),
            ),
        ),
    )
    assert created.endpoint_auth is not None
    return created


async def _key_with_unreadable_endpoint_auth(
    async_db: AsyncSession, service: OrgProviderKeyService, owner: User
) -> OrgProviderKeyPublic:
    """A key whose stored method this build cannot read, as a later build then a rollback leaves it."""
    created = await _key_with_endpoint_auth(service, owner)
    await async_db.execute(
        update(OrgProviderKey).where(col(OrgProviderKey.id) == created.id).values(endpoint_auth_method="mtls")
    )
    return created


async def test_moving_the_address_asks_for_an_unreadable_endpoint_credential_again(
    async_db: AsyncSession,
) -> None:
    """A value is stored whether or not this build can read it, so the refusal names resending it."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)
    created = await _key_with_unreadable_endpoint_auth(async_db, service, owner)

    with pytest.raises(OrgProviderKeyCredentialRequiredError):
        await service.update_key_for_user(
            user=owner, key_id=created.id, request=OrgProviderKeyUpdateRequest(api_base="https://proxy/v2")
        )

    row = await async_db.get(OrgProviderKey, created.id)
    assert row is not None
    assert row.encrypted_endpoint_auth_secret is not None
    assert row.endpoint_auth_header_name == "Fastly-Key"


async def test_moving_a_key_to_a_plain_http_address_with_its_credential_resent_is_refused(
    async_db: AsyncSession,
) -> None:
    """The address gate admits http, so this is the only thing between the credential and the clear.

    The credentials are resent because a move refuses without them first, so an
    address-only move never reaches the rule under test.
    """
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)
    created = await _key_with_endpoint_auth(service, owner)

    with pytest.raises(OrgProviderKeyEndpointAuthRefusedError):
        await service.update_key_for_user(
            user=owner,
            key_id=created.id,
            request=OrgProviderKeyUpdateRequest(
                api_base="http://proxy/v1",
                api_key="sk-live-5678",
                endpoint_auth=EndpointAuthRequest(
                    method=EndpointAuthMethod.STATIC_HEADER,
                    header_name="Fastly-Key",
                    secret="edge-secret-2",
                    expires_at=datetime.now(UTC) + timedelta(days=30),
                ),
            ),
        )

    row = await async_db.get(OrgProviderKey, created.id)
    assert row is not None
    assert row.api_base == "https://proxy/v1"


async def test_a_key_with_no_credential_may_still_use_a_plain_http_address(async_db: AsyncSession) -> None:
    """The rule is about the credential travelling, so a key carrying none is not held to it."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)
    created = await service.create_key_for_user(
        user=owner,
        request=OrgProviderKeyCreateRequest(
            provider="openai", name="plain", api_key="sk-live-1234", api_base="http://proxy/v1"
        ),
    )

    assert created.api_base == "http://proxy/v1"
    assert created.endpoint_auth is None


async def test_an_unreadable_endpoint_credential_can_be_removed(async_db: AsyncSession) -> None:
    """Removing it reads nothing, so a row this build cannot read is not stuck carrying one."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)
    created = await _key_with_unreadable_endpoint_auth(async_db, service, owner)

    updated = await service.update_key_for_user(
        user=owner, key_id=created.id, request=OrgProviderKeyUpdateRequest(name="renamed", endpoint_auth=None)
    )

    assert (updated.name, updated.endpoint_auth) == ("renamed", None)
    row = await async_db.get(OrgProviderKey, created.id)
    assert row is not None
    assert row.encrypted_endpoint_auth_secret is None
    assert row.endpoint_auth_method is None


async def test_an_unreadable_endpoint_credential_can_be_replaced_whole(async_db: AsyncSession) -> None:
    """A credential sent with its own value keeps nothing, so replacing it reads nothing either."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)
    created = await _key_with_unreadable_endpoint_auth(async_db, service, owner)

    updated = await service.update_key_for_user(
        user=owner,
        key_id=created.id,
        request=OrgProviderKeyUpdateRequest(
            endpoint_auth=EndpointAuthRequest(
                method=EndpointAuthMethod.STATIC_HEADER,
                header_name="CF-Access-Client-Id",
                secret="replaced-9f2a",
                expires_at=datetime.now(UTC) + timedelta(days=30),
            )
        ),
    )

    assert updated.endpoint_auth is not None
    assert (updated.endpoint_auth.header_name, updated.endpoint_auth.last4) == ("CF-Access-Client-Id", "9f2a")


_ENDPOINT_AUTH_COLUMNS = (
    "encrypted_endpoint_auth_secret",
    "endpoint_auth_expires_at",
    "endpoint_auth_header_name",
    "endpoint_auth_last4",
    "endpoint_auth_method",
)


@pytest.mark.parametrize("column", _ENDPOINT_AUTH_COLUMNS)
async def test_the_database_refuses_an_endpoint_credential_missing_one_column(
    async_db: AsyncSession, column: str
) -> None:
    """The five columns carry one credential, so a row holding four of them is refused.

    The service writes all five together, so this reaches past it to the
    database, which holds the rule for every writer.
    """
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)
    created = await _key_with_endpoint_auth(service, owner)

    with pytest.raises(IntegrityError):
        await async_db.execute(
            update(OrgProviderKey).where(col(OrgProviderKey.id) == created.id).values(**{column: None})
        )
    await async_db.rollback()


async def test_clearing_every_endpoint_credential_column_is_allowed(async_db: AsyncSession) -> None:
    """A key that carries no endpoint credential is the ordinary case, so all five NULL must store."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)
    created = await _key_with_endpoint_auth(service, owner)

    await async_db.execute(
        update(OrgProviderKey)
        .where(col(OrgProviderKey.id) == created.id)
        .values(**dict.fromkeys(_ENDPOINT_AUTH_COLUMNS))
    )

    row = await async_db.get(OrgProviderKey, created.id)
    assert row is not None
    assert row.endpoint_auth is None


async def test_a_provider_counts_as_zero_data_retention_only_while_every_key_declares_it(
    async_db: AsyncSession,
) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)
    primary = await service.create_key_for_user(
        user=owner,
        request=OrgProviderKeyCreateRequest(
            provider="openai", name="primary", api_key="sk-live-1234", zero_data_retention=True
        ),
    )
    assert primary.zero_data_retention is True

    async def declared() -> frozenset[str]:
        return await service.get_zero_data_retention_providers(organization_id=organization.id)

    assert await declared() == frozenset({"openai"})
    second = await service.create_key_for_user(user=owner, request=_create_request(name="second"))
    assert second.zero_data_retention is False
    assert await declared() == frozenset()

    kept = await service.update_key_for_user(
        user=owner, key_id=second.id, request=OrgProviderKeyUpdateRequest(zero_data_retention=None)
    )
    assert kept.zero_data_retention is False, "an explicit null changes nothing"
    await service.update_key_for_user(
        user=owner, key_id=second.id, request=OrgProviderKeyUpdateRequest(zero_data_retention=True)
    )
    assert await declared() == frozenset({"openai"})

    await service.create_key_for_user(user=owner, request=_create_request(name="keyless", api_key=None))
    assert await declared() == frozenset({"openai"}), "a key with no credential serves nothing"
    await service.create_key_for_user(
        user=owner, request=OrgProviderKeyCreateRequest(provider="openai", name="blank base", api_base="")
    )
    assert await declared() == frozenset({"openai"}), "an empty base URL is no credential either"


@pytest.mark.parametrize(
    "api_base",
    [
        "http://127.0.0.1:8000/v1",
        "http://10.0.0.5/v1",
        "http://169.254.169.254/latest",
        "http://100.100.100.200/",
        "http://[::1]/v1",
    ],
)
async def test_an_internal_api_base_is_refused_whatever_provider_allow_private_hosts_says(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch, api_base: str
) -> None:
    """An organization chose the address, so the operator's allowance for its own endpoints does not reach it."""
    monkeypatch.setenv("OTARI_PROVIDER_ALLOW_PRIVATE_HOSTS", "true")
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)

    with pytest.raises(OrgProviderKeyUnsafeApiBaseError):
        await service.create_key_for_user(
            user=owner,
            request=OrgProviderKeyCreateRequest(provider="openai", name="internal", api_base=api_base),
        )

    created = await service.create_key_for_user(
        user=owner, request=OrgProviderKeyCreateRequest(provider="openai", name="public", api_base="https://1.1.1.1/v1")
    )
    with pytest.raises(OrgProviderKeyUnsafeApiBaseError):
        await service.update_key_for_user(
            user=owner, key_id=created.id, request=OrgProviderKeyUpdateRequest(api_base=api_base)
        )


async def test_a_provider_whose_client_cannot_be_pinned_takes_no_api_base(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)

    with pytest.raises(OrgProviderKeyUnsafeApiBaseError, match="cannot take a custom api_base"):
        await service.create_key_for_user(
            user=owner,
            request=OrgProviderKeyCreateRequest(provider="mistral", name="m", api_base="https://1.1.1.1/v1"),
        )


@pytest.mark.parametrize(
    ("provider", "client_args"),
    [
        ("openai", {"default_headers": {"Authorization": "Bearer internal"}}),
        ("openai", {"http_client": "anything"}),
        ("cerebras", {"base_url": "http://169.254.169.254"}),
        ("bedrock", {"region_name": "us-east-1", "endpoint_url": "http://10.0.0.1"}),
        ("bedrock", {"region_name": "us-east-1", "profile_name": "operator"}),
        ("gemini", {"http_options": {"base_url": "http://10.0.0.1"}}),
    ],
)
async def test_client_args_outside_the_providers_allow_list_are_refused(
    async_db: AsyncSession, provider: str, client_args: dict[str, Any]
) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)

    with pytest.raises(OrgProviderKeyClientArgsRefusedError):
        await service.create_key_for_user(
            user=owner,
            request=OrgProviderKeyCreateRequest(provider=provider, name="k", api_key="sk-1", client_args=client_args),
        )

    created = await service.create_key_for_user(
        user=owner, request=OrgProviderKeyCreateRequest(provider=provider, name="ok", api_key="sk-1")
    )
    with pytest.raises(OrgProviderKeyClientArgsRefusedError):
        await service.update_key_for_user(
            user=owner, key_id=created.id, request=OrgProviderKeyUpdateRequest(client_args=client_args)
        )


async def test_delete_requires_archived_first(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)
    created = await service.create_key_for_user(user=owner, request=_create_request())

    with pytest.raises(OrgProviderKeyNotArchivedError):
        await service.delete_key_for_user(user=owner, key_id=created.id)


async def test_updating_a_nonexistent_key_is_not_found(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)

    with pytest.raises(OrgProviderKeyNotFoundError):
        await service.update_key_for_user(
            user=owner, key_id=uuid.uuid4(), request=OrgProviderKeyUpdateRequest(name="new-name")
        )


async def test_a_key_from_another_organization_is_not_found(async_db: AsyncSession) -> None:
    organization_a = await _organization(async_db, slug="a")
    organization_b = await _organization(async_db, slug="b")
    owner_a = await _member(async_db, organization_a, role="owner", full_name="Owner A")
    owner_b = await _member(async_db, organization_b, role="owner", full_name="Owner B")
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=owner_a, request=_create_request())

    with pytest.raises(OrgProviderKeyNotFoundError):
        await service.archive_key_for_user(user=owner_b, key_id=key.id)


async def test_create_duplicate_provider_name_conflicts(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)
    await service.create_key_for_user(user=owner, request=_create_request())

    with pytest.raises(OrgProviderKeyAlreadyExistsError):
        await service.create_key_for_user(user=owner, request=_create_request())


async def test_a_rename_that_loses_the_name_race_is_a_conflict(
    async_db: AsyncSession, postgres_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The unique constraint decides a name taken after the pre-check, and the
    rollback that follows expires every instance the session holds. The conflict
    still names the provider and the requested name.

    The keys are created and committed in a session of their own, because the
    losing rename's rollback takes its session down with it.
    """
    async with _committed_session(postgres_url) as setup:
        organization = await _organization(setup)
        owner = await _member(setup, organization, role="owner", full_name="Owner")
        service = OrgProviderKeyService(setup)
        await service.create_key_for_user(user=owner, request=_create_request(name="alpha"))
        beta = await service.create_key_for_user(user=owner, request=_create_request(name="beta"))

    service = OrgProviderKeyService(async_db)

    async def _precheck_misses_the_taken_name(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(service.keys, "get_by_org_provider_name", _precheck_misses_the_taken_name)

    with pytest.raises(OrgProviderKeyAlreadyExistsError, match="'alpha'"):
        await service.update_key_for_user(user=owner, key_id=beta.id, request=OrgProviderKeyUpdateRequest(name="alpha"))

    async with _committed_session(postgres_url) as check:
        stored = await check.get(OrgProviderKey, beta.id)
        assert stored is not None
        assert stored.name == "beta"


async def test_plain_member_cannot_create_a_key(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    member = await _member(async_db, organization, role="member", full_name="Member")
    service = OrgProviderKeyService(async_db)

    with pytest.raises(NotAuthorizedError):
        await service.create_key_for_user(user=member, request=_create_request())


async def test_plain_member_cannot_set_or_remove_the_default(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    member = await _member(async_db, organization, role="member", full_name="Member")
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=owner, request=_create_request())
    await service.set_org_default_for_user(user=owner, key_id=key.id)

    with pytest.raises(NotAuthorizedError):
        await service.set_org_default_for_user(user=member, key_id=key.id)
    with pytest.raises(NotAuthorizedError):
        await service.unset_org_default_for_user(user=member, key_id=key.id)


async def test_plain_member_cannot_list_keys(async_db: AsyncSession) -> None:
    """The list read is management-gated too (otari-ai#1944): a row names the
    provider, the endpoint and the credential's last four, and the roles matrix
    puts that out of a member's sight. The admin who set the key still reads it
    back, `client_args` included."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    member = await _member(async_db, organization, role="member", full_name="Member")
    service = OrgProviderKeyService(async_db)
    await service.create_key_for_user(
        user=owner,
        request=OrgProviderKeyCreateRequest(
            provider="openai", name="primary", api_key="sk-live-1234", client_args={"organization": "org-acme"}
        ),
    )

    as_owner = await service.list_keys_for_user(user=owner)
    assert as_owner.data[0].client_args == {"organization": "org-acme"}

    with pytest.raises(NotAuthorizedError):
        await service.list_keys_for_user(user=member)


async def test_a_superuser_with_only_a_member_role_cannot_list_keys(async_db: AsyncSession) -> None:
    """The gate is `require_active_organization_management_access`, which no longer
    admits a superuser whatever their role: deployment-operator status is not an
    organization role, and does not stand in for one here. mozilla-ai/otari#1011."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    operator = await _member(async_db, organization, role="member", full_name="Operator")
    operator.is_superuser = True
    async_db.add(operator)
    await async_db.commit()
    service = OrgProviderKeyService(async_db)
    await service.create_key_for_user(user=owner, request=_create_request())

    with pytest.raises(NotAuthorizedError):
        await service.list_keys_for_user(user=operator)


async def test_credential_shaped_client_args_are_redacted_even_for_the_admin_who_set_them(
    async_db: AsyncSession,
) -> None:
    """A credential-shaped field placed in `client_args` (this gateway's own
    Bedrock support genuinely needs `aws_access_key_id`/`aws_secret_access_key`
    there, so the field cannot simply be rejected outright) never round-trips,
    the same treatment `encrypted_api_key` itself already gets: only `last4`
    comes back, never the plaintext. The admin who set it is the only reader
    this surface has left, so the masking has to hold for them: there is no
    lower-privileged audience a coarser gate could withhold the field from."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)
    await service.create_key_for_user(
        user=owner,
        request=OrgProviderKeyCreateRequest(
            provider="bedrock",
            name="primary",
            api_key="bearer-token",
            client_args={
                "region_name": "us-east-1",
                "aws_access_key_id": "AKIAABCDEFGHIJKLMNOP",
                "aws_secret_access_key": "supersecretvalue",
            },
        ),
    )

    as_owner = await service.list_keys_for_user(user=owner)
    assert as_owner.data[0].client_args == {
        "region_name": "us-east-1",
        "aws_access_key_id": "***",
        "aws_secret_access_key": "***",
    }


# --------------------------------------------------------------------------- #
# set_org_default
# --------------------------------------------------------------------------- #


async def test_set_org_default_clears_the_previous_default(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)

    first = await service.create_key_for_user(user=owner, request=_create_request(name="first"))
    second = await service.create_key_for_user(user=owner, request=_create_request(name="second"))

    first = await service.set_org_default_for_user(user=owner, key_id=first.id)
    assert first.is_org_default is True

    second = await service.set_org_default_for_user(user=owner, key_id=second.id)
    assert second.is_org_default is True
    refreshed_first = (await service.list_keys_for_user(user=owner)).data
    assert next(k for k in refreshed_first if k.id == first.id).is_org_default is False


async def test_set_org_default_refuses_an_archived_key(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=owner, request=_create_request())
    await service.archive_key_for_user(user=owner, key_id=key.id)

    with pytest.raises(OrgProviderKeyArchivedError):
        await service.set_org_default_for_user(user=owner, key_id=key.id)


async def test_unset_org_default_clears_the_flag_and_is_idempotent(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=owner, request=_create_request())
    await service.set_org_default_for_user(user=owner, key_id=key.id)

    unset = await service.unset_org_default_for_user(user=owner, key_id=key.id)
    assert unset.is_org_default is False
    assert (await service.list_keys_for_user(user=owner)).data[0].is_org_default is False

    again = await service.unset_org_default_for_user(user=owner, key_id=key.id)
    assert again.is_org_default is False


async def test_the_partial_unique_index_admits_only_one_default_per_org_and_provider(
    async_db: AsyncSession,
) -> None:
    """The database-level guarantee `set_org_default`'s race handling depends on:
    a second row with ``is_org_default=True`` for the same (organization,
    provider) violates ``uq_org_provider_keys_org_default`` even though the two
    rows are otherwise unrelated. Exercised directly against the constraint in
    one session rather than with two genuinely concurrent transactions: the
    repository's ``set_org_default`` clears every sibling before setting its
    own row, so the only way two rows both end up ``is_org_default=True`` is
    a race the index alone decides, which is what this pins."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)
    first = await service.create_key_for_user(user=owner, request=_create_request(name="first"))
    await service.set_org_default_for_user(user=owner, key_id=first.id)

    second_row = OrgProviderKey(organization_id=organization.id, provider="openai", name="second", is_org_default=True)
    async_db.add(second_row)
    with pytest.raises(IntegrityError):
        await async_db.flush()


async def test_a_default_election_that_loses_the_index_race_is_a_conflict(
    async_db: AsyncSession, postgres_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The partial unique index is the arbiter: a default that committed after this
    call cleared the siblings makes this election fail. The conflict names the
    provider, read before the rollback expires the row.

    The first key is created and committed in a session of its own, because the
    losing election's rollback takes its session down with it.
    """
    async with _committed_session(postgres_url) as setup:
        organization = await _organization(setup)
        owner = await _member(setup, organization, role="owner", full_name="Owner")
        service = OrgProviderKeyService(setup)
        first = await service.create_key_for_user(user=owner, request=_create_request(name="first"))
        await service.set_org_default_for_user(user=owner, key_id=first.id)
        second = await service.create_key_for_user(user=owner, request=_create_request(name="second"))

    service = OrgProviderKeyService(async_db)

    async def _clears_nothing_meanwhile(key: OrgProviderKey) -> OrgProviderKey:
        key.is_org_default = True
        async_db.add(key)
        await async_db.flush()
        await async_db.refresh(key)
        return key

    monkeypatch.setattr(service.keys, "set_org_default", _clears_nothing_meanwhile)

    with pytest.raises(OrgDefaultProviderKeyConflictError, match="'openai'"):
        await service.set_org_default_for_user(user=owner, key_id=second.id)


# --------------------------------------------------------------------------- #
# Workspace inheritance and overrides
# --------------------------------------------------------------------------- #


async def test_workspace_with_no_override_inherits_org_default(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = OrgProviderKeyService(async_db)

    key = await service.create_key_for_user(user=owner, request=_create_request())
    await service.set_org_default_for_user(user=owner, key_id=key.id)

    effective = await service.list_effective_keys_for_workspace(user=owner, workspace_id=workspace.id)
    (view,) = effective.data
    assert view.is_effective_default is True
    assert view.is_effective_enabled is True
    assert view.is_default is False, "no override row exists; the effective flag comes from the org default"


async def test_a_key_that_will_not_decrypt_says_so_on_both_surfaces(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A credential this deployment cannot read is listed, and reports that it cannot serve.

    The override flags answer what the workspace chose and stay true, because
    the workspace chose nothing: the credential is what broke. So the row is
    otherwise identical to a working key while the catalog withholds its
    provider, and the two surfaces disagree with nothing on this one to explain
    it. That is the state a migration run under a different ``OTARI_SECRET_KEY``
    leaves behind.
    """
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = OrgProviderKeyService(async_db)

    key = await service.create_key_for_user(user=owner, request=_create_request())
    assert key.usable is True

    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    reset_org_provider_cache()

    (listed,) = (await service.list_keys_for_user(user=owner)).data
    assert listed.usable is False
    # Still listed, and still carrying its tail: replacing it is the fix, so a
    # row the deployment cannot read must not vanish from the page that edits it.
    assert listed.last4 == "1234"

    (view,) = (await service.list_effective_keys_for_workspace(user=owner, workspace_id=workspace.id)).data
    assert view.usable is False
    assert view.is_effective_enabled is True
    assert view.is_effective_default is True


async def test_sibling_workspace_can_pin_a_different_key(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace_a = await _workspace(async_db, organization, name="A", owner=owner)
    workspace_b = await _workspace(async_db, organization, name="B", owner=owner)
    service = OrgProviderKeyService(async_db)

    default_key = await service.create_key_for_user(user=owner, request=_create_request(name="default"))
    await service.set_org_default_for_user(user=owner, key_id=default_key.id)
    other_key = await service.create_key_for_user(user=owner, request=_create_request(name="other"))

    await service.set_workspace_override_for_user(
        user=owner,
        workspace_id=workspace_b.id,
        key_id=other_key.id,
        request=WorkspaceProviderKeyOverrideRequest(is_default=True),
    )

    a_effective = await service.list_effective_keys_for_workspace(user=owner, workspace_id=workspace_a.id)
    assert next(k for k in a_effective.data if k.is_effective_default).org_provider_key_id == default_key.id

    b_effective = await service.list_effective_keys_for_workspace(user=owner, workspace_id=workspace_b.id)
    assert next(k for k in b_effective.data if k.is_effective_default).org_provider_key_id == other_key.id


async def test_archiving_the_default_falls_through_to_earliest_fallback(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = OrgProviderKeyService(async_db)

    fallback = await service.create_key_for_user(user=owner, request=_create_request(name="fallback"))
    default_key = await service.create_key_for_user(user=owner, request=_create_request(name="default"))
    await service.set_org_default_for_user(user=owner, key_id=default_key.id)

    await service.archive_key_for_user(user=owner, key_id=default_key.id)

    effective = await service.list_effective_keys_for_workspace(user=owner, workspace_id=workspace.id)
    assert [k.org_provider_key_id for k in effective.data] == [fallback.id], "the archived key is not a candidate"
    assert effective.data[0].is_effective_default is True


async def test_pinning_reenables_a_disabled_key_and_disabling_unpins(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=owner, request=_create_request())

    disabled = await service.set_workspace_override_for_user(
        user=owner, workspace_id=workspace.id, key_id=key.id, request=WorkspaceProviderKeyOverrideRequest(disabled=True)
    )
    assert disabled.disabled is True

    pinned = await service.set_workspace_override_for_user(
        user=owner,
        workspace_id=workspace.id,
        key_id=key.id,
        request=WorkspaceProviderKeyOverrideRequest(is_default=True),
    )
    assert pinned.is_default is True
    assert pinned.disabled is False, "pinning re-enables"

    reset = await service.set_workspace_override_for_user(
        user=owner, workspace_id=workspace.id, key_id=key.id, request=WorkspaceProviderKeyOverrideRequest(disabled=True)
    )
    assert reset.disabled is True
    assert reset.is_default is False, "disabling un-pins"


async def test_repinning_an_already_pinned_key_stays_pinned(async_db: AsyncSession) -> None:
    """Regression: `clear_workspace_pinned_default` must exclude the key being
    (re-)pinned. Clearing it too raced the ORM's own change tracking: a bulk
    UPDATE with ``synchronize_session=False`` cleared the row in the database
    without the loaded object noticing, so the following ``is_default = True``
    assignment looked like a no-op to SQLAlchemy and was never re-flushed,
    silently un-pinning a key an admin asked to keep pinned."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=owner, request=_create_request())

    first = await service.set_workspace_override_for_user(
        user=owner,
        workspace_id=workspace.id,
        key_id=key.id,
        request=WorkspaceProviderKeyOverrideRequest(is_default=True),
    )
    assert first.is_default is True

    again = await service.set_workspace_override_for_user(
        user=owner,
        workspace_id=workspace.id,
        key_id=key.id,
        request=WorkspaceProviderKeyOverrideRequest(is_default=True),
    )
    assert again.is_default is True


async def test_conflicting_explicit_pin_and_disable_is_refused(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=owner, request=_create_request())

    with pytest.raises(WorkspaceProviderKeyOverrideConflictError):
        await service.set_workspace_override_for_user(
            user=owner,
            workspace_id=workspace.id,
            key_id=key.id,
            request=WorkspaceProviderKeyOverrideRequest(is_default=True, disabled=True),
        )


async def test_disabling_a_key_cascades_deleting_its_model_restrictions(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=owner, request=_create_request())

    await service.add_model_restriction_for_user(user=owner, workspace_id=workspace.id, key_id=key.id, model="gpt-4o")
    assert (
        await service.list_model_restrictions_for_user(user=owner, workspace_id=workspace.id, key_id=key.id)
    ).models == ["gpt-4o"]

    await service.set_workspace_override_for_user(
        user=owner, workspace_id=workspace.id, key_id=key.id, request=WorkspaceProviderKeyOverrideRequest(disabled=True)
    )

    assert (
        await service.list_model_restrictions_for_user(user=owner, workspace_id=workspace.id, key_id=key.id)
    ).models == []


async def test_the_effective_view_carries_each_key_allow_list(async_db: AsyncSession) -> None:
    """The narrowing travels on the row beside the flags, so a caller summarizing
    a workspace reads both in one call rather than one call per key. An empty
    list is the common answer and means every model the key serves."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = OrgProviderKeyService(async_db)
    narrowed = await service.create_key_for_user(user=owner, request=_create_request(name="narrowed"))
    open_key = await service.create_key_for_user(user=owner, request=_create_request(name="open"))

    await service.add_model_restriction_for_user(
        user=owner, workspace_id=workspace.id, key_id=narrowed.id, model="gpt-4o-mini"
    )
    await service.add_model_restriction_for_user(
        user=owner, workspace_id=workspace.id, key_id=narrowed.id, model="gpt-4o"
    )

    effective = await service.list_effective_keys_for_workspace(user=owner, workspace_id=workspace.id)
    by_key = {row.org_provider_key_id: row.allowed_models for row in effective.data}
    assert by_key[narrowed.id] == ["gpt-4o", "gpt-4o-mini"], "sorted, as the repository orders them"
    assert by_key[open_key.id] == []


async def test_a_sibling_workspace_allow_list_does_not_leak_into_this_one(async_db: AsyncSession) -> None:
    """The batch read filters on the two columns independently, so a pair nobody
    asked about can match the query. One workspace's narrowing must not show up
    on another's view of the same key."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace_a = await _workspace(async_db, organization, name="A", owner=owner)
    workspace_b = await _workspace(async_db, organization, name="B", owner=owner)
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=owner, request=_create_request())

    await service.add_model_restriction_for_user(user=owner, workspace_id=workspace_a.id, key_id=key.id, model="gpt-4o")

    b_effective = await service.list_effective_keys_for_workspace(user=owner, workspace_id=workspace_b.id)
    assert [row.allowed_models for row in b_effective.data] == [[]]


async def test_an_override_write_answers_with_the_allow_list_it_left_behind(async_db: AsyncSession) -> None:
    """Pinning keeps the narrowing, disabling deletes it, and both say so in the
    row they return: the dashboard renders that row, so a stale allow-list on it
    would report a narrowing the gateway no longer holds."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=owner, request=_create_request())
    await service.add_model_restriction_for_user(user=owner, workspace_id=workspace.id, key_id=key.id, model="gpt-4o")

    pinned = await service.set_workspace_override_for_user(
        user=owner,
        workspace_id=workspace.id,
        key_id=key.id,
        request=WorkspaceProviderKeyOverrideRequest(is_default=True),
    )
    assert pinned.allowed_models == ["gpt-4o"]

    disabled = await service.set_workspace_override_for_user(
        user=owner, workspace_id=workspace.id, key_id=key.id, request=WorkspaceProviderKeyOverrideRequest(disabled=True)
    )
    assert disabled.allowed_models == [], "disabling deletes the allow-list, so the row cannot still name it"


async def test_restricting_models_on_a_disabled_key_is_refused(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=owner, request=_create_request())
    await service.set_workspace_override_for_user(
        user=owner, workspace_id=workspace.id, key_id=key.id, request=WorkspaceProviderKeyOverrideRequest(disabled=True)
    )

    with pytest.raises(OrgProviderKeyDisabledForWorkspaceError):
        await service.add_model_restriction_for_user(
            user=owner, workspace_id=workspace.id, key_id=key.id, model="gpt-4o"
        )


async def test_model_restriction_is_cached_for_the_active_key(async_db: AsyncSession) -> None:
    """The dispatch-path cache carries the active key's model allow-list too
    (otari#643 review), not only its credentials: a workspace restricted to
    one model must not be able to dispatch every model with the same key."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=owner, request=_create_request())
    await service.set_org_default_for_user(user=owner, key_id=key.id)
    await service.add_model_restriction_for_user(user=owner, workspace_id=workspace.id, key_id=key.id, model="gpt-4o")

    await refresh_org_provider_cache(async_db)

    assert cached_org_model_restriction(workspace.id, "openai") == ["gpt-4o"]


async def test_adding_a_model_restriction_refreshes_the_cache_immediately(async_db: AsyncSession) -> None:
    """Regression: add_model_restriction_for_user/remove_model_restriction_for_user
    must refresh the overlay themselves, like every other mutation on this
    surface, rather than leaving dispatch to serve the stale allow-list for up
    to ORG_PROVIDER_CACHE_TTL_SECONDS on the very worker that made the change."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=owner, request=_create_request())
    await service.set_org_default_for_user(user=owner, key_id=key.id)
    await refresh_org_provider_cache(async_db)
    assert cached_org_model_restriction(workspace.id, "openai") is None

    await service.add_model_restriction_for_user(user=owner, workspace_id=workspace.id, key_id=key.id, model="gpt-4o")
    assert cached_org_model_restriction(workspace.id, "openai") == ["gpt-4o"], "no manual refresh call here"

    await service.remove_model_restriction_for_user(
        user=owner, workspace_id=workspace.id, key_id=key.id, model="gpt-4o"
    )
    assert cached_org_model_restriction(workspace.id, "openai") is None, "no manual refresh call here either"


async def test_model_restriction_is_absent_with_no_restrictions_configured(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=owner, request=_create_request())
    await service.set_org_default_for_user(user=owner, key_id=key.id)

    await refresh_org_provider_cache(async_db)

    assert cached_org_model_restriction(workspace.id, "openai") is None


async def test_model_restriction_follows_the_active_key_not_a_stale_one(async_db: AsyncSession) -> None:
    """Restricting key A's models must not leak onto key B once B becomes the
    workspace's active key: the cache keys restrictions by the resolved
    key's id, not by (workspace, provider) alone."""
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = OrgProviderKeyService(async_db)
    key_a = await service.create_key_for_user(user=owner, request=_create_request(name="a"))
    await service.set_org_default_for_user(user=owner, key_id=key_a.id)
    await service.add_model_restriction_for_user(user=owner, workspace_id=workspace.id, key_id=key_a.id, model="gpt-4o")

    key_b = await service.create_key_for_user(user=owner, request=_create_request(name="b"))
    await service.set_org_default_for_user(user=owner, key_id=key_b.id)

    await refresh_org_provider_cache(async_db)

    assert cached_org_model_restriction(workspace.id, "openai") is None


async def test_workspace_owner_who_is_not_an_org_admin_can_still_set_overrides(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    admin = await _member(async_db, organization, role="owner", full_name="Admin")
    plain_member = await _member(async_db, organization, role="member", full_name="Member")
    workspace = await _workspace(async_db, organization, owner=plain_member)
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=admin, request=_create_request())

    # The workspace's own owner, an organization plain member otherwise,
    # may still pin/disable a key for that one workspace.
    result = await service.set_workspace_override_for_user(
        user=plain_member,
        workspace_id=workspace.id,
        key_id=key.id,
        request=WorkspaceProviderKeyOverrideRequest(is_default=True),
    )
    assert result.is_default is True


async def test_org_member_with_no_workspace_membership_gets_workspace_not_found(async_db: AsyncSession) -> None:
    """Not a member of the workspace at all: 404, matching `WorkspaceService`'s
    own rule that a workspace the caller cannot see must be indistinguishable
    from one that does not exist."""
    organization = await _organization(async_db)
    admin = await _member(async_db, organization, role="owner", full_name="Admin")
    outsider = await _member(async_db, organization, role="member", full_name="Outsider")
    workspace = await _workspace(async_db, organization, owner=admin)
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=admin, request=_create_request())

    with pytest.raises(WorkspaceNotFoundError):
        await service.set_workspace_override_for_user(
            user=outsider,
            workspace_id=workspace.id,
            key_id=key.id,
            request=WorkspaceProviderKeyOverrideRequest(is_default=True),
        )


async def test_workspace_member_without_management_role_cannot_set_overrides(async_db: AsyncSession) -> None:
    """A plain member of the workspace can see it, but not manage its keys: 403."""
    organization = await _organization(async_db)
    admin = await _member(async_db, organization, role="owner", full_name="Admin")
    plain_workspace_member = await _member(async_db, organization, role="member", full_name="Plain")
    workspace = await _workspace(async_db, organization, owner=admin)
    await WorkspaceMemberRepository(async_db).create(
        workspace_id=workspace.id, user_id=plain_workspace_member.id, role="member"
    )
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=admin, request=_create_request())

    with pytest.raises(NotAuthorizedError):
        await service.set_workspace_override_for_user(
            user=plain_workspace_member,
            workspace_id=workspace.id,
            key_id=key.id,
            request=WorkspaceProviderKeyOverrideRequest(is_default=True),
        )


# --------------------------------------------------------------------------- #
# Dispatch-path integration
# --------------------------------------------------------------------------- #


async def test_dispatch_resolves_an_organization_scoped_key_with_no_config_entry(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=owner, request=_create_request(api_key="sk-org-scoped-5678"))
    await service.set_org_default_for_user(user=owner, key_id=key.id)

    await refresh_org_provider_cache(async_db)

    config = GatewayConfig(providers={})
    resolved = resolve_provider_selector(config, "openai:gpt-4o", workspace_id=workspace.id)
    assert resolved.kwargs["api_key"] == "sk-org-scoped-5678"


async def test_an_instance_addressed_selector_never_consults_organization_scoped_keys(
    async_db: AsyncSession,
) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=owner, request=_create_request(api_key="sk-org-scoped-5678"))
    await service.set_org_default_for_user(user=owner, key_id=key.id)
    await refresh_org_provider_cache(async_db)

    # "openai" here is a config.yml *instance* name, disjoint from the bare
    # "openai:model" selector the previous test used; the config-file key wins
    # outright and the organization-scoped one is never consulted.
    config = GatewayConfig(providers={"openai": {"api_key": "sk-config-file"}})
    resolved = resolve_provider_selector(config, "openai:gpt-4o", workspace_id=workspace.id)
    assert resolved.kwargs["api_key"] == "sk-config-file"


async def test_a_config_entry_without_a_credential_does_not_shadow_an_organization_scoped_key(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    workspace = await _workspace(async_db, organization, owner=owner)
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=owner, request=_create_request(api_key="sk-org-scoped-5678"))
    await service.set_org_default_for_user(user=owner, key_id=key.id)
    await refresh_org_provider_cache(async_db)

    # The config.yml entry is there in name only (``api_key: ${OPENAI_API_KEY}``
    # with the variable empty). Once the configured providers are settled it is
    # gone, so the selector is bare and the organization's own key serves it.
    config = GatewayConfig(providers={"openai": {"api_key": ""}})
    settle_configured_providers(config)
    assert "openai" not in config.providers

    resolved = resolve_provider_selector(config, "openai:gpt-4o", workspace_id=workspace.id)
    assert resolved.kwargs["api_key"] == "sk-org-scoped-5678"


async def test_dispatch_without_workspace_id_ignores_organization_scoped_keys(async_db: AsyncSession) -> None:
    organization = await _organization(async_db)
    owner = await _member(async_db, organization, role="owner", full_name="Owner")
    service = OrgProviderKeyService(async_db)
    key = await service.create_key_for_user(user=owner, request=_create_request())
    await service.set_org_default_for_user(user=owner, key_id=key.id)
    await refresh_org_provider_cache(async_db)

    # No config.yml provider and no workspace_id: this must behave exactly as
    # it did before this feature existed, i.e. no credentials found (any-llm's
    # own env-var fallback would apply next, at the actual dispatch call, not
    # here), rather than a silent org-scoped resolution finding the org default
    # anyway because it happens to be the only key configured anywhere.
    config = GatewayConfig(providers={})
    resolved = resolve_provider_selector(config, "openai:gpt-4o")
    assert resolved.kwargs == {}


def _stored_api_key(key_state: str) -> str | None:
    if key_state == "decrypts":
        return encrypt_secret("sk-live-1234")
    if key_state == "does_not_decrypt":
        return "not-a-fernet-token"
    return None


@pytest.mark.parametrize(
    ("key_state", "workspace_count", "disabled_in_last_workspace", "expected"),
    [
        pytest.param(None, 1, False, frozenset(), id="no-key"),
        pytest.param("decrypts", 0, False, frozenset({"openai"}), id="no-workspaces"),
        pytest.param("decrypts", 2, False, frozenset({"openai"}), id="every-workspace-uses-the-key"),
        pytest.param("decrypts", 2, True, frozenset(), id="one-workspace-disables-the-key"),
        pytest.param("no_api_key_or_base_url", 1, False, frozenset(), id="key-without-a-credential"),
        pytest.param("does_not_decrypt", 1, False, frozenset(), id="key-that-does-not-decrypt"),
    ],
)
async def test_get_byo_providers(
    async_db: AsyncSession,
    key_state: str | None,
    workspace_count: int,
    disabled_in_last_workspace: bool,
    expected: frozenset[str],
) -> None:
    organization = await _organization(async_db)
    workspaces = [await _workspace(async_db, organization, name=f"W{index}") for index in range(workspace_count)]
    if key_state is not None:
        key = await OrgProviderKeyRepository(async_db).create_key(
            organization_id=organization.id,
            provider="openai",
            name="primary",
            encrypted_api_key=_stored_api_key(key_state),
            last4=None,
            api_base=None,
            encrypted_client_args=None,
        )
        if disabled_in_last_workspace:
            await WorkspaceProviderKeyOverrideRepository(async_db).create(
                workspace_id=workspaces[-1].id,
                organization_id=organization.id,
                org_provider_key_id=key.id,
                is_default=False,
                disabled=True,
            )

    assert await OrgProviderKeyService(async_db).get_byo_providers(organization_id=organization.id) == expected
