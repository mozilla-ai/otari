import asyncio
import secrets
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps._base import (
    UnitOfWorkDep,
    get_config,
    get_container,
    get_unit_of_work,
)
from gateway.api.deps._deployment_access import deployment_administration_access
from gateway.api.key_scopes import UndeclaredKeyScope, declared_key_scope
from gateway.auth.models import MCP_ACCESS_TOKEN_PREFIX, PERSONAL_ACCESS_TOKEN_PREFIX, hash_key
from gateway.core.change_audit import ChangeActor, set_change_actor
from gateway.core.config import (
    API_KEY_HEADER,
    X_API_KEY_HEADER,
    GatewayConfig,
)
from gateway.core.database import (
    DATABASE_ERRORS,
    create_session,
    describe_database_error,
    get_db,
    release_session,
)
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.api_keys_exceptions import KeyScopeMissingError
from gateway.log_config import logger
from gateway.metrics import REGISTRY, Counter
from gateway.models.api_keys import APIKey
from gateway.models.audit import ACTOR_API_KEY, ACTOR_MASTER_KEY, ACTOR_SESSION
from gateway.models.tenancy import User as TenancyUser
from gateway.ports.api_key_format_port import ApiKeyFormatPort, Malformed, Misdirected
from gateway.repositories.api_keys import ApiKeyRepository, FederationRuleRepository
from gateway.repositories.identity import (
    BlockedEmailRepository,
    DashboardSessionRepository,
    IdentityRepositories,
    OAuthIdentityLinkRepository,
    PersonalAccessTokenRepository,
)
from gateway.repositories.tenancy import OrganizationMemberRepository, UserRepository
from gateway.services.api_keys import (
    FederatedTokenVerifier,
    FederationRefusedError,
    FederationUnavailableError,
    is_access_token,
    key_refusal,
    match_federation_rules,
    read_access_token,
    unverified_issuer,
)
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, resolve_dashboard_session
from gateway.services.identity import EmailBlocklist, KeyOwnerBlocklist, PersonalAccessTokenService
from gateway.services.master_key_service import hash_master_key, is_generated_master_key, load_master_key_hash
from gateway.services.secret_box import configured_secret_keys
from gateway.services.workspace_scope import (
    organization_for_key_id,
)
from gateway.types.key_scope import END_USER_SCOPES

_LAST_USED_UPDATE_INTERVAL_SECONDS = 300

SERVICE_KEY_REQUIRED_DETAIL = "This endpoint requires a service key."

AUTH_FAILURES = Counter(
    "gateway_auth_failures",
    "Total number of authentication failures",
    ["reason"],
    registry=REGISTRY,
)


def record_auth_failure(reason: str) -> None:
    AUTH_FAILURES.labels(reason=reason).inc()


def _invalid_api_key(reason: str) -> HTTPException:
    record_auth_failure(reason)
    return HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")


def _authentication_unavailable(reason: str) -> HTTPException:
    record_auth_failure(reason)
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Authentication temporarily unavailable, please retry",
    )


def _as_utc(value: datetime | None) -> datetime | None:
    """SQLite returns DateTime(timezone=True) naive and PostgreSQL aware; a naive value is assumed
    UTC, matching how the gateway writes them.
    """
    if value is None or value.tzinfo is not None:
        return value
    return value.replace(tzinfo=UTC)


def extract_credential_token(request: Request) -> str:
    """Otari-Key carries the raw token and Bearer is accepted for back-compat; Authorization
    requires Bearer; a whitespace-only credential is missing.
    """
    token: str | None = None
    value = request.headers.get(API_KEY_HEADER)
    if value:
        value = value.lstrip()
        token = value[7:] if value.startswith("Bearer ") else value
    else:
        auth_header = request.headers.get("Authorization")
        if auth_header:
            auth_header = auth_header.lstrip()
            # A blank value is a missing credential, not a scheme violation; only a non-empty non-
            # Bearer value is an invalid format.
            if auth_header and not auth_header.startswith("Bearer "):
                record_auth_failure("invalid_format")
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid header format. Expected 'Bearer <token>'",
                )
            token = auth_header[7:]
        else:
            token = request.headers.get(X_API_KEY_HEADER)

    token = token.strip() if token else ""
    if token:
        return token

    record_auth_failure("missing_credentials")
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=f"Missing {API_KEY_HEADER}, Authorization, or {X_API_KEY_HEADER} header",
    )


def misdirected_key_detail(host: str) -> str:
    return f"This API key belongs to {host}. Send the request there instead."


async def _verify_and_update_api_key(db: AsyncSession, token: str, key_format: ApiKeyFormatPort) -> APIKey:
    match key_format.route(token):
        case Misdirected(host=host):
            record_auth_failure("misdirected_key")
            raise HTTPException(
                status_code=status.HTTP_421_MISDIRECTED_REQUEST,
                detail=misdirected_key_detail(host),
            )
        case Malformed():
            raise _invalid_api_key("invalid_format")

    key_hash = hash_key(token)

    try:
        api_key = await ApiKeyRepository(db).get_by_hash(key_hash)
    except DATABASE_ERRORS as e:
        raise _authentication_unavailable("db_error") from e

    if not api_key:
        raise _invalid_api_key("invalid_key")

    return await _admit_api_key(db, api_key)


async def _admit_api_key(db: AsyncSession, api_key: APIKey) -> APIKey:
    """A key whose owner's address the email blocklist matches is refused only while the entry
    stands; nothing on the key changes.
    """
    now = datetime.now(UTC)
    refusal = key_refusal(api_key, now)
    if refusal is not None:
        reason, detail = refusal
        record_auth_failure(reason)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=detail)
    try:
        owner_blocked = await build_key_owner_blocklist(get_unit_of_work(db)).blocks(api_key.user_id)
    except DATABASE_ERRORS as exc:
        raise _authentication_unavailable("db_error") from exc
    if owner_blocked:
        record_auth_failure("blocked_owner")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="This API key's account is blocked on this deployment. Contact its operator.",
        )

    last_used_at = _as_utc(api_key.last_used_at)
    should_update_last_used = (
        last_used_at is None or (now - last_used_at).total_seconds() >= _LAST_USED_UPDATE_INTERVAL_SECONDS
    )

    if should_update_last_used:
        _schedule_last_used_bump(api_key, now)

    return api_key


def federated_token_verifier(request: Request, config: GatewayConfig) -> FederatedTokenVerifier:
    """Kept on the app rather than per request because it caches each issuer's signing keys."""
    verifier: FederatedTokenVerifier | None = getattr(request.app.state, "federated_token_verifier", None)
    if (
        verifier is None
        or verifier.issuers != tuple(config.federation_issuers)
        or verifier.audiences != tuple(config.federation_audiences)
        or verifier.allow_private_hosts != config.federation_allow_private_hosts
        or verifier.member_issuers != config.federation_member_rules
    ):
        verifier = FederatedTokenVerifier(
            config.federation_issuers,
            audiences=config.federation_audiences,
            allow_private_hosts=config.federation_allow_private_hosts,
            member_issuers=config.federation_member_rules,
        )
        request.app.state.federated_token_verifier = verifier
    return verifier


async def _verify_federated_token(request: Request, db: AsyncSession, token: str, config: GatewayConfig) -> APIKey:
    try:
        identity = await federated_token_verifier(request, config).verify(token)
        match = match_federation_rules(
            await FederationRuleRepository(db).candidates(identity.issuer, identity.audiences), identity
        )
        api_key = await ApiKeyRepository(db).get(match.api_key_id)
    except FederationUnavailableError as exc:
        raise _authentication_unavailable("federation_unavailable") from exc
    except FederationRefusedError as exc:
        raise _invalid_api_key(exc.reason) from exc
    except DATABASE_ERRORS as exc:
        raise _authentication_unavailable("db_error") from exc
    if api_key is None:
        raise _invalid_api_key("federation_no_rule")
    logger.debug(
        "Federated token from %s matched rule(s) %s of API key %s",
        identity.issuer,
        ",".join(match.rule_ids),
        api_key.id,
    )
    return await _admit_api_key(db, api_key)


async def _verify_access_token(db: AsyncSession, token: str, config: GatewayConfig) -> APIKey:
    """The rule and key are reloaded every request, so deleting the rule, deactivating the key or
    dropping its issuer ends the token at once.
    """
    try:
        claims = read_access_token(token, configured_secret_keys(), now=time.time())
        rule = await FederationRuleRepository(db).get(claims.rule_id)
        if rule is None or rule.api_key_id != claims.api_key_id:
            raise FederationRefusedError("federation_rule_gone")
        if rule.member_managed:
            if not config.federation_member_rules:
                raise FederationRefusedError("federation_member_rules_off")
        elif all(entry.issuer != rule.issuer for entry in config.federation_issuers):
            raise FederationRefusedError("federation_unknown_issuer")
        api_key = await ApiKeyRepository(db).get(claims.api_key_id)
    except FederationRefusedError as exc:
        raise _invalid_api_key(exc.reason) from exc
    except DATABASE_ERRORS as exc:
        raise _authentication_unavailable("db_error") from exc
    if api_key is None:
        raise _invalid_api_key("federation_rule_gone")
    return await _admit_api_key(db, api_key)


async def _verify_credential(request: Request, db: AsyncSession, token: str, config: GatewayConfig) -> APIKey:
    if config.federation_enabled and is_access_token(token):
        api_key = await _verify_access_token(db, token, config)
    elif config.federation_enabled and config.federation_issuers and unverified_issuer(token) is not None:
        api_key = await _verify_federated_token(request, db, token, config)
    else:
        api_key = await _verify_and_update_api_key(db, token, _api_key_format(request, db))
    _require_route_scope(request, api_key)
    set_change_actor(ChangeActor(ACTOR_API_KEY, key_id=api_key.id))
    return api_key


def _require_route_scope(request: Request, api_key: APIKey) -> None:
    """A route that declares no scope is refused to every key, so a new route fails closed until
    someone names its scope.
    """
    route = request.scope.get("route")
    required = declared_key_scope(route)
    if isinstance(required, UndeclaredKeyScope):
        record_auth_failure("undeclared_key_scope")
        logger.error("Refused an API key on %s, which declares no key scope", getattr(route, "path", "?"))
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="This endpoint does not accept API keys.")
    if required in END_USER_SCOPES and not api_key.is_service_key:
        record_auth_failure("not_service_key")
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=SERVICE_KEY_REQUIRED_DETAIL)
    if required is not None and required not in api_key.scopes:
        record_auth_failure("missing_key_scope")
        logger.info(
            "Refused API key %s on %s: it lacks the %s scope", api_key.id, getattr(route, "path", "?"), required
        )
        missing = KeyScopeMissingError(required, "this endpoint")
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=missing.message, headers=missing.headers)


_bumps_in_flight: set[str] = set()
_bump_tasks: set["asyncio.Task[None]"] = set()


def _schedule_last_used_bump(api_key: APIKey, now: datetime) -> None:
    """Never awaited: the request holds a pooled connection, so waiting on a second one here
    deadlocks the pool once enough requests do it at once. A key already being bumped in this
    process is skipped; a bump lost to shutdown or an error is retried by the next request.
    """
    key_hash = api_key.key_hash
    if key_hash in _bumps_in_flight:
        return
    _bumps_in_flight.add(key_hash)
    task = asyncio.create_task(_bump_last_used_at(api_key.id, key_hash, now))
    _bump_tasks.add(task)

    def _done(finished: "asyncio.Task[None]") -> None:
        _bump_tasks.discard(finished)
        _bumps_in_flight.discard(key_hash)

    task.add_done_callback(_done)


async def _bump_last_used_at(api_key_id: str, key_hash: str, now: datetime) -> None:
    """Runs on its own session so it never commits the caller's; best-effort and throttled."""
    try:
        async with create_session() as session:
            await ApiKeyRepository(session).touch_last_used(api_key_id, key_hash, now)
            await session.commit()
    except DATABASE_ERRORS as exc:
        # Widened past SQLAlchemyError because this promises never to fail the request and a connect
        # timeout raises a bare TimeoutError.
        logger.warning("Failed to update last_used_at for API key %s (%s)", api_key_id, describe_database_error(exc))


def _header_credentials_present(request: Request) -> bool:
    """Header credentials always win over the session cookie, which is consulted only for requests
    presenting nothing else.
    """
    return bool(
        request.headers.get(API_KEY_HEADER)
        or request.headers.get("Authorization")
        or request.headers.get(X_API_KEY_HEADER)
    )


# same-site is deliberately excluded so a sibling-subdomain page cannot ride the cookie;
# cookie_may_authenticate admits it only from a listed origin.
_COOKIE_SAFE_FETCH_SITES = ("same-origin", "none")


def cookie_may_authenticate(request: Request, config: GatewayConfig) -> bool:
    """A same-site request is admitted only when its Origin is in cors_allow_origins; a * entry
    never matches.
    """
    fetch_site = request.headers.get("Sec-Fetch-Site")
    if fetch_site is None or fetch_site in _COOKIE_SAFE_FETCH_SITES:
        return True
    if fetch_site != "same-site":
        return False
    origin = request.headers.get("Origin", "")
    return bool(origin) and origin != "*" and origin in config.cors_allow_origins


# Personal access tokens read as their owner and never write.
_READ_METHODS = frozenset({"GET", "HEAD"})
_through_mcp: ContextVar[bool] = ContextVar("through_mcp", default=False)


@contextmanager
def reading_through_mcp() -> Iterator[None]:
    reset = _through_mcp.set(True)
    try:
        yield
    finally:
        _through_mcp.reset(reset)


def _presented_access_token(request: Request) -> str | None:
    """A peek that never refuses, so a request carrying any other credential reaches the check that
    owns it.
    """
    otari_key = (request.headers.get(API_KEY_HEADER) or "").strip()
    authorization = (request.headers.get("Authorization") or "").strip()
    if otari_key:
        token = otari_key.removeprefix("Bearer ").strip()
    elif authorization.startswith("Bearer "):
        token = authorization.removeprefix("Bearer ").strip()
    else:
        return None
    return token if token.startswith((PERSONAL_ACCESS_TOKEN_PREFIX, MCP_ACCESS_TOKEN_PREFIX)) else None


def build_key_owner_blocklist(uow: UnitOfWork) -> KeyOwnerBlocklist:
    return KeyOwnerBlocklist(uow, IdentityRepositories.on(uow))


def build_personal_access_token_service(uow: UnitOfWork) -> PersonalAccessTokenService:
    return PersonalAccessTokenService(
        uow,
        PersonalAccessTokenRepository(uow),
        UserRepository(uow),
        DashboardSessionRepository(uow),
        OrganizationMemberRepository(uow),
        EmailBlocklist(uow, BlockedEmailRepository(uow)),
        OAuthIdentityLinkRepository(uow),
    )


def is_personal_access_token_request(request: Request) -> bool:
    return bool(getattr(request.state, "personal_access_token", False))


def refuse_access_tokens(request: Request) -> None:
    if _presented_access_token(request) is not None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access tokens cannot use this endpoint")


async def _resolve_personal_access_token(request: Request, uow: UnitOfWork, token: str) -> TenancyUser:
    if token.startswith(MCP_ACCESS_TOKEN_PREFIX) and not _through_mcp.get():
        record_auth_failure("mcp_access_token_outside_mcp")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="This access token works only through the MCP server"
        )
    try:
        identity = await build_personal_access_token_service(uow).authenticate(token)
    except DATABASE_ERRORS as exc:
        raise _authentication_unavailable("db_error") from exc
    if identity is None:
        record_auth_failure("invalid_personal_access_token")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid access token")
    if request.method not in _READ_METHODS:
        record_auth_failure("personal_access_token_write")
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access tokens are read-only")
    request.state.personal_access_token = True
    return identity


async def get_session_identity(
    request: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    uow: UnitOfWorkDep,
) -> TenancyUser | None:
    """SameSite=Strict on the cookie is the primary CSRF control; the Sec-Fetch-Site check is belt-
    and-braces.
    """
    pat = _presented_access_token(request)
    if pat is not None:
        return await _resolve_personal_access_token(request, uow, pat)
    if _header_credentials_present(request):
        return None
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        return None
    if not cookie_may_authenticate(request, config):
        record_auth_failure("cross_site_cookie")
        return None
    try:
        session_user = await resolve_dashboard_session(db, token)
    except DATABASE_ERRORS as exc:
        raise _authentication_unavailable("db_error") from exc
    if session_user is not None:
        set_change_actor(ChangeActor(ACTOR_SESSION, user_id=session_user.id))
    return session_user


def refuse_ended_session(request: Request, config: GatewayConfig) -> None:
    """Without this a browser whose session ended would be told it sent no API key header, which
    describes an API client.
    """
    if (
        _header_credentials_present(request)
        or not request.cookies.get(SESSION_COOKIE_NAME)
        or not cookie_may_authenticate(request, config)
    ):
        return
    record_auth_failure("session_ended")
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Your dashboard session has ended. Sign in again.",
    )


async def is_valid_master_key(token: str, config: GatewayConfig, db: AsyncSession) -> bool:
    if config.is_master_key(token):
        return True
    if config.master_key is not None or not is_generated_master_key(token):
        return False
    stored_hash = await _load_generated_master_key_hash(config, db)
    if stored_hash is None:
        return False
    return secrets.compare_digest(hash_master_key(token), stored_hash)


async def _load_generated_master_key_hash(config: GatewayConfig, db: AsyncSession) -> str | None:
    try:
        stored_hash = await load_master_key_hash(db)
    except DATABASE_ERRORS as exc:
        raise _authentication_unavailable("db_error") from exc
    config._master_key_hash = stored_hash
    return stored_hash


def _api_key_format(request: Request, db: AsyncSession) -> ApiKeyFormatPort:
    """verify_api_key_or_master_key is called directly from routes, so the container is read from
    the request's app, not a dependency argument.
    """
    return get_container(request).resolve(ApiKeyFormatPort, db)


async def verify_api_key(
    request: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> APIKey:
    """Called directly (not only via Depends) by downstream deployments, so the three-argument shape
    is API.
    """
    token = extract_credential_token(request)
    return await _verify_credential(request, db, token, config)


async def verify_service_key(api_key: Annotated[APIKey, Depends(verify_api_key)]) -> APIKey:
    if not api_key.is_service_key or not api_key.user_id:
        record_auth_failure("not_service_key")
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=SERVICE_KEY_REQUIRED_DETAIL)
    return api_key


ServiceKey = Annotated[APIKey, Depends(verify_service_key)]

CallingKey = Annotated[APIKey, Depends(verify_api_key)]


async def verify_master_key(
    request: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
) -> str | None:
    if session_identity is not None:
        return None
    refuse_ended_session(request, config)
    token = extract_credential_token(request)

    if config.master_key is None:
        stored_hash = await _load_generated_master_key_hash(config, db)
        if stored_hash is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Master key not configured. Set OTARI_MASTER_KEY environment variable.",
            )
        if is_generated_master_key(token) and secrets.compare_digest(hash_master_key(token), stored_hash):
            set_change_actor(ChangeActor(ACTOR_MASTER_KEY))
            return token
    elif config.is_master_key(token):
        set_change_actor(ChangeActor(ACTOR_MASTER_KEY))
        return token

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid master key",
    )


async def require_deployment_operator(
    db: Annotated[AsyncSession, Depends(get_db)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    _master_key: Annotated[str | None, Depends(verify_master_key)],
) -> None:
    """verify_master_key proves authentication only; deployment-wide routers need this gate or any
    tenant member would hold cross-organization authority.
    """
    if session_identity is not None and not await deployment_administration_access(db).has_administration_access(
        session_identity
    ):
        record_auth_failure("not_deployment_operator")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This endpoint requires deployment operator access.",
        )


async def verify_api_key_or_master_key(
    request: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> tuple[APIKey | None, bool]:
    """Ignores the session cookie: is_master_key bills through the default workspace, so a member
    could spend another organization's BYO credential.
    """
    token = extract_credential_token(request)

    if await is_valid_master_key(token, config, db):
        set_change_actor(ChangeActor(ACTOR_MASTER_KEY))
        return None, True

    api_key = await _verify_credential(request, db, token, config)
    return api_key, False


async def verify_api_key_or_master_key_for_upload(
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> tuple[APIKey | None, bool]:
    """A route parsing its own upload frees the connection after auth, or a slow client would pin
    the pooled connection.
    """
    await release_session(db)
    return auth_result


async def verify_catalog_reader(
    request: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
) -> tuple[APIKey | None, bool]:
    """Split out so a new route on this plane defaults to refusing the cookie; the guardrail
    profiles read is cached per worker for 30 seconds.
    """
    if session_identity is not None:
        return None, True
    refuse_ended_session(request, config)
    return await verify_api_key_or_master_key(request, db, config)


async def catalog_reader_operates_deployment(
    db: Annotated[AsyncSession, Depends(get_db)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    auth: Annotated[tuple[APIKey | None, bool], Depends(verify_catalog_reader)],
) -> bool:
    if session_identity is not None:
        return await deployment_administration_access(db).has_administration_access(session_identity)
    _, is_master_key = auth
    return is_master_key


async def catalog_reader_organization(
    db: Annotated[AsyncSession, Depends(get_db)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    auth: Annotated[tuple[APIKey | None, bool], Depends(verify_catalog_reader)],
) -> uuid.UUID | None:
    if session_identity is not None:
        return session_identity.active_organization_id
    api_key, _ = auth
    return await organization_for_key_id(db, api_key.id if api_key is not None else None)


async def verify_catalog_reader_or_public(
    request: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
) -> tuple[APIKey | None, bool] | None:
    """The address is the socket's and the counter is per process, so behind a reverse proxy
    visitors share one bucket and N workers allow N times the limit.
    """
    if session_identity is not None:
        return None, True
    if _header_credentials_present(request) or not config.public_catalog:
        return await verify_api_key_or_master_key(request, db, config)
    limiter = getattr(request.app.state, "public_catalog_rate_limiter", None)
    if limiter is not None:
        limiter.check(request.client.host if request.client is not None else "unknown")
    return None
