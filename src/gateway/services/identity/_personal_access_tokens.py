import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from gateway.auth.models import (
    MCP_ACCESS_TOKEN_PREFIX,
    MCP_REFRESH_TOKEN_PREFIX,
    PERSONAL_ACCESS_TOKEN_PREFIX,
    key_suffix,
)
from gateway.core.tokens import generate_token, hash_token
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.identity_exceptions import (
    PersonalAccessTokenBlockedError,
    PersonalAccessTokenLimitReachedError,
    PersonalAccessTokenNoOrganizationError,
    PersonalAccessTokenNotFoundError,
    PersonalAccessTokenSessionEndedError,
)
from gateway.models.identity import MAX_ACCESS_TOKEN_NAME_LENGTH, PersonalAccessToken
from gateway.models.tenancy import User
from gateway.repositories.identity import (
    DashboardSessionRepository,
    OAuthIdentityLinkRepository,
    PersonalAccessTokenRepository,
)
from gateway.repositories.tenancy import OrganizationMemberRepository, UserRepository
from gateway.services.identity._blocklist import EmailBlocklist

# A ceiling on a table a signed-in caller writes in a loop they control; ended tokens do not count.
MAX_PERSONAL_ACCESS_TOKENS = 50
MCP_ACCESS_TOKEN_LIFETIME = timedelta(hours=1)
# How stale ``last_used_at`` may get before a request writes it again, so a busy
# agent does not turn every read into a write.
_TOUCH_INTERVAL = timedelta(minutes=1)


@dataclass(frozen=True)
class McpSignIn:
    access_token: str
    refresh_token: str
    expires_in: int


class PersonalAccessTokenService:
    def __init__(
        self,
        uow: UnitOfWork,
        tokens: PersonalAccessTokenRepository,
        users: UserRepository,
        sessions: DashboardSessionRepository,
        members: OrganizationMemberRepository,
        blocklist: EmailBlocklist,
        links: OAuthIdentityLinkRepository,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.uow, self.tokens, self.users = uow, tokens, users
        self.sessions, self.members, self.blocklist, self.links = sessions, members, blocklist, links
        self.clock = clock

    async def create(
        self, user: User, *, name: str, lifetime: timedelta, session_token: str | None = None
    ) -> tuple[PersonalAccessToken, str]:
        """session_token is re-read: events that end an account's tokens also end its sessions, so a
        gone session means the token must not be minted.
        """
        token = PERSONAL_ACCESS_TOKEN_PREFIX + generate_token()
        now = self.clock()
        async with self.uow:
            # The blocklist's lock before any row lock, as a sign-in takes it: a block commits either
            # before this (and is read here) or after it (and deletes the token this makes).
            if user.email and await self.blocklist.blocked_among({user.email}):
                raise PersonalAccessTokenBlockedError()
            owner = await self._make_room(user.id, now)
            if owner is None or not owner.is_active:
                raise PersonalAccessTokenSessionEndedError()
            if session_token is not None and not await self.sessions.is_live(hash_token(session_token), owner.id, now):
                raise PersonalAccessTokenSessionEndedError()
            if owner.active_organization_id is None:
                raise PersonalAccessTokenNoOrganizationError()
            row = await self.tokens.add(
                user_id=owner.id,
                name=name,
                token_hash=hash_token(token),
                token_suffix=key_suffix(token),
                created_at=now,
                expires_at=now + lifetime,
                organization_id=owner.active_organization_id,
            )
        return row, token

    async def owner_blocked(self, user_id: uuid.UUID) -> bool:
        """Ask before any lock on the account, inside the block that signs it in: a block holds the
        blocklist lock exclusive while it locks accounts, and commits either before the addresses
        are read or after the sign-in, deleting its token. Every address a block matches is read.
        """
        async with self.uow:
            await self.blocklist.hold()
            email = await self.users.email_of(user_id)
            addresses = {address for address in (email, *await self.links.asserted_addresses_of(user_id)) if address}
            return bool(await self.blocklist.blocked_among(addresses))

    async def sign_in_client(
        self,
        user_id: uuid.UUID,
        *,
        organization_id: uuid.UUID,
        client_id: str,
        name: str,
        lifetime: timedelta,
    ) -> McpSignIn | None:
        access, refresh = MCP_ACCESS_TOKEN_PREFIX + generate_token(), MCP_REFRESH_TOKEN_PREFIX + generate_token()
        now = self.clock()
        async with self.uow:
            owner = await self.users.get_locked(user_id)
            if owner is None or not owner.is_active:
                return None
            await self._make_room(user_id, now)
            expires_at = now + lifetime
            access_expires_at = min(now + MCP_ACCESS_TOKEN_LIFETIME, expires_at)
            await self.tokens.add(
                user_id=user_id,
                name=name[:MAX_ACCESS_TOKEN_NAME_LENGTH],
                token_hash=hash_token(access),
                token_suffix=key_suffix(access),
                created_at=now,
                expires_at=expires_at,
                organization_id=organization_id,
                client_id=client_id,
                access_expires_at=access_expires_at,
                refresh_token_hash=hash_token(refresh),
            )
        return McpSignIn(access, refresh, int((access_expires_at - now).total_seconds()))

    async def renew(self, client_id: str, refresh_token: str) -> McpSignIn | None:
        """A refresh token already rotated out ends its sign-in: only a copy someone else kept would
        still be in use (OAuth 2.0 Security BCP, 4.14).
        """
        now = self.clock()
        presented = hash_token(refresh_token)
        access, refresh = MCP_ACCESS_TOKEN_PREFIX + generate_token(), MCP_REFRESH_TOKEN_PREFIX + generate_token()
        async with self.uow:
            row = await self.tokens.find_by_refresh_hash_locked(presented)
            if row is None:
                await self.tokens.delete_by_previous_refresh_hash(presented)
                await self.tokens.delete_sign_in_for_retired_refresh(presented)
                return None
            if row.client_id != client_id or row.expires_at is None or row.expires_at <= now:
                return None
            if await self._live_owner(row) is None:
                return None
            access_expires_at = min(now + MCP_ACCESS_TOKEN_LIFETIME, row.expires_at)
            await self.tokens.retire_refresh_hashes(row.id, presented, row.previous_refresh_token_hash)
            await self.tokens.rotate(
                row.id,
                token_hash=hash_token(access),
                token_suffix=key_suffix(access),
                access_expires_at=access_expires_at,
                refresh_token_hash=hash_token(refresh),
                previous_refresh_token_hash=presented,
            )
        return McpSignIn(access, refresh, int((access_expires_at - now).total_seconds()))

    async def _make_room(self, user_id: uuid.UUID, now: datetime) -> User | None:
        """The lock is held until the block commits, so a second create counts what the first
        inserted.
        """
        owner = await self.users.get_locked(user_id)
        await self.tokens.delete_expired_for_user(user_id, now)
        if len(await self.tokens.list_for_user(user_id)) >= MAX_PERSONAL_ACCESS_TOKENS:
            raise PersonalAccessTokenLimitReachedError(MAX_PERSONAL_ACCESS_TOKENS)
        return owner

    async def _live_owner(self, token: PersonalAccessToken) -> User | None:
        """Reads fall back to another organization when the token's membership is gone, so the
        membership is checked here: a token reads one organization.
        """
        if token.organization_id is None:
            return None
        owner = await self.users.get(token.user_id)
        if owner is None or not owner.is_active:
            return None
        membership = await self.members.get_active_by_organization_and_user(token.organization_id, token.user_id)
        return owner if membership is not None else None

    async def list(self, user: User) -> Sequence[PersonalAccessToken]:
        async with self.uow:
            return await self.tokens.list_for_user(user.id)

    async def revoke(self, user: User, token_id: uuid.UUID) -> None:
        async with self.uow:
            if not await self.tokens.delete_for_user(user.id, token_id):
                raise PersonalAccessTokenNotFoundError(token_id)

    async def revoke_presented(self, token: str) -> None:
        async with self.uow:
            await self.tokens.delete_by_hash(hash_token(token))

    async def authenticate(self, token: str) -> User | None:
        """A deactivated account's tokens resolve to nothing, as its dashboard sessions do."""
        now = self.clock()
        async with self.uow:
            row = await self.tokens.find_by_hash(hash_token(token))
            if row is None or _ended(row.expires_at, now) or _ended(row.access_expires_at, now):
                return None
            owner = await self._live_owner(row)
            if owner is None:
                return None
            if row.last_used_at is None or now - row.last_used_at >= _TOUCH_INTERVAL:
                await self.tokens.touch(row.id, now)
            self.users.act_in(owner, row.organization_id)
            return owner


def _ended(moment: datetime | None, now: datetime) -> bool:
    return moment is not None and moment <= now
