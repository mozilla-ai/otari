"""Which sign-in methods an account keeps, and the recent proof a change to them needs.

Three rules live here, and they are one module because each leans on the others.

**A sensitive change needs a recent proof.** A dashboard session lasts for hours, and the
cookie that carries it is the one thing a person leaves behind on a shared or stolen
machine. Adding a passkey with only that cookie would plant a credential the session's
holder keeps after the session is gone, so the changes that add, remove or replace a way
in ask that the session was started, or re-proved with a passkey or the password, within
``RECENT_AUTHENTICATION_WINDOW``. A caller authenticated by the master key in a header is
the deployment's own credential and is never asked.

**An account keeps a way in.** Turning password sign-in off needs a passkey this
deployment can verify, and the last such passkey of an account with no password cannot be
removed while nothing else signs it in. Each check runs in the transaction that makes the
change, under a lock on the account, so two changes racing each other cannot both pass a
check the pair of them would fail.

**The deployment operator keeps a password.** The operator's password is what retires
master-key sign-in to the dashboard, so removing it would quietly bring that sign-in back.

Each change it makes is mailed to the account's owner once it has committed and the response is on its way
(``SignInNotices``).
"""

import uuid
from datetime import UTC, datetime, timedelta

from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.identity_exceptions import (
    CurrentPasswordIncorrectError,
    LastSignInMethodError,
    OperatorPasswordRequiredError,
    PasskeyNotFoundError,
    PasswordNotSetError,
    ReauthenticationRequiredError,
)
from gateway.models.tenancy import User
from gateway.repositories.identity import IdentityRepositories
from gateway.services.identity._enforcement import has_route_without, provider_signs_in
from gateway.services.identity._sign_in_notices import SignInChange, SignInChangeDetails, SignInNotices
from gateway.services.organizations import BootstrapOperatorMarker, UsableSignIns
from gateway.services.password_service import verify_password_async

# How long a sign-in or a re-authentication counts as recent. Long enough to add a passkey
# straight after signing in, short enough that a session left open on a shared machine is
# not enough on its own to change how the account signs in.
RECENT_AUTHENTICATION_WINDOW = timedelta(minutes=5)

# A provider no account is ever linked to, passed to ``has_route_without`` so that every
# link an account holds counts as a way in.
_NO_PROVIDER = ""


class AccountSecurityService:
    """Hold an account's sign-in methods to the rules above.

    Each write runs in a Unit of Work block, so what it stages commits together.
    """

    def __init__(
        self,
        uow: UnitOfWork,
        repositories: IdentityRepositories,
        *,
        bootstrap_operator: BootstrapOperatorMarker,
        passkey_rp_id: str | None,
        offered_providers: frozenset[str],
        notices: SignInNotices,
    ) -> None:
        """``passkey_rp_id`` is the relying party this deployment serves, or ``None`` where it serves none.

        ``offered_providers`` are the built-in providers somebody can sign in through here, so a
        link to one counts as a way in. ``notices`` mails the owner each change.
        """
        self._uow = uow
        self._repositories = repositories
        self._passkeys = repositories.passkeys
        self._sessions = repositories.sessions
        self._users = repositories.users
        self._bootstrap_operator = bootstrap_operator
        self._passkey_rp_id = passkey_rp_id
        self._offered_providers = offered_providers
        self._notices = notices

    def notify_sign_in_change(
        self,
        account: User,
        change: SignInChange,
        *,
        client_ip: str | None,
        details: SignInChangeDetails | None = None,
    ) -> None:
        """Mail the account's owner a change made outside this service, once it has committed.

        For the changes still made elsewhere: registering a passkey, setting, changing or resetting
        a password, and linking a provider account. Never raises.
        """
        self._notices.schedule(change, to=account.email, client_ip=client_ip, details=details)

    async def require_recent_authentication(self, account: User, *, session_token_hash: str | None) -> None:
        """Refuse a change unless the caller's session was started or re-proved recently.

        ``session_token_hash`` is the hash of the session cookie that authenticated the request,
        or ``None`` where a header credential did, which is never asked.

        Raises:
            ReauthenticationRequiredError: The session's last proof is older than the window,
                or the session is gone.
        """
        if session_token_hash is None:
            return
        now = datetime.now(UTC)
        async with self._uow:
            proved_at = await self._sessions.last_proved_at(session_token_hash, account.id, now)
        if proved_at is None or proved_at < now - RECENT_AUTHENTICATION_WINDOW:
            raise ReauthenticationRequiredError

    async def record_reauthentication(self, account: User, *, session_token_hash: str | None) -> None:
        """Record that the holder of the caller's session just proved who they are.

        A header-authenticated caller has no session to record it on, and needs none.

        Raises:
            ReauthenticationRequiredError: The session ended while the proof was being checked.
        """
        if session_token_hash is None:
            return
        async with self._uow:
            if not await self._sessions.record_reauthentication(session_token_hash, account.id, datetime.now(UTC)):
                raise ReauthenticationRequiredError

    async def reauthenticate_with_password(
        self, account: User, *, session_token_hash: str | None, password: str
    ) -> None:
        """Re-prove the caller's session with the account's password.

        Raises:
            PasswordNotSetError: The account has no password to prove.
            CurrentPasswordIncorrectError: The password does not match. A 400, not a 401, so a
                browser client does not read a mistyped password as having been signed out.
        """
        if account.hashed_password is None:
            raise PasswordNotSetError
        if not await verify_password_async(password, account.hashed_password):
            raise CurrentPasswordIncorrectError
        await self.record_reauthentication(account, session_token_hash=session_token_hash)

    async def remove_password(self, account: User, *, session_token_hash: str | None, client_ip: str | None) -> None:
        """Turn password sign-in off for the caller's own account, and mail its owner that it was.

        Every other session the account holds ends, the caller's own excepted, and so does every
        personal access token, as a password change ends them: whoever held one of those may have
        got it with the password that is going away. Outstanding reset and verification links are
        cleared for the same reason.
        A later emailed reset link sets a password again, which is how an account that has lost
        its passkeys gets back in.

        Raises:
            ReauthenticationRequiredError: The caller's session has no recent proof.
            PasswordNotSetError: Password sign-in is already off.
            OperatorPasswordRequiredError: The account is the deployment operator's.
            LastSignInMethodError: The account holds no passkey this deployment can verify.
        """
        await self.require_recent_authentication(account, session_token_hash=session_token_hash)
        async with self._uow:
            locked = await self._users.get_locked(account.id)
            if locked is None or locked.hashed_password is None:
                raise PasswordNotSetError
            if await self._bootstrap_operator.user_id() == locked.id:
                raise OperatorPasswordRequiredError
            if self._passkey_rp_id is None or not await self._passkeys.exists_for_user(
                locked.id, rp_id=self._passkey_rp_id
            ):
                raise LastSignInMethodError.for_password()
            locked.hashed_password = None
            locked.password_reset_token_hash = None
            locked.password_reset_token_expires_at = None
            locked.email_verification_token_hash = None
            locked.email_verification_token_expires_at = None
            self._users.stage(locked)
            await self._sessions.delete_for_user_except(locked.id, keep_token_hash=session_token_hash)
            await self._repositories.access_tokens.delete_all_for_users({locked.id})
        self._notices.schedule(SignInChange.PASSWORD_TURNED_OFF, to=account.email, client_ip=client_ip)

    async def remove_passkey(
        self, account: User, credential_id: uuid.UUID, *, session_token_hash: str | None, client_ip: str | None
    ) -> None:
        """Remove one of the caller's own passkeys, and mail its owner that it was.

        A passkey registered under a relying party this deployment no longer serves signs nobody
        in, so it can always be removed. A usable one is refused when it is the account's last way
        in: no password, no other usable passkey, and no link to a provider somebody can still sign
        in through.

        Raises:
            ReauthenticationRequiredError: The caller's session has no recent proof.
            PasskeyNotFoundError: The account holds no such passkey.
            LastSignInMethodError: Removing it would leave the account no way to sign in.
        """
        await self.require_recent_authentication(account, session_token_hash=session_token_hash)
        async with self._uow:
            locked = await self._users.get_locked(account.id)
            credential = await self._passkeys.get_for_user(account.id, credential_id)
            if locked is None or credential is None:
                raise PasskeyNotFoundError(credential_id)
            usable = self._passkey_rp_id is not None and credential.rp_id == self._passkey_rp_id
            if usable and not await self._has_way_in_besides(locked, credential_id):
                raise LastSignInMethodError.for_passkey()
            passkey_name = credential.name
            await self._passkeys.remove(credential)
        self._notices.schedule(
            SignInChange.PASSKEY_REMOVED,
            to=account.email,
            client_ip=client_ip,
            details=SignInChangeDetails(passkey_name=passkey_name),
        )

    async def usable_sign_ins(self, *, user: User) -> UsableSignIns:
        """Which of the account's provider links and passkeys still sign it in here.

        For a message naming how the account signs in, so it never names a provider this
        deployment no longer offers, or a passkey registered under a relying party it no longer serves.
        """
        async with self._uow:
            linked = await self._repositories.links.get_other_providers_for_user(provider=_NO_PROVIDER, user_id=user.id)
            providers = frozenset(
                [
                    provider
                    for provider in linked
                    if await provider_signs_in(
                        provider, offered_providers=self._offered_providers, repositories=self._repositories
                    )
                ]
            )
            passkey = self._passkey_rp_id is not None and await self._passkeys.exists_for_user(
                user.id, rp_id=self._passkey_rp_id
            )
        return UsableSignIns(providers=providers, passkey=passkey)

    async def _has_way_in_besides(self, account: User, credential_id: uuid.UUID) -> bool:
        """Whether ``account`` can still sign in once the passkey ``credential_id`` is gone."""
        if self._passkey_rp_id is not None and await self._passkeys.exists_other_for_user(
            account.id, rp_id=self._passkey_rp_id, excluding=credential_id
        ):
            return True
        # The operator of a deployment nobody has claimed signs in with the master key, which
        # needs nothing this account holds.
        if account.hashed_password is None and await self._bootstrap_operator.user_id() == account.id:
            return True
        # Passkeys are answered above, so the check below is asked only about the password and
        # every provider link the account holds.
        return await has_route_without(
            account,
            provider=_NO_PROVIDER,
            passkey_rp_id=None,
            offered_providers=self._offered_providers,
            repositories=self._repositories,
        )


__all__ = ["AccountSecurityService"]
