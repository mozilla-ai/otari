"""Errors the sign-in and account surfaces raise, and the HTTP status each carries."""

from fastapi import status

from gateway.core.error_codes import LAST_SIGN_IN_METHOD, REAUTHENTICATION_REQUIRED, TERMS_NOT_ACCEPTED
from gateway.exceptions import (
    TenancyConflictError,
    TenancyError,
    TenancyForbiddenError,
    TenancyNotFoundError,
    TenancyValidationError,
)
from gateway.models.identity import ProviderSignInRefusal


class DeploymentAdministrationUnavailableError(TenancyNotFoundError):
    """The caller is not an operator of this deployment, so the surface is not there.

    A 404 and not the 403 the condition really is, because a surface that answers
    403 confirms it exists to anyone who asks, which for a deployment-wide
    account list is a thing worth not confirming. A caller who is not an operator
    gets the answer an unentitled deployment gets, which is the one that tells
    them least. The hosted backends' own admin surface refuses the same way
    (mozilla-ai/otari-ai#1842).
    """

    def __init__(self) -> None:
        super().__init__("Not found")


class DeploymentUserNotFoundError(TenancyNotFoundError):
    def __init__(self, user_id: object):
        super().__init__(f"User {user_id} not found")


class DeploymentUserSelfChangeError(TenancyValidationError):
    """An operator aiming one of these flags at their own account.

    Deactivating yourself ends the session you are holding, and clearing your own
    superuser flag takes away the page you did it from. Neither is recoverable
    from the dashboard, so both are refused rather than confirmed: an operator
    who really means to stand down has another operator do it, or the deployment
    still has its bootstrap identity.
    """


class BootstrapOperatorProtectedError(TenancyValidationError):
    """A change aimed at the identity ``tenancy_bootstrap_user_id`` names.

    That identity is what master-key sign-in mints a session for, and
    ``resolve_dashboard_session`` refuses a deactivated one, so deactivating it
    turns the deployment's fallback credential into a session that dies on
    arrival. Its superuser flag is protected for the matching reason: the marker
    is the gate that survives a cleared flag, and the two together are what keep
    a deployment from being locked out of its own administration.
    """


class AccountDeletionUnconfirmedError(TenancyValidationError):
    """An account deletion whose typed confirmation is not the account's own address."""

    def __init__(self) -> None:
        super().__init__("Type the account's email address to confirm its deletion")


class AccountDeletionPasswordRequiredError(TenancyValidationError):
    """An account deletion with no password, for an account that has one."""

    def __init__(self) -> None:
        super().__init__("The current password is required to delete the account")


class AccountErasureFailedError(TenancyError):
    """A store outside the deployment's transaction refused to erase a deleted account's records.

    Some may already be erased, but the account is not deleted, so the deletion can be retried to finish.
    """

    def __init__(self) -> None:
        super().__init__(
            "Could not erase all of this account's telemetry and traces; the account was not deleted. Try again."
        )


class BootstrapHandoverRefusedError(TenancyValidationError):
    """A handover of the bootstrap operator role that would not leave a usable anchor.

    A 400 rather than a 403 even when the caller is the reason, because the dashboard's
    `apiFetch` ends the session on a 403 and the caller here is an operator in good standing.
    """


class MasterKeyRotationRefusedError(TenancyValidationError):
    """A session-authenticated master-key rotation that did not prove the bootstrap operator's password.

    A 400 rather than a 403 for the reason ``BootstrapHandoverRefusedError`` gives: the
    dashboard's ``apiFetch`` ends the session on a 403, and the caller is an operator in good
    standing who has not proved the password this action requires.
    """


class EmptyDeploymentUserUpdateError(TenancyValidationError):
    """A change request that names neither flag.

    Refused rather than answered as a no-op: the two fields are optional so that
    deactivating an account and changing what it may administer stay separate
    decisions, and a body that set neither is a decision that got lost on the way.
    """

    def __init__(self) -> None:
        super().__init__("Set is_active or is_superuser; a change naming neither does nothing")


class InvalidCredentialsError(TenancyError):
    """A password sign-in that did not succeed, without saying which part failed.

    401 rather than 403: nothing is known about the caller, so the answer is
    "authenticate", not "you may not". Declared on this class rather than on a
    shared 401 base, because it is the only 401 the tenancy family raises today
    and a base class with one subclass is an abstraction with no second user.

    **A deliberate departure from the platform's port.** ``user_service`` there
    distinguishes ``UserNotFoundError``, ``OAuthAccountPasswordLoginError``,
    ``IncorrectPasswordError`` and ``EmailNotVerifiedError`` at the sign-in
    endpoint. Each of those answers "does this address hold an account here, and
    how does it sign in", which is a question an unauthenticated caller may ask
    an unlimited number of times. A self-hosted deployment's roster is small
    enough that enumerating it is worth doing, so the four collapse into one
    message here, and `gateway.services.password_service` makes them cost the
    same wall-clock time as well.

    The distinctions survive where a caller has already authenticated:
    ``CurrentPasswordIncorrectError`` and ``PasswordNotSetError`` below say
    exactly what went wrong, because by then the caller is not being told
    anything about somebody else's account.
    """

    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self) -> None:
        super().__init__("Incorrect email or password")


class PasskeysNotConfiguredError(TenancyValidationError):
    """This deployment has no relying-party ID, so it cannot run a ceremony.

    503 rather than the 400 its base carries: nothing is wrong with the request,
    the deployment is not set up to answer it, and that is the same shape
    `api.routes.mail` gives an unconfigured mailer. The message names the
    setting, because an operator who reached this endpoint meant to offer
    passkeys and needs to know which line is missing rather than that something
    was refused.
    """

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    def __init__(self) -> None:
        super().__init__(
            "Passkeys are unavailable on this deployment: it does not know its own address. "
            "Set public_base_url (or webauthn_rp_id) and restart."
        )


class PasskeyNotFoundError(TenancyNotFoundError):
    def __init__(self, credential_id: object):
        super().__init__(f"Passkey {credential_id} not found")


class PasskeyNameTakenError(TenancyConflictError):
    def __init__(self, name: str):
        super().__init__(f"You already have a passkey named '{name}'")


class PasskeyAlreadyRegisteredError(TenancyConflictError):
    """This authenticator already has a row, possibly on another identity.

    Said plainly rather than hidden, and the wording does not reveal *whose*.
    A caller performing this ceremony is signed in and holds the authenticator
    that just answered, so telling them it is already known here costs nothing;
    telling them which identity holds it would be somebody else's business.
    """

    def __init__(self) -> None:
        super().__init__("That passkey is already registered on this deployment")


class PasskeyLimitReachedError(TenancyValidationError):
    """This identity already holds as many passkeys as it may.

    A ceiling on a table an authenticated caller writes in a loop they control,
    not a policy about how many devices a person should have; see
    ``MAX_PASSKEYS_PER_IDENTITY``. The message says the number, because the only
    useful action is to delete one and the caller cannot count what they cannot
    see.
    """

    def __init__(self, limit: int):
        super().__init__(
            f"You already have {limit} passkeys, which is the most one identity may hold. Delete one first."
        )


class PasskeyCeremonyError(TenancyValidationError):
    """A registration or authentication ceremony did not verify.

    One error for every way the ceremony can fail (an unknown or expired
    challenge, a mismatched origin or relying-party ID, a signature that does
    not check out, an authenticator answering somebody else's challenge),
    carrying the library's reason in the log and a fixed sentence to the caller.

    Undifferentiated on purpose, for the reason ``InvalidCredentialsError``
    gives: the sign-in half of this is reachable unauthenticated, and each
    distinct refusal would answer a question about which credentials this
    deployment holds. The registration half is authenticated and could afford
    to say more, but a caller there cannot act on the distinction either: every
    branch means "try the ceremony again".
    """

    def __init__(self) -> None:
        super().__init__("That passkey could not be verified. Try again.")


class PasskeySignInFailedError(TenancyError):
    """A passkey sign-in that did not succeed, without saying which part failed.

    401 for the reason ``InvalidCredentialsError`` is: nothing is known about
    the caller. Separate from that class only because the message names the
    credential the caller actually used, and being told to check an email and
    password after tapping a passkey is a dead end.
    """

    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self) -> None:
        super().__init__("That passkey did not sign you in")


class PasskeyReauthenticationFailedError(TenancyValidationError):
    """A signed-in caller's passkey did not confirm it is them.

    A 400 rather than the 401 a failed sign-in is: the caller's session is still
    valid, and a 401 reads to a browser client as "you were signed out".
    """

    def __init__(self) -> None:
        super().__init__("That passkey did not confirm it's you. Try again, or use your password.")


class OAuthNotConfiguredError(TenancyValidationError):
    """This deployment cannot sign anybody in with the named provider.

    503 rather than the 400 its base carries, for the reason
    ``PasskeysNotConfiguredError`` gives: nothing is wrong with the request, the
    deployment is not set up to answer it. The message names the setting,
    because the only caller who reaches this meant to offer that provider and
    needs to know which line to fix.

    Reachable at all only because the dashboard hides a provider this deployment
    does not configure: the affordance is absent rather than disabled
    (``GET /v1/bootstrap``'s ``oauth_providers``), so this answers a bookmark or
    a hand-made request rather than a button somebody was offered.
    """

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    def __init__(self, provider: str, *, reason: str | None = None) -> None:
        super().__init__(
            reason
            or (
                f"{provider} sign-in is not configured on this deployment. "
                f"Set oauth_{provider}_client_id and oauth_{provider}_client_secret, and public_base_url, then restart."
            )
        )

    @classmethod
    def insecure_address(cls, provider: str) -> "OAuthNotConfiguredError":
        """This deployment's own address cannot build a redirect URI for ``provider``."""
        return cls(
            provider,
            reason=(
                f"{provider} sign-in needs public_base_url to be an https address. "
                "Set it to the address this deployment's users actually visit, then restart."
            ),
        )


class OAuthExchangeError(TenancyValidationError):
    """The authorization code did not exchange for an identity.

    One error for every way the exchange can fail (a code already spent, a code
    that expired, a redirect URI the provider does not recognize, the provider
    being unreachable), carrying a fixed sentence to the caller.

    The provider's own reason is deliberately not interpolated into the message.
    apron-auth's exchange errors carry the provider's RFC 6749 ``error`` and
    ``error_description`` verbatim, and this message reaches both the HTTP
    client and the log aggregator (CWE-532). Chaining keeps that payload on the
    traceback, which is where debugging needs it and where the error-detail
    boundary in ``gateway.main`` leaves it.
    """

    def __init__(self, provider: str) -> None:
        super().__init__(f"{provider} did not complete the sign-in. Try again.")


class OAuthProviderUnavailableError(OAuthExchangeError):
    """The provider failed or could not be reached while exchanging the code or reading the identity.

    502 rather than its base's 400: the request was sound and the upstream failed, so a provider outage
    shows as a server-side failure to whatever watches the status codes. The message stays the base's,
    which is why the route renders this error itself instead of leaving it to the tenancy handler,
    which replaces every 5xx message with a generic one.
    """

    status_code = status.HTTP_502_BAD_GATEWAY


class OAuthStateError(TenancyValidationError):
    """The callback did not carry a ``state`` this deployment is still waiting on.

    Covers every way that can be true (never minted here, already spent,
    expired, or minted for a different provider), because they are one answer to
    the caller: start the sign-in again. Which of them it was stays in the log.

    Deliberately indistinguishable from the outside. Telling an attacker that a
    state existed but had expired, as against never existing at all, tells them
    their guess was in the right shape.
    """

    def __init__(self) -> None:
        super().__init__("That sign-in did not start here, or it expired. Start again.")


class OAuthEmailNotVerifiedError(TenancyError):
    """The provider returned an address it will not vouch for.

    401, and named rather than collapsed into the refusal below, for the reason
    ``InvalidCredentialsError``'s own docstring carves out: the distinctions
    survive where a caller has already authenticated. By the time this is
    raised the provider has confirmed the person at the browser holds that
    account, so naming the reason tells them about themselves and nobody else,
    and it is the one refusal here they can act on without an operator.

    An address the provider simply did not speak to (apron-auth reports
    ``email_verified`` as tri-state, and silence is not an assertion) lands
    here too. That is the point: an unasserted address is treated as
    unverified rather than laundered into a verified identity.
    """

    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self, provider: str) -> None:
        super().__init__(
            f"{provider} did not confirm that address is yours, so it cannot sign you in here. "
            f"Verify your email address with {provider} and try again."
        )


class OAuthEmailMissingError(TenancyError):
    """The provider shared no email address, so nothing here can be matched to the person.

    401 and named for the reason ``OAuthEmailNotVerifiedError`` gives. Separate from it because the advice
    differs: there is no address to verify, so the person adds one at the provider.
    """

    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self, provider: str) -> None:
        super().__init__(
            f"{provider} did not share an email address, so it cannot sign you in here. "
            f"Add a verified email address to your {provider} account and try again."
        )


class OAuthIdentityUnknownError(TenancyError):
    """No account on this deployment signs in as that external identity.

    401, and the message says what to do, because the caller has already proven
    to the provider that they hold the address: the enumeration risk
    ``InvalidCredentialsError`` exists to close is a caller asking about
    *other people's* addresses, and nobody can complete a consent screen for an
    address they do not control.

    A deactivated identity is refused here rather than in an error of its own.
    Deactivating somebody has to close every road in, and "your account is
    switched off" and "there is no account" are the same instruction to the same
    person: talk to whoever administers this gateway. Saying which would let
    somebody an operator has already shut out keep confirming their account is
    still on file.

    This is the base build's roster policy speaking, not a property of OAuth.
    Otari's signup claims an identity an operator already added and never
    creates one from nothing (``user_service.create_user_for_signup``), and
    social sign-in does not get to be the exception that lets any holder of a
    Google account in. An overlay that provisions on first sight binds its own
    ``IdentityProviderPort`` adapter and never raises this.
    """

    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self, provider: str) -> None:
        super().__init__(
            f"That {provider} account is not registered on this gateway. "
            "Ask whoever administers it to add your email address, then sign in again."
        )


class OAuthAccountSignsInAnotherWayError(TenancyError):
    """The account holding the address does not sign in through the provider presenting it.

    401, and named, for the reason ``OAuthEmailNotVerifiedError`` gives: the provider has confirmed
    that the person at the browser holds the address, so the reason tells them about their own
    account and nobody else's.

    ``OAuthIdentityUnknownError`` cannot stand in for it. That message says the address is not
    registered and asks an administrator to add it, and neither half is true here: the account
    exists, and adding the address restores nothing.

    The advice comes from ``refusal`` rather than being one sentence for every case, because the three
    reasons have three remedies and only one of them needs a deployment operator.
    """

    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self, provider: str, refusal: ProviderSignInRefusal) -> None:
        super().__init__(f"The account for that address does not sign in with {provider}. {refusal.advice}")


class SsoIdentityNotAdmittedError(TenancyError):
    """No organization both proves the address's email domain and holds a connection to its issuer.

    Distinct from ``OAuthIdentityUnknownError``, whose advice is to have an address added: nothing
    here is waiting to be added to, because what admits an address is an organization's proof of its
    domain. Naming neither the issuer nor the organization, because a refusal is answered to whoever
    presented the identity and would otherwise say which domains this deployment holds proofs for.
    """

    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self) -> None:
        super().__init__(
            "That sign-in is not set up to admit your email address here. Ask whoever administers "
            "your organization to confirm its sign-in covers the domain of your address."
        )


class OAuthAccountLinkedElsewhereError(TenancyError):
    """The account that holds the address is linked to another identity at the same provider.

    401, and named, for the reason ``OAuthEmailNotVerifiedError`` gives: the provider has confirmed that the
    person at the browser holds the address, so the reason tells them about their own account.
    """

    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self, provider: str) -> None:
        super().__init__(
            f"The account for that address signs in with a different {provider} account. "
            f"Sign in with that {provider} account, or with your password or passkey."
        )


class OAuthIdentityLinkConflictError(TenancyConflictError):
    """Another sign-in linked the provider identity, or the account at that provider, first."""

    def __init__(self, provider: str) -> None:
        super().__init__(f"Another sign-in with that {provider} account finished first. Sign in again.")


class OIDCConnectionConflictError(TenancyConflictError):
    """Another request stored this organization's own sign-in connection first."""

    def __init__(self) -> None:
        super().__init__("Another change to this organization's sign-in connection finished first. Try again.")


class OIDCConnectionDisabledError(TenancyValidationError):
    """A connection an organization requires sign-in through, given as disabled.

    Enforcement over a connection nobody can sign in through refuses every member holding no
    exemption, so the pair is refused rather than stored and reported afterwards.
    """

    status_code = status.HTTP_409_CONFLICT

    def __init__(self) -> None:
        super().__init__(
            "A connection this organization requires must stay enabled. Stop requiring sign-in "
            "through it first, or enable it."
        )


class OIDCConnectionEnforcedError(TenancyValidationError):
    """A connection is asked to be removed while its organization still requires sign-in through it.

    Deleting it would leave the requirement in place with no connection left to satisfy it, locking
    out every member the break-glass exception does not cover.
    """

    def __init__(self) -> None:
        super().__init__(
            "This organization still requires sign-in through its own connection. Turn that "
            "requirement off before removing the connection."
        )


class OIDCConnectionNotFoundError(TenancyNotFoundError):
    """An organization has not configured its own sign-in connection."""

    def __init__(self) -> None:
        super().__init__("This organization has not configured its own sign-in connection yet")


class OIDCConnectionSecretRequiredError(TenancyValidationError):
    """A submitted connection left the client secret out where the stored one cannot stand in."""

    def __init__(self) -> None:
        super().__init__(
            "Enter the client secret. The stored one is kept only when the issuer and the client ID both "
            "stay the same, because a secret belongs to one client at one issuer."
        )


class OIDCConnectionUnprovenError(TenancyValidationError):
    """Enforcement is asked for before this organization's connection has signed anybody in.

    An administrator cannot require a route nobody has proven works.
    """

    def __init__(self) -> None:
        super().__init__(
            "Nobody has signed in through this organization's connection yet, so there is nothing proven to require."
        )


class OIDCDiscoveryError(TenancyValidationError):
    """An organization's own OpenID Connect issuer could not be read into a usable configuration.

    The message names the issuer field alone. It carries no host, no status code, and no provider
    or transport text, because the issuer is an address the deployment did not choose and a refusal
    must not describe the attempt back to whoever can read it.
    """

    def __init__(self) -> None:
        super().__init__(
            "This deployment could not read the issuer's OpenID configuration. Check the issuer address and try again."
        )


class OIDCSignInUnavailableError(TenancyNotFoundError):
    """No organization admits a sign-in at this slug.

    One answer for a slug naming no organization and for one naming an organization with no
    enabled connection: telling the two apart would turn this surface into a directory of which
    organizations use Otari.
    """

    def __init__(self) -> None:
        super().__init__("No sign-in is available at this address")


class SsoBreakGlassRequiredError(TenancyValidationError):
    """Enforcement is asked for without naming an owner who keeps a non-SSO route, or waiving one.

    An organization that wants no exception says so explicitly, so a request setting neither
    cannot be a half-made decision.
    """

    def __init__(self) -> None:
        super().__init__(
            "Name one of this organization's owners to keep a non-SSO route, or waive that "
            "exception explicitly, before requiring sign-in through this connection."
        )


class SsoNotAddressableError(TenancyValidationError):
    """This deployment has no address an organization's own provider may send a browser back to.

    Signing in through a provider needs a callback it can reach, which has to be an https address
    or a loopback one. A deployment that has not been told its own public address cannot offer it.
    """

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    def __init__(self) -> None:
        super().__init__(
            "Company sign-in needs this deployment's public address to be set to an https address. "
            "Set it to the address people actually visit, then restart."
        )


class SsoBreakGlassRouteRequiredError(TenancyValidationError):
    """The owner named to keep a non-SSO route has no way in that the connection does not provide.

    An exemption for an account that cannot authenticate without the connection is no exemption, so
    naming one would leave the organization believing it kept a route back that it does not have.
    """

    def __init__(self) -> None:
        super().__init__(
            "The owner named to keep a non-SSO route has no password, no passkey and no other "
            "sign-in provider, so they could not sign in while this connection is unavailable."
        )


class ReauthenticationRequiredError(TenancyForbiddenError):
    """A sensitive account change from a session whose last proof of its holder is not recent.

    403 and not 401, for the reason ``CurrentPasswordIncorrectError`` is a 400: the session is
    valid, and a 401 reads to a browser client as "you were signed out". The code is what a
    client maps it by, to ask for a passkey or the password and retry the same request.
    """

    error_code = REAUTHENTICATION_REQUIRED

    def __init__(self) -> None:
        super().__init__(
            "Confirm it's you before making this change: use a passkey or your password, or sign in again, "
            "then try again."
        )


class LastSignInMethodError(TenancyConflictError):
    """The change would leave the account with no way to sign in."""

    error_code = LAST_SIGN_IN_METHOD

    @classmethod
    def for_password(cls) -> "LastSignInMethodError":
        """Turning password sign-in off on an account with no passkey this deployment can verify."""
        return cls(
            "Add a passkey before turning off password sign-in. Without one this account would have no way to sign in."
        )

    @classmethod
    def for_passkey(cls) -> "LastSignInMethodError":
        """Removing the only passkey an account without a password can sign in with."""
        return cls(
            "This passkey is the only way this account can sign in. Set a password or add another "
            "passkey before removing it."
        )


class OperatorPasswordRequiredError(TenancyConflictError):
    """The deployment operator's password, which is what keeps master-key sign-in retired."""

    def __init__(self) -> None:
        super().__init__(
            "The deployment operator's password cannot be turned off: it is what keeps the master key "
            "from signing in to the dashboard. Hand the operator role to another account first."
        )


class CurrentPasswordIncorrectError(TenancyValidationError):
    """The current password given with a password change does not match.

    400 and not 401, as the platform's own note says: a 401 on this route reads
    to a browser client as "your session died", and it would sign the caller out
    of a form they filled in correctly except for one field.
    """

    def __init__(self) -> None:
        super().__init__("Current password is incorrect")


class PasswordNotSetError(TenancyValidationError):
    """A password change on an identity that has no password to change."""

    def __init__(self) -> None:
        super().__init__("This identity has no password set; set one instead of changing it")


class UnmodifiedPasswordError(TenancyValidationError):
    """The new password is the one already stored."""

    def __init__(self) -> None:
        super().__init__("The new password cannot be the same as the current one")


class CurrentPasswordRequiredError(TenancyValidationError):
    """A password change from a session, with no current password supplied."""

    def __init__(self) -> None:
        super().__init__("The current password is required to change it")


class EmailChangeNotSupportedError(TenancyValidationError):
    """An address change attempted through the password endpoint.

    Supplying an address is part of claiming an identity that has none. Changing
    one that already exists is a different operation with its own requirements
    (it invalidates a sign-in handle, and the new address has to be verified),
    and it belongs to the verification flow rather than being smuggled in
    alongside a password.
    """

    def __init__(self) -> None:
        super().__init__("This identity already has an email address; changing it is not supported yet")


class PasswordPolicyError(TenancyValidationError):
    """A password that is too short, or longer than bcrypt will hash."""


class SignInAddressRequiredError(TenancyValidationError):
    """Setting a password on an identity that has no address to sign in with.

    The operator identity first boot provisions is a label rather than a sign-in
    address (`gateway.services.tenancy.provisioning_service`), so claiming it
    supplies one. Refused rather than defaulted: a synthesized address would be
    a credential handle nobody knows.
    """

    def __init__(self) -> None:
        super().__init__("This identity has no email address; supply one to sign in with a password")


class EmailAlreadyInUseError(TenancyConflictError):
    """Another identity already holds the address being claimed.

    The claim sets the caller's own address and password, never another account's, so the message says so
    and names the way an operator helps somebody else back in.
    """

    def __init__(self, email: str) -> None:
        super().__init__(
            f"'{email}' already belongs to another account. This sets the address and password of the account "
            "making the request, not another one; to help that person sign in, send them a password link from "
            "the Accounts page."
        )


class PasswordLinkUnavailableError(TenancyConflictError):
    """An account cannot be given a usable password right now."""


class InvalidEmailError(TenancyValidationError):
    """An address that could not be a claim handle.

    Deliberately a shape check and nothing more. The address is not delivered to
    by this edition, and ownership of it is proven by the claim flow that
    arrives with sign-in, so anything stricter here would be theater.
    """

    def __init__(self, email: str):
        super().__init__(f"'{email}' is not a valid email address")


class VerificationTokenInvalidError(TenancyValidationError):
    """A verification token that is unknown, expired, or already consumed.

    One message for all of them, the same reasoning ``InvitationNotFoundError``
    gives an unknown-or-foreign invitation: distinguishing "expired" from
    "already used" from "never existed" would let a caller narrow down which
    is true of a token they do not hold.
    """

    def __init__(self, message: str = "This verification link is invalid, expired, or already used") -> None:
        super().__init__(message)


class VerificationPasswordIncorrectError(VerificationTokenInvalidError):
    """A live verification token presented with a password other than the one chosen at signup.

    Named apart from a dead link because the two need different actions: this link still works, so the person
    tries the password again. Only a holder of the link learns that it is live. A subclass, so every refusal
    still counts toward the per-client limit on verification attempts.
    """

    def __init__(self) -> None:
        super().__init__(
            "That is not the password chosen when signing up. This link still works, so try again, "
            'or choose a new password with "Forgot your password?".'
        )


class ResetTokenInvalidError(TenancyValidationError):
    """A password-reset token that is unknown, expired, or already consumed.

    Same collapse as ``VerificationTokenInvalidError``, for the same reason.
    """

    def __init__(self) -> None:
        super().__init__("This password reset link is invalid, expired, or already used")


class TermsNotAcceptedError(TenancyValidationError):
    """An account was about to become usable without accepting the terms this deployment publishes."""

    error_code = TERMS_NOT_ACCEPTED

    def __init__(self) -> None:
        super().__init__("Accept the terms of service to continue")


class EmailNotVerifiedError(TenancyForbiddenError):
    """A password sign-in on an identity that has not verified its address.

    Raised only after the password itself has already checked out, which is
    why it is allowed to say what is actually wrong: the distinction the
    module docstring on ``authenticate`` promises survives once a caller has
    proven something, the same way ``CurrentPasswordIncorrectError`` and
    ``PasswordNotSetError`` do.
    """

    def __init__(self) -> None:
        super().__init__("Verify your email before signing in; request a new verification email if yours expired")


class SignInBlockedError(TenancyForbiddenError):
    """A sign-in by an account whose address the deployment's operator has blocked.

    Raised only once the account has proven who it is, so it may say what is wrong.
    """

    def __init__(self) -> None:
        super().__init__("This email address is blocked on this deployment. Contact its operator.")


class SsoSignInRequiredError(TenancyForbiddenError):
    """A sign-in by an account every one of whose organizations admits it only through their own connection.

    Raised only once the account has proven who it is, so it may say what is wrong and what to do
    instead. Names no issuer: which provider an organization uses is not this refusal's to disclose.
    """

    def __init__(self) -> None:
        super().__init__(
            "Your organization requires sign-in through its own provider. Use the company sign-in option instead."
        )


class BlockedEmailError(TenancyValidationError):
    """An address the deployment's operator has blocked, given to a surface that would add or invite it."""

    def __init__(self, email: str) -> None:
        super().__init__(f"'{email}' is blocked on this deployment and cannot be added or invited")


class InvalidBlockedEmailEntryError(TenancyValidationError):
    """A blocklist entry that is neither an address nor a domain."""

    def __init__(self, value: str) -> None:
        super().__init__(f"'{value}' is not an email address or a domain")


class BlockedEmailEntryExistsError(TenancyConflictError):
    def __init__(self, pattern: str) -> None:
        super().__init__(f"'{pattern}' is already blocked")


class BlockedEmailEntryNotFoundError(TenancyNotFoundError):
    def __init__(self, entry_id: object) -> None:
        super().__init__(f"Blocked email entry {entry_id} not found")


__all__ = [
    "AccountDeletionPasswordRequiredError",
    "AccountDeletionUnconfirmedError",
    "AccountErasureFailedError",
    "BlockedEmailEntryExistsError",
    "BlockedEmailEntryNotFoundError",
    "BlockedEmailError",
    "BootstrapHandoverRefusedError",
    "MasterKeyRotationRefusedError",
    "BootstrapOperatorProtectedError",
    "CurrentPasswordIncorrectError",
    "CurrentPasswordRequiredError",
    "DeploymentAdministrationUnavailableError",
    "DeploymentUserNotFoundError",
    "DeploymentUserSelfChangeError",
    "EmailAlreadyInUseError",
    "EmailChangeNotSupportedError",
    "EmailNotVerifiedError",
    "EmptyDeploymentUserUpdateError",
    "InvalidCredentialsError",
    "InvalidEmailError",
    "OAuthAccountLinkedElsewhereError",
    "OAuthAccountSignsInAnotherWayError",
    "OAuthEmailMissingError",
    "OAuthEmailNotVerifiedError",
    "OAuthExchangeError",
    "OAuthIdentityLinkConflictError",
    "OAuthIdentityUnknownError",
    "OAuthNotConfiguredError",
    "OAuthProviderUnavailableError",
    "OAuthStateError",
    "OIDCConnectionConflictError",
    "OIDCConnectionDisabledError",
    "OIDCConnectionEnforcedError",
    "OIDCConnectionNotFoundError",
    "OIDCConnectionSecretRequiredError",
    "OIDCConnectionUnprovenError",
    "OIDCDiscoveryError",
    "OIDCSignInUnavailableError",
    "PasskeyAlreadyRegisteredError",
    "PasskeyCeremonyError",
    "PasskeyLimitReachedError",
    "PasskeyNameTakenError",
    "PasskeyNotFoundError",
    "PasskeySignInFailedError",
    "LastSignInMethodError",
    "OperatorPasswordRequiredError",
    "PasskeyReauthenticationFailedError",
    "PasskeysNotConfiguredError",
    "PasswordLinkUnavailableError",
    "PasswordNotSetError",
    "PasswordPolicyError",
    "PersonalAccessTokenBlockedError",
    "PersonalAccessTokenLimitReachedError",
    "PersonalAccessTokenNoOrganizationError",
    "PersonalAccessTokenNotFoundError",
    "PersonalAccessTokenSessionEndedError",
    "ReauthenticationRequiredError",
    "ResetTokenInvalidError",
    "InvalidBlockedEmailEntryError",
    "SignInAddressRequiredError",
    "SignInBlockedError",
    "SsoBreakGlassRequiredError",
    "SsoBreakGlassRouteRequiredError",
    "SsoNotAddressableError",
    "SsoSignInRequiredError",
    "TermsNotAcceptedError",
    "UnmodifiedPasswordError",
    "VerificationPasswordIncorrectError",
    "VerificationTokenInvalidError",
]


class OAuthAppGrantError(TenancyValidationError):
    """A refused OAuth app request, rendered with the protocol's error response."""

    def __init__(self, error: str, description: str) -> None:
        super().__init__(description)
        self.error, self.description = error, description


class PersonalAccessTokenNotFoundError(TenancyNotFoundError):
    def __init__(self, token_id: object):
        super().__init__(f"Access token {token_id} not found")


class PersonalAccessTokenLimitReachedError(TenancyValidationError):
    """This identity already holds as many access tokens as it may, for the reason passkeys have a ceiling."""

    def __init__(self, limit: int):
        super().__init__(
            f"You already have {limit} access tokens, which is the most one account may hold. Delete one first."
        )


class PersonalAccessTokenNoOrganizationError(TenancyValidationError):
    """The account is acting in no organization, and a token reads exactly one."""

    def __init__(self) -> None:
        super().__init__(
            "An access token reads one organization, and your account is not acting in one. "
            "Sign in again to pick one, then create the token."
        )


class PersonalAccessTokenBlockedError(TenancyForbiddenError):
    """The account's address is on the deployment's blocklist, so no token is made for it."""

    def __init__(self) -> None:
        super().__init__("Your email address is blocked, so no access token can be made for this account.")


class PersonalAccessTokenSessionEndedError(TenancyError):
    """The dashboard session that asked for the token, or its account, ended while it was being made."""

    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self) -> None:
        super().__init__("Your dashboard session has ended. Sign in again.")
