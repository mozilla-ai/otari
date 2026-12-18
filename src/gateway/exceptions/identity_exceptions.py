from fastapi import status

from gateway.core.error_codes import DISPOSABLE_EMAIL_ADDRESS, SIGNUP_VERIFICATION_REQUIRED, TERMS_NOT_ACCEPTED
from gateway.exceptions import (
    TenancyConflictError,
    TenancyError,
    TenancyForbiddenError,
    TenancyNotFoundError,
    TenancyValidationError,
)
from gateway.models.identity import ProviderSignInRefusal


class DeploymentAdministrationUnavailableError(TenancyNotFoundError):
    """A 404 and not the 403 the condition really is: a 403 would confirm the surface exists to
    anyone who asks.
    """

    def __init__(self) -> None:
        super().__init__("Not found")


class DeploymentUserNotFoundError(TenancyNotFoundError):
    def __init__(self, user_id: object):
        super().__init__(f"User {user_id} not found")


class DeploymentUserSelfChangeError(TenancyValidationError):
    """Deactivating yourself ends your session and clearing your own superuser flag removes the page
    you did it from; neither is recoverable from the dashboard.
    """


class BootstrapOperatorProtectedError(TenancyValidationError):
    """Deactivating this identity would kill the master-key sign-in fallback, so it is protected
    against lockout.
    """


class AccountDeletionUnconfirmedError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("Type the account's email address to confirm its deletion")


class AccountDeletionPasswordRequiredError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("The current password is required to delete the account")


class AccountErasureFailedError(TenancyError):
    """Some stores may already be erased, but the account is not deleted, so the deletion can be
    retried to finish.
    """

    def __init__(self) -> None:
        super().__init__(
            "Could not erase all of this account's telemetry and traces; the account was not deleted. Try again."
        )


class AccountStillCreatingError(TenancyConflictError):
    """The account went on creating vector stores or attaching files to them through every attempt to delete it."""

    def __init__(self) -> None:
        super().__init__(
            "This account was still creating vector stores or attaching files to them, so it was not deleted. Stop "
            "whatever is using its API keys, then try again."
        )


class BootstrapHandoverRefusedError(TenancyValidationError):
    """A 400 rather than a 403: the dashboard's `apiFetch` ends the session on a 403, and the caller
    is an operator in good standing.
    """


class MasterKeyRotationRefusedError(TenancyValidationError):
    """A 400 rather than a 403 for the reason ``BootstrapHandoverRefusedError`` gives: the
    dashboard's ``apiFetch`` ends the session on a 403.
    """


class EmptyDeploymentUserUpdateError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("Set is_active or is_superuser; a change naming neither does nothing")


class InvalidCredentialsError(TenancyError):
    """All unauthenticated sign-in failures collapse into one 401 message (and constant-time work in
    ``password_service``) to prevent account enumeration.
    """

    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self) -> None:
        super().__init__("Incorrect email or password")


class AccountRecoveredMeanwhileError(TenancyError):
    """A self-service change to an account whose mailbox was proven after the request was authenticated.

    The proof ends every session set up before it, so the request no longer speaks for the account.
    """

    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self) -> None:
        super().__init__("Your session has ended. Sign in again.")


class PasskeysNotConfiguredError(TenancyValidationError):
    """503 rather than the 400 its base carries: nothing is wrong with the request, the deployment
    is not set up to answer it.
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
    """The caller is signed in and holds the authenticator, so saying it is already known costs
    nothing; the wording does not reveal whose it is.
    """

    def __init__(self) -> None:
        super().__init__("That passkey is already registered on this deployment")


class PasskeyLimitReachedError(TenancyValidationError):
    """A ceiling on a table an authenticated caller could fill in a loop, not a policy on how many
    devices a person should have; see ``MAX_PASSKEYS_PER_IDENTITY``.
    """

    def __init__(self, limit: int):
        super().__init__(
            f"You already have {limit} passkeys, which is the most one identity may hold. Delete one first."
        )


class PasskeyCeremonyError(TenancyValidationError):
    """One undifferentiated error for every ceremony failure: the sign-in half is unauthenticated
    and distinct refusals would reveal which credentials the deployment holds.
    """

    def __init__(self) -> None:
        super().__init__("That passkey could not be verified. Try again.")


class PasskeySignInFailedError(TenancyError):
    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self) -> None:
        super().__init__("That passkey did not sign you in")


class OAuthNotConfiguredError(TenancyValidationError):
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
        return cls(
            provider,
            reason=(
                f"{provider} sign-in needs public_base_url to be an https address. "
                "Set it to the address this deployment's users actually visit, then restart."
            ),
        )


class OAuthExchangeError(TenancyValidationError):
    """The provider's RFC 6749 ``error`` and ``error_description`` are not interpolated because the
    message reaches the client and logs (CWE-532).
    """

    def __init__(self, provider: str) -> None:
        super().__init__(f"{provider} did not complete the sign-in. Try again.")


class OAuthProviderUnavailableError(OAuthExchangeError):
    """502 rather than the base's 400. The route renders this error itself because the tenancy
    handler replaces every 5xx message with a generic one.
    """

    status_code = status.HTTP_502_BAD_GATEWAY


class OAuthStateError(TenancyValidationError):
    """Every state failure (never minted, spent, expired, another provider) answers alike, so an
    attacker cannot tell a well-shaped guess from a bad one.
    """

    def __init__(self) -> None:
        super().__init__("That sign-in did not start here, or it expired. Start again.")


class OAuthEmailNotVerifiedError(TenancyError):
    """An ``email_verified`` the provider did not assert (apron-auth reports it tri-state) lands
    here too.
    """

    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self, provider: str) -> None:
        super().__init__(
            f"{provider} did not confirm that address is yours, so it cannot sign you in here. "
            f"Verify your email address with {provider} and try again."
        )


class OAuthEmailMissingError(TenancyError):
    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self, provider: str) -> None:
        super().__init__(
            f"{provider} did not share an email address, so it cannot sign you in here. "
            f"Add a verified email address to your {provider} account and try again."
        )


class OAuthIdentityUnknownError(TenancyError):
    """Deactivated identities share this refusal so deactivated users cannot probe whether their
    account remains on file.
    """

    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self, provider: str) -> None:
        super().__init__(
            f"That {provider} account is not registered on this gateway. "
            "Ask whoever administers it to add your email address, then sign in again."
        )


class OAuthAccountSignsInAnotherWayError(TenancyError):
    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self, provider: str, refusal: ProviderSignInRefusal) -> None:
        super().__init__(f"The account for that address does not sign in with {provider}. {refusal.advice}")


class SsoIdentityNotAdmittedError(TenancyError):
    """Names neither the issuer nor the organization, because the refusal would otherwise say which
    domains this deployment holds proofs for.
    """

    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self) -> None:
        super().__init__(
            "That sign-in is not set up to admit your email address here. Ask whoever administers "
            "your organization to confirm its sign-in covers the domain of your address."
        )


class OAuthAccountLinkedElsewhereError(TenancyError):
    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self, provider: str) -> None:
        super().__init__(
            f"The account for that address signs in with a different {provider} account. "
            f"Sign in with that {provider} account, or with your password or passkey."
        )


class OAuthIdentityLinkConflictError(TenancyConflictError):
    def __init__(self, provider: str) -> None:
        super().__init__(f"Another sign-in with that {provider} account finished first. Sign in again.")


class OIDCConnectionConflictError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__("Another change to this organization's sign-in connection finished first. Try again.")


class OIDCConnectionDisabledError(TenancyValidationError):
    """Enforcement over a connection nobody can sign in through refuses every member holding no
    exemption, so the pair is refused rather than stored.
    """

    status_code = status.HTTP_409_CONFLICT

    def __init__(self) -> None:
        super().__init__(
            "A connection this organization requires must stay enabled. Stop requiring sign-in "
            "through it first, or enable it."
        )


class OIDCConnectionEnforcedError(TenancyValidationError):
    """Deleting it would leave the requirement with no connection to satisfy it, locking out every
    member the break-glass exception does not cover.
    """

    def __init__(self) -> None:
        super().__init__(
            "This organization still requires sign-in through its own connection. Turn that "
            "requirement off before removing the connection."
        )


class OIDCConnectionNotFoundError(TenancyNotFoundError):
    def __init__(self) -> None:
        super().__init__("This organization has not configured its own sign-in connection yet")


class OIDCConnectionSecretRequiredError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__(
            "Enter the client secret. The stored one is kept only when the issuer and the client ID both "
            "stay the same, because a secret belongs to one client at one issuer."
        )


class OIDCConnectionUnprovenError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__(
            "Nobody has signed in through this organization's connection yet, so there is nothing proven to require."
        )


class OIDCDiscoveryError(TenancyValidationError):
    """The message names the issuer field alone, with no host, status or provider text."""

    def __init__(self) -> None:
        super().__init__(
            "This deployment could not read the issuer's OpenID configuration. Check the issuer address and try again."
        )


class OIDCSignInUnavailableError(TenancyNotFoundError):
    """One answer for no organization and for one with no enabled connection, so this surface is not
    a directory of which organizations use Otari.
    """

    def __init__(self) -> None:
        super().__init__("No sign-in is available at this address")


class SsoBreakGlassRequiredError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__(
            "Name one of this organization's owners to keep a non-SSO route, or waive that "
            "exception explicitly, before requiring sign-in through this connection."
        )


class SsoNotAddressableError(TenancyValidationError):
    """A provider callback needs an https or loopback address."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    def __init__(self) -> None:
        super().__init__(
            "Company sign-in needs this deployment's public address to be set to an https address. "
            "Set it to the address people actually visit, then restart."
        )


class SsoBreakGlassRouteRequiredError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__(
            "The owner named to keep a non-SSO route has no password, no passkey and no other "
            "sign-in provider, so they could not sign in while this connection is unavailable."
        )


class CurrentPasswordIncorrectError(TenancyValidationError):
    """400 and not 401: a 401 on this route reads to a browser client as "your session died" and
    would sign the caller out of a form filled in correctly except for one field.
    """

    def __init__(self) -> None:
        super().__init__("Current password is incorrect")


class PasswordNotSetError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("This identity has no password set; set one instead of changing it")


class UnmodifiedPasswordError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("The new password cannot be the same as the current one")


class CurrentPasswordRequiredError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("The current password is required to change it")


class EmailChangeNotSupportedError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("This identity already has an email address; changing it is not supported yet")


class PasswordPolicyError(TenancyValidationError):
    """A password that is too short, or longer than bcrypt will hash."""


class SignInAddressRequiredError(TenancyValidationError):
    """The operator identity first boot provisions is a label rather than a sign-in address; a
    synthesized address would be a credential handle nobody knows.
    """

    def __init__(self) -> None:
        super().__init__("This identity has no email address; supply one to sign in with a password")


class EmailAlreadyInUseError(TenancyConflictError):
    def __init__(self, email: str) -> None:
        super().__init__(
            f"'{email}' already belongs to another account. This sets the address and password of the account "
            "making the request, not another one; to help that person sign in, send them a password link from "
            "the Accounts page."
        )


class FirstPasswordNotAcceptedError(TenancyConflictError):
    def __init__(self, provider: str) -> None:
        super().__init__(f"This account signs in with {provider}. A password cannot be added to it.")


class PasswordLinkUnavailableError(TenancyConflictError): ...


class InvalidEmailError(TenancyValidationError):
    """Deliberately a shape check only: ownership of the address is proven by the claim flow."""

    def __init__(self, email: str):
        super().__init__(f"'{email}' is not a valid email address")


class VerificationTokenInvalidError(TenancyValidationError):
    """One message for unknown, expired and consumed, so a caller cannot narrow down which is true
    of a token they do not hold.
    """

    def __init__(self, message: str = "This verification link is invalid, expired, or already used") -> None:
        super().__init__(message)


class VerificationPasswordIncorrectError(VerificationTokenInvalidError):
    """A subclass, so every refusal still counts toward the per-client limit on verification
    attempts.
    """

    def __init__(self) -> None:
        super().__init__(
            "That is not the password chosen when signing up. This link still works, so try again, "
            'or choose a new password with "Forgot your password?".'
        )


class ResetTokenInvalidError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("This password reset link is invalid, expired, or already used")


class DisposableEmailAddressError(TenancyValidationError):
    error_code = DISPOSABLE_EMAIL_ADDRESS

    def __init__(self) -> None:
        super().__init__("Try a different email address. This one appears to be temporary.")


class SignupChallengeFailedError(TenancyForbiddenError):
    error_code = SIGNUP_VERIFICATION_REQUIRED

    def __init__(self) -> None:
        super().__init__("We could not verify this sign-up. Reload the page and try again.")


class TermsNotAcceptedError(TenancyValidationError):
    error_code = TERMS_NOT_ACCEPTED

    def __init__(self) -> None:
        super().__init__("Accept the terms of service to continue")


class EmailNotVerifiedError(TenancyForbiddenError):
    """Raised only after the password has checked out, so it may say what is actually wrong."""

    def __init__(self) -> None:
        super().__init__("Verify your email before signing in; request a new verification email if yours expired")


class SignInBlockedError(TenancyForbiddenError):
    def __init__(self) -> None:
        super().__init__("This email address is blocked on this deployment. Contact its operator.")


class SsoSignInRequiredError(TenancyForbiddenError):
    """Names no issuer: which provider an organization uses is not this refusal's to disclose."""

    def __init__(self) -> None:
        super().__init__(
            "Your organization requires sign-in through its own provider. Use the company sign-in option instead."
        )


class BlockedEmailError(TenancyValidationError):
    def __init__(self, email: str) -> None:
        super().__init__(f"'{email}' is blocked on this deployment")


class InvalidBlockedEmailEntryError(TenancyValidationError):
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
    "AccountRecoveredMeanwhileError",
    "AccountDeletionUnconfirmedError",
    "AccountErasureFailedError",
    "BlockedEmailEntryExistsError",
    "BlockedEmailEntryNotFoundError",
    "BlockedEmailError",
    "BootstrapHandoverRefusedError",
    "FirstPasswordNotAcceptedError",
    "MasterKeyRotationRefusedError",
    "BootstrapOperatorProtectedError",
    "CurrentPasswordIncorrectError",
    "CurrentPasswordRequiredError",
    "DeploymentAdministrationUnavailableError",
    "DeploymentUserNotFoundError",
    "DeploymentUserSelfChangeError",
    "DisposableEmailAddressError",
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
    "PasskeysNotConfiguredError",
    "PasswordLinkUnavailableError",
    "PasswordNotSetError",
    "PasswordPolicyError",
    "PersonalAccessTokenBlockedError",
    "PersonalAccessTokenLimitReachedError",
    "PersonalAccessTokenNoOrganizationError",
    "PersonalAccessTokenNotFoundError",
    "PersonalAccessTokenSessionEndedError",
    "ResetTokenInvalidError",
    "InvalidBlockedEmailEntryError",
    "SignInAddressRequiredError",
    "SignInBlockedError",
    "SignupChallengeFailedError",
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
    def __init__(self, error: str, description: str) -> None:
        super().__init__(description)
        self.error, self.description = error, description


class PersonalAccessTokenNotFoundError(TenancyNotFoundError):
    def __init__(self, token_id: object):
        super().__init__(f"Access token {token_id} not found")


class PersonalAccessTokenLimitReachedError(TenancyValidationError):
    def __init__(self, limit: int):
        super().__init__(
            f"You already have {limit} access tokens, which is the most one account may hold. Delete one first."
        )


class PersonalAccessTokenNoOrganizationError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__(
            "An access token reads one organization, and your account is not acting in one. "
            "Sign in again to pick one, then create the token."
        )


class PersonalAccessTokenBlockedError(TenancyForbiddenError):
    def __init__(self) -> None:
        super().__init__("Your email address is blocked, so no access token can be made for this account.")


class PersonalAccessTokenSessionEndedError(TenancyError):
    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self) -> None:
        super().__init__("Your dashboard session has ended. Sign in again.")
