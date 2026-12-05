"""The identity domain owns who a person is and how they sign in."""

from gateway.models.identity import ProviderIdentity
from gateway.services.identity._account_deletion import AccountDeletionService, DeletedAccount
from gateway.services.identity._account_security import AccountSecurityService
from gateway.services.identity._blocklist import EmailBlocklist, KeyOwnerBlocklist
from gateway.services.identity._connection_service import OIDCConnectionService
from gateway.services.identity._deactivation import SelfServiceKeyDeactivationListener
from gateway.services.identity._deployment_user_service import (
    DeploymentAdministrationAccess,
    DeploymentUserService,
)
from gateway.services.identity._oauth_apps import OAuthAppService
from gateway.services.identity._personal_access_tokens import PersonalAccessTokenService
from gateway.services.identity._service import EmailBlock, IdentityService, PasswordLink, SignIn, SignInListener
from gateway.services.identity._sign_in_notices import SignInChange, SignInChangeDetails, SignInNotices
from gateway.services.identity._sso_exchange import exchange_sso_code

__all__ = [
    "AccountDeletionService",
    "AccountSecurityService",
    "DeletedAccount",
    "DeploymentAdministrationAccess",
    "DeploymentUserService",
    "EmailBlock",
    "EmailBlocklist",
    "SelfServiceKeyDeactivationListener",
    "OAuthAppService",
    "IdentityService",
    "KeyOwnerBlocklist",
    "OIDCConnectionService",
    "PasswordLink",
    "PersonalAccessTokenService",
    "ProviderIdentity",
    "SignIn",
    "SignInChange",
    "SignInChangeDetails",
    "SignInListener",
    "SignInNotices",
    "exchange_sso_code",
]
