"""Nothing here may reach model discovery: it dials back to `workspace_scope`, which imports this
package, so a name from that ring breaks imports.
"""

from gateway.services.tenancy.authorization import (
    ManagerChecks,
    VisibleWorkspaces,
    WorkspaceAccess,
    resolve_visible_workspace_scope,
)
from gateway.services.tenancy.org_provider_key_service import OrgProviderKeyService
from gateway.services.tenancy.organization_domain_service import (
    DomainAutoJoinListener,
    OrganizationDomainService,
    VerifiedDomainLookup,
)
from gateway.services.tenancy.organization_service import (
    OrganizationService,
    sso_blocks_membership,
    sso_would_block_membership,
)
from gateway.services.tenancy.password_reset_email import render_password_reset_email
from gateway.services.tenancy.provisioning_service import ensure_bootstrap_identity
from gateway.services.tenancy.user_service import (
    describe_caller,
    forget_unproven_access,
    providers_closed_for_ip_consent,
    report_new_account,
    report_sign_in,
    unverified_identity_is_claimable,
    update_avatar_face,
    update_full_name,
    update_ip_consent,
)
from gateway.services.tenancy.workspace_service import WorkspaceService

__all__ = [
    "DomainAutoJoinListener",
    "ManagerChecks",
    "OrgProviderKeyService",
    "OrganizationDomainService",
    "OrganizationService",
    "VerifiedDomainLookup",
    "VisibleWorkspaces",
    "WorkspaceAccess",
    "WorkspaceService",
    "describe_caller",
    "ensure_bootstrap_identity",
    "forget_unproven_access",
    "providers_closed_for_ip_consent",
    "render_password_reset_email",
    "report_new_account",
    "report_sign_in",
    "resolve_visible_workspace_scope",
    "sso_blocks_membership",
    "sso_would_block_membership",
    "unverified_identity_is_claimable",
    "update_avatar_face",
    "update_full_name",
    "update_ip_consent",
]
