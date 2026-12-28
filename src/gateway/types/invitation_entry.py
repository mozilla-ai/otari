"""How one unanswered invitation reads to the admin of the organization that sent it.

Neither value is stored. Both are worked out when an invitation is listed, from
the invitation's own columns and the caller's role. They live here rather than
beside the service that works them out because two layers name them: the
organizations service produces them and ``schemas/organizations.py`` publishes
them. Both may import a type, and a schema may not import a service.
"""

from enum import StrEnum


class InvitationState(StrEnum):
    """The state an invitation is shown in, to the organization's own admin.

    NOTE: This is not whether the invitation can be accepted.
    A declined invitation is still shown as pending.
    """

    EXPIRED = "expired"
    PENDING = "pending"


class ResendRefusal(StrEnum):
    """Why a resend of an invitation is unavailable to the admin who asked for it.

    NOTE: Every member is the organization's own data, so a list of invitations may carry one.
    """

    LIMIT_SPENT = "limit_spent"
    # The caller reads the invitation as a manager of one of its workspaces, which grants no say over it.
    ORGANIZATION_ADMINS_ONLY = "organization_admins_only"
    OWNER_ROLE = "owner_role"
    SSO_ENFORCED = "sso_enforced"
    TOO_SOON = "too_soon"
