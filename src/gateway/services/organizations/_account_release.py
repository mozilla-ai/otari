"""What leaving the deployment for good does to the organizations an account belongs to."""

import uuid
from collections.abc import Collection
from dataclasses import dataclass

from gateway.exceptions.organizations_exceptions import (
    AccountDeletionLastOwnerError,
    AccountDeletionMembershipsChangedError,
)
from gateway.repositories.organizations import OrganizationRepositories
from gateway.services.organizations._membership_listener import MembershipListener


@dataclass(frozen=True)
class ReleasedOrganizations:
    """The organizations an account left nobody active in, and their workspaces."""

    organization_ids: list[uuid.UUID]
    workspace_ids: list[uuid.UUID]


class AccountRelease:
    """Release an account's organizations ahead of its deletion. Runs in the caller's Unit of Work block."""

    def __init__(self, repositories: OrganizationRepositories, membership_listener: MembershipListener) -> None:
        self._membership_listener = membership_listener
        self._workspace_members = repositories.workspace_members
        self._bootstrap_marker = repositories.bootstrap_marker
        self._members = repositories.members
        self._organizations = repositories.organizations
        self._invitations = repositories.invitations
        self._workspaces = repositories.workspaces

    async def is_bootstrap_operator(self, identity_id: uuid.UUID) -> bool:
        """Whether the bootstrap operator marker names this account now, read past the session's cache."""
        return await self._bootstrap_marker.user_id() == identity_id

    async def ensure_releasable(self, identity_id: uuid.UUID) -> None:
        """Refuse while this account is the last active owner of an organization other people are active in.

        Nobody else could then manage or delete that organization.
        """
        await self._abandoned(identity_id)

    async def lock_memberships(self, identity_id: uuid.UUID) -> list[uuid.UUID]:
        """Lock the account's organizations in id order before its identity or dependent rows."""
        memberships = await self._members.get_by_user(identity_id)
        organization_ids = sorted({row.organization_id for row in memberships}, key=str)
        for organization_id in organization_ids:
            await self._organizations.lock(organization_id)
        return organization_ids

    async def lock_workspaces(self, organization_ids: Collection[uuid.UUID]) -> None:
        """Make the account's deletion wait for a setup guide that holds one of these organizations' workspaces.

        Deleting the account's keys clears the key a guide's state row names, and a guide locks its
        workspace before that row. Usage rows and keys written for the account meanwhile still land:
        they reference a workspace and the billing user that the deletion locks next.
        """
        await self._workspaces.lock_in_organizations_for_no_key_update(organization_ids)

    async def release(
        self, identity_id: uuid.UUID, *, locked_organization_ids: Collection[uuid.UUID]
    ) -> ReleasedOrganizations:
        """Anonymize every organization only this account is active in, and return them.

        An organization other people are active in keeps its name and loses only this membership,
        which goes with the account, as do its workspace memberships, including those kept for it on a removal.
        Refused as ``ensure_releasable`` refuses.
        The caller holds ``lock_memberships`` and the identity lock in this transaction.
        """
        released = await self._abandoned(identity_id, locked_organization_ids=locked_organization_ids)
        await self._membership_listener.account_deleted(await self._workspace_members.ids_for_user(identity_id))
        workspace_ids: list[uuid.UUID] = []
        for organization_id in released:
            await self._organizations.anonymize(organization_id)
            workspace_ids.extend(await self._workspaces.get_ids_by_organization(organization_id))
        await self._invitations.delete_all_in_organizations(released)
        return ReleasedOrganizations(organization_ids=released, workspace_ids=workspace_ids)

    async def withdraw_invitations(self, email: str) -> None:
        """Delete every invitation to this address, in any organization, so none keeps mailing a person who left."""
        await self._invitations.delete_addressed_to(email)

    async def _abandoned(
        self, identity_id: uuid.UUID, *, locked_organization_ids: Collection[uuid.UUID] | None = None
    ) -> list[uuid.UUID]:
        """The organizations nobody but this account is active in, raising for one it would leave ownerless."""
        abandoned: list[uuid.UUID] = []
        orphaned: list[str] = []
        memberships = await self._members.get_by_user(identity_id, refresh=locked_organization_ids is not None)
        if locked_organization_ids is not None and not set(locked_organization_ids).issuperset(
            row.organization_id for row in memberships
        ):
            raise AccountDeletionMembershipsChangedError
        for membership in memberships:
            organization_id = membership.organization_id
            active = membership.status == "active"
            others = await self._members.count_active(organization_id) - (1 if active else 0)
            if others == 0:
                abandoned.append(organization_id)
            elif (
                active and membership.role == "owner" and await self._members.count_active_owners(organization_id) <= 1
            ):
                organization = await self._organizations.get(organization_id)
                orphaned.append(organization.name if organization is not None else str(organization_id))
        if orphaned:
            raise AccountDeletionLastOwnerError(orphaned)
        return abandoned
