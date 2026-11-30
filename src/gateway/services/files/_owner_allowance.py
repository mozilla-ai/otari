"""A member's own Files allowance, where the billing port grants one."""

import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.log_config import logger
from gateway.ports.billing_port import BillingPort


@dataclass(frozen=True)
class OwnerAllowance:
    """What one member may keep, counted over their files in ``workspace_ids``."""

    max_bytes: int
    max_file_bytes: int
    max_files: int | None
    workspace_ids: tuple[uuid.UUID, ...]


@dataclass(frozen=True)
class OwnerAllowances:
    """Asks the billing port for a member's allowance, given the workspace they upload into.

    ``organization_for`` names a workspace's organization, ``None`` for one with
    none, and ``workspaces_in`` lists an organization's workspaces.
    """

    billing: BillingPort
    organization_for: Callable[[uuid.UUID], Awaitable[uuid.UUID | None]]
    workspaces_in: Callable[[uuid.UUID], Awaitable[Sequence[uuid.UUID]]]

    async def for_owner(self, workspace_id: uuid.UUID, user_id: str) -> OwnerAllowance | None:
        """The allowance the file's owner holds, or ``None`` to hold them to their workspace's limits.

        A port that fails to answer is logged and reads as ``None``, so the
        workspace's limits still bound the upload.
        """
        actor = _member_id(user_id)
        if actor is None:
            return None
        organization_id = await self.organization_for(workspace_id)
        if organization_id is None:
            return None
        try:
            allowance = await self.billing.file_allowance(organization_id=organization_id, actor_user_id=actor)
        except Exception as exc:
            logger.error(
                "BillingPort failed to read a file allowance: organization=%s: %s",
                organization_id,
                describe_database_error(exc) if isinstance(exc, DATABASE_ERRORS) else type(exc).__name__,
            )
            return None
        if allowance is None:
            return None
        return OwnerAllowance(
            max_bytes=allowance.max_bytes,
            max_file_bytes=allowance.max_file_bytes,
            max_files=allowance.max_files,
            workspace_ids=tuple(await self.workspaces_in(organization_id)),
        )


def _member_id(user_id: str) -> uuid.UUID | None:
    # A key a member minted for themselves carries their identity's uuid as its
    # user id; any other user id names no member, and so holds no allowance.
    try:
        return uuid.UUID(user_id)
    except ValueError:
        return None
