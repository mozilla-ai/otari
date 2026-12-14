"""Data access for stored routing policies and the model access reserved for them.

New reads of the table go here. The routes and the policy store that read and
write it directly predate this module and are on the architecture check's
baseline until they move.

The model access tables live beside the policies because one statement has to
read a rule's grants with the policies they name, so a grant is never matched
against a policy read at a different moment.
"""

import uuid
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any, Never

from sqlalchemy import and_, delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.routing_exceptions import PolicyModelAccessConflictError
from gateway.models.routing import PolicyModelAccessGrant, PolicyModelAccessRule, RoutingPolicy
from gateway.repositories.base_repository import BaseRepository


class RoutingPolicyRepository(BaseRepository[RoutingPolicy, Never, Never]):
    """Read stored routing policy rows."""

    def __init__(self, db: AsyncSession | UnitOfWork) -> None:
        super().__init__(db, RoutingPolicy)

    async def count_in_workspaces(self, workspace_ids: Collection[uuid.UUID]) -> int:
        """How many policies these workspaces store, user-scoped ones included."""
        if not workspace_ids:
            return 0
        result = await self.db.execute(
            select(func.count()).select_from(RoutingPolicy).where(RoutingPolicy.workspace_id.in_(workspace_ids))
        )
        return int(result.scalar_one())

    async def get_workspace_policy(self, workspace_id: uuid.UUID, name: str) -> RoutingPolicy | None:
        """The workspace-wide policy of this name in the workspace, or None. A user-scoped one never matches."""
        statement = select(RoutingPolicy).where(
            RoutingPolicy.workspace_id == workspace_id,
            RoutingPolicy.name == name,
            RoutingPolicy.user_id.is_(None),
        )
        return (await self.db.execute(statement)).scalar_one_or_none()


@dataclass(frozen=True)
class GrantedPolicyRow:
    """One reserved offering with one policy granted it, or with none."""

    selector: str
    policy_id: str | None
    """None for a rule no live workspace-wide policy of the workspace is granted."""
    policy_name: str | None
    policy_spec: dict[str, Any] | None


class PolicyModelAccessRepository(BaseRepository[PolicyModelAccessRule, Never, Never]):
    """The offerings a workspace reserves for routing policies, and the grants on each. Flushes, never commits."""

    def __init__(self, db: AsyncSession | UnitOfWork) -> None:
        super().__init__(db, PolicyModelAccessRule)

    async def list_granted_policies(self, workspace_id: uuid.UUID) -> list[GrantedPolicyRow]:
        """Every rule in the workspace with each live workspace-wide policy granted it, in one statement.

        A grant to a policy that is gone, user-scoped, or in another workspace
        joins nothing, so its rule reads as granted to no policy.
        """
        policy_join = and_(
            RoutingPolicy.id == PolicyModelAccessGrant.policy_id,
            RoutingPolicy.workspace_id == PolicyModelAccessRule.workspace_id,
            RoutingPolicy.user_id.is_(None),
        )
        statement = (
            select(PolicyModelAccessRule.selector, RoutingPolicy.id, RoutingPolicy.name, RoutingPolicy.spec)
            .select_from(PolicyModelAccessRule)
            .outerjoin(PolicyModelAccessGrant, PolicyModelAccessGrant.rule_id == PolicyModelAccessRule.id)
            .outerjoin(RoutingPolicy, policy_join)
            .where(PolicyModelAccessRule.workspace_id == workspace_id)
            .order_by(PolicyModelAccessRule.selector, RoutingPolicy.name)
        )
        rows = (await self.db.execute(statement)).all()
        return [
            GrantedPolicyRow(selector=selector, policy_id=policy_id, policy_name=name, policy_spec=spec)
            for selector, policy_id, name, spec in rows
        ]

    async def list_rules(self, workspace_id: uuid.UUID, selectors: Collection[str]) -> dict[str, PolicyModelAccessRule]:
        """The workspace's rules on these offerings, by selector."""
        if not selectors:
            return {}
        statement = select(PolicyModelAccessRule).where(
            PolicyModelAccessRule.workspace_id == workspace_id,
            PolicyModelAccessRule.selector.in_(selectors),
        )
        return {rule.selector: rule for rule in (await self.db.execute(statement)).scalars()}

    async def list_granted_rule_ids(self, rule_ids: Collection[uuid.UUID], policy_id: str) -> set[uuid.UUID]:
        """Which of these rules already grant the policy."""
        if not rule_ids:
            return set()
        statement = select(PolicyModelAccessGrant.rule_id).where(
            PolicyModelAccessGrant.rule_id.in_(rule_ids),
            PolicyModelAccessGrant.policy_id == policy_id,
        )
        return set((await self.db.execute(statement)).scalars())

    async def add_rule(self, workspace_id: uuid.UUID, selector: str) -> PolicyModelAccessRule:
        """Reserve an offering. Flushed, not committed.

        Raises:
            PolicyModelAccessConflictError: another write reserved it at the same moment.

        """
        rule = PolicyModelAccessRule(id=uuid.uuid4(), workspace_id=workspace_id, selector=selector)
        self.db.add(rule)
        await self._flush()
        return rule

    async def add_grant(self, rule_id: uuid.UUID, policy_id: str) -> None:
        """Grant a policy a reserved offering. Flushed, not committed.

        Raises:
            PolicyModelAccessConflictError: another write granted it, or deleted the policy, at the same moment.

        """
        self.db.add(PolicyModelAccessGrant(rule_id=rule_id, policy_id=policy_id))
        await self._flush()

    async def delete_rule(self, rule: PolicyModelAccessRule) -> None:
        """Release an offering, its grants with it. Flushed, not committed.

        The grants go explicitly rather than by the foreign key's cascade, which
        SQLite enforces only when the connection asks it to.
        """
        await self.db.execute(delete(PolicyModelAccessGrant).where(PolicyModelAccessGrant.rule_id == rule.id))
        await self.db.delete(rule)
        await self.db.flush()

    async def _flush(self) -> None:
        try:
            await self.db.flush()
        except IntegrityError:
            raise PolicyModelAccessConflictError from None
