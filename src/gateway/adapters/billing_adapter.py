"""This Null Object adapter satisfies the billing port for a deployment that bills nobody.

Every method does nothing and neither gate refuses, so the request path runs with no funding model.
Budgets are a separate capability and still bound what a request may spend.
"""

import uuid
from collections.abc import Mapping
from decimal import Decimal

from sqlalchemy.ext.asyncio import AsyncSession

from gateway.ports.billing_port import UNKNOWN_INVOCATION, BilledModel, BillingPort, InvocationFacts, ModelUse, ToolUse


class NullBillingAdapter(BillingPort):
    """``BillingPort`` adapter for a deployment that does not bill.

    Holds no state, so the request's database session is unused.
    """

    def __init__(self, session: AsyncSession | None) -> None:
        # Accepted to match the container's per-request factory; unused, because
        # there is no funding record to read or write.
        del session

    async def apply_due_credit(self, *, organization_id: uuid.UUID) -> None:
        return None

    async def require_funds_on_deposit(
        self,
        *,
        organization_id: uuid.UUID,
        billed: BilledModel | None,
        tools: frozenset[str],
        actor_user_id: uuid.UUID | None,
        api_key_id: str | None = None,
    ) -> None:
        # Returns rather than raises: nothing is owed here, so no request is
        # ever refused for want of funds.
        return None

    async def has_funds_on_deposit(
        self,
        *,
        organization_id: uuid.UUID,
        billed: BilledModel | None,
        tools: frozenset[str],
        actor_user_id: uuid.UUID | None,
    ) -> bool:
        return True

    async def require_funds_for_invocation(
        self,
        *,
        organization_id: uuid.UUID,
        billed: BilledModel,
        invocation: InvocationFacts,
        actor_user_id: uuid.UUID | None,
        api_key_id: str | None = None,
    ) -> None:
        return None

    async def concurrency_limit(
        self, *, organization_id: uuid.UUID, billed: BilledModel, actor_user_id: uuid.UUID | None
    ) -> int | None:
        return None

    async def hold(self, *, organization_id: uuid.UUID, amount: Decimal, hold_id: str) -> None:
        return None

    async def release_hold(self, *, organization_id: uuid.UUID, amount: Decimal, hold_id: str) -> None:
        return None

    async def charge(
        self,
        *,
        organization_id: uuid.UUID,
        amount: Decimal,
        billed: BilledModel | None,
        tools: Mapping[str, ToolUse],
        description: str | None = None,
        actor_user_id: uuid.UUID | None = None,
        api_key_id: str | None = None,
        idempotency_key: str | None = None,
        invocation: InvocationFacts = UNKNOWN_INVOCATION,
        hold_ids: tuple[str, ...] = (),
        model_uses: tuple[ModelUse, ...] = (),
    ) -> None:
        return None
