"""What a refusal by a key's own spending limit tells its holder."""

import asyncio
from decimal import Decimal

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

import gateway.models  # noqa: F401  (registers every table on the shared metadata)
from gateway.models.budgets import SCOPE_API_TOKEN, Budget, ScopedBudget
from gateway.services.budgets._refusals import BlockedAxis, KeyRefusalHint, key_limit_detail
from gateway.services.budgets._reservations import _scoped_refusal_detail
from gateway.services.budgets._scoped_enforcement import ApplicableBudget

LIMIT = Decimal("5")
URL = "https://otari.example/keys"


def test_a_spent_limit_for_a_cli_key_names_the_command_and_the_page() -> None:
    detail = key_limit_detail(
        BlockedAxis("budget"), limit=LIMIT, new_request=True, hint=KeyRefusalHint(cli_key=True, dashboard_url=URL)
    )

    assert detail == (
        f"This API key reached its $5.00 spending limit. Run `otari limit <usd>` to raise it, or raise it at {URL}."
    )


def test_a_spent_limit_for_another_key_points_at_the_dashboard() -> None:
    blocked = BlockedAxis("budget")

    assert key_limit_detail(blocked, limit=LIMIT, new_request=True, hint=None) == (
        "This API key reached its $5.00 spending limit. Raise or remove the limit in the dashboard."
    )
    assert key_limit_detail(blocked, limit=LIMIT, new_request=True, hint=KeyRefusalHint(dashboard_url=URL)) == (
        f"This API key reached its $5.00 spending limit. Raise or remove the limit at {URL}."
    )


def test_a_hold_that_does_not_fit_names_what_is_left_and_the_limit() -> None:
    blocked = BlockedAxis("budget", remaining=Decimal("0.25"), held=Decimal("0.4"))

    assert key_limit_detail(blocked, limit=LIMIT, new_request=True, hint=None) == (
        "This API key has $0.25 of its $5.00 spending limit left, less than this request's estimated cost of $0.40. "
        "Raise or remove the limit in the dashboard."
    )
    assert key_limit_detail(blocked, limit=LIMIT, new_request=False, hint=None) == (
        "This API key has $0.25 of its $5.00 spending limit left, less than the $0.40 this request's estimated "
        "cost grew by. Raise or remove the limit in the dashboard."
    )


def test_a_refusal_on_another_axis_or_without_a_limit_keeps_the_generic_wording() -> None:
    assert key_limit_detail(BlockedAxis("token"), limit=LIMIT, new_request=True, hint=None) is None
    assert key_limit_detail(BlockedAxis("budget"), limit=None, new_request=True, hint=None) is None


def test_a_shared_limit_sends_a_cli_key_to_an_admin_and_not_to_otari_limit() -> None:
    detail = key_limit_detail(
        BlockedAxis("budget"),
        limit=LIMIT,
        new_request=True,
        hint=KeyRefusalHint(cli_key=True, dashboard_url=URL),
        shared=True,
    )

    assert detail == (
        f"This API key reached its $5.00 spending limit. This limit is shared with other keys or members, "
        f"so an admin manages it at {URL}."
    )
    assert detail is not None
    assert "otari limit" not in detail


def _refusal_for_a_cli_key(*, others_on_the_budget: int) -> str:
    """The detail a CLI key's refusal gets, read from a real database holding its budget."""

    async def scenario(session: AsyncSession) -> str:
        session.add(Budget(budget_id="cap", max_budget=LIMIT))
        mine = ScopedBudget(scope_type=SCOPE_API_TOKEN, scope_id="key-1", budget_id="cap")
        session.add(mine)
        for index in range(others_on_the_budget):
            session.add(ScopedBudget(scope_type=SCOPE_API_TOKEN, scope_id=f"other-{index}", budget_id="cap"))
        await session.commit()
        refused = ApplicableBudget(budget_id=mine.id, scope_type=SCOPE_API_TOKEN, provider_key_id=None)
        return await _scoped_refusal_detail(
            session,
            refused,
            BlockedAxis("budget"),
            new_request=True,
            reserved_output_tokens=None,
            hint=KeyRefusalHint(cli_key=True, dashboard_url=URL),
        )

    async def main() -> str:
        engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(SQLModel.metadata.create_all)
            async with async_sessionmaker(engine, expire_on_commit=False)() as session:
                return await scenario(session)
        finally:
            await engine.dispose()

    return asyncio.run(main())


def test_a_key_that_shares_its_budget_is_not_told_to_run_otari_limit() -> None:
    detail = _refusal_for_a_cli_key(others_on_the_budget=1)

    assert "otari limit" not in detail
    assert "an admin manages it" in detail


def test_a_key_with_a_budget_of_its_own_is_still_told_to_run_otari_limit() -> None:
    assert "Run `otari limit <usd>`" in _refusal_for_a_cli_key(others_on_the_budget=0)


def test_a_new_request_priced_at_its_output_allowance_also_names_a_lower_one() -> None:
    blocked = BlockedAxis("budget", remaining=Decimal("0.25"), held=Decimal("0.4"))
    detail = key_limit_detail(blocked, limit=LIMIT, new_request=True, hint=None, reserved_output_tokens=8000)
    assert detail == (
        "This API key has $0.25 of its $5.00 spending limit left, less than this request's estimated cost of $0.40. "
        "The estimate assumes 8000 output tokens; a lower output token limit on the request may let it fit. "
        "Raise or remove the limit in the dashboard."
    )
    exhausted = key_limit_detail(
        BlockedAxis("budget"), limit=LIMIT, new_request=True, hint=None, reserved_output_tokens=8000
    )
    assert exhausted == "This API key reached its $5.00 spending limit. Raise or remove the limit in the dashboard."
