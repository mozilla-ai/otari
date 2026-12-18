"""A ceiling stores its own window, so a budget period change leaves it stale until retimed; a
ceiling with no window never rolls and its spend accumulates.
"""

from datetime import UTC, datetime

from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.models.budgets import ScopedBudget
from gateway.repositories.users_repository import retime_budget_users
from gateway.services.budgets._periods import period_window

__all__ = ["cadence_of", "retime_ceilings_for_budget"]


def cadence_of(duration: int | None, alignment: str | None) -> tuple[int | None, str | None]:
    """Keyed on the cadence rather than on "an update happened": retiming on every write would
    restart a period for a rename or a limit change, discarding the spend a ceiling had already
    recorded.
    """
    return (duration, alignment)


async def retime_ceilings_for_budget(
    db: AsyncSession,
    *,
    budget_id: str,
    duration: int | None,
    alignment: str | None,
) -> None:
    """Not committed here, so a write refused afterwards takes the retiming back. Counters and
    reserved_spend are untouched, so a hold taken before releases against its original counter.
    """
    window = period_window(datetime.now(UTC), duration=duration, alignment=alignment)
    period_start, period_end = window if window is not None else (None, None)
    # Users before ceilings, the order settlement takes these rows in.
    await retime_budget_users(db, budget_id, budget_started_at=period_start, next_budget_reset_at=period_end)
    await db.execute(
        update(ScopedBudget)
        .where(ScopedBudget.budget_id == budget_id)
        .values(period_start=period_start, period_end=period_end)
        .execution_options(synchronize_session=False)
    )
