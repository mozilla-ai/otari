"""The pure rules that turn a user's branch costs and a hand-set limit into a branch budget."""

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from gateway.repositories.usage_and_telemetry import ReceiptRow
from gateway.services.usage_and_telemetry._service import _history_budget, _task_budget


def _costs(*values: str) -> list[Decimal]:
    return [Decimal(value) for value in values]


def _row(branch: str, cost: str, repo: str = "otari") -> ReceiptRow:
    now = datetime(2026, 6, 1, tzinfo=UTC)
    return ReceiptRow(
        repo=repo,
        branch=branch,
        cost=Decimal(cost),
        tokens=1,
        requests=1,
        sessions=1,
        first_activity=now,
        last_activity=now,
    )


@pytest.mark.parametrize(
    ("costs", "expected"),
    [
        # The 75th percentile is the ceil(0.75 * n)th smallest cost.
        (["1", "2", "3", "4", "5"], "4"),
        (["5", "1", "4", "2", "3"], "4"),
        (["1", "2", "3", "4", "5", "6"], "5"),
        (["1", "2", "3", "4", "5", "6", "7", "8"], "6"),
        (["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"], "8"),
        (["3"] * 5, "3"),
    ],
)
def test_the_history_budget_is_the_third_quartile_of_what_branches_cost(costs: list[str], expected: str) -> None:
    assert _history_budget(_costs(*costs)) == (Decimal(expected), len(costs))


def test_the_history_budget_is_rounded_up_to_the_cent() -> None:
    assert _history_budget(_costs("1", "2", "3", "4.001", "5")) == (Decimal("4.01"), 5)
    assert _history_budget(_costs("1", "2", "3", "4.0000001", "5")) == (Decimal("4.01"), 5)
    assert _history_budget(_costs("1", "2", "3", "4.01", "5")) == (Decimal("4.01"), 5)


def test_a_cost_of_nothing_is_no_history() -> None:
    assert _history_budget(_costs("0", "0", "1", "2", "3", "4")) == (None, 4)
    assert _history_budget(_costs("0", "1", "2", "3", "4", "5")) == (Decimal("4"), 5)


@pytest.mark.parametrize("count", [0, 1, 4])
def test_fewer_than_five_paid_branches_suggest_nothing(count: int) -> None:
    assert _history_budget(_costs(*["9"] * count)) == (None, count)


def test_the_history_budget_reads_any_iterable_once() -> None:
    assert _history_budget(iter(_costs("1", "2", "3", "4", "5"))) == (Decimal("4"), 5)


def test_a_limit_set_by_hand_wins_over_history() -> None:
    rows = [_row("b", "2.5")] + [_row(f"o{n}", str(n)) for n in range(1, 6)]

    budget = _task_budget(rows, "b", Decimal("100"))

    assert (budget.limit_usd, budget.source, budget.suggested_usd, budget.history_tasks) == (100.0, "set", 4.0, 5)
    assert budget.spent_usd == 2.5


def test_without_a_limit_history_decides() -> None:
    rows = [_row("b", "2.5")] + [_row(f"o{n}", str(n)) for n in range(1, 6)]

    budget = _task_budget(rows, "b", None)

    assert (budget.limit_usd, budget.source, budget.suggested_usd) == (4.0, "history", 4.0)


def test_the_branch_itself_is_never_part_of_its_history() -> None:
    rows = [_row("b", "1000")] + [_row(f"o{n}", str(n)) for n in range(1, 5)]

    budget = _task_budget(rows, "b", None)

    assert (budget.limit_usd, budget.source, budget.suggested_usd, budget.history_tasks) == (None, None, None, 4)
    assert budget.spent_usd == 1000.0


def test_a_branch_with_no_row_has_spent_nothing() -> None:
    budget = _task_budget([_row("o", "3")], "new", None)

    assert (budget.spent_usd, budget.limit_usd, budget.source, budget.history_tasks) == (0.0, None, None, 1)


def test_no_rows_and_no_limit_is_no_budget() -> None:
    budget = _task_budget([], "b", None)

    assert budget.model_dump() == {
        "spent_usd": 0.0,
        "limit_usd": None,
        "source": None,
        "suggested_usd": None,
        "history_tasks": 0,
    }


def test_a_limit_alone_is_a_budget_with_no_history() -> None:
    budget = _task_budget([], "b", Decimal("0.5"))

    assert (budget.limit_usd, budget.source, budget.suggested_usd) == (0.5, "set", None)
