"""What a refusal by a key's own spending limit tells its holder."""

from decimal import Decimal

from gateway.services.budgets._refusals import BlockedAxis, KeyRefusalHint, key_limit_detail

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
