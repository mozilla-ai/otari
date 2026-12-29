from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from gateway.services.budgets._periods import seconds_until

_MICRO_DOLLAR = Decimal("0.000001")

_CLI_CLIENT_ID = "otari-cli"


@dataclass(frozen=True)
class BlockedAxis:
    name: str
    remaining: Decimal | None = None
    held: Decimal | None = None
    exceeds_cap: bool = False
    resets_at: datetime | None = None

    def retry_after(self, now: datetime) -> int | None:
        if self.resets_at is None or self.exceeds_cap:
            return None
        return seconds_until(self.resets_at, now)


def blocked_on(
    name: str,
    *,
    committed: Decimal,
    cap: Decimal,
    wanted: Decimal,
    new_request: bool,
) -> BlockedAxis | None:
    exceeds_cap = wanted > cap
    if committed + wanted > cap:
        if name == "budget" and committed < cap:
            return BlockedAxis(name, remaining=cap - committed, held=wanted, exceeds_cap=exceeds_cap)
        return BlockedAxis(name, exceeds_cap=exceeds_cap)
    if new_request and committed >= cap:
        return BlockedAxis(name, exceeds_cap=exceeds_cap)
    return None


def _usd(amount: Decimal, rounding: str) -> str:
    text = f"{amount.quantize(_MICRO_DOLLAR, rounding=rounding):f}"
    whole, _, fraction = text.partition(".")
    return f"${whole}.{fraction.rstrip('0').ljust(2, '0')}"


def user_subject(user_id: str, *, external_id: str | None = None) -> str:
    if external_id is not None:
        return f"End user '{external_id}'"
    return f"User '{user_id}'"


def end_user_fields(external_id: str | None) -> dict[str, str]:
    return {} if external_id is None else {"end_user": external_id}


@dataclass(frozen=True)
class KeyRefusalHint:
    cli_key: bool = False
    dashboard_url: str | None = None

    @classmethod
    def for_client(cls, oauth_client_id: object, dashboard_url: str | None) -> KeyRefusalHint:
        return cls(cli_key=oauth_client_id == _CLI_CLIENT_ID, dashboard_url=dashboard_url)


def key_limit_detail(
    blocked: BlockedAxis,
    *,
    limit: Decimal | None,
    new_request: bool,
    hint: KeyRefusalHint | None,
    shared: bool = False,
    reserved_output_tokens: int | None = None,
) -> str | None:
    if blocked.name != "budget" or limit is None:
        return None
    hint = hint or KeyRefusalHint()
    cap = _usd(limit, ROUND_FLOOR)
    if blocked.remaining is None or blocked.held is None:
        detail = f"This API key reached its {cap} spending limit."
    else:
        left = _usd(blocked.remaining, ROUND_FLOOR)
        estimate = _usd(blocked.held, ROUND_CEILING)
        cost = (
            f"the {estimate} this request's estimated cost grew by"
            if not new_request
            else (f"this request's estimated cost of {estimate}")
        )
        detail = f"This API key has {left} of its {cap} spending limit left, less than {cost}."
        if new_request and reserved_output_tokens is not None and reserved_output_tokens > 0:
            detail += (
                f" The estimate assumes {reserved_output_tokens} output tokens; a lower output token limit on the"
                " request may let it fit."
            )
    page = f" at {hint.dashboard_url}" if hint.dashboard_url else " in the dashboard"
    if hint.cli_key and shared:
        return f"{detail} This limit is shared with other keys or members, so an admin manages it{page}."
    if hint.cli_key:
        return f"{detail} Run `otari limit <usd>` to raise it, or raise it{page}."
    return f"{detail} Raise or remove the limit{page}."


def refusal_detail(
    subject: str,
    blocked: BlockedAxis,
    *,
    new_request: bool,
    reserved_output_tokens: int | None = None,
) -> str:
    """The estimate is rounded up and the remainder down, so the two never print as equal."""
    if blocked.remaining is None or blocked.held is None:
        return f"{subject} has exceeded {blocked.name} limit"
    estimate = _usd(blocked.held, ROUND_CEILING)
    remaining = _usd(blocked.remaining, ROUND_FLOOR)
    if not new_request:
        return (
            f"{subject} has {remaining} of budget remaining, "
            f"less than the {estimate} this request's estimated cost grew by"
        )
    detail = f"{subject} has {remaining} of budget remaining, less than this request's estimated cost of {estimate}"
    if reserved_output_tokens is not None and reserved_output_tokens > 0:
        detail += (
            f". The estimate assumes {reserved_output_tokens} output tokens; "
            "a lower output token limit on the request may let it fit"
        )
    return detail
