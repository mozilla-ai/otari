"""Every method joins the caller's unit of work and commits nothing; gates raise
:class:`InsufficientFundsError` and expose no amounts.
"""

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from types import MappingProxyType
from typing import Protocol

from gateway.core.error_codes import INSUFFICIENT_FUNDS, error_headers

FUNDS_CHECK_UNAVAILABLE_DETAIL = "This organization's funds could not be checked. Retry later."


def actor_user_id_for(user_id: str | None) -> uuid.UUID | None:
    """The billed user as the dashboard identity it names, where it names one.

    A key a member minted for themselves carries their identity's uuid as its
    user id; any other user id is free-form and attributes to no one.
    """
    if user_id is None:
        return None
    try:
        return uuid.UUID(user_id)
    except ValueError:
        return None


@dataclass(frozen=True)
class BilledModel:
    """``open_weights`` is ``False`` only for a closed model (Claude, GPT, Gemini, Grok and their
    providers).
    """

    provider: str
    """The any-llm implementation serving the call, by its wire name."""
    model: str
    """The model as that provider names it."""
    open_weights: bool


@dataclass(frozen=True)
class ToolUse:
    calls: int
    amount: Decimal
    """USD, already included in the charge's ``amount``."""


NO_TOOLS: Mapping[str, ToolUse] = MappingProxyType({})
"""The ``tools`` of a charge that pays for no gateway-run tool call."""


@dataclass(frozen=True)
class FileAllowance:
    """What one member may keep in Files, counted over their own files in their organization's workspaces."""

    max_bytes: int
    """Bytes of the member's files, all together."""
    max_file_bytes: int
    """Bytes of any one file."""
    max_files: int | None = None
    """How many files, or ``None`` for no count."""


@dataclass(frozen=True)
class InvocationFacts:
    """Read from content types, MIME types and field names, never from prompt text."""

    operation: str = "unknown"
    """The endpoint the request arrived on, as the usage log labels it."""
    input_kinds: frozenset[str] = frozenset()
    """What the request sends: ``text``, ``image``, ``audio``, ``video``, ``file`` or ``unknown``."""
    output_modalities: frozenset[str] = frozenset()
    """What the request asks to receive back."""
    complete: bool = False
    """Whether the gateway could see everything the request sends."""
    choices: int = 1
    """How many completions the request asks for."""
    declares_tools: bool = False
    """Whether the request declares a tool, server, or tool header the gateway or the provider would run."""
    continues_tool_call: bool = False
    """Whether the newest input is the result of a tool call the model made: the request carries on a turn."""


UNKNOWN_INVOCATION = InvocationFacts()
"""The facts of a request nothing classified, which a port reads as one it should not sponsor."""


@dataclass(frozen=True)
class SponsorshipRequest:
    organization_id: uuid.UUID
    actor_user_id: uuid.UUID | None
    api_key_id: str | None
    requested_model: str
    prompt_chars: int
    """The size of the prompt, counted the way the request's budget estimate counts it."""
    invocation: InvocationFacts


@dataclass(frozen=True)
class Sponsorship:
    model: str
    """The selector served in place of the one the caller named. It is one the deployment pays for."""
    max_output_tokens: int
    """The most the response may write, which replaces whatever the caller asked for.

    A Messages request's ``thinking`` is dropped with it, since its budget must stay under the cap.
    """
    max_prompt_chars: int
    """The most input the terms cover."""
    claim: str
    """An opaque handle the port is handed back at :meth:`BillingPort.claim_sponsorship`."""


class InsufficientFundsError(Exception):
    """``available`` is in USD and zero when the organization has no funding record."""

    def __init__(
        self,
        available: Decimal,
        message: str | None = None,
        *,
        action_url: str | None = None,
        reason: str | None = None,
    ) -> None:
        """``reason`` is the adapter's own word for the cause, recorded with the refusal and sent as
        ``Otari-Error-Reason``; ``None`` when the adapter names none.
        """
        message = message or f"Insufficient funds (${available:.2f}) to serve this request."
        self.public_message = message if action_url is None else f"{message} Add funds at {action_url}."
        super().__init__(self.public_message)
        self.action_url = action_url
        self.reason = reason

    def refusal_headers(self) -> dict[str, str]:
        return error_headers(INSUFFICIENT_FUNDS, billing_url=self.action_url, reason=self.reason)

    def with_note(self, note: str) -> "InsufficientFundsError":
        # Rebuilt without ``__init__``: a copy would call it with the message in place of ``available``.
        noted = type(self).__new__(type(self))
        noted.__dict__.update(self.__dict__)
        noted.public_message = f"{note} {self.public_message}"
        Exception.__init__(noted, noted.public_message)
        return noted


class BillingPort(Protocol):
    """``Decimal`` throughout, as the rest of the money path (see ``src/gateway/AGENTS.md``, "Cost
    math").
    """

    async def apply_due_credit(self, *, organization_id: uuid.UUID) -> None:
        """Idempotent: credit already granted for the current period is not granted twice."""
        ...

    async def require_funds_on_deposit(
        self,
        *,
        organization_id: uuid.UUID,
        billed: BilledModel | None,
        tools: frozenset[str],
        actor_user_id: uuid.UUID | None,
        api_key_id: str | None = None,
    ) -> None:
        """Counts what the organization has paid in and ignores holds. It claims nothing: two
        callers can pass this gate on the same funds, and :meth:`hold` settles between them.
        """
        ...

    async def has_funds_on_deposit(
        self,
        *,
        organization_id: uuid.UUID,
        billed: BilledModel | None,
        tools: frozenset[str],
        actor_user_id: uuid.UUID | None,
    ) -> bool:
        """For callers that advertise rather than serve (``GET /tools``): grants no credit and
        starts nothing.
        """
        return True

    async def concurrency_limit(
        self, *, organization_id: uuid.UUID, billed: BilledModel, actor_user_id: uuid.UUID | None
    ) -> int | None:
        """Asked once a call passes :meth:`require_funds_on_deposit`; every limited call counts
        under one limit per organization and waits briefly for a slot before refusal.
        """
        ...

    async def file_allowance(self, *, organization_id: uuid.UUID, actor_user_id: uuid.UUID) -> FileAllowance | None:
        """What ``actor_user_id`` may keep in Files, or ``None`` to leave them on the deployment's workspace limits.

        For funds that buy storage for one member, such as a plan: the member's
        uploads are then held to this allowance instead of their workspace's. An
        adapter that does not override it leaves every member on those limits.
        """
        return None

    async def hold_for_call(
        self,
        *,
        organization_id: uuid.UUID,
        amount: Decimal,
        billed: BilledModel,
        actor_user_id: uuid.UUID | None,
        api_key_id: str | None,
        lasts: timedelta,
        hold_id: str,
    ) -> Decimal:
        """Returns the amount held under ``hold_id`` (zero if none); a hold unreleased within
        ``lasts`` is released by the adapter.
        """
        return Decimal("0")

    async def hold(self, *, organization_id: uuid.UUID, amount: Decimal, hold_id: str) -> None:
        """Decided and claimed as one step, so overlapping requests cannot both be served on the
        same funds.
        """
        ...

    async def release_hold(self, *, organization_id: uuid.UUID, amount: Decimal, hold_id: str) -> None:
        """Idempotent: releasing a hold already released, lapsed or never committed lands nothing;
        the release is on the caller's session, so a rolled-back one never landed.
        """
        ...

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
        sponsored: bool = False,
    ) -> None:
        """Records the charge even when the organization cannot cover it, since the deployment
        already paid upstream.
        """
        ...

    async def offers_sponsorship(self) -> bool:
        """Asked before the gateway reads a request's body, so a port that offers nothing (every
        port by default) costs a request nothing.
        """
        return False

    async def sponsor_request(self, request: SponsorshipRequest) -> Sponsorship | None:
        """Claims nothing: concurrent requests may be offered the same terms and
        :meth:`claim_sponsorship` decides.
        """
        return None

    async def explain_declined_sponsorship(self, *, organization_id: uuid.UUID, rule: str, reason: str) -> str | None:
        """Asked only when a request is refused for funds; the sentence is shown to the caller so it
        carries nothing they could not see.
        """
        return None

    async def claim_sponsorship(
        self, *, organization_id: uuid.UUID, claim: str, request_id: str | None, worst_case: Decimal
    ) -> None:
        """``worst_case`` is the most the request can cost at the dearest candidate, so a port
        holding a ceiling can refuse a claim that would exceed it without consuming it.
        """
        raise InsufficientFundsError(Decimal("0"))

    async def release_sponsorship(self, *, organization_id: uuid.UUID, claim: str, request_id: str | None) -> None:
        """Only the request that consumed a claim can release it, so a retry or replay releases
        nothing of another's.
        """
        return None
