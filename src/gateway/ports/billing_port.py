"""Funding decisions for requests the deployment itself pays for.

The seam between the core and whichever build pays for a request that runs on
credentials the deployment owns. A request served from the caller's own
provider key never reaches this port: that caller is billed by their upstream
directly. Only deployment-paid traffic does, because only there does the
deployment owe the upstream bill and so has something to meter.

Billing is the overlay-only row of ``ARCHITECTURE.md``'s capability lines: the
core adapter is a Null Object, so a deployment can serve deployment-paid
traffic with no funding model at all, and nothing in the core needs to know
whether real billing exists anywhere.

Every method joins the caller's unit of work and commits nothing, so a hold,
the charge that consumes it, and whatever record the caller keeps of them
either all land or none do. That holds only where the caller's session is the
one the port was resolved against; see ``PortSessionDep`` in
``gateway.api.deps`` for which routes share it and which do not.

Each gate is a decision, not a reading: it either returns or raises
:class:`InsufficientFundsError`. Callers get no funding amounts to interpret,
so "this deployment does not bill" and "this organization is out of funds"
cannot be confused at a call site.
"""

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from types import MappingProxyType
from typing import Protocol

# What a caller is told when the billing port cannot say whether an organization's funds cover a request.
FUNDS_CHECK_UNAVAILABLE_DETAIL = "This organization's funds could not be checked. Retry later."


@dataclass(frozen=True)
class BilledModel:
    """The model a deployment-paid call is served on, so an adapter can fund models differently.

    ``open_weights`` is ``False`` only for a closed model (Claude, GPT, Gemini,
    Grok and their providers); any other model counts as open-weight.
    """

    provider: str
    """The any-llm implementation serving the call, by its wire name."""
    model: str
    """The model as that provider names it."""
    open_weights: bool


@dataclass(frozen=True)
class ToolUse:
    """The successful calls of one gateway-run tool that a charge pays for, and their part of its amount."""

    calls: int
    amount: Decimal
    """USD, already included in the charge's ``amount``."""


NO_TOOLS: Mapping[str, ToolUse] = MappingProxyType({})
"""The ``tools`` of a charge that pays for no gateway-run tool call."""


@dataclass(frozen=True)
class InvocationFacts:
    """What the gateway can tell about a request from the structure of its body, whatever its funding.

    Read from content types, MIME types and field names, never from prompt text.
    """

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
    """What a port is told about a request whose organization may not be able to pay for it."""

    organization_id: uuid.UUID
    actor_user_id: uuid.UUID | None
    api_key_id: str | None
    requested_model: str
    prompt_chars: int
    """The size of the prompt, counted the way the request's budget estimate counts it."""
    invocation: InvocationFacts


@dataclass(frozen=True)
class Sponsorship:
    """The terms a port serves a request on when its organization cannot pay for it."""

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
    """Raised when an organization's funds cannot cover a deployment-paid request.

    The port owns this error so a caller can refuse a request without naming
    the funding model that produced it. An adapter may raise a subclass
    carrying its own wording; ``available`` is the amount the decision was made
    against, in USD, and is zero when the organization has no funding record at
    all. ``public_message`` is what the caller is told, and so carries nothing
    an adapter would not show them. ``action_url`` is where the organization
    adds funds, when the adapter knows one; the refusal then names it.
    """

    def __init__(self, available: Decimal, message: str | None = None, *, action_url: str | None = None) -> None:
        message = message or f"Insufficient funds (${available:.2f}) to serve this request."
        self.public_message = message if action_url is None else f"{message} Add funds at {action_url}."
        super().__init__(self.public_message)
        self.action_url = action_url

    def with_note(self, note: str) -> "InsufficientFundsError":
        """This refusal with ``note`` in front of its message, keeping its type, amount and ``action_url``."""
        # Rebuilt without ``__init__``: a copy would call it with the message in place of ``available``.
        noted = type(self).__new__(type(self))
        noted.__dict__.update(self.__dict__)
        noted.public_message = f"{note} {self.public_message}"
        Exception.__init__(noted, noted.public_message)
        return noted


class BillingPort(Protocol):
    """What a build must answer to serve a request on deployment-paid credentials.

    Amounts are USD, and ``Decimal`` throughout for the reason the rest of the
    money path is (see ``src/gateway/AGENTS.md``, "Cost math").
    """

    async def apply_due_credit(self, *, organization_id: uuid.UUID) -> None:
        """Grant any credit the organization is owed by now.

        Idempotent: credit already granted for the current period is not
        granted twice, so a caller may invoke this as often as it likes.
        """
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
        """Refuse unless the organization has funds paid in that can pay for ``billed``.

        Counts what the organization has paid in and disregards holds, so it
        answers "may this organization be served at all", a question about the
        account rather than about what is currently in flight. It claims
        nothing: two callers can pass this gate on the same funds, and
        :meth:`hold` is what settles between them.

        ``billed`` is the model the call is served on, or ``None`` for a call
        that is not a model's, such as a gateway tool. ``tools`` names, by
        pricing key, the gateway-run tools a tool's call may run, so funds that
        pay for some tools and not others can be judged per tool; it is empty
        for a model's call. ``actor_user_id`` is the
        user :meth:`charge` will attribute the call to, so funds that pay for
        one member alone are judged for the member they would pay for.
        ``api_key_id`` is the key the call is made with, as :meth:`charge` takes
        it, so funds whose terms differ by key are judged for that key.

        Raises:
            InsufficientFundsError: If the organization has no funds paid in.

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
        """Whether :meth:`require_funds_on_deposit` would pass, counting credit owed, while changing nothing.

        Takes the same arguments and judges them the same way. For a caller that
        advertises rather than serves, such as ``GET /tools``: it grants no
        credit and starts nothing a refusal would, so asking as often as a client
        lists tools leaves the organization untouched. An adapter that does not
        override it reads every organization as funded, which only advertises a
        tool the request's own gate still refuses.
        """
        return True

    async def concurrency_limit(
        self, *, organization_id: uuid.UUID, billed: BilledModel, actor_user_id: uuid.UUID | None
    ) -> int | None:
        """How many of the organization's calls on ``billed`` may be in flight at once, or ``None`` for no limit.

        Asked once a call passes :meth:`require_funds_on_deposit`, for the same
        ``actor_user_id``. The caller counts every call the port limits under one
        limit per organization, whichever models they are on, and a call waits
        briefly for a slot before it is refused.
        """
        ...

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
        """Claim what a model's call admitted by :meth:`require_funds_on_deposit` is estimated to charge.

        Returns the amount held under ``hold_id``, a name the caller chose and
        no other hold shares, which the caller ends with :meth:`release_hold`
        once the call is charged or fails, and zero when nothing was held: funds
        that pay for the call without the organization's money (a plan, say)
        need no hold. Without one, every concurrent call passes the deposit gate
        on the same funds, so a call whose charge lands long after it is
        admitted (a video, a batch) could run up any amount before the first is
        charged. ``billed``, ``actor_user_id`` and ``api_key_id`` are as at
        :meth:`require_funds_on_deposit`.

        A hold its caller has not released within ``lasts`` is released by the
        adapter, which then lands nothing for a :meth:`release_hold` of it that
        arrives later. A caller that gives up on a call past ``lasts`` (the job
        settlement sweeps do, after a week) leaves its hold to this rule.

        An adapter that does not override it holds nothing.

        Raises:
            InsufficientFundsError: If the unheld funds cannot cover ``amount``.

        """
        return Decimal("0")

    async def hold(self, *, organization_id: uuid.UUID, amount: Decimal, hold_id: str) -> None:
        """Claim ``amount`` against the organization's unheld funds, under ``hold_id`` as at :meth:`hold_for_call`.

        Decided and claimed as one step, so overlapping requests cannot both be
        served on the same funds. Every hold is ended by :meth:`release_hold`,
        whether or not it is charged.

        Raises:
            InsufficientFundsError: If the unheld funds cannot cover ``amount``.

        """
        ...

    async def release_hold(self, *, organization_id: uuid.UUID, amount: Decimal, hold_id: str) -> None:
        """Return the hold named ``hold_id``, of ``amount``, to the organization's unheld funds.

        Idempotent: a release of a hold the adapter no longer holds (one already
        released, one it let lapse, or one whose commit never landed) lands
        nothing, so a caller that cannot tell whether its hold or an earlier
        release committed releases it again. An adapter writes the release on
        the caller's session, so a release rolled back with it never landed.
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
        """Charge ``amount`` for a request already served on ``billed``.

        Records the charge even when the organization cannot cover it: the
        deployment has already paid for that request upstream, so dropping the
        charge would give the compute away. What is charged is bounded by the
        hold taken beforehand, and the gates above refuse the next request.

        ``billed`` is the model the request was served on, or ``None`` for a
        charge that is not a model's, as at :meth:`require_funds_on_deposit`.
        ``tools`` holds the gateway-run tool calls the charge pays for, keyed by
        the tool's pricing name (``otari:web_search``), and is empty when there
        are none; ``amount`` less their amounts is the model's share. A tool
        loop settles its model call and its tool calls as one charge, so an
        adapter that funds tools apart from models reads the split from here.
        ``description``, ``actor_user_id`` and ``api_key_id`` attribute the
        charge, so an adapter that keeps a ledger can trace it back to the
        request that incurred it.

        A charge under an ``idempotency_key`` already charged lands nothing, so
        a caller that cannot tell whether its settlement committed settles it
        again under the same key. ``None`` charges every time.

        ``sponsored`` is passed, and only ever as ``True``, for a request served
        on terms this port offered at :meth:`sponsor_request`, so a port that
        never offers any is never called with it. Such a charge always carries
        an ``idempotency_key`` of its own. A port whose ``charge`` takes neither
        ``sponsored`` nor ``**kwargs`` is never put on terms: the gateway reads
        the signature before it asks for them, since a charge that fails once
        the response is served cannot be taken back.
        """
        ...

    async def offers_sponsorship(self) -> bool:
        """Whether this port may offer terms at :meth:`sponsor_request` at all.

        Asked before the gateway reads a request's body for what it sends, so a
        port that offers nothing, which is every port by default, costs a
        request nothing.
        """
        return False

    async def sponsor_request(self, request: SponsorshipRequest) -> Sponsorship | None:
        """Offer terms for a request its organization cannot otherwise pay for, or ``None``.

        Claims nothing: several concurrent requests may be offered the same
        terms, and :meth:`claim_sponsorship` decides which one is served. The
        gateway accepts the terms only for a request it can serve on them,
        so a port answers from the organization and the request's
        :class:`InvocationFacts`, never from its body. A port may read
        ``invocation.continues_tool_call`` to cover the follow-up to a tool call
        it served on terms. It asks only for a request whose own model the
        deployment would pay for: one its caller's own credential serves is
        never put on terms.

        A request that continues a tool call and is offered no terms carries the
        rule ``continuation_not_covered`` onward. It matters only if the request
        is then refused for funds, which a funded organization's is not: it
        proceeds as any request does, and the rule is never read.
        """
        return None

    async def explain_declined_sponsorship(self, *, organization_id: uuid.UUID, rule: str, reason: str) -> str | None:
        """What to tell a caller refused for funds whose request did not get :meth:`sponsor_request`'s terms.

        Asked only when such a request is refused for funds, never on the serving path.
        ``rule`` is the stable name of the rule that kept it off, and ``reason`` finishes
        the sentence "this request ...", as in "this request asks for a tool the gateway would run". Return a sentence
        for an organization that holds terms it did not get to use, and ``None`` for one
        that holds none, so a refusal does not mention terms it never had. The sentence is
        shown to the caller, so it carries nothing the port would not show them.

        The rule ``continuation_not_covered`` marks a request that continues a tool call
        and was offered no terms, so it reaches a port that offered none, and only once the
        request is refused for funds: say the organization's turn is over if it held
        terms, and ``None`` if it never did.
        """
        return None

    async def claim_sponsorship(
        self, *, organization_id: uuid.UUID, claim: str, request_id: str | None, worst_case: Decimal
    ) -> None:
        """Consume ``claim`` for ``request_id``, refusing unless it is still available.

        ``worst_case`` is the most the request can cost, at the dearest
        candidate it could be served on, so a port holding a ceiling can refuse a
        claim that would exceed it without consuming it.

        Raises:
            InsufficientFundsError: If the claim was consumed already, or its
                worst case exceeds what the port funds.

        """
        raise InsufficientFundsError(Decimal("0"))

    async def release_sponsorship(self, *, organization_id: uuid.UUID, claim: str, request_id: str | None) -> None:
        """Return ``claim`` when ``request_id`` produced nothing billable. Idempotent.

        Only the request that consumed a claim can release it, so a retry or a
        replay releases nothing of another's.
        """
        return None
