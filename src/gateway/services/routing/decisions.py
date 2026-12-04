"""Smart routing: asking a decision model which candidate should serve a task.

A policy entry ``{router: decisions, model: <decision model>, criteria: <words>}``
names this backend. The policy says how the routing must be, in the operator's own
words, and the decision model reads that plus the request's task and picks one of
the policy's candidates. The pick leads the plan; the rest of the pool follows in
declared order, so a failure still falls over the way any policy's does.

The question is the one the decisions endpoint takes: a ``choice`` question whose
``criteria`` are the candidate selectors and whose ``instructions`` are the
operator's rule. This module builds it and reads the answer; the call in between
is the decisions client's, the same one ``/api/v1/decisions`` uses.

**The answer is remembered per session.** Asking on every request would put a
decision-model round trip in front of every completion, and a conversation does
not change its task between turns. A decision is kept for
``smart_routing.session_ttl_seconds`` under the caller's conversation id, or, for
a client that sends none, under a digest of the task itself, so a fresh task is
still decided and a follow-up is not. Nothing about the task is kept: the digest
is what the memory holds.

The switch on the Subagent router page is not this backend's. A policy names the
decision model it asks, so several policies can ask different ones; that switch
decides which one answers a subagent's question.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import ValidationError

from gateway.log_config import logger
from gateway.schemas.inference import ChoiceQuestion, DecisionRequest, DecisionResponse
from gateway.services.inference import (
    DecisionProvider,
    DecisionProviderError,
    decision_body,
    decision_provider_for,
    request_decision,
)
from gateway.services.routing._agent_recommenders import StoredRecommender, stored_decision_model
from gateway.services.routing.backends import RoutingContext, RoutingDecision
from gateway.types.decision_charge import DecisionCharge

__all__ = [
    "CHOICE_QUESTION",
    "DECISION_DEADLINE_SECONDS",
    "MAX_TASK_CHARS",
    "DecisionRouterBackend",
    "clear_smart_routing_memory",
    "read_choice",
]

CHOICE_QUESTION = "model"
"""The one question's key, in the decision request and in its answer."""

MAX_TASK_CHARS = 8000
"""How much of the request's task reaches the decision model.

A task statement puts what matters first, and the answer is needed before the
caller's own request can be dispatched, so the tail is what goes.
"""

DECISION_DEADLINE_SECONDS = 4.0
"""How long the decision model has to answer.

Under the router's own five-second cap, so a slow decision model declines (and the
policy serves its default target) rather than being cut off by the outer timeout.
"""

_PICK_INSTRUCTION = (
    "Choose the one option that best serves the task above under the routing rule. Answer with the option's name alone."
)

# What one decision model's failure was last reported as, so a broken one is said
# once per policy rather than once per request. Bounded by the policies that name
# one, not by traffic.
_warned: set[tuple[uuid.UUID | None, str, str]] = set()


def clear_smart_routing_memory() -> None:
    """Forget every remembered decision and every warning (test isolation, and reset_config)."""
    _memory.clear()
    _warned.clear()


def clear_warnings() -> None:
    """Forget which failures were reported (test isolation, so a warning is observable again)."""
    _warned.clear()


def _warn_once(workspace_id: uuid.UUID | None, policy_name: str, reason: str, *args: object) -> None:
    key = (workspace_id, policy_name, reason)
    if key in _warned:
        return
    _warned.add(key)
    logger.warning(*args)


@dataclass(frozen=True)
class _Choice:
    """What the decision model chose for one session, and what it said about it."""

    selector: str
    confidence: float
    rationale: str


class _SessionMemory:
    """What each session was decided to, in this worker's memory.

    Bounded and expiring, for the reason ``_automatic.py``'s tables are: a policy
    with a decision model must not be able to grow a process without bound. A
    decision holds no task text, only the selector that was chosen and the words
    that explain it.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic, limit: int = 10_000) -> None:
        self._clock = clock
        self._limit = limit
        self._entries: OrderedDict[str, tuple[float, _Choice]] = OrderedDict()

    def get(self, key: str, now: float | None = None) -> _Choice | None:
        at = self._clock() if now is None else now
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at, choice = entry
        if at >= expires_at:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return choice

    def put(self, key: str, choice: _Choice, ttl: float, now: float | None = None) -> None:
        at = self._clock() if now is None else now
        self._entries.pop(key, None)
        self._entries[key] = (at + ttl, choice)
        while len(self._entries) > self._limit:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


_memory = _SessionMemory()


def build_decision_request(
    *, decision_model: str, criteria: str, candidates: list[str], task: str | None
) -> DecisionRequest:
    """The one choice question a smart-routing decision asks.

    The options are the policy's candidates, each named as the policy wrote it, so
    the answer is already a selector the compiler can resolve. The task is the
    state: what the decision model reads to tell a mechanical edit from a
    security-sensitive one.
    """
    state = (task or "").strip()
    if len(state) > MAX_TASK_CHARS:
        state = state[:MAX_TASK_CHARS]
    if not state:
        state = "The request carries no task text. Choose under the routing rule alone."
    question = ChoiceQuestion(
        type="choice",
        instructions=f"{criteria.strip()}\n\n{_PICK_INSTRUCTION}",
        criteria=dict.fromkeys(candidates),
    )
    return DecisionRequest(model=decision_model, state=state, questions={CHOICE_QUESTION: question})


def read_choice(answer: DecisionResponse, candidates: list[str]) -> _Choice | None:
    """The candidate the decision model chose, or ``None`` when it named none of them.

    A choice outside the pool is refused rather than mapped onto something: the
    model answered a question that was not asked, and serving the first candidate
    on that would make a broken decision look like a routing decision.
    """
    answered = answer.answers.get(CHOICE_QUESTION)
    if answered is None or answered.choice is None:
        return None
    chosen = answered.choice.strip()
    if chosen not in candidates:
        return None
    share = None
    if answered.probabilities:
        share = answered.probabilities.get(chosen)
    confidence = share if share is not None else (answered.confidence or 0.0)
    if share is not None:
        rationale = f"{chosen} chosen by the decision model with {share:.0%}"
    else:
        rationale = f"{chosen} chosen by the decision model"
    return _Choice(selector=chosen, confidence=float(confidence), rationale=rationale)


def _charge_of(answer: DecisionResponse, ctx: RoutingContext) -> DecisionCharge | None:
    """What this answer costs, at the rates stored with the decision model that gave it.

    ``None`` when nothing is known to charge: the model is not stored (a declined
    decision) or the answer reported no tokens, which would price to zero. The
    tokens are the provider's own count, as a recommendation is charged.
    """
    stored = stored_decision_model(ctx.decision_model or "") if ctx.decision_model else None
    if stored is None:
        return None
    usage = answer.usage
    input_tokens = usage.input_tokens if usage is not None else 0
    output_tokens = usage.output_tokens if usage is not None else 0
    if input_tokens < 0 or output_tokens < 0:
        return None
    cost = stored.price.charge(input_tokens=input_tokens, output_tokens=output_tokens)
    if cost <= 0:
        return None
    return DecisionCharge(
        provider=stored.provider,
        model=stored.model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost=cost,
    )


class DecisionRouterBackend:
    """``RouterBackend`` that asks a decision model, once per session.

    It declines rather than raises on every failure, because a router is an
    optimization: a decision model that is down, slow or unreadable leaves the
    policy serving its default target, and the routing plan says so.
    """

    async def rank(self, ctx: RoutingContext) -> RoutingDecision:
        stored = stored_decision_model(ctx.decision_model or "") if ctx.decision_model else None
        if stored is None:
            reason = "the policy's decision model is not configured on this deployment"
            _warn_once(
                ctx.workspace_id,
                ctx.policy_name,
                "missing",
                "Routing policy '%s' asks decision model '%s', which is not stored on this deployment, so the "
                "policy serves '%s'. Add it on the Subagent router page, or point the policy at one that exists. "
                "Logged once per policy and workspace per process.",
                ctx.policy_name,
                ctx.decision_model,
                ctx.default_model,
            )
            return RoutingDecision.decline(reason)
        if not ctx.criteria:
            return RoutingDecision.decline("the policy's routing criteria is empty")
        pool = list(ctx.candidate_pool)
        if not pool:
            return RoutingDecision.decline("no candidate in the pool is usable by this caller")

        # Before the pool-size check: a decision already made stands even if the
        # caller's allow-list has since narrowed the pool to that one candidate.
        key = self._memory_key(ctx, stored)
        remembered = _memory.get(key) if key is not None else None
        if remembered is not None and remembered.selector in pool:
            # The pool can change under a remembered decision (the policy is
            # edited), so the chosen candidate leads and the pool as it stands
            # follows. A candidate that is gone is never re-injected.
            return RoutingDecision(
                ordered_models=self._ordered(remembered.selector, pool),
                confidence=remembered.confidence,
                rationale=f"{remembered.rationale} (kept for this session)",
                log_decision=False,
            )

        if len(pool) < 2:
            # A choice question needs two options, and a decision between one is not
            # a decision. The policy's own schema refuses a one-candidate pool, so
            # this is the caller's allow-list having narrowed it to one.
            return RoutingDecision.decline("only one candidate is usable by this caller, so there is nothing to decide")

        request = build_decision_request(
            decision_model=stored.selector,
            criteria=ctx.criteria,
            candidates=pool,
            task=ctx.task,
        )
        provider = decision_provider_for(
            stored.provider,
            stored.provider,
            api_key=stored.api_key,
            api_base=stored.api_base,
            timeout_s=DECISION_DEADLINE_SECONDS,
        )
        choice, charge = await self._ask(provider, decision_body(request, stored.model), pool, ctx)
        if choice is None:
            return RoutingDecision.decline("the decision model named none of the policy's candidates")
        if key is not None:
            _memory.put(key, choice, ctx.session_ttl_seconds)
        return RoutingDecision(
            ordered_models=self._ordered(choice.selector, pool),
            confidence=choice.confidence,
            rationale=choice.rationale,
            charge=charge,
        )

    @staticmethod
    def _ordered(chosen: str, pool: list[str]) -> list[str]:
        """The chosen candidate first, then the rest of the pool as declared."""
        return [chosen, *(selector for selector in pool if selector != chosen)]

    @staticmethod
    def _memory_key(ctx: RoutingContext, stored: StoredRecommender) -> str | None:
        """What one decision is remembered under, or ``None`` when there is nothing to key on.

        The conversation id when the caller sends one, so a session is decided once
        however many turns it takes. Otherwise a digest of the task itself: a client
        with no conversation id still gets one decision per task rather than one per
        request, and a new task is decided afresh. The task is not stored, only its
        digest.
        """
        session = (ctx.session_id or "").strip()
        if not session:
            task = (ctx.task or "").strip()
            if not task:
                return None
            session = "task:" + hashlib.sha256(task[:MAX_TASK_CHARS].encode()).hexdigest()
        # The pool is deliberately not part of the key: a decision outlives an edit
        # to the policy's candidates, and ``rank`` re-orders the pool as it stands.
        parts = (
            str(ctx.workspace_id or ""),
            ctx.user_id,
            ctx.policy_name,
            stored.selector,
            ctx.criteria or "",
            session,
        )
        return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()

    async def _ask(
        self, provider: DecisionProvider, body: dict[str, object], pool: list[str], ctx: RoutingContext
    ) -> tuple[_Choice | None, DecisionCharge | None]:
        """Put the question within the deadline; every failure is a decline, said once.

        The second value is what the answer cost, priced at the decision model's
        own rates as a subagent recommendation is. A call that failed is charged
        nothing: the upstream may still bill the deployment for it, but the caller
        is not billed for an answer they did not get, which is the rule a
        recommendation follows too.
        """
        try:
            # httpx's timeout bounds each phase of the call, not the call.
            async with asyncio.timeout(DECISION_DEADLINE_SECONDS):
                raw = await request_decision(provider, body)
            answer = DecisionResponse.model_validate(raw)
        except TimeoutError:
            self._report(ctx, "timeout", "did not answer within %ss", DECISION_DEADLINE_SECONDS)
            return None, None
        except DecisionProviderError as exc:
            # The error's own text names the vendor and may quote the answer, so
            # only the status is kept, as the recommender adapter does.
            self._report(ctx, "provider", "failed (%s)", exc.status_code or "no response")
            return None, None
        except ValidationError as exc:
            self._report(ctx, "unreadable", "answered something unreadable (%s invalid field(s))", exc.error_count())
            return None, None
        return read_choice(answer, pool), _charge_of(answer, ctx)

    @staticmethod
    def _report(ctx: RoutingContext, kind: str, detail: str, *args: object) -> None:
        _warn_once(
            ctx.workspace_id,
            ctx.policy_name,
            kind,
            "The decision model '%s' on routing policy '%s' " + detail + "; serving '%s'. Logged once per policy "
            "and workspace per process.",
            ctx.decision_model,
            ctx.policy_name,
            *args,
            ctx.default_model,
        )
