"""Unit tests for smart routing: the policy entry, the question, the answer, and the memory.

Four claims this feature makes are worth pinning down, because each is one a
plausible implementation would break:

* A decision is asked once per session, not once per request, and a session that
  sent no conversation id is still decided once per task rather than per call.
* A decision never re-injects a candidate the policy no longer lists, and a
  caller's allow-list is applied before the decision model ever sees the pool.
* Every failure (no stored decision model, a timeout, an unreadable answer, a
  choice outside the pool) declines to the policy's default target instead of
  failing the request, and says so once rather than once per request.
* The policy's ``criteria`` and the request's task are what reach the decision
  model, and nothing else about the request does.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Iterator
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import ValidationError

from gateway.core.config import GatewayConfig
from gateway.models.routing import AgentRecommender, PolicySpec
from gateway.schemas.inference import DecisionResponse
from gateway.services.routing import (
    RoutingContext,
    RoutingSignal,
    apply_agent_recommenders,
    decide_ordering,
    explain_router_ordering,
    reset_agent_recommenders,
)
from gateway.services.routing.backends import backend_is_decisions, get_router_backend, known_backends
from gateway.services.routing.decisions import (
    CHOICE_QUESTION,
    MAX_TASK_CHARS,
    DecisionRouterBackend,
    build_decision_request,
    clear_smart_routing_memory,
    read_choice,
)
from gateway.services.secret_box import encrypt_secret
from gateway.types.decision_charge import DecisionCharge

CANDIDATES = ["openai:gpt-5-nano", "anthropic:claude-sonnet-5"]

# One workspace for the whole module: a session is decided within a workspace, so a
# key that changed per call would never be a session.
WORKSPACE = uuid.uuid4()

CRITERIA = "Prefer the cheapest model that can finish the task well."


def _answer(choice: str | None, *, share: float | None = 0.8) -> dict[str, Any]:
    answer: dict[str, Any] = {"type": "choice"}
    if choice is not None:
        answer["choice"] = choice
    if share is not None:
        answer["probabilities"] = {choice or "x": share}
    return {
        "model": "jev-latest",
        "answers": {CHOICE_QUESTION: answer},
        "usage": {"input_tokens": 900, "output_tokens": 12},
    }


@pytest.fixture(autouse=True)
def clean_memory(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A fresh decision memory and no stored rows per test."""
    from gateway.services.secret_box import generate_secret_key

    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    clear_smart_routing_memory()
    reset_agent_recommenders()
    yield
    clear_smart_routing_memory()
    reset_agent_recommenders()


@pytest.fixture
def config() -> GatewayConfig:
    return GatewayConfig(
        master_key="test-master-key",
        model_discovery=False,
        providers={
            "openai": {"api_key": "sk-openai"},
            "anthropic": {"api_key": "sk-anthropic"},
        },
    )


def _row(
    *, enabled: bool = True, model: str = "jev-latest", input_price: str = "20", output_price: str = "0"
) -> AgentRecommender:
    return AgentRecommender(
        id=uuid.uuid4(),
        provider="openrouter",
        model=model,
        api_base=None,
        encrypted_api_key=encrypt_secret("sk-decision"),
        api_key_last4="sion",
        input_price_per_million=Decimal(input_price),
        output_price_per_million=Decimal(output_price),
        enabled=enabled,
    )


def _store(*, enabled: bool = True, model: str = "jev-latest") -> AgentRecommender:
    """Store one decision model as the only one this deployment has."""
    row = _row(enabled=enabled, model=model)
    apply_agent_recommenders([row])
    return row


def _spec(*, criteria: str = CRITERIA, model: str = "openrouter:jev-latest") -> PolicySpec:
    return PolicySpec.model_validate(
        {
            "select": [
                {"router": "decisions", "model": model, "criteria": criteria, "candidates": list(CANDIDATES)},
                {"default": CANDIDATES[0]},
            ]
        }
    )


def _context(**overrides: Any) -> RoutingContext:
    fields: dict[str, Any] = {
        "user_id": "user-1",
        "default_model": CANDIDATES[0],
        "candidate_pool": list(CANDIDATES),
        "workspace_id": WORKSPACE,
        "policy_name": "fast",
        "decision_model": "openrouter:jev-latest",
        "criteria": CRITERIA,
        "task": "Fix the typo in the README.",
        "session_id": "session-1",
    }
    fields.update(overrides)
    return RoutingContext(**fields)


def _mock_decision(answer: dict[str, Any] | None = None, *, side_effect: Exception | None = None) -> Any:
    mock = AsyncMock(
        return_value=answer if answer is not None else _answer(CANDIDATES[1]),
        side_effect=side_effect,
    )
    return patch("gateway.services.routing.decisions.request_decision", mock)


# -- the policy entry ------------------------------------------------------


def test_a_decisions_entry_needs_a_model_and_criteria() -> None:
    with pytest.raises(ValidationError, match="needs `model`"):
        PolicySpec.model_validate(
            {
                "select": [
                    {"router": "decisions", "criteria": "be cheap", "candidates": CANDIDATES},
                    {"default": CANDIDATES[0]},
                ]
            }
        )
    with pytest.raises(ValidationError, match="needs `criteria`"):
        PolicySpec.model_validate(
            {
                "select": [
                    {"router": "decisions", "model": "typesafe:jev", "criteria": "   ", "candidates": CANDIDATES},
                    {"default": CANDIDATES[0]},
                ]
            }
        )


def test_the_model_must_be_a_provider_and_model_pair() -> None:
    with pytest.raises(ValidationError, match="names no decision model"):
        PolicySpec.model_validate(
            {
                "select": [
                    {"router": "decisions", "model": "jev-latest", "criteria": "be cheap", "candidates": CANDIDATES},
                    {"default": CANDIDATES[0]},
                ]
            }
        )


def test_the_decision_fields_are_refused_on_another_backend() -> None:
    # They would read as configured smart routing and do nothing.
    with pytest.raises(ValidationError, match="only applies to a `router: decisions` entry"):
        PolicySpec.model_validate(
            {
                "select": [
                    {"router": "priority", "criteria": "be cheap", "candidates": CANDIDATES},
                    {"default": CANDIDATES[0]},
                ]
            }
        )


def test_a_decisions_policy_is_dynamic() -> None:
    # It has no single target, so it cannot be resolved where one is needed.
    assert _spec().is_dynamic is True


def test_the_decisions_backend_is_registered() -> None:
    assert "decisions" in known_backends()
    assert backend_is_decisions(" Decisions ") is True
    assert get_router_backend("decisions") is not None


# -- the question ----------------------------------------------------------


def test_the_question_carries_the_criteria_the_candidates_and_the_task() -> None:
    request = build_decision_request(
        decision_model="openrouter:jev-latest",
        criteria=CRITERIA,
        candidates=CANDIDATES,
        task="Refactor the auth module.",
    )

    assert request.model == "openrouter:jev-latest"
    assert request.state == "Refactor the auth module."
    question = request.questions[CHOICE_QUESTION]
    assert question.type == "choice"
    assert list(question.criteria or {}) == CANDIDATES
    assert CRITERIA in question.instructions
    # Nothing about the caller travels with the question.
    assert "user-1" not in request.state


def test_the_task_is_bounded_and_a_missing_one_is_said_rather_than_asked() -> None:
    long = build_decision_request(
        decision_model="openrouter:jev-latest",
        criteria=CRITERIA,
        candidates=CANDIDATES,
        task="x" * (MAX_TASK_CHARS + 500),
    )
    assert len(long.state) == MAX_TASK_CHARS

    empty = build_decision_request(
        decision_model="openrouter:jev-latest", criteria=CRITERIA, candidates=CANDIDATES, task=None
    )
    assert "no task text" in empty.state


# -- the answer ------------------------------------------------------------


def test_the_chosen_candidate_is_read_with_its_share() -> None:
    choice = read_choice(DecisionResponse.model_validate(_answer(CANDIDATES[1])), list(CANDIDATES))

    assert choice is not None
    assert choice.selector == CANDIDATES[1]
    assert choice.confidence == pytest.approx(0.8)
    assert "80%" in choice.rationale


def test_a_choice_outside_the_pool_is_not_read() -> None:
    # Mapping it onto something would make a broken decision look like a decision.
    assert read_choice(DecisionResponse.model_validate(_answer("openai:gpt-4")), list(CANDIDATES)) is None
    assert read_choice(DecisionResponse.model_validate(_answer(None)), list(CANDIDATES)) is None


# -- the backend -----------------------------------------------------------


@pytest.mark.asyncio
async def test_the_answer_is_charged_at_the_decision_models_own_rates() -> None:
    # 900 input tokens at $20/M and 12 output at $30/M: the same rates a subagent
    # recommendation of the same model is charged at.
    apply_agent_recommenders([_row(input_price="20", output_price="30")])

    with _mock_decision(_answer(CANDIDATES[1])):
        decision = await DecisionRouterBackend().rank(_context())

    assert decision.charge is not None
    assert decision.charge.model == "jev-latest"
    assert decision.charge.provider == "openrouter"
    assert decision.charge.input_tokens == 900
    assert decision.charge.output_tokens == 12
    assert decision.charge.cost == pytest.approx(Decimal("0.01836"))


@pytest.mark.asyncio
async def test_a_free_decision_model_charges_nothing() -> None:
    apply_agent_recommenders([_row(input_price="0", output_price="0")])

    with _mock_decision(_answer(CANDIDATES[1])):
        decision = await DecisionRouterBackend().rank(_context())

    assert decision.charge is None


@pytest.mark.asyncio
async def test_a_remembered_decision_is_not_charged_twice() -> None:
    apply_agent_recommenders([_row()])
    backend = DecisionRouterBackend()

    with _mock_decision(_answer(CANDIDATES[1])):
        first = await backend.rank(_context())
        second = await backend.rank(_context())

    assert first.charge is not None
    # The session already paid for this answer.
    assert second.charge is None


@pytest.mark.asyncio
async def test_a_failed_decision_charges_nothing() -> None:
    apply_agent_recommenders([_row()])

    with _mock_decision(side_effect=TimeoutError("slow")):
        decision = await DecisionRouterBackend().rank(_context())

    assert decision.charge is None


@pytest.mark.asyncio
async def test_the_choice_leads_and_the_rest_of_the_pool_follows() -> None:
    _store()

    with _mock_decision(_answer(CANDIDATES[1])):
        decision = await DecisionRouterBackend().rank(_context())

    assert decision.ordered_models == [CANDIDATES[1], CANDIDATES[0]]
    assert decision.confidence == pytest.approx(0.8)


@pytest.mark.asyncio
async def test_the_decision_model_is_asked_the_policy_criteria_and_the_task() -> None:
    _store()

    with _mock_decision(_answer(CANDIDATES[1])) as mock:
        await DecisionRouterBackend().rank(_context())

    provider, sent = mock.await_args.args
    assert provider.name == "openrouter"
    assert sent["model"] == "jev-latest"
    assert sent["state"] == "Fix the typo in the README."
    assert CRITERIA in sent["questions"][CHOICE_QUESTION]["instructions"]
    assert sent["questions"][CHOICE_QUESTION]["criteria"] == dict.fromkeys(CANDIDATES)


@pytest.mark.asyncio
async def test_a_session_is_decided_once() -> None:
    _store()
    backend = DecisionRouterBackend()

    with _mock_decision(_answer(CANDIDATES[1])) as mock:
        first = await backend.rank(_context())
        # A follow-up turn of the same conversation: a different task text, same session.
        second = await backend.rank(_context(task="Now add a test for it."))

    assert mock.await_count == 1
    assert second.ordered_models == first.ordered_models
    assert "kept for this session" in second.rationale
    # The remembered decision does not earn a second INFO line.
    assert second.log_decision is False


@pytest.mark.asyncio
async def test_a_client_with_no_conversation_id_is_decided_once_per_task() -> None:
    _store()
    backend = DecisionRouterBackend()

    with _mock_decision(_answer(CANDIDATES[1])) as mock:
        await backend.rank(_context(session_id=None))
        await backend.rank(_context(session_id=None))
        assert mock.await_count == 1
        # A different task is a different decision.
        await backend.rank(_context(session_id=None, task="Design the migration."))
        assert mock.await_count == 2


@pytest.mark.asyncio
async def test_a_remembered_decision_never_reinjects_a_candidate_the_policy_dropped() -> None:
    _store()
    backend = DecisionRouterBackend()

    with _mock_decision(_answer(CANDIDATES[1])):
        await backend.rank(_context())
        narrowed = await backend.rank(_context(candidate_pool=[CANDIDATES[1]]))

    assert narrowed.ordered_models == [CANDIDATES[1]]


@pytest.mark.asyncio
async def test_a_remembered_choice_that_left_the_pool_asks_again() -> None:
    _store()
    backend = DecisionRouterBackend()

    with _mock_decision(_answer(CANDIDATES[1])) as mock:
        await backend.rank(_context())
        await backend.rank(_context(candidate_pool=[CANDIDATES[0], "openai:gpt-5"]))

    assert mock.await_count == 2


@pytest.mark.asyncio
async def test_an_unstored_decision_model_declines() -> None:
    decision = await DecisionRouterBackend().rank(_context(decision_model="typesafe:jev-latest"))

    assert decision.ordered_models == []
    assert "not configured on this deployment" in decision.rationale


@pytest.mark.asyncio
async def test_a_timeout_declines_rather_than_failing_the_request() -> None:
    _store()

    with _mock_decision(side_effect=TimeoutError("slow")):
        decision = await DecisionRouterBackend().rank(_context())

    assert decision.ordered_models == []


@pytest.mark.asyncio
async def test_an_unreadable_answer_declines() -> None:
    _store()

    with _mock_decision({"model": "jev-latest"}):
        decision = await DecisionRouterBackend().rank(_context())

    assert decision.ordered_models == []
    assert "none of the policy's candidates" in decision.rationale


@pytest.mark.asyncio
async def test_an_empty_pool_asks_nothing() -> None:
    _store()

    with _mock_decision() as mock:
        decision = await DecisionRouterBackend().rank(_context(candidate_pool=[]))

    assert mock.await_count == 0
    assert decision.ordered_models == []


# -- through decide_ordering ----------------------------------------------


@pytest.mark.asyncio
async def test_decide_ordering_asks_the_stored_decision_model(config: GatewayConfig) -> None:
    _store()

    with _mock_decision(_answer(CANDIDATES[1])) as mock:
        ordering = await decide_ordering(
            config,
            _spec(),
            policy_name="fast",
            user_id="user-1",
            allowlist=None,
            signal=RoutingSignal(conversation_id="session-1", task="Refactor the auth module."),
            workspace_id=uuid.uuid4(),
        )

    assert ordering is not None
    assert ordering.selectors == [CANDIDATES[1], CANDIDATES[0]]
    provider, sent = mock.await_args.args
    assert sent["state"] == "Refactor the auth module."


@pytest.mark.asyncio
async def test_a_caller_opt_out_asks_nothing(config: GatewayConfig) -> None:
    _store()

    with _mock_decision() as mock:
        ordering = await decide_ordering(
            config,
            _spec(),
            policy_name="fast",
            user_id="user-1",
            allowlist=None,
            signal=RoutingSignal(conversation_id="session-1", task="x", opted_out=True),
            workspace_id=uuid.uuid4(),
        )

    assert mock.await_count == 0
    assert ordering is not None
    assert ordering.selectors == []


@pytest.mark.asyncio
async def test_the_allow_list_narrows_the_pool_to_one_and_that_candidate_serves(config: GatewayConfig) -> None:
    _store()

    with _mock_decision() as mock:
        ordering = await decide_ordering(
            config,
            _spec(),
            policy_name="fast",
            user_id="user-1",
            allowlist=["openai:*"],
            signal=RoutingSignal(conversation_id="session-1", task="x"),
            workspace_id=uuid.uuid4(),
        )

    # The pool is filtered before any backend sees it, so the decision model is
    # never offered a candidate the caller may not be served. The one candidate
    # left is served: falling through to the policy's default target would have
    # been refused by the same allow-list.
    assert mock.await_count == 0
    assert ordering is not None
    assert ordering.selectors == [CANDIDATES[0]]
    assert [item.selector for item in ordering.dropped] == [CANDIDATES[1]]
    assert "only candidate" in ordering.rationale
    assert ordering.charge is None


@pytest.mark.asyncio
async def test_the_allow_list_filters_the_pool_before_the_decision_model_sees_it(config: GatewayConfig) -> None:
    _store()
    apply_agent_recommenders([_row(), _row(model="second-decider")])
    spec = PolicySpec.model_validate(
        {
            "select": [
                {
                    "router": "decisions",
                    "model": "openrouter:jev-latest",
                    "criteria": CRITERIA,
                    "candidates": ["openai:gpt-5-nano", "openai:gpt-5"],
                },
                {"default": "openai:gpt-5-nano"},
            ]
        }
    )

    with _mock_decision(_answer("openai:gpt-5")) as mock:
        ordering = await decide_ordering(
            config,
            spec,
            policy_name="fast",
            user_id="user-1",
            allowlist=None,
            signal=RoutingSignal(conversation_id="session-1", task="x"),
            workspace_id=uuid.uuid4(),
        )

    _, sent = mock.await_args.args
    assert sent["questions"][CHOICE_QUESTION]["criteria"] == {"openai:gpt-5-nano": None, "openai:gpt-5": None}
    assert ordering is not None
    assert ordering.selectors == ["openai:gpt-5", "openai:gpt-5-nano"]


@pytest.mark.asyncio
async def test_a_surface_with_no_request_asks_nothing(config: GatewayConfig) -> None:
    _store()

    with _mock_decision() as mock:
        ordering = await decide_ordering(
            config, _spec(), policy_name="fast", user_id="user-1", allowlist=None, signal=None
        )

    assert mock.await_count == 0
    assert ordering is None


def test_explain_shows_the_declared_pool_and_says_where_the_order_comes_from(config: GatewayConfig) -> None:
    # A decision needs a task, which explain does not have, so it shows the pool
    # the compiler would walk and names the backend rather than claiming this
    # build lacks one.
    ordering, shares = explain_router_ordering(config, _spec())

    assert shares == []
    assert ordering is not None
    assert ordering.selectors == list(CANDIDATES)
    assert "decision model" in ordering.rationale


@pytest.mark.asyncio
async def test_overlapping_requests_of_one_session_share_one_decision() -> None:
    """Two turns of a session that overlap ask once, and only the asker pays.

    Without the per-session lock both requests miss the memory, both call the
    decision model, and the later write replaces the first's choice while the
    conversation is still running on it.
    """
    _store()
    backend = DecisionRouterBackend()
    asked = asyncio.Event()
    release = asyncio.Event()

    async def answer(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        asked.set()
        await release.wait()
        return _answer(CANDIDATES[1])

    with patch("gateway.services.routing.decisions.request_decision", new=AsyncMock(side_effect=answer)) as mock:
        first = asyncio.create_task(backend.rank(_context()))
        await asked.wait()
        second = asyncio.create_task(backend.rank(_context()))
        # Let the second request reach the lock before the first one answers.
        await asyncio.sleep(0)
        release.set()
        first_decision, second_decision = await asyncio.gather(first, second)

    assert mock.await_count == 1
    assert first_decision.ordered_models[0] == CANDIDATES[1]
    assert second_decision.ordered_models[0] == CANDIDATES[1]
    assert first_decision.charge is not None
    assert second_decision.charge is None


@pytest.mark.asyncio
async def test_the_charge_survives_a_catalog_write_during_the_call() -> None:
    """The answering row prices the answer even if it is deleted while it answers."""
    _store()
    backend = DecisionRouterBackend()

    async def answer(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        apply_agent_recommenders([])
        return _answer(CANDIDATES[1])

    with patch("gateway.services.routing.decisions.request_decision", new=AsyncMock(side_effect=answer)):
        decision = await backend.rank(_context())

    assert decision.charge is not None
    assert decision.charge.model == "jev-latest"
    assert decision.charge.cost > 0


@pytest.mark.asyncio
async def test_the_decision_row_carries_the_request_s_own_workspace() -> None:
    """A Playground request has no key, so the row's workspace comes from the request.

    Deriving it from ``api_key_id`` would file every Playground decision under the
    default workspace, whatever workspace the caller's session named.
    """
    from gateway.api.routes import _pipeline

    workspace = uuid.uuid4()
    charge = DecisionCharge(
        provider="typesafe",
        model="jev-latest",
        input_tokens=10,
        output_tokens=2,
        cost=Decimal("0.01"),
    )
    with (
        patch.object(_pipeline, "log_usage", new=AsyncMock(return_value=Decimal("0.01"))) as log,
        patch.object(_pipeline, "reconcile_reservation", new=AsyncMock()),
        patch(
            "gateway.api.routes._pipeline_admission.prepare_direct_spend_handle",
            new=AsyncMock(),
        ),
    ):
        await _pipeline._bill_router_decision(
            db=AsyncMock(),
            log_writer=AsyncMock(),
            config=GatewayConfig(master_key="test-master-key", model_discovery=False),
            api_key_id=None,
            workspace_id=workspace,
            user_id="user-1",
            endpoint="/v1/chat/completions",
            charge=charge,
            counts_toward_budget=True,
        )

    assert log.await_args is not None
    assert log.await_args.kwargs["workspace_id"] == workspace


@pytest.mark.asyncio
async def test_workspace_requiring_zero_data_retention_declines_without_asking() -> None:
    _store()
    with (
        patch("gateway.services.routing.decisions.workspace_requires_zero_data_retention", return_value=True),
        _mock_decision(_answer(CANDIDATES[1])) as mock,
    ):
        decision = await DecisionRouterBackend().rank(_context())

    assert mock.await_count == 0
    assert decision.ordered_models == []
    assert "zero data retention" in decision.rationale


@pytest.mark.asyncio
async def test_billing_failure_keeps_pending_charge_and_retry_bills_once(config: GatewayConfig) -> None:
    _store()
    attempts = 0
    billed: list[DecisionCharge] = []

    async def fail_once(charge: DecisionCharge) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("db timeout")
        billed.append(charge)

    with _mock_decision(_answer(CANDIDATES[1])) as mock:
        with pytest.raises(RuntimeError, match="db timeout"):
            await decide_ordering(
                config,
                _spec(),
                policy_name="fast",
                user_id="user-1",
                allowlist=None,
                signal=RoutingSignal(conversation_id="session-retry", task="Refactor auth."),
                workspace_id=WORKSPACE,
                on_charge=fail_once,
            )

        second = await decide_ordering(
            config,
            _spec(),
            policy_name="fast",
            user_id="user-1",
            allowlist=None,
            signal=RoutingSignal(conversation_id="session-retry", task="Follow-up."),
            workspace_id=WORKSPACE,
            on_charge=fail_once,
        )
        third = await decide_ordering(
            config,
            _spec(),
            policy_name="fast",
            user_id="user-1",
            allowlist=None,
            signal=RoutingSignal(conversation_id="session-retry", task="Third turn."),
            workspace_id=WORKSPACE,
            on_charge=fail_once,
        )

    assert mock.await_count == 1
    assert len(billed) == 1
    assert second is not None and second.selectors == [CANDIDATES[1], CANDIDATES[0]]
    assert third is not None and third.charge is None


@pytest.mark.asyncio
async def test_cancellation_during_decision_billing_finishes_settlement() -> None:
    _store()
    started = asyncio.Event()
    release = asyncio.Event()
    finished = False

    async def slow_bill(_charge: DecisionCharge) -> None:
        nonlocal finished
        started.set()
        await release.wait()
        finished = True

    with _mock_decision(_answer(CANDIDATES[1])):
        task = asyncio.create_task(DecisionRouterBackend().rank(_context(on_charge=slow_bill)))
        await started.wait()
        task.cancel()
        await asyncio.sleep(0)
        release.set()

        with pytest.raises(asyncio.CancelledError):
            await task
    assert finished is True

    # Follow-up must see the settled choice with no duplicate charge.
    with _mock_decision(_answer(CANDIDATES[1])) as mock:
        again = await DecisionRouterBackend().rank(_context(on_charge=slow_bill))
    assert mock.await_count == 0
    assert again.charge is None


@pytest.mark.asyncio
async def test_stored_selector_whitespace_matches_at_lookup() -> None:
    apply_agent_recommenders([_row(model="  jev-latest  ")])

    with _mock_decision(_answer(CANDIDATES[1])):
        decision = await DecisionRouterBackend().rank(_context(decision_model="openrouter:jev-latest"))

    assert decision.ordered_models == [CANDIDATES[1], CANDIDATES[0]]


@pytest.mark.asyncio
async def test_peek_replay_reads_existing_record_without_inserting() -> None:
    from datetime import UTC, datetime, timedelta

    from gateway.models.inference import IdempotencyRecord, IdempotencyState
    from gateway.services.inference import KeyReused, Replay, StillInFlight
    from gateway.services.inference._idempotency import IdempotentRequest, InferenceService
    from gateway.services.secret_box import encrypt_secret

    request = IdempotentRequest.of(
        "idem-1",
        endpoint="/v1/chat/completions",
        body=b'{"model":"tuned"}',
        options=[],
        user_id="user-1",
        api_key_id="key-1",
    )
    assert isinstance(request, IdempotentRequest)
    now = datetime.now(UTC)

    class _FakeKeys:
        def __init__(self, record: IdempotencyRecord | None) -> None:
            self.record = record
            self.inserted = False

        async def get_caller(self, _user_id: str) -> Any:
            return type("Caller", (), {"blocked": False, "external_id": None})()

        async def get_database_time(self) -> datetime:
            return now

        async def find(self, _scope: str, _key: str) -> IdempotencyRecord | None:
            return self.record

        async def insert_claim(self, _values: dict[str, Any]) -> bool:
            self.inserted = True
            return True

    class _FakeUoW:
        async def __aenter__(self) -> "_FakeUoW":
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

    def _service(record: IdempotencyRecord | None) -> tuple[InferenceService, _FakeKeys]:
        keys = _FakeKeys(record)
        svc = InferenceService.__new__(InferenceService)
        svc._uow = _FakeUoW()  # type: ignore[assignment]
        svc._keys = keys  # type: ignore[assignment]
        return svc, keys

    svc, keys = _service(None)
    assert await svc.peek_replay(request) is None
    assert keys.inserted is False

    completed = IdempotencyRecord(
        scope=request.scope,
        idempotency_key=request.key,
        request_hash=request.request_hash,
        claim_token="tok",
        state=IdempotencyState.COMPLETED,
        user_id="user-1",
        api_key_id="key-1",
        status_code=200,
        response_body=encrypt_secret('{"ok":true}'),
        response_headers={},
        created_at=now - timedelta(minutes=10),
        locked_until=now - timedelta(minutes=5),
        expires_at=now + timedelta(hours=1),
    )
    svc, keys = _service(completed)
    replayed = await svc.peek_replay(request)
    assert isinstance(replayed, Replay)
    assert replayed.body == '{"ok":true}'

    mismatch = IdempotencyRecord(
        scope=request.scope,
        idempotency_key=request.key,
        request_hash="other-hash",
        claim_token="tok",
        state=IdempotencyState.COMPLETED,
        user_id="user-1",
        api_key_id="key-1",
        status_code=200,
        response_body=None,
        response_headers={},
        created_at=now,
        locked_until=now + timedelta(minutes=1),
        expires_at=now + timedelta(hours=1),
    )
    svc, _ = _service(mismatch)
    assert isinstance(await svc.peek_replay(request), KeyReused)

    in_flight = IdempotencyRecord(
        scope=request.scope,
        idempotency_key=request.key,
        request_hash=request.request_hash,
        claim_token="tok",
        state=IdempotencyState.IN_PROGRESS,
        user_id="user-1",
        api_key_id="key-1",
        status_code=None,
        response_body=None,
        response_headers={},
        created_at=now,
        locked_until=now + timedelta(minutes=1),
        expires_at=now + timedelta(hours=1),
    )
    svc, _ = _service(in_flight)
    assert isinstance(await svc.peek_replay(request), StillInFlight)


@pytest.mark.asyncio
async def test_pre_admitted_rate_limit_blocks_before_decision_and_does_not_double_count() -> None:
    from fastapi import HTTPException

    from gateway.api.routes import _pipeline_admission

    calls = 0

    async def refuse_rate_limit(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        raise HTTPException(status_code=429, detail="rate limited")

    from gateway.models.routing import RoutingConfig

    config = GatewayConfig(
        master_key="test-master-key",
        model_discovery=False,
        providers={"openai": {"api_key": "sk-openai"}, "anthropic": {"api_key": "sk-anthropic"}},
        routing=RoutingConfig.model_validate({"policies": {"fast": _spec().model_dump()}}),
    )
    _store()
    with _mock_decision(_answer(CANDIDATES[1])) as mock:
        with pytest.raises(HTTPException) as exc_info:
            await _pipeline_admission._compile_request_plan(
                adapter=AsyncMock(endpoint="/v1/chat/completions"),
                db=AsyncMock(),
                log_writer=AsyncMock(),
                config=config,
                model="fast",
                user_id="user-1",
                api_key=None,
                allowlist=None,
                endpoint="/v1/chat/completions",
                started_at=0.0,
                routing_signal=lambda: RoutingSignal(conversation_id="s-rl", task="hello"),
                workspace_id=WORKSPACE,
                before_decision=refuse_rate_limit,
            )

    assert exc_info.value.status_code == 429
    assert calls == 1
    assert mock.await_count == 0


@pytest.mark.asyncio
async def test_require_stored_decision_model_normalizes_selector_whitespace() -> None:
    from gateway.api.routes.routing import _require_stored_decision_model
    from gateway.schemas.routing import DecisionModelPublic, DecisionModelsPublic

    recommenders = AsyncMock()
    recommenders.decision_models = AsyncMock(
        return_value=DecisionModelsPublic(
            data=[
                DecisionModelPublic(
                    provider="typesafe",
                    model="jev-latest ",
                    selector="typesafe:jev-latest ",
                    enabled=True,
                )
            ]
        )
    )
    await _require_stored_decision_model(recommenders, "fast", _spec(model="typesafe:jev-latest"))


@pytest.mark.asyncio
async def test_prepare_direct_spend_handle_exempt_and_rolls_expired_and_scoped() -> None:
    from datetime import UTC, datetime, timedelta

    from gateway.services.budgets import ZERO, BudgetScopeRequest, prepare_direct_spend_handle
    from gateway.services.budgets._scoped_enforcement import ApplicableBudget

    db = AsyncMock()
    exempt = await prepare_direct_spend_handle(
        db,
        "user-1",
        strategy="for_update",
        counts_toward_budget=False,
        scope=BudgetScopeRequest(api_key=None, provider_instance="typesafe", workspace_id=WORKSPACE),
    )
    assert exempt.counts_toward_budget is False
    assert exempt.reserved is False
    assert exempt.scoped_budgets == ()
    assert db.execute.await_count == 0

    user = type("User", (), {"next_budget_reset_at": datetime.now(UTC) - timedelta(minutes=5)})()
    budget = object()
    scoped_item = ApplicableBudget(budget_id="b-ws", scope_type="workspace", provider_key_id=None)
    with (
        patch(
            "gateway.services.budgets._reservations._active_user_with_budget",
            new=AsyncMock(return_value=(user, budget)),
        ),
        patch(
            "gateway.services.budgets._reservations._cas_reset_user_budget", new=AsyncMock(return_value=user)
        ) as cas_reset,
        patch(
            "gateway.services.budgets._reservations.get_scope_ceilings", new=AsyncMock(return_value=())
        ) as get_ceilings,
        patch(
            "gateway.services.budgets._reservations.roll_and_list_applicable",
            new=AsyncMock(return_value=(scoped_item,)),
        ),
    ):
        handle = await prepare_direct_spend_handle(
            db,
            "user-1",
            strategy="for_update",
            counts_toward_budget=True,
            scope=BudgetScopeRequest(api_key=None, provider_instance="typesafe", workspace_id=WORKSPACE),
        )

    assert cas_reset.await_count == 1
    assert get_ceilings.await_count == 1
    assert handle.reserved is False
    assert handle.scoped_estimate == ZERO
    assert handle.scoped_budgets == (scoped_item,)
