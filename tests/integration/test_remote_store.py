"""Otari Remote's session store: ordered, sealed, owner-scoped events, replayed from the contract fixtures."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import pytest_asyncio
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from gateway.adapters.content_key_adapter import build_content_key_port
from gateway.api.deps.remote import build_remote_session_service
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.remote_exceptions import (
    RemoteCommandRefusedError,
    RemoteContentUnavailableError,
    RemoteEventRefusedError,
    RemoteRunnerNotFoundError,
    RemoteSessionNotFoundError,
    RemoteSessionRefusedError,
    RemoteSessionTransitionError,
)
from gateway.models.remote import (
    RemoteApproval,
    RemoteCommandKind,
    RemoteEventType,
    RemoteRunner,
    RemoteSession,
    RemoteSessionEvent,
    RemoteSessionMode,
    RemoteSessionState,
)
from gateway.models.users import User as BillingUser
from gateway.ports.content_key_port import ContentKeyPort
from gateway.repositories.remote import RemoteRepositories
from gateway.schemas.remote import (
    AgentDescriptor,
    ApproveCommand,
    CloseCommand,
    CreateRemoteSessionRequest,
    DenyCommand,
    MessageCommand,
    RunnerEvent,
    RunnerRegistration,
    SetModeCommand,
)
from gateway.services.remote import RemoteSessionService
from gateway.services.remote._signals import SessionSignals
from gateway.services.secret_box import generate_secret_key

from .tenancy_helpers import create_member, create_organization, create_workspace

pytestmark = pytest.mark.asyncio

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "remote"


_ASSIGNED = {"schema_version", "session_id", "sequence"}


class _Owner(NamedTuple):
    user_id: str
    workspace_id: uuid.UUID


def _runner_events(scenario: str) -> list[RunnerEvent]:
    """The scenario's events after ``session.created``, as a runner reports them: no session, no sequence."""
    events = json.loads((_FIXTURES / scenario).read_text())["events"][1:]
    return [
        RunnerEvent.model_validate({key: value for key, value in event.items() if key not in _ASSIGNED})
        for event in events
    ]


def _event(event_type: RemoteEventType, payload: dict[str, Any], *, turn_id: str | None = None) -> RunnerEvent:
    return RunnerEvent(
        event_id=f"evt_{uuid.uuid4().hex}",
        type=event_type,
        occurred_at=datetime.now(UTC),
        turn_id=turn_id,
        payload=payload,
    )


async def _owner(db: AsyncSession, *, slug: str) -> _Owner:
    organization = await create_organization(db, slug=slug)
    member = await create_member(db, organization, role="owner", full_name=slug.title())
    workspace = await create_workspace(db, organization, name="Engineering", owner=member)
    db.add(BillingUser(user_id=str(member.id)))
    await db.commit()
    return _Owner(str(member.id), workspace.id)


@pytest.fixture
def keys(test_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch) -> ContentKeyPort:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    return build_content_key_port(test_config)


@pytest_asyncio.fixture
async def sessions(postgres_url: str, clean_database: None) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    url = postgres_url.replace("postgresql+psycopg2://", "postgresql+asyncpg://").replace(
        "postgresql://", "postgresql+asyncpg://"
    )
    engine = create_async_engine(url)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


def _registration(label: str) -> RunnerRegistration:
    pi = AgentDescriptor.model_validate(
        {
            "agent": "pi",
            "label": "Pi",
            "capabilities": {"interrupt": True, "steer": False, "resume": False, "approvals": False},
        }
    )
    gated = AgentDescriptor.model_validate(
        {
            "agent": "gated",
            "label": "Gated",
            "capabilities": {"interrupt": True, "steer": False, "resume": False, "approvals": True},
        }
    )
    return RunnerRegistration(label=label, agents=[pi, gated], projects=["prj_otari"])


def _service(db: AsyncSession, keys: ContentKeyPort | None) -> RemoteSessionService:
    return build_remote_session_service(UnitOfWork(db), keys)


async def _started(db: AsyncSession, keys: ContentKeyPort, owner: _Owner, *, agent: str = "pi") -> tuple[str, str]:
    """A runner of ``owner``'s and a session on it, returned as (runner id, session id)."""
    service = _service(db, keys)
    runner = await service.register_runner(owner.user_id, owner.workspace_id, _registration("laptop"))
    session = await service.create_session(
        owner.user_id, CreateRemoteSessionRequest(runner_id=runner.id, project_id="prj_otari", agent=agent)
    )
    return runner.id, session.id


async def test_a_new_session_records_session_created_as_its_first_event(
    async_db: AsyncSession, keys: ContentKeyPort
) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, session_id = await _started(async_db, keys, owner)

    snapshot = await _service(async_db, keys).get_session(owner.user_id, session_id)
    [created] = (await _service(async_db, keys).read_events(owner.user_id, session_id)).events

    assert snapshot.state is RemoteSessionState.CREATED
    assert snapshot.last_sequence == 1
    assert created.sequence == 1
    assert created.type is RemoteEventType.SESSION_CREATED
    assert created.payload.model_dump() == {
        "runner_id": runner_id,
        "project_id": "prj_otari",
        "agent": "pi",
        "model": None,
        "mode": "auto",
    }


@pytest.mark.parametrize("scenario", ["turn.json", "interrupt.json", "approval.json", "runner_lost.json"])
async def test_a_runner_replaying_a_scenario_gets_gapless_sequences_and_the_scenario_state(
    async_db: AsyncSession, keys: ContentKeyPort, scenario: str
) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, session_id = await _started(async_db, keys, owner)
    reported = [event for event in _runner_events(scenario) if event.type != RemoteEventType.SESSION_RUNNER_LOST]
    expected = json.loads((_FIXTURES / scenario).read_text())

    sequences = await _service(async_db, keys).append_runner_events(owner.user_id, runner_id, session_id, reported)
    events = (await _service(async_db, keys).read_events(owner.user_id, session_id)).events
    snapshot = await _service(async_db, keys).get_session(owner.user_id, session_id)

    assert sequences == list(range(2, len(reported) + 2))
    assert [event.sequence for event in events] == list(range(1, len(reported) + 2))
    assert [event.event_id for event in events[1:]] == [event.event_id for event in reported]
    assert [event.payload.model_dump(mode="json", exclude_none=True) for event in events[1:]] == [
        event["payload"] for event in expected["events"][1:] if event["type"] != "session.runner_lost"
    ]
    assert snapshot.state == RemoteSessionState(expected["final_state"])
    assert snapshot.last_sequence == len(reported) + 1


async def test_reading_after_a_cursor_returns_only_later_events(async_db: AsyncSession, keys: ContentKeyPort) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, session_id = await _started(async_db, keys, owner)
    await _service(async_db, keys).append_runner_events(
        owner.user_id, runner_id, session_id, _runner_events("turn.json")
    )

    tail = (await _service(async_db, keys).read_events(owner.user_id, session_id, after=7)).events
    page = (await _service(async_db, keys).read_events(owner.user_id, session_id, after=2, limit=2)).events

    assert [event.sequence for event in tail] == [8, 9]
    assert [event.sequence for event in page] == [3, 4]


async def test_a_resent_batch_is_recorded_once_and_keeps_its_sequences(
    async_db: AsyncSession, keys: ContentKeyPort
) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, session_id = await _started(async_db, keys, owner)
    batch = _runner_events("interrupt.json")

    first = await _service(async_db, keys).append_runner_events(owner.user_id, runner_id, session_id, batch)
    again = await _service(async_db, keys).append_runner_events(owner.user_id, runner_id, session_id, batch)
    stored = await async_db.scalar(
        select(func.count()).select_from(RemoteSessionEvent).where(RemoteSessionEvent.session_id == session_id)
    )

    assert again == first
    assert stored == len(batch) + 1


async def test_a_refused_transition_records_nothing_of_its_batch(async_db: AsyncSession, keys: ContentKeyPort) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, session_id = await _started(async_db, keys, owner)
    batch = [
        _event(RemoteEventType.SESSION_READY, {}),
        _event(RemoteEventType.TOOL_STARTED, {"call_id": "call_01", "tool": "bash"}, turn_id="turn_01"),
    ]

    with pytest.raises(RemoteSessionTransitionError):
        await _service(async_db, keys).append_runner_events(owner.user_id, runner_id, session_id, batch)
    snapshot = await _service(async_db, keys).get_session(owner.user_id, session_id)

    assert snapshot.state is RemoteSessionState.CREATED
    assert snapshot.last_sequence == 1


@pytest.mark.parametrize("event_type", [RemoteEventType.SESSION_CREATED, RemoteEventType.SESSION_RUNNER_LOST])
async def test_a_runner_cannot_report_what_only_the_gateway_knows(
    async_db: AsyncSession, keys: ContentKeyPort, event_type: RemoteEventType
) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, session_id = await _started(async_db, keys, owner)

    with pytest.raises(RemoteEventRefusedError):
        await _service(async_db, keys).append_runner_events(
            owner.user_id, runner_id, session_id, [_event(event_type, {})]
        )


async def test_a_payload_that_does_not_match_its_type_is_refused(async_db: AsyncSession, keys: ContentKeyPort) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, session_id = await _started(async_db, keys, owner)

    with pytest.raises(RemoteEventRefusedError, match="payload.error"):
        await _service(async_db, keys).append_runner_events(
            owner.user_id, runner_id, session_id, [_event(RemoteEventType.SESSION_FAILED, {"error": "Not A Tag"})]
        )


async def test_another_user_cannot_see_or_drive_a_session(async_db: AsyncSession, keys: ContentKeyPort) -> None:
    owner = await _owner(async_db, slug="acme")
    other = await _owner(async_db, slug="globex")
    runner_id, session_id = await _started(async_db, keys, owner)
    other_runner = await _service(async_db, keys).register_runner(
        other.user_id, other.workspace_id, _registration("desktop")
    )
    ready = [_event(RemoteEventType.SESSION_READY, {})]

    with pytest.raises(RemoteSessionNotFoundError):
        await _service(async_db, keys).get_session(other.user_id, session_id)
    with pytest.raises(RemoteSessionNotFoundError):
        await _service(async_db, keys).read_events(other.user_id, session_id)
    with pytest.raises(RemoteRunnerNotFoundError):
        await _service(async_db, keys).append_runner_events(other.user_id, runner_id, session_id, ready)
    with pytest.raises(RemoteSessionNotFoundError):
        await _service(async_db, keys).append_runner_events(other.user_id, other_runner.id, session_id, ready)
    with pytest.raises(RemoteRunnerNotFoundError):
        await _service(async_db, keys).create_session(
            other.user_id, CreateRemoteSessionRequest(runner_id=runner_id, project_id="prj_otari", agent="pi")
        )
    assert await _service(async_db, keys).list_sessions(other.user_id) == []
    assert [session.id for session in await _service(async_db, keys).list_sessions(owner.user_id)] == [session_id]


async def test_content_is_sealed_at_rest_and_bound_to_its_row(async_db: AsyncSession, keys: ContentKeyPort) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, session_id = await _started(async_db, keys, owner)
    await _service(async_db, keys).append_runner_events(
        owner.user_id, runner_id, session_id, _runner_events("turn.json")
    )

    stored = (
        await async_db.scalars(
            select(RemoteSessionEvent.sealed_payload).where(RemoteSessionEvent.session_id == session_id)
        )
    ).all()
    assert stored
    assert not any(b"Run the unit tests" in sealed or b"All 412 tests" in sealed for sealed in stored)

    # A ciphertext moved to another row of the same session no longer opens.
    third = await async_db.scalar(
        select(RemoteSessionEvent.sealed_payload).where(
            RemoteSessionEvent.session_id == session_id, RemoteSessionEvent.sequence == 3
        )
    )
    await async_db.execute(
        update(RemoteSessionEvent)
        .where(RemoteSessionEvent.session_id == session_id, RemoteSessionEvent.sequence == 4)
        .values(sealed_payload=third)
    )
    await async_db.commit()
    with pytest.raises(RemoteContentUnavailableError):
        await _service(async_db, keys).read_events(owner.user_id, session_id, after=3)


async def test_without_a_content_key_nothing_is_recorded(async_db: AsyncSession) -> None:
    owner = await _owner(async_db, slug="acme")
    runner = await _service(async_db, None).register_runner(owner.user_id, owner.workspace_id, _registration("laptop"))

    with pytest.raises(RemoteContentUnavailableError):
        await _service(async_db, None).create_session(
            owner.user_id, CreateRemoteSessionRequest(runner_id=runner.id, project_id="prj_otari", agent="pi")
        )
    assert await async_db.scalar(select(func.count()).select_from(RemoteSession)) == 0


async def test_retention_deletes_idle_sessions_with_their_events(async_db: AsyncSession, keys: ContentKeyPort) -> None:
    owner = await _owner(async_db, slug="acme")
    _, idle_id = await _started(async_db, keys, owner)
    _, recent_id = await _started(async_db, keys, owner)
    await async_db.execute(
        update(RemoteSession)
        .where(RemoteSession.id == idle_id)
        .values(updated_at=datetime.now(UTC) - timedelta(days=31))
    )
    await async_db.commit()

    deleted = await _service(async_db, keys).purge_idle(30)
    left = (await async_db.scalars(select(RemoteSessionEvent.session_id).distinct())).all()

    assert deleted == 1
    assert left == [recent_id]


async def test_concurrent_appends_to_one_session_share_one_gapless_sequence(
    async_db: AsyncSession, keys: ContentKeyPort, sessions: async_sessionmaker[AsyncSession]
) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, session_id = await _started(async_db, keys, owner)
    started = [
        _event(RemoteEventType.SESSION_READY, {}),
        _event(RemoteEventType.TURN_STARTED, {"command_id": "cmd_client_0001", "text": "go"}, turn_id="turn_01"),
    ]
    await _service(async_db, keys).append_runner_events(owner.user_id, runner_id, session_id, started)

    async def one_delta(index: int) -> list[int]:
        delta = _event(
            RemoteEventType.AGENT_MESSAGE_DELTA, {"message_id": "msg_01", "text": f"part {index}"}, turn_id="turn_01"
        )
        async with sessions() as db:
            return await _service(db, keys).append_runner_events(owner.user_id, runner_id, session_id, [delta])

    assigned = sorted(
        sequence for result in await asyncio.gather(*(one_delta(i) for i in range(8))) for sequence in result
    )

    assert assigned == list(range(4, 12))
    assert (await _service(async_db, keys).get_session(owner.user_id, session_id)).last_sequence == 11


async def test_a_poll_waits_for_a_command_without_holding_a_transaction(
    async_db: AsyncSession, keys: ContentKeyPort
) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, session_id = await _started(async_db, keys, owner)
    await _service(async_db, keys).poll_commands(owner.user_id, runner_id, wait_s=0)
    waited: list[float] = []

    async def sleep(seconds: float) -> None:
        waited.append(seconds)
        assert not async_db.in_transaction()
        message = MessageCommand(kind=RemoteCommandKind.MESSAGE, command_id="cmd_waited1", text="Run the tests")
        await _service(async_db, keys).send_command(owner.user_id, session_id, message)

    uow = UnitOfWork(async_db)
    polling = RemoteSessionService(uow, RemoteRepositories.on(uow), keys=keys, sleep=sleep)
    commands = await polling.poll_commands(owner.user_id, runner_id, wait_s=10)

    assert waited == [1.0]
    assert [(command.command_id, command.text) for command in commands] == [("cmd_waited1", "Run the tests")]


async def test_a_poll_whose_runner_has_gone_leaves_its_commands_for_the_next_poll(
    async_db: AsyncSession, keys: ContentKeyPort
) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, session_id = await _started(async_db, keys, owner)
    await _service(async_db, keys).poll_commands(owner.user_id, runner_id, wait_s=0)
    left = [False]

    async def sleep(seconds: float) -> None:
        message = MessageCommand(kind=RemoteCommandKind.MESSAGE, command_id="cmd_leftover", text="Run the tests")
        await _service(async_db, keys).send_command(owner.user_id, session_id, message)
        left[0] = True

    async def gone() -> bool:
        return left[0]

    uow = UnitOfWork(async_db)
    polling = RemoteSessionService(uow, RemoteRepositories.on(uow), keys=keys, sleep=sleep)

    assert await polling.poll_commands(owner.user_id, runner_id, wait_s=10, gone=gone) == []
    commands = await _service(async_db, keys).poll_commands(owner.user_id, runner_id, wait_s=0)
    assert [command.command_id for command in commands] == ["cmd_leftover"]


async def test_a_poll_with_nothing_queued_returns_empty_at_its_deadline(
    async_db: AsyncSession, keys: ContentKeyPort
) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, _ = await _started(async_db, keys, owner)
    await _service(async_db, keys).poll_commands(owner.user_id, runner_id, wait_s=0)
    now = [datetime.now(UTC)]
    waited: list[float] = []

    async def sleep(seconds: float) -> None:
        waited.append(seconds)
        now[0] += timedelta(seconds=seconds)

    uow = UnitOfWork(async_db)
    polling = RemoteSessionService(uow, RemoteRepositories.on(uow), keys=keys, clock=lambda: now[0], sleep=sleep)

    assert await polling.poll_commands(owner.user_id, runner_id, wait_s=2.5) == []
    assert waited == [1.0, 1.0, 0.5]


def _following(
    db: AsyncSession,
    keys: ContentKeyPort,
    *,
    clock: Any = None,
    sleep: Any = None,
    signals: SessionSignals | None = None,
) -> RemoteSessionService:
    uow = UnitOfWork(db)
    options: dict[str, Any] = {"signals": signals or SessionSignals()}
    if clock is not None:
        options["clock"] = clock
    if sleep is not None:
        options["sleep"] = sleep
    return RemoteSessionService(uow, RemoteRepositories.on(uow), keys=keys, **options)


async def test_a_quiet_stream_sends_keepalives_and_ends_at_its_limit(
    async_db: AsyncSession, keys: ContentKeyPort
) -> None:
    owner = await _owner(async_db, slug="acme")
    _, session_id = await _started(async_db, keys, owner)
    now = [datetime.now(UTC)]
    waited: list[float] = []

    async def sleep(seconds: float) -> None:
        assert not async_db.in_transaction()
        waited.append(seconds)
        now[0] += timedelta(seconds=seconds)

    following = _following(async_db, keys, clock=lambda: now[0], sleep=sleep)
    received = [event async for event in await following.follow_events(owner.user_id, session_id)]

    assert received[0] is not None and received[0].type == RemoteEventType.SESSION_CREATED
    assert received[1:] == [None] * 19
    assert sum(waited) == 300
    assert max(waited) == 2.0


async def test_a_stream_is_woken_when_its_runner_reports(async_db: AsyncSession, keys: ContentKeyPort) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, session_id = await _started(async_db, keys, owner)
    signals = SessionSignals()

    async def never(seconds: float) -> None:
        await asyncio.Event().wait()

    stream = await _following(async_db, keys, sleep=never, signals=signals).follow_events(
        owner.user_id, session_id, after=1
    )
    waiting = asyncio.ensure_future(anext(stream))
    await asyncio.sleep(0.05)
    assert not waiting.done()
    reporting = _following(async_db, keys, signals=signals)
    await reporting.append_runner_events(
        owner.user_id, runner_id, session_id, [_event(RemoteEventType.SESSION_READY, {})]
    )

    ready = await asyncio.wait_for(waiting, 5)
    assert ready is not None and (ready.sequence, ready.type) == (2, RemoteEventType.SESSION_READY)
    await stream.aclose()


async def test_a_stream_of_someone_elses_session_fails_before_it_starts(
    async_db: AsyncSession, keys: ContentKeyPort
) -> None:
    owner = await _owner(async_db, slug="acme")
    stranger = await _owner(async_db, slug="globex")
    _, session_id = await _started(async_db, keys, owner)

    with pytest.raises(RemoteSessionNotFoundError):
        await _following(async_db, keys).follow_events(stranger.user_id, session_id)


async def test_following_a_closed_session_from_its_end_sends_nothing_and_ends(
    async_db: AsyncSession, keys: ContentKeyPort
) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, session_id = await _started(async_db, keys, owner)
    closed = await _service(async_db, keys).append_runner_events(
        owner.user_id, runner_id, session_id, [_event(RemoteEventType.SESSION_CLOSED, {})]
    )

    stream = await _following(async_db, keys).follow_events(owner.user_id, session_id, after=closed[-1])

    assert [event async for event in stream] == []


async def _waiting(
    db: AsyncSession, keys: ContentKeyPort, owner: _Owner, *, expires_in: timedelta = timedelta(minutes=5)
) -> tuple[str, str]:
    """A session of an agent that holds tool calls, with one waiting as ``apr_01``: (runner id, session id)."""
    runner_id, session_id = await _started(db, keys, owner, agent="gated")
    events = [
        _event(RemoteEventType.SESSION_READY, {}),
        _event(RemoteEventType.TURN_STARTED, {"command_id": "cmd_client_0001", "text": "Clean up"}, turn_id="turn_01"),
        _event(
            RemoteEventType.APPROVAL_REQUESTED,
            {
                "approval_id": "apr_01",
                "tool": "bash",
                "summary": "rm -rf build/",
                "expires_at": (datetime.now(UTC) + expires_in).isoformat(),
            },
            turn_id="turn_01",
        ),
    ]
    await _service(db, keys).append_runner_events(owner.user_id, runner_id, session_id, events)
    return runner_id, session_id


async def _approval(db: AsyncSession, session_id: str) -> RemoteApproval:
    db.expire_all()
    return (
        await db.execute(
            select(RemoteApproval).where(
                RemoteApproval.session_id == session_id, RemoteApproval.approval_id == "apr_01"
            )
        )
    ).scalar_one()


def _approve(command_id: str, approval_id: str = "apr_01") -> ApproveCommand:
    return ApproveCommand(kind=RemoteCommandKind.APPROVE, command_id=command_id, approval_id=approval_id)


def _deny(command_id: str, approval_id: str = "apr_01") -> DenyCommand:
    return DenyCommand(kind=RemoteCommandKind.DENY, command_id=command_id, approval_id=approval_id)


async def test_a_session_runs_in_approval_mode_only_with_an_agent_that_holds_calls(
    async_db: AsyncSession, keys: ContentKeyPort
) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, ungated = await _started(async_db, keys, owner)
    service = _service(async_db, keys)

    gated = await service.create_session(
        owner.user_id, CreateRemoteSessionRequest(runner_id=runner_id, project_id="prj_otari", agent="gated")
    )
    planning = await service.create_session(
        owner.user_id,
        CreateRemoteSessionRequest(
            runner_id=runner_id, project_id="prj_otari", agent="gated", mode=RemoteSessionMode.PLAN
        ),
    )
    with pytest.raises(RemoteSessionRefusedError, match="only in auto"):
        await service.create_session(
            owner.user_id,
            CreateRemoteSessionRequest(
                runner_id=runner_id, project_id="prj_otari", agent="pi", mode=RemoteSessionMode.APPROVAL
            ),
        )

    assert (await service.get_session(owner.user_id, ungated)).mode is RemoteSessionMode.AUTO
    assert gated.mode is RemoteSessionMode.APPROVAL
    starts = {
        command.session_id: command.mode for command in await service.poll_commands(owner.user_id, runner_id, wait_s=0)
    }
    assert starts == {ungated: "auto", gated.id: "approval", planning.id: "plan"}
    [created] = (await service.read_events(owner.user_id, planning.id)).events
    assert created.payload.model_dump()["mode"] == "plan"


async def test_an_approval_is_decided_once_by_its_owner_while_it_waits(
    async_db: AsyncSession, keys: ContentKeyPort
) -> None:
    owner = await _owner(async_db, slug="acme")
    other = await _owner(async_db, slug="globex")
    runner_id, session_id = await _waiting(async_db, keys, owner)
    service = _service(async_db, keys)
    await service.poll_commands(owner.user_id, runner_id, wait_s=0)

    with pytest.raises(RemoteSessionNotFoundError):
        await service.send_command(other.user_id, session_id, _approve("cmd_theirs01"))
    receipt = await service.send_command(owner.user_id, session_id, _approve("cmd_approve1"))
    again = await service.send_command(owner.user_id, session_id, _approve("cmd_approve1"))
    with pytest.raises(RemoteCommandRefusedError, match="no longer waiting"):
        await service.send_command(owner.user_id, session_id, _deny("cmd_deny0001"))
    with pytest.raises(RemoteCommandRefusedError, match="no longer waiting"):
        await service.send_command(owner.user_id, session_id, _approve("cmd_approve2"))
    with pytest.raises(RemoteCommandRefusedError, match="no longer waiting"):
        await service.send_command(owner.user_id, session_id, _approve("cmd_other001", approval_id="apr_02"))

    assert again == receipt
    [delivered] = await service.poll_commands(owner.user_id, runner_id, wait_s=0)
    assert (delivered.kind, delivered.approval_id) == ("approve", "apr_01")
    approval = await _approval(async_db, session_id)
    assert (approval.decision, approval.decided_by, approval.command_id) == ("approved", owner.user_id, "cmd_approve1")
    assert approval.outcome is None

    resolved = _event(
        RemoteEventType.APPROVAL_RESOLVED, {"approval_id": "apr_01", "outcome": "approved"}, turn_id="turn_01"
    )
    await service.append_runner_events(owner.user_id, runner_id, session_id, [resolved])
    assert (await _approval(async_db, session_id)).outcome == "approved"
    assert (await service.get_session(owner.user_id, session_id)).state is RemoteSessionState.RUNNING


async def test_an_expired_approval_takes_no_decision(async_db: AsyncSession, keys: ContentKeyPort) -> None:
    owner = await _owner(async_db, slug="acme")
    _, session_id = await _waiting(async_db, keys, owner, expires_in=timedelta(seconds=-1))

    with pytest.raises(RemoteCommandRefusedError, match="no longer waiting"):
        await _service(async_db, keys).send_command(owner.user_id, session_id, _deny("cmd_deny0001"))

    assert (await _approval(async_db, session_id)).decision is None


async def test_a_turn_that_ends_while_a_call_waits_expires_its_approval(
    async_db: AsyncSession, keys: ContentKeyPort
) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, session_id = await _waiting(async_db, keys, owner)
    service = _service(async_db, keys)

    interrupted = _event(RemoteEventType.TURN_INTERRUPTED, {}, turn_id="turn_01")
    await service.append_runner_events(owner.user_id, runner_id, session_id, [interrupted])

    assert (await _approval(async_db, session_id)).outcome == "expired"
    with pytest.raises(RemoteCommandRefusedError, match="no tool call is waiting"):
        await service.send_command(owner.user_id, session_id, _approve("cmd_approve1"))


async def test_a_runner_cannot_ask_twice_under_one_approval_id(async_db: AsyncSession, keys: ContentKeyPort) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, session_id = await _waiting(async_db, keys, owner)
    service = _service(async_db, keys)
    resolved = _event(
        RemoteEventType.APPROVAL_RESOLVED, {"approval_id": "apr_01", "outcome": "denied"}, turn_id="turn_01"
    )
    await service.append_runner_events(owner.user_id, runner_id, session_id, [resolved])
    asked_again = _event(
        RemoteEventType.APPROVAL_REQUESTED,
        {"approval_id": "apr_01", "tool": "bash", "summary": "rm -rf /", "expires_at": datetime.now(UTC).isoformat()},
        turn_id="turn_01",
    )

    with pytest.raises(RemoteEventRefusedError, match="already requested"):
        await service.append_runner_events(owner.user_id, runner_id, session_id, [asked_again])


async def test_a_mode_switch_is_queued_and_shows_once_the_runner_applies_it(
    async_db: AsyncSession, keys: ContentKeyPort
) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, session_id = await _started(async_db, keys, owner, agent="gated")
    _, ungated = await _started(async_db, keys, owner)
    service = _service(async_db, keys)
    await service.poll_commands(owner.user_id, runner_id, wait_s=0)

    await service.send_command(
        owner.user_id,
        session_id,
        SetModeCommand(kind=RemoteCommandKind.SET_MODE, command_id="cmd_plan0001", mode=RemoteSessionMode.PLAN),
    )
    with pytest.raises(RemoteCommandRefusedError, match="cannot hold a tool call"):
        await service.send_command(
            owner.user_id,
            ungated,
            SetModeCommand(kind=RemoteCommandKind.SET_MODE, command_id="cmd_plan0002", mode=RemoteSessionMode.PLAN),
        )

    assert (await service.get_session(owner.user_id, session_id)).mode is RemoteSessionMode.APPROVAL
    [delivered] = [
        command
        for command in await service.poll_commands(owner.user_id, runner_id, wait_s=0)
        if command.kind == "set_mode"
    ]
    assert (delivered.session_id, delivered.mode) == (session_id, "plan")
    changed = _event(RemoteEventType.SESSION_MODE_CHANGED, {"mode": "plan"})
    await service.append_runner_events(owner.user_id, runner_id, session_id, [changed])
    snapshot = await service.get_session(owner.user_id, session_id)
    assert (snapshot.mode, snapshot.state) == (RemoteSessionMode.PLAN, RemoteSessionState.CREATED)


async def test_a_runner_that_starts_again_fails_the_sessions_its_last_process_ran(
    async_db: AsyncSession, keys: ContentKeyPort
) -> None:
    owner = await _owner(async_db, slug="acme")
    other = await _owner(async_db, slug="globex")
    runner_id, waiting = await _waiting(async_db, keys, owner)
    service = _service(async_db, keys)
    await service.send_command(owner.user_id, waiting, _approve("cmd_approve1"))
    not_started = await service.create_session(
        owner.user_id, CreateRemoteSessionRequest(runner_id=runner_id, project_id="prj_otari", agent="pi")
    )

    with pytest.raises(RemoteRunnerNotFoundError):
        await service.refresh_runner(other.user_id, runner_id, _registration("laptop"))
    await service.refresh_runner(owner.user_id, runner_id, _registration("laptop"))

    snapshot = await service.get_session(owner.user_id, waiting)
    assert snapshot.state is RemoteSessionState.FAILED
    last = (await service.read_events(owner.user_id, waiting)).events[-1]
    assert (last.type, last.payload.model_dump()) == ("session.failed", {"error": "session_lost"})
    assert (await _approval(async_db, waiting)).outcome == "expired"
    approve = await service.send_command(owner.user_id, waiting, _approve("cmd_approve1"))
    assert (approve.status, approve.error) == ("failed", "session_lost")
    assert (await service.get_session(owner.user_id, not_started.id)).state is RemoteSessionState.CREATED
    await service.send_command(
        owner.user_id, waiting, CloseCommand(kind=RemoteCommandKind.CLOSE, command_id="cmd_close001")
    )
    delivered = await service.poll_commands(owner.user_id, runner_id, wait_s=0)
    assert {(command.session_id, command.kind) for command in delivered} == {
        (not_started.id, "start"),
        (waiting, "close"),
    }

    await service.refresh_runner(owner.user_id, runner_id, _registration("laptop"))
    assert (await service.read_events(owner.user_id, waiting)).events[-1].event_id == last.event_id


async def _runner_quiet_for(db: AsyncSession, runner_id: str, quiet: timedelta) -> None:
    await db.execute(
        update(RemoteRunner).where(RemoteRunner.id == runner_id).values(last_seen_at=datetime.now(UTC) - quiet)
    )
    await db.commit()


async def test_a_session_in_a_turn_whose_runner_goes_offline_shows_its_runner_lost(
    async_db: AsyncSession, keys: ContentKeyPort
) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, waiting = await _waiting(async_db, keys, owner)
    service = _service(async_db, keys)
    idle = await service.create_session(
        owner.user_id, CreateRemoteSessionRequest(runner_id=runner_id, project_id="prj_otari", agent="pi")
    )
    await service.append_runner_events(owner.user_id, runner_id, idle.id, [_event(RemoteEventType.SESSION_READY, {})])
    await _runner_quiet_for(async_db, runner_id, timedelta(minutes=6))

    assert await service.mark_runners_lost() == [waiting]

    assert (await service.get_session(owner.user_id, waiting)).state is RemoteSessionState.UNKNOWN
    lost = (await service.read_events(owner.user_id, waiting)).events[-1]
    assert (lost.type, lost.payload.model_dump()) == ("session.runner_lost", {})
    assert (await _approval(async_db, waiting)).outcome == "expired"
    assert (await service.get_session(owner.user_id, idle.id)).state is RemoteSessionState.READY
    assert await service.mark_runners_lost() == []
    assert (await service.read_events(owner.user_id, waiting)).events[-1].event_id == lost.event_id

    completed = _event(RemoteEventType.TURN_COMPLETED, {}, turn_id="turn_01")
    await service.append_runner_events(owner.user_id, runner_id, waiting, [completed])
    assert (await service.get_session(owner.user_id, waiting)).state is RemoteSessionState.READY


async def test_a_runner_that_is_only_late_keeps_its_sessions_running(
    async_db: AsyncSession, keys: ContentKeyPort
) -> None:
    owner = await _owner(async_db, slug="acme")
    runner_id, waiting = await _waiting(async_db, keys, owner)
    await _runner_quiet_for(async_db, runner_id, timedelta(minutes=4))
    service = _service(async_db, keys)

    assert await service.mark_runners_lost() == []
    assert (await service.get_session(owner.user_id, waiting)).state is RemoteSessionState.WAITING_APPROVAL
