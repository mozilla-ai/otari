import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta

from pydantic import TypeAdapter, ValidationError

from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.remote_exceptions import (
    RemoteEventRefusedError,
    RemoteRunnerNotFoundError,
    RemoteSessionNotFoundError,
)
from gateway.models.remote import RemoteEventType, RemoteSessionState, new_remote_session_id
from gateway.ports.content_key_port import ContentKeyPort
from gateway.repositories.remote import RemoteRepositories
from gateway.schemas.remote import (
    MAX_EVENTS_PER_BATCH,
    REMOTE_SCHEMA_VERSION,
    RemoteEvent,
    RemoteRunnerPublic,
    RemoteSessionPublic,
    RunnerEvent,
)
from gateway.services.remote._lifecycle import next_session_state
from gateway.services.remote._sealing import new_session_key, open_session_key, seal, unseal

_EVENT: TypeAdapter[RemoteEvent] = TypeAdapter(RemoteEvent)
# Facts only the gateway can know: that a session exists, and that its runner stopped reporting.
_GATEWAY_EVENTS = frozenset({RemoteEventType.SESSION_CREATED, RemoteEventType.SESSION_RUNNER_LOST})
MAX_EVENTS_PER_READ = 500


def _utcnow() -> datetime:
    return datetime.now(UTC)


class RemoteSessionService:
    """Every read and write is scoped to the session's own user; anyone else gets a 404."""

    def __init__(
        self,
        uow: UnitOfWork,
        repositories: RemoteRepositories,
        *,
        keys: ContentKeyPort | None,
        clock: Callable[[], datetime] = _utcnow,
    ) -> None:
        self._uow = uow
        self._repos = repositories
        self._keys = keys
        self._clock = clock

    async def register_runner(self, user_id: str, workspace_id: uuid.UUID, label: str) -> RemoteRunnerPublic:
        async with self._uow:
            runner = await self._repos.runners.add(
                user_id=user_id, workspace_id=workspace_id, label=label, seen_at=self._clock()
            )
            return RemoteRunnerPublic.model_validate(runner)

    async def create_session(
        self, user_id: str, *, runner_id: str, project_id: str, agent: str, model: str | None
    ) -> RemoteSessionPublic:
        async with self._uow:
            runner = await self._repos.runners.get_owned(runner_id, user_id)
            if runner is None:
                raise RemoteRunnerNotFoundError()
            session_id = new_remote_session_id()
            key = await new_session_key(self._keys, workspace_id=runner.workspace_id, session_id=session_id)
            session = await self._repos.sessions.add(
                session_id=session_id,
                user_id=user_id,
                workspace_id=runner.workspace_id,
                runner_id=runner.id,
                project_id=project_id,
                agent=agent,
                model=model,
                content_key_wrapper=key.wrapper,
                content_key_wrapped=key.wrapped,
                now=self._clock(),
            )
            created = RunnerEvent(
                event_id=f"evt_{uuid.uuid4().hex}",
                type=RemoteEventType.SESSION_CREATED,
                occurred_at=self._clock(),
                payload={"runner_id": runner.id, "project_id": project_id, "agent": agent, "model": model},
            )
            await self._append(session.id, user_id, key.plaintext, [created])
            return RemoteSessionPublic.model_validate(session)

    async def get_session(self, user_id: str, session_id: str) -> RemoteSessionPublic:
        async with self._uow:
            session = await self._repos.sessions.get_owned(session_id, user_id)
            if session is None:
                raise RemoteSessionNotFoundError()
            return RemoteSessionPublic.model_validate(session)

    async def list_sessions(self, user_id: str, *, limit: int = 50) -> list[RemoteSessionPublic]:
        async with self._uow:
            sessions = await self._repos.sessions.list_owned(user_id, limit=limit)
            return [RemoteSessionPublic.model_validate(session) for session in sessions]

    async def append_runner_events(
        self, user_id: str, runner_id: str, session_id: str, events: Sequence[RunnerEvent]
    ) -> list[int]:
        """The sequence of each event, in order. A resent ``event_id`` keeps the sequence it was first
        given, so a runner retrying a batch that landed records nothing twice. The batch is recorded
        whole or not at all.
        """
        if len(events) > MAX_EVENTS_PER_BATCH:
            raise RemoteEventRefusedError(f"a batch holds at most {MAX_EVENTS_PER_BATCH} events")
        refused = sorted({event.type for event in events} & _GATEWAY_EVENTS)
        if refused:
            raise RemoteEventRefusedError(f"a runner cannot report {', '.join(refused)}")
        async with self._uow:
            session = await self._repos.sessions.get_owned(session_id, user_id)
            if session is None or session.runner_id != runner_id:
                raise RemoteSessionNotFoundError()
            key = await open_session_key(
                self._keys,
                wrapper=session.content_key_wrapper,
                wrapped=session.content_key_wrapped,
                workspace_id=session.workspace_id,
                session_id=session.id,
            )
            return await self._append(session_id, user_id, key, events)

    async def read_events(
        self, user_id: str, session_id: str, *, after: int = 0, limit: int = MAX_EVENTS_PER_READ
    ) -> list[RemoteEvent]:
        async with self._uow:
            session = await self._repos.sessions.get_owned(session_id, user_id)
            if session is None:
                raise RemoteSessionNotFoundError()
            rows = await self._repos.events.list_after(
                session_id, max(after, 0), limit=min(max(limit, 1), MAX_EVENTS_PER_READ)
            )
            if not rows:
                return []
            key = await open_session_key(
                self._keys,
                wrapper=session.content_key_wrapper,
                wrapped=session.content_key_wrapped,
                workspace_id=session.workspace_id,
                session_id=session.id,
            )
            return [
                _EVENT.validate_python(
                    {
                        "schema_version": REMOTE_SCHEMA_VERSION,
                        "event_id": row.event_id,
                        "session_id": session_id,
                        "sequence": row.sequence,
                        "type": row.type,
                        "occurred_at": row.occurred_at,
                        "turn_id": row.turn_id,
                        "payload": unseal(
                            key, row.sealed_payload, session_id=session_id, sequence=row.sequence, event_type=row.type
                        ),
                    }
                )
                for row in rows
            ]

    async def purge_idle(self, retention_days: int) -> int:
        async with self._uow:
            return await self._repos.sessions.delete_idle_since(self._clock() - timedelta(days=retention_days))

    async def _append(self, session_id: str, user_id: str, key: bytes, events: Sequence[RunnerEvent]) -> list[int]:
        session = await self._repos.sessions.lock_owned(session_id, user_id)
        if session is None:
            raise RemoteSessionNotFoundError()
        known = await self._repos.events.sequences_of(session_id, {event.event_id for event in events})
        state = None if session.last_sequence == 0 else RemoteSessionState(session.state)
        sequence = session.last_sequence
        assigned: list[int] = []
        for event in events:
            if event.event_id in known:
                assigned.append(known[event.event_id])
                continue
            sequence += 1
            try:
                envelope = _EVENT.validate_python(
                    {**event.model_dump(), "session_id": session_id, "sequence": sequence}
                )
            except ValidationError as exc:
                fields = sorted({".".join(str(part) for part in error["loc"][1:]) for error in exc.errors()})
                message = f"{event.type} event {event.event_id}: invalid {', '.join(fields)}"
                raise RemoteEventRefusedError(message) from None
            state = next_session_state(state, envelope.type)
            await self._repos.events.add(
                session_id=session_id,
                sequence=sequence,
                event_id=envelope.event_id,
                type=envelope.type,
                turn_id=envelope.turn_id,
                occurred_at=envelope.occurred_at,
                sealed_payload=seal(
                    key,
                    envelope.payload.model_dump(mode="json"),
                    session_id=session_id,
                    sequence=sequence,
                    event_type=envelope.type,
                ),
            )
            known[event.event_id] = sequence
            assigned.append(sequence)
        if state is not None and sequence != session.last_sequence:
            await self._repos.sessions.update(
                session, {"state": state, "last_sequence": sequence, "updated_at": self._clock()}
            )
        return assigned
