"""Ownership mismatch answers as an unknown id, and one request at a time holds a sandbox, so
concurrent runs cannot collect each other's files.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.api_keys_exceptions import KeyScopeMissingError
from gateway.repositories.code_execution import (
    SandboxContainerRow,
    claim_container_row,
    delete_container_rows,
    get_container_row,
    release_container_claim,
    upsert_container_row,
)
from gateway.types.key_scope import KeyScope

# OpenAI issues ``cntr_`` ids and Anthropic ``container_`` ones, so a reserved prefix tells a
# gateway-minted id from a provider's.
CONTAINER_ID_PREFIX = "otari_cntr_"
# OpenAI's own spelling on a ``code_interpreter`` entry is the object ``{"type": "auto"}``, which
# means the same thing.
CONTAINER_AUTO = "auto"
# Equals the session lease ceiling (``_MAX_SESSION_TTL_S``), so a claim a crashed gateway never
# released expires with its lease.
CONTAINER_CLAIM_TTL_S = 3600.0


def new_container_id() -> str:
    return f"{CONTAINER_ID_PREFIX}{uuid.uuid4().hex}"


def requested_container(value: object) -> str | None:
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return None
        return CONTAINER_AUTO if cleaned.lower() == CONTAINER_AUTO else cleaned
    if isinstance(value, dict):
        nested = value.get("id")
        if isinstance(nested, str) and nested.strip():
            return nested.strip()
        kind = value.get("type")
        return CONTAINER_AUTO if isinstance(kind, str) and kind.strip().lower() == CONTAINER_AUTO else None
    return None


def gateway_container_value(raw: object) -> str | None:
    """Deliberately string only: the object form is the provider's own and must reach it untouched."""
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if cleaned.lower() == CONTAINER_AUTO or cleaned.startswith(CONTAINER_ID_PREFIX):
        return cleaned
    return None


def _tool_container(tool: object) -> object:
    if not isinstance(tool, dict):
        return None
    if tool.get("type") == "code_interpreter":
        return tool.get("container")
    # OpenAI's shell tool resumes through ``environment``; only ``container_id`` names a container,
    # ``container_auto`` and ``local`` name none.
    return _environment_container(tool.get("environment"))


def _environment_container(environment: object) -> object:
    if isinstance(environment, Mapping) and environment.get("type") == "container_reference":
        return environment.get("container_id")
    return None


def _tool_mounted_ids(tool: object) -> list[object]:
    if not isinstance(tool, dict) or tool.get("type") != "shell":
        return []
    environment = tool.get("environment")
    if not isinstance(environment, Mapping) or environment.get("type") != "container_auto":
        return []
    file_ids = environment.get("file_ids")
    mounted = [] if isinstance(file_ids, str) or not isinstance(file_ids, Sequence) else [i for i in file_ids if i]
    skills = environment.get("skills")
    if isinstance(skills, str) or not isinstance(skills, Sequence):
        return mounted
    return mounted + [
        skill.get("skill_id")
        for skill in skills
        if isinstance(skill, Mapping) and skill.get("type") == "skill_reference" and skill.get("skill_id")
    ]


def _requested_skills(value: object) -> list[object]:
    """Anthropic's container object mounts the skills named in it; ``anthropic`` ones are the provider's own."""
    if not isinstance(value, Mapping):
        return []
    skills = value.get("skills")
    if isinstance(skills, Mapping) or not isinstance(skills, Sequence) or isinstance(skills, str):
        return []
    return [
        skill.get("skill_id")
        for skill in skills
        if isinstance(skill, Mapping) and skill.get("type") != "anthropic" and skill.get("skill_id")
    ]


def names_provider_container(call_kwargs: Mapping[str, Any]) -> bool:
    """Provider-side container, file and skill ids name state on the provider's account, so where
    that account is shared the id cannot be honored.
    """
    container = call_kwargs.get("container")
    if _requested_skills(container):
        return True
    values = [container]
    tools = call_kwargs.get("tools") or ()
    values.extend(_tool_container(tool) for tool in tools)
    for value in values:
        asked = requested_container(value)
        if asked is not None and asked != CONTAINER_AUTO and not asked.startswith(CONTAINER_ID_PREFIX):
            return True
    return any(_tool_mounted_ids(tool) for tool in tools)


class ContainerNotFoundError(LookupError):
    """One error covers unknown, expired, another tenant's and another provider's, so a caller
    cannot tell which ids exist.
    """


class ContainerBusyError(RuntimeError):
    """Distinct from unknown because the id is good and retrying works; only reachable for the
    caller's own container.
    """


@dataclass(frozen=True)
class ContainerLease:
    """The sandbox may live a little longer than ``expires_at`` and ``hard_expires_at`` report,
    never shorter.
    """

    container_id: str
    provider: str
    provider_session_id: str
    expires_at: datetime
    hard_expires_at: datetime
    image: str | None = None
    # The claim a resume took; releasing compares it so a lapsed claim never clears a successor's.
    claimed_until: datetime | None = None


class SandboxContainers(Protocol):
    def keep_alive_s(self, resumed: ContainerLease | None) -> float: ...

    def lease(
        self, container_id: str, provider_session_id: str, *, resumed: ContainerLease | None, image: str | None
    ) -> ContainerLease: ...

    async def record(self, lease: ContainerLease) -> None: ...

    async def release(self, lease: ContainerLease) -> None: ...


class SandboxContainerRegistry:
    """Writes go through the request's Unit of Work, one block each, because the request session is
    released before the provider is dispatched.
    """

    def __init__(
        self,
        *,
        uow: UnitOfWork,
        user_id: str,
        workspace_id: uuid.UUID,
        may_read_stored_files: bool,
        provider: str,
        idle_ttl_s: int,
        max_lifetime_s: int,
    ) -> None:
        self._uow = uow
        self._user_id = user_id
        self._workspace_id = workspace_id
        self._may_read_stored_files = may_read_stored_files
        self._provider = provider
        self._idle_ttl_s = idle_ttl_s
        self._max_lifetime_s = max_lifetime_s

    @property
    def caller_may_resume(self) -> bool:
        return self._may_read_stored_files

    def keep_alive_s(self, resumed: ContainerLease | None) -> float:
        # Never past the hard clock, and never so short the provider reclaims the sandbox before the
        # row saying so is written.
        if resumed is None:
            return float(self._idle_ttl_s)
        remaining = (resumed.hard_expires_at - datetime.now(UTC)).total_seconds()
        return max(1.0, min(float(self._idle_ttl_s), remaining))

    def lease(
        self, container_id: str, provider_session_id: str, *, resumed: ContainerLease | None, image: str | None
    ) -> ContainerLease:
        now = datetime.now(UTC)
        hard = resumed.hard_expires_at if resumed is not None else now + timedelta(seconds=self._max_lifetime_s)
        return ContainerLease(
            container_id=container_id,
            provider=self._provider,
            provider_session_id=provider_session_id,
            expires_at=min(now + timedelta(seconds=self._idle_ttl_s), hard),
            hard_expires_at=hard,
            image=resumed.image if resumed is not None else image,
        )

    async def resolve(self, container_id: str) -> ContainerLease:
        """Every write lands before either error is raised, which is why the block closes first."""
        if not container_id.startswith(CONTAINER_ID_PREFIX):
            raise ContainerNotFoundError(container_id)
        if not self._may_read_stored_files:
            raise KeyScopeMissingError(KeyScope.FILES_READ, "resuming a held container")
        now = datetime.now(UTC)
        until = now + timedelta(seconds=CONTAINER_CLAIM_TTL_S)
        async with self._uow:
            row = await get_container_row(self._uow, container_id)
            expired = row is not None and (row.expires_at <= now or row.hard_expires_at <= now)
            if expired:
                await delete_container_rows(self._uow, [container_id])
            resumable = (
                row is not None
                and not expired
                and row.user_id == self._user_id
                and row.workspace_id == self._workspace_id
                and row.provider == self._provider
            )
            claimed = resumable and await claim_container_row(self._uow, container_id, now=now, until=until)
        if row is None or not resumable:
            raise ContainerNotFoundError(container_id)
        if not claimed:
            raise ContainerBusyError(container_id)
        return replace(_lease_from_row(row), claimed_until=until)

    async def record(self, lease: ContainerLease) -> None:
        now = datetime.now(UTC)
        async with self._uow:
            await upsert_container_row(
                self._uow,
                SandboxContainerRow(
                    id=lease.container_id,
                    user_id=self._user_id,
                    workspace_id=self._workspace_id,
                    provider=lease.provider,
                    provider_session_id=lease.provider_session_id,
                    created_at=now,
                    last_used_at=now,
                    expires_at=lease.expires_at,
                    hard_expires_at=lease.hard_expires_at,
                    session_image=lease.image,
                ),
            )

    async def forget(self, container_id: str) -> None:
        async with self._uow:
            await delete_container_rows(self._uow, [container_id])

    async def release(self, lease: ContainerLease) -> None:
        if lease.claimed_until is None:
            return
        async with self._uow:
            await release_container_claim(self._uow, lease.container_id, claimed_until=lease.claimed_until)


def _lease_from_row(row: SandboxContainerRow) -> ContainerLease:
    return ContainerLease(
        container_id=row.id,
        provider=row.provider,
        provider_session_id=row.provider_session_id,
        expires_at=row.expires_at,
        hard_expires_at=row.hard_expires_at,
        image=row.session_image,
    )
