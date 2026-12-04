"""Leasing one code-execution sandbox to a caller across requests.

A container id (``otari_cntr_…``) names a sandbox this deployment leased on a
caller's behalf. Within one request the tool loop already shares it across
every code call; this module is what lets the *next* request pick it up, so
the files a run wrote, the packages it installed and the variables it set are
still there. It is the gateway's counterpart to Anthropic's ``container`` and
OpenAI's ``code_interpreter`` container: a client reads the id off one
response and sends it with the next.

What the registry decides:

* **Ownership.** A lease is bound to the user and workspace that took it, and
  a resume by anyone else is answered exactly as an unknown id, so an id never
  reveals that another tenant's sandbox exists.
* **Lifetime.** Two clocks. The idle clock restarts on every use and is what
  the provider is told to hold the sandbox for; the hard clock starts at the
  first lease and never restarts, so a client resuming forever still gives the
  sandbox back. Past either, the id is gone.
* **Provider.** A lease belongs to the provider that made it. A deployment
  that switched providers cannot resume the other's sandbox, and is told so
  the same way.
* **Exclusivity.** One request at a time holds a sandbox. Two sharing one
  workspace would interleave their code and each collect the other's files, so
  a resume while another request is running is refused with
  :class:`ContainerBusyError` rather than admitted.

It keeps its rows in the local database. Reclaiming the
sandbox itself is the provider's job, told the idle timeout at release; the
sweep (``container_sweeper``) only drops rows whose clocks ran out.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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

# The gateway's own container ids. OpenAI issues ``cntr_``-prefixed ids and
# Anthropic ``container_``-prefixed ones, so a reserved prefix is what lets an
# id the gateway minted be told from one that names a provider's container.
CONTAINER_ID_PREFIX = "otari_cntr_"
# What a request sends to ask for a sandbox that outlives it, in place of an id
# it does not have yet. OpenAI's own spelling on a ``code_interpreter`` entry is
# the object ``{"type": "auto"}``, which means the same thing.
CONTAINER_AUTO = "auto"
# How long a request's claim on a container lasts before another request may
# take it. The ceiling on a sandbox session's lease
# (``sandbox_backend._MAX_SESSION_TTL_S``), because a request cannot outlive the
# sandbox it is running code in, so nothing legitimate is displaced and a claim
# a crashed gateway never released expires with the lease it was protecting.
CONTAINER_CLAIM_TTL_S = 3600.0


def new_container_id() -> str:
    """A fresh container id, minted once per lease and kept across resumes."""
    return f"{CONTAINER_ID_PREFIX}{uuid.uuid4().hex}"


def requested_container(value: object) -> str | None:
    """What a ``container`` field asks for: an id to resume, ``auto``, or nothing.

    ``auto`` is how a request asks for a sandbox that outlives it, and is what
    OpenAI's ``{"type": "auto"}`` object already means on a ``code_interpreter``
    entry; the string spelling is for the dialects with no object form, which is
    Anthropic's top-level field and the gateway's own entry. An id asks for that
    sandbox back. Absent, which is every request written before this existed,
    asks for neither and gets the sandbox released with the request.
    """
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
    """A ``container`` value only this gateway could have named, or ``None``.

    Which is an id it minted, or its own ``auto`` spelling. Deliberately string
    only: the object form is the provider's own (OpenAI's ``{"type": "auto"}``
    on a ``code_interpreter`` entry), which means something upstream and must
    reach it untouched. A provider's own id is not ours either, and passes.
    """
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if cleaned.lower() == CONTAINER_AUTO or cleaned.startswith(CONTAINER_ID_PREFIX):
        return cleaned
    return None


def _tool_container(tool: object) -> object:
    """The container id a tool the provider runs asks for, in whichever field its vocabulary puts it."""
    if not isinstance(tool, dict):
        return None
    if tool.get("type") == "code_interpreter":
        return tool.get("container")
    # OpenAI's shell tool resumes one through ``environment``, an object whose
    # ``container_id`` is the id and whose other types (``container_auto``,
    # ``local``) mint nothing or name no container at all.
    return _environment_container(tool.get("environment"))


def _environment_container(environment: object) -> object:
    """The ``container_id`` an ``environment`` object names, or ``None`` where it names no container."""
    if isinstance(environment, Mapping) and environment.get("type") == "container_reference":
        return environment.get("container_id")
    return None


def _tool_file_ids(tool: object) -> list[object]:
    """The raw file ids a tool's ``container_auto`` environment mounts, which name files on the provider's account."""
    if not isinstance(tool, dict) or tool.get("type") != "shell":
        return []
    environment = tool.get("environment")
    if not isinstance(environment, Mapping) or environment.get("type") != "container_auto":
        return []
    file_ids = environment.get("file_ids")
    if isinstance(file_ids, str) or not isinstance(file_ids, Sequence):
        return []
    return [file_id for file_id in file_ids if file_id]


def names_provider_file(call_kwargs: Mapping[str, Any]) -> bool:
    """Whether a provider call mounts a file by a raw id on the provider's account.

    That is a ``file_ids`` entry of an OpenAI ``shell`` tool's ``container_auto``
    environment. A file id names a file on the account that uploaded it, so where
    the account is shared, forwarding an id the caller picked reads another
    workspace's file. ``code_interpreter`` mounts files by id too, but its ids are
    copies this gateway makes in the caller's own account.
    """
    return any(_tool_file_ids(tool) for tool in call_kwargs.get("tools") or ())


def names_provider_container(call_kwargs: Mapping[str, Any]) -> bool:
    """Whether a provider call asks the provider to resume a container by id.

    That is Anthropic's top-level ``container``, the ``container`` of an OpenAI
    ``code_interpreter`` tool the provider runs, or the ``container_id`` in the
    ``environment`` of its ``shell`` tool. A container id names an execution
    environment and its files on the *provider account* that minted it, not on an
    Otari tenant, so where that account is shared the id cannot be honored.
    ``auto`` names no container, and an id this gateway minted addresses its own
    sandbox rather than the provider's.

    A replayed input item is not read here: one carries the environment the
    provider answered with, which names no container of the caller's, so
    :func:`without_replayed_container_environment` drops it rather than refusing
    the turn.
    """
    values = [call_kwargs.get("container")]
    values.extend(_tool_container(tool) for tool in call_kwargs.get("tools") or ())
    for value in values:
        asked = requested_container(value)
        if asked is not None and asked != CONTAINER_AUTO and not asked.startswith(CONTAINER_ID_PREFIX):
            return True
    return False


def without_replayed_container_environment(input_data: Any) -> Any:
    """An inbound Responses ``input`` with the container each replayed item names taken off it.

    Continuing a turn means echoing the previous ``response.output`` back, and a
    ``shell_call`` (where the Codex dialect puts a call) or a
    ``code_interpreter_call`` names the container it ran in. That id is the
    provider's, so sending it back asks the provider's account, which a shared one
    cannot honor on the caller's behalf; the item says where the earlier call ran,
    not where this one should. Only touches a list, and copies the items it
    rewrites, so what the caller sent is left as it was.
    """
    if not isinstance(input_data, list):
        return input_data
    if not any(isinstance(item, dict) and ("environment" in item or "container_id" in item) for item in input_data):
        return input_data
    # Rebuilt rather than copied on write: a request model's dump may be shared with another model.
    stripped: list[Any] = []
    for item in input_data:
        if isinstance(item, dict) and item.get("type") == "shell_call" and "environment" in item:
            stripped.append({key: value for key, value in item.items() if key != "environment"})
        elif isinstance(item, dict) and item.get("type") == "code_interpreter_call" and "container_id" in item:
            stripped.append({key: value for key, value in item.items() if key != "container_id"})
        else:
            stripped.append(item)
    return stripped


class ContainerNotFoundError(LookupError):
    """The container is unknown, expired, another tenant's, or another provider's.

    One error for all four on purpose: telling them apart would tell a caller
    which ids exist.
    """


class ContainerBusyError(RuntimeError):
    """The container is this caller's, and another of their requests is using it.

    Distinct from unknown because the answer is different: the id is good and
    retrying works, where an unknown id has to be dropped. Only reachable for a
    container the caller owns, so it reveals nothing about anyone else's.
    """


@dataclass(frozen=True)
class ContainerLease:
    """One held sandbox: the id a client resumes it by and what it maps to.

    ``provider_session_id`` is the provider's own handle, the one the port
    resumes. ``expires_at`` is the idle clock and ``hard_expires_at`` the hard
    one, both as reported to the client; the sandbox may in fact live a little
    longer, never shorter.
    """

    container_id: str
    provider: str
    provider_session_id: str
    expires_at: datetime
    hard_expires_at: datetime
    #: The image the sandbox was created in, kept across resumes; ``None`` where none was asked for or recorded.
    image: str | None = None


class SandboxContainers(Protocol):
    """What the sandbox backend needs to hold a session past its request.

    Implemented by :class:`SandboxContainerRegistry`; a Protocol so the backend
    does not depend on the database-backed one and a test can hand it a stub.
    """

    def keep_alive_s(self, resumed: ContainerLease | None) -> float:
        """How long the provider should hold the session after this request."""
        ...

    def lease(
        self, container_id: str, provider_session_id: str, *, resumed: ContainerLease | None, image: str | None
    ) -> ContainerLease:
        """The lease this request holds, with both clocks set from now, in ``resumed``'s image or else ``image``."""
        ...

    async def record(self, lease: ContainerLease) -> None:
        """Persist the lease so the next request can resume it."""
        ...

    async def release(self, container_id: str) -> None:
        """Give back a claim taken at admission that no lease will be recorded against."""
        ...


class SandboxContainerRegistry:
    """The database-backed :class:`SandboxContainers`, scoped to one caller.

    Built per request by the route once the billed user and workspace are
    known. Writes go through the request's Unit of Work, one block each, for
    the reason the file bridge's do: the request session is released before
    the provider is dispatched, so nothing here holds a transaction open while
    code runs.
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
        """Whether this caller could re-enter a container held for them, so holding one is worth it."""
        return self._may_read_stored_files

    def keep_alive_s(self, resumed: ContainerLease | None) -> float:
        # Never past the hard clock, and never so short the provider reclaims
        # the sandbox before the row saying so is written.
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
        """The lease behind ``container_id`` for this caller, claimed for this request.

        Raises :class:`KeyScopeMissingError` when the caller may not read stored files, because a
        container holds what earlier runs staged into it, :class:`ContainerNotFoundError` when the id
        is unknown, expired, another tenant's or another provider's, and :class:`ContainerBusyError`
        when it is this caller's own and another of their requests holds it.

        A row whose clocks ran out is dropped on the way, so the next resume
        does not read it again. Every write lands before either error is raised,
        which is why the block closes first.
        """
        if not container_id.startswith(CONTAINER_ID_PREFIX):
            raise ContainerNotFoundError(container_id)
        if not self._may_read_stored_files:
            raise KeyScopeMissingError(KeyScope.FILES_READ, "resuming a held container")
        now = datetime.now(UTC)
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
            claimed = resumable and await claim_container_row(
                self._uow,
                container_id,
                now=now,
                until=now + timedelta(seconds=CONTAINER_CLAIM_TTL_S),
            )
        if row is None or not resumable:
            raise ContainerNotFoundError(container_id)
        if not claimed:
            raise ContainerBusyError(container_id)
        return _lease_from_row(row)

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

    async def release(self, container_id: str) -> None:
        """Give back a claim this request took and will not record a lease against."""
        async with self._uow:
            await release_container_claim(self._uow, container_id)


def _lease_from_row(row: SandboxContainerRow) -> ContainerLease:
    return ContainerLease(
        container_id=row.id,
        provider=row.provider,
        provider_session_id=row.provider_session_id,
        expires_at=row.expires_at,
        hard_expires_at=row.hard_expires_at,
        image=row.session_image,
    )
