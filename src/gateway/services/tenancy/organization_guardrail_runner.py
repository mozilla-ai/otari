"""``create`` and ``evaluate`` are synchronous vendor HTTP calls on a bounded thread pool; a thread
cannot be cancelled, so a late answer is dropped.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import httpx
from any_guardrail import AnyGuardrail, Guardrail, GuardrailName, GuardrailOutput
from any_guardrail.guardrails.openai_moderation.openai_moderation import OpenaiModeration

from gateway.core.env import otari_env
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.log_config import logger
from gateway.repositories.tenancy import OrganizationGuardrailDefinitionRepository
from gateway.services.guardrails import GuardrailsNotReachableError, readable_score
from gateway.services.providers import OwnedEndpointSyncTransport
from gateway.services.tenancy.organization_guardrail_definition_service import (
    build_arguments,
    require_own_credentials,
    stored_arguments_problem,
)
from gateway.services.url_safety import UnresolvableHostError

if TYPE_CHECKING:
    from datetime import datetime

    from gateway.models.guardrails import OrganizationGuardrailDefinition

GUARDRAIL_RUNNER_REFRESH_SECONDS = 30.0

# Small on purpose: a hung vendor must not take threads the rest of the process needs.
_DEFAULT_MAX_THREADS = 4

# Well under the remote path's 30 seconds: a guardrail runs before dispatch, so its deadline is
# caller latency.
_CHECK_TIMEOUT_SECONDS = 10.0

# ``AnyGuardrail.evaluate``'s own parameters: a stored argument of the same name would collide with them.
_EVALUATE_PARAMETERS = frozenset({"guardrail_name", "guardrail", "prompt"})

# Checks share the pool and a timed-out build keeps its thread, so a refresh takes few of them.
_REFRESH_BUILDS_AT_ONCE = 2

# Longer, because `watsonx_guardian` validates its URL over the network inside the constructor.
_BUILD_TIMEOUT_SECONDS = 20.0

# Shorter because somebody is watching the form; running out reports `pending`, and the refresher
# retries with the full deadline.
_WRITE_BUILD_TIMEOUT_SECONDS = 10.0

# A vendor SDK can report an outage as any exception, so a failed build is not held for good.
_FAILED_BUILD_RETRY_SECONDS = 300.0

_T = TypeVar("_T")

BuildState = Literal["built", "failed", "pending"]

_held: dict[tuple[uuid.UUID, uuid.UUID], "_Held"] = {}
# Orders reads of the definitions against what was stored or removed because of them.
_clock = 0
_reads_in_flight: set[int] = set()
_removed: dict[tuple[uuid.UUID, uuid.UUID], int] = {}
_loaded_at: float | None = None
_threads: ThreadPoolExecutor | None = None
# The pool has one thread more than an organization may hold, so one slow vendor cannot fill it.
_places: dict[uuid.UUID | None, asyncio.Semaphore] = {}


@dataclass(frozen=True)
class GuardrailCheck:
    valid: bool
    explanation: str | None
    score: float | None
    categories: tuple[str, ...] = ()
    """The names of the categories the guardrail says fired, unfiltered: the caller holds them to its own rule."""


@dataclass
class _Held:
    """A failure is held so a read can say saved but not running, and is retried after a delay; a
    refusal is held until the definition changes, and an unfinished build is not held at all.
    """

    fingerprint: datetime
    guardrail_name: str
    guardrail: Guardrail | None
    refusal: str | None = None
    failed_at: float | None = None
    """Set for a failure worth retrying, which a refusal under the store's rules is not."""
    stored_at: int = 0
    read_at: int = 0
    """The mark of the newest read that found this definition enabled, so an older read cannot remove it."""

    def is_current(self, fingerprint: datetime) -> bool:
        if self.fingerprint != fingerprint:
            return False
        return self.failed_at is None or time.monotonic() - self.failed_at < _FAILED_BUILD_RETRY_SECONDS


class OrganizationGuardrailHandle:
    def __init__(
        self,
        definition_id: uuid.UUID,
        guardrail_name: GuardrailName,
        guardrail: Guardrail,
        *,
        organization_id: uuid.UUID | None = None,
        fingerprint: datetime | None = None,
    ) -> None:
        self._definition_id = definition_id
        self._organization_id = organization_id
        self._guardrail_name = guardrail_name
        self._guardrail = guardrail
        self._fingerprint = fingerprint

    @property
    def identity(self) -> str | None:
        if self._fingerprint is None:
            return None
        return f"definition:{self._definition_id}:{self._fingerprint.isoformat()}"

    async def check(self, prompt: str, /, **validate_kwargs: Any) -> GuardrailCheck:
        """Every failure becomes `GuardrailsNotReachableError` so fail-open and fail-closed handling
        matches the remote path.
        """
        arguments = {key: value for key, value in validate_kwargs.items() if key not in _EVALUATE_PARAMETERS}
        try:
            output = await _in_a_thread(
                lambda: AnyGuardrail.evaluate(self._guardrail_name, self._guardrail, prompt, **arguments),
                organization_id=self._organization_id,
                seconds=_CHECK_TIMEOUT_SECONDS,
            )
        except Exception as exc:  # noqa: BLE001 - see the module docstring: the message is never logged
            raise GuardrailsNotReachableError(
                f"guardrail definition {self._definition_id} failed to run: {type(exc).__name__}",
                public_detail="guardrail could not be evaluated",
            ) from exc

        # ``evaluate`` can return a list, which no definable guardrail does for one prompt, so it is
        # refused rather than hiding verdicts behind the first.
        if not isinstance(output, GuardrailOutput):
            raise GuardrailsNotReachableError(
                f"guardrail definition {self._definition_id} returned {type(output).__name__}, not one verdict",
                public_detail="guardrail could not be evaluated",
            )
        # Only a category the guardrail decided fired: ``triggered`` is None where it reports a
        # score and no verdict.
        return GuardrailCheck(
            valid=output.valid,
            explanation=output.explanation,
            score=readable_score(output.score),
            categories=tuple(category.name for category in output.categories if category.triggered is True),
        )


def handle(organization_id: uuid.UUID, definition_id: uuid.UUID) -> OrganizationGuardrailHandle | None:
    entry = _held.get((organization_id, definition_id))
    if entry is None or entry.guardrail is None:
        return None
    return OrganizationGuardrailHandle(
        definition_id,
        GuardrailName(entry.guardrail_name),
        entry.guardrail,
        organization_id=organization_id,
        fingerprint=entry.fingerprint,
    )


def build_state(organization_id: uuid.UUID, definition_id: uuid.UUID, updated_at: datetime) -> BuildState:
    """A worker may hold a guardrail built from arguments the row no longer has, so a held entry
    whose ``updated_at`` fingerprint moved is `pending`.
    """
    entry = _held.get((organization_id, definition_id))
    if entry is None or entry.fingerprint != updated_at:
        return "pending"
    return _state_of(entry)


def build_refusal(organization_id: uuid.UUID, definition_id: uuid.UUID, updated_at: datetime) -> str | None:
    """Only a refusal under the definition store's rules, never a vendor's error, which can repeat
    what it was sent.
    """
    entry = _held.get((organization_id, definition_id))
    if entry is None or entry.fingerprint != updated_at:
        return None
    return entry.refusal


def _state_of(entry: _Held) -> BuildState:
    return "built" if entry.guardrail is not None else "failed"


def reset_guardrail_runner() -> None:
    global _loaded_at, _threads  # noqa: PLW0603

    _held.clear()
    _removed.clear()
    _places.clear()
    _loaded_at = None
    if _threads is not None:
        _threads.shutdown(wait=False, cancel_futures=True)
        _threads = None


async def load_guardrail_runner_at_startup(*, own_credentials_required: bool = False) -> None:
    require_own_credentials(own_credentials_required)
    reset_guardrail_runner()
    try:
        await _refresh_on_a_session_of_its_own()
    except Exception:
        logger.exception("Failed to build organization guardrail definitions; continuing with none held")
        return
    if _held:
        logger.info(
            "Built %d of %d organization guardrail definition(s)",
            sum(1 for entry in _held.values() if entry.guardrail is not None),
            len(_held),
        )


async def run_guardrail_runner_refresher(interval: float = GUARDRAIL_RUNNER_REFRESH_SECONDS) -> None:
    while True:
        await asyncio.sleep(interval)
        try:
            await _refresh_on_a_session_of_its_own()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Organization guardrail rebuild failed; retrying in %ss", interval, exc_info=True)


async def _refresh_on_a_session_of_its_own() -> None:
    async with create_unit_of_work() as uow:
        await refresh_guardrail_runner(uow)


async def rebuild_definition(uow: UnitOfWork, organization_id: uuid.UUID, definition_id: uuid.UUID) -> BuildState:
    """Called after the write commits and never raises, since raising would report a committed save
    as failed.
    """
    with _reading() as read_at:
        try:
            async with uow:
                row = await OrganizationGuardrailDefinitionRepository(uow).get_in_organization(
                    definition_id, organization_id, refresh=True
                )
        except Exception:  # noqa: BLE001 - the write has committed; see the docstring
            logger.warning("Could not reread definition %s to rebuild it; converges on the tick", definition_id)
            return "pending"

        key = (organization_id, definition_id)
        if row is None or not row.enabled:
            _remove(key, read_at=read_at)
            return "pending"

        entry = _held.get(key)
        if entry is not None and entry.is_current(row.updated_at):
            _confirm(entry, read_at)
            return _state_of(entry)

        built = await _build(row, seconds=_WRITE_BUILD_TIMEOUT_SECONDS)
        _apply(key, row.updated_at, built, read_at=read_at)
        return build_state(organization_id, definition_id, row.updated_at)


async def refresh_guardrail_runner(uow: UnitOfWork) -> None:
    """The read's block closes before the first build so no vendor call runs in a transaction."""
    global _loaded_at  # noqa: PLW0603

    with _reading() as read_at:
        async with uow:
            rows = await OrganizationGuardrailDefinitionRepository(uow).list_enabled_in_every_organization()

        enabled = {(row.organization_id, row.id) for row in rows}
        for key in [key for key in _held if key not in enabled]:
            _remove(key, read_at=read_at)

        builds_at_once = asyncio.Semaphore(min(_REFRESH_BUILDS_AT_ONCE, _max_threads()))

        async def converge(row: OrganizationGuardrailDefinition) -> None:
            async with builds_at_once:
                key = (row.organization_id, row.id)
                entry = _held.get(key)
                if entry is not None and entry.is_current(row.updated_at):
                    _confirm(entry, read_at)
                    return
                _apply(key, row.updated_at, await _build(row), read_at=read_at)

        async with asyncio.TaskGroup() as builds:
            for row in rows:
                builds.create_task(converge(row))

    _loaded_at = time.monotonic()


def _tick() -> int:
    global _clock  # noqa: PLW0603

    _clock += 1
    return _clock


@contextmanager
def _reading() -> Iterator[int]:
    """Wraps a read of the definitions and the builds from it, yielding the mark taken before the query."""
    read_at = _tick()
    _reads_in_flight.add(read_at)
    try:
        yield read_at
    finally:
        _reads_in_flight.discard(read_at)
        oldest = min(_reads_in_flight, default=_clock)
        for key in [key for key, removed_at in _removed.items() if removed_at <= oldest]:
            del _removed[key]


def _apply(key: tuple[uuid.UUID, uuid.UUID], version: datetime, built: _Held | None, *, read_at: int) -> None:
    """The newest version wins, for one version a built guardrail beats a failed or unfinished build,
    and a removal beats both. ``built`` is ``None`` for a build that did not finish.
    """
    if _removed.get(key, 0) > read_at:
        return
    held = _held.get(key)
    if held is not None:
        if held.fingerprint == version and held.guardrail is not None:
            _confirm(held, read_at)
            return
        # Versions come from each writer's clock, so they order only reads that overlap: an entry
        # stored before this read began is older than what it saw.
        if held.stored_at > read_at and (held.fingerprint > version or (held.fingerprint == version and built is None)):
            return
        read_at = max(read_at, held.read_at)
    if built is None:
        _held.pop(key, None)
    else:
        _held[key] = replace(built, stored_at=_tick(), read_at=read_at)


def _confirm(entry: _Held, read_at: int) -> None:
    entry.read_at = max(entry.read_at, read_at)


def _remove(key: tuple[uuid.UUID, uuid.UUID], *, read_at: int) -> None:
    """A removal outlives the entry, so a build from an earlier read cannot bring the definition back.
    It carries its read's mark, since a read can be answered after a later one.
    """
    held = _held.get(key)
    if held is not None and held.read_at > read_at:
        return
    _removed[key] = max(_removed.get(key, 0), read_at)
    _held.pop(key, None)


async def _build(definition: OrganizationGuardrailDefinition, *, seconds: float | None = None) -> _Held | None:
    """``None`` means the build timed out and is not held as a failure, so the next tick tries again
    rather than after the retry delay.
    """
    try:
        arguments = build_arguments(definition)
        try:
            problem = await stored_arguments_problem(definition.guardrail_name, arguments)
        except UnresolvableHostError:
            logger.warning(
                "Guardrail %s for definition %s names a host that did not resolve; will retry",
                definition.guardrail_name,
                definition.id,
            )
            return None
        if problem is not None:
            logger.warning(
                "Refusing to build guardrail %s for definition %s: %s",
                definition.guardrail_name,
                definition.id,
                problem,
            )
            return _Held(
                fingerprint=definition.updated_at,
                guardrail_name=definition.guardrail_name,
                guardrail=None,
                refusal=problem,
            )
        deadline = seconds if seconds is not None else _BUILD_TIMEOUT_SECONDS
        guardrail = await _in_a_thread(
            lambda: _create(GuardrailName(definition.guardrail_name), arguments),
            organization_id=definition.organization_id,
            seconds=deadline,
        )
    except TimeoutError:
        logger.warning(
            "Guardrail %s for definition %s did not build within its deadline; will retry",
            definition.guardrail_name,
            definition.id,
        )
        return None
    except Exception as exc:  # noqa: BLE001 - see the module docstring: the message is never logged
        logger.warning(
            "Could not build guardrail %s for definition %s: %s",
            definition.guardrail_name,
            definition.id,
            _safe_reason(exc),
        )
        return _Held(
            fingerprint=definition.updated_at,
            guardrail_name=definition.guardrail_name,
            guardrail=None,
            failed_at=time.monotonic(),
        )
    return _Held(fingerprint=definition.updated_at, guardrail_name=definition.guardrail_name, guardrail=guardrail)


_PINNED_CLIENT_TIMEOUT = httpx.Timeout(60.0, connect=5.0)


def _create(name: GuardrailName, arguments: dict[str, Any]) -> Guardrail:
    """Where the vendor SDK takes an HTTP client it gets :class:`OwnedEndpointSyncTransport`;
    Alinia, Lakera, Patronus and Azure build their own connection.
    """
    if name is GuardrailName.WATSONX_GUARDIAN and arguments.get("url") and "api_client" not in arguments:
        arguments = _watsonx_on_a_pinned_client(arguments)
    guardrail = AnyGuardrail.create(name, **arguments)
    if isinstance(guardrail, OpenaiModeration) and arguments.get("base_url"):
        # Typed for httpx2 only, but the SDK takes an httpx client too (its legacy-client branch).
        # One attempt, since a retry cannot help after the check's deadline has passed.
        guardrail.client = guardrail.client.with_options(
            http_client=_pinned_client(_CHECK_TIMEOUT_SECONDS),  # type: ignore[arg-type]
            timeout=httpx.Timeout(_CHECK_TIMEOUT_SECONDS, connect=5.0),  # type: ignore[arg-type]
            max_retries=0,
        )
    return guardrail


def _pinned_client(total_seconds: float) -> httpx.Client:
    return httpx.Client(
        transport=OwnedEndpointSyncTransport(total_seconds=total_seconds),
        timeout=_PINNED_CLIENT_TIMEOUT,
        follow_redirects=False,
    )


def _watsonx_on_a_pinned_client(arguments: dict[str, Any]) -> dict[str, Any]:
    """A definition naming its own ``url`` must not have the operator's ``WATSONX_*`` variables fill
    a gap and travel there.
    """
    api_key = arguments.get("api_key")
    project_id = arguments.get("project_id")
    space_id = arguments.get("space_id")
    if not api_key or not (project_id or space_id):
        raise ValueError("a watsonx definition that names its url needs its own api_key and project_id or space_id")
    from ibm_watsonx_ai import APIClient, Credentials

    api_client = APIClient(
        Credentials(url=arguments["url"], api_key=api_key),
        project_id=project_id,
        space_id=space_id,
        httpx_client=_pinned_client(_BUILD_TIMEOUT_SECONDS),
    )
    remaining = {k: v for k, v in arguments.items() if k not in {"api_key", "url", "project_id", "space_id"}}
    return {**remaining, "api_client": api_client}


def _safe_reason(exc: BaseException) -> str:
    """`ImportError` is the exception: its message is upstream's constant install hint and names the
    extra the deployment lacks.
    """
    return f"{type(exc).__name__}: {exc}" if isinstance(exc, ImportError) else type(exc).__name__


async def _in_a_thread(call: Callable[[], _T], *, organization_id: uuid.UUID | None, seconds: float) -> _T:
    """A deadline abandons the answer, not the work: the thread runs to the end, and holds its
    place until then.
    """
    loop = asyncio.get_running_loop()
    async with asyncio.timeout(seconds):
        place = _place(organization_id)
        await place.acquire()
        try:
            work: Future[_T] = _thread_pool().submit(call)
        except BaseException:
            place.release()
            raise
        # The thread outlives a caller that stops waiting, and holds the place until it ends.
        work.add_done_callback(lambda _done: _on_the_loop(loop, place.release))
        return await asyncio.wrap_future(work)


def _place(organization_id: uuid.UUID | None) -> asyncio.Semaphore:
    """Made on first use, sized for the pool as it is then."""
    place = _places.get(organization_id)
    if place is None:
        place = asyncio.Semaphore(_max_threads())
        _places[organization_id] = place
    return place


def _on_the_loop(loop: asyncio.AbstractEventLoop, call: Callable[[], None]) -> None:
    try:
        loop.call_soon_threadsafe(call)
    except RuntimeError:
        # The loop is closed: the worker is shutting down, and no place is worth keeping.
        pass


def _max_threads() -> int:
    """Read through ``otari_env`` because this process-global cache has no ``GatewayConfig``;
    startup validation refuses bad values.
    """
    configured = otari_env("GUARDRAIL_THREAD_POOL_SIZE")
    if not configured:
        return _DEFAULT_MAX_THREADS
    try:
        size = int(configured)
    except ValueError:
        logger.warning(
            "OTARI_GUARDRAIL_THREAD_POOL_SIZE=%r is not an integer; using %d",
            configured,
            _DEFAULT_MAX_THREADS,
        )
        return _DEFAULT_MAX_THREADS
    if size < 1:
        logger.warning(
            "OTARI_GUARDRAIL_THREAD_POOL_SIZE=%r is not at least 1; using %d",
            configured,
            _DEFAULT_MAX_THREADS,
        )
        return _DEFAULT_MAX_THREADS
    return size


def _thread_pool() -> ThreadPoolExecutor:
    """Not the default executor that `services/file_extractors` shares through
    ``asyncio.to_thread``: a burst of checks would stall unrelated uploads.
    """
    global _threads  # noqa: PLW0603

    if _threads is None:
        _threads = ThreadPoolExecutor(max_workers=_max_threads() + 1, thread_name_prefix="otari-guardrail")
    return _threads


__all__ = [
    "GUARDRAIL_RUNNER_REFRESH_SECONDS",
    "BuildState",
    "GuardrailCheck",
    "OrganizationGuardrailHandle",
    "build_refusal",
    "build_state",
    "handle",
    "load_guardrail_runner_at_startup",
    "rebuild_definition",
    "refresh_guardrail_runner",
    "reset_guardrail_runner",
    "run_guardrail_runner_refresher",
]
