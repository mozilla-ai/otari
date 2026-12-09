"""The guardrails an organization defined, built once per worker and held ready.

The store next door (`organization_guardrail_definition_service`) says what each
check is. This builds it and holds it ready. The request path looks one up by id
through :func:`handle` and runs it (`services/guardrails.py`); nothing here reads
a request or decides what happens to one.

A write asks for two things beyond that. :func:`rebuild_definition` brings this
worker back in step with one row once the write has committed, and
:func:`build_state` says what this worker holds for a given version of a row, so
an admin is told "saved, but not running" rather than being left to find out
from a request that stopped being served.

It lives in this package, and not beside `services/guardrails.py`, because
`org_provider_key_service` here already does this exact job for provider keys: a
process-wide cache, a load at startup and a background refresher. A
`services/guardrails/` package would collide with the module that serves the
remote path, which stays a supported backend and is untouched.

**Three facts about any-guardrail drive the whole design.**

*One: ``create`` and ``evaluate`` are plain synchronous calls.* Both end in a
vendor HTTP request, and `watsonx_guardian` reaches the network inside ``create``
rather than only inside a check. Run either on the event loop and every other
request on this worker stops, so both go to a thread.

*Two: a thread cannot be cancelled.* A build or a check that outruns its deadline
runs to the end and its answer is dropped. Nothing waits on it, which is what
keeps this simple, and it is also why the pool is bounded rather than trusted to
drain: the bound is the backstop a cancellation cannot be.

*Three: ``asyncio.to_thread`` would share the process-wide default executor* with
`services/file_extractors`, so a burst of checks would stall file extraction as
collateral damage. This pool is its own, and small unless a deployment running
many organizations' guardrails raises `guardrail_thread_pool_size`.

**The cache is keyed on the definition, not on the profile an organization
mandates it under.** One definition mandated under three profiles is one entry
and one vendor client, which is the whole return on storing the two separately.

**A refresh is a diff, not a rebuild.** The provider overlay next door reloads
decrypted dictionaries, where this holds constructed vendor clients; rebuilding
all of them twice a minute per worker would do real I/O for nothing. Each entry
carries the row's ``updated_at``, which the column sets on every write, so a tick
builds only what moved or is missing and drops what is gone or disabled.

**There is no lazy build.** A definition this worker does not hold is disabled,
absent, or one that failed to build, and a request cannot tell those apart. A
build while a request waits is the thing the cache exists to prevent.

**A vendor exception's message never reaches a log line.** A vendor SDK
constructor raises whatever it likes and may echo the arguments it was handed,
which are the organization's credentials. What is logged is the guardrail class,
the definition id and the exception's type. Not the definition's name either: an
admin may have typed a credential into it by mistake. The one exception is
`ImportError`, whose text is upstream's own fixed install hint and the only
build failure an operator can act on.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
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

# Same cadence as the provider key overlay, and for the same reason: a write
# refreshes the worker that served it, and this is what carries it to the
# siblings and the other replicas.
GUARDRAIL_RUNNER_REFRESH_SECONDS = 30.0

# Small on purpose. These are vendor HTTP calls, not model loads, and the bound
# is what stops a hung vendor from taking threads the rest of the process needs.
# A deployment that runs many organizations' guardrails raises it with
# `guardrail_thread_pool_size`.
_DEFAULT_MAX_THREADS = 4

# Well under the remote path's 30 seconds. A guardrail runs before a request is
# dispatched, so its deadline is part of the caller's latency rather than a
# backstop on a call already made.
_CHECK_TIMEOUT_SECONDS = 10.0

# Longer, because a build happens off the request path and `watsonx_guardian`
# validates its URL over the network inside the constructor.
_BUILD_TIMEOUT_SECONDS = 20.0

# Shorter than the one above, because somebody pressed Save and is watching the
# form. Running out of it reports `pending` rather than `failed`, and the
# refresher retries with the full deadline, so the only thing a short deadline
# here costs is how soon the answer is certain.
_WRITE_BUILD_TIMEOUT_SECONDS = 10.0

_T = TypeVar("_T")

# What this worker holds for one version of one definition. Not whether the
# guardrail works: a worker answers for itself, and a sibling that has not
# caught up yet says `pending` rather than borrowing this one's answer.
BuildState = Literal["built", "failed", "pending"]

# (organization_id, definition_id) -> what this worker holds for it.
_held: dict[tuple[uuid.UUID, uuid.UUID], "_Held"] = {}
_loaded_at: float | None = None
_threads: ThreadPoolExecutor | None = None


@dataclass(frozen=True)
class GuardrailCheck:
    """One in-process verdict, in the fields the remote path also reports.

    Deliberately not any-guardrail's own `GuardrailOutput`: the caller is
    `services/guardrails`, which knows nothing about this package and must not
    have to import a vendor library to name the answer it already has a shape
    for.
    """

    valid: bool
    explanation: str | None
    score: float | None
    categories: tuple[str, ...] = ()
    """The names of the categories the guardrail says fired, unfiltered: the caller holds them to its own rule."""


@dataclass(frozen=True)
class _Held:
    """One definition this worker has tried to build.

    ``guardrail`` is None when the build failed. A failure is held rather than
    dropped so that a later read can say "saved, but not running" instead of
    leaving a mandated check silently unevaluated, and so the next tick does not
    retry a build that cannot work until the row changes.

    A build that ran out of time is held as neither: see :func:`_build`.
    """

    fingerprint: datetime
    guardrail_name: str
    guardrail: Guardrail | None
    # Set when the build was refused under one of the definition store's rules, which
    # names an argument and never a value, so an admin can be told why.
    refusal: str | None = None


class OrganizationGuardrailHandle:
    """A built guardrail, ready to run, with the deadline and the thread around it."""

    def __init__(
        self,
        definition_id: uuid.UUID,
        guardrail_name: GuardrailName,
        guardrail: Guardrail,
        *,
        fingerprint: datetime | None = None,
    ) -> None:
        self._definition_id = definition_id
        self._guardrail_name = guardrail_name
        self._guardrail = guardrail
        self._fingerprint = fingerprint

    @property
    def identity(self) -> str | None:
        """The version of the definition this guardrail was built from, which decides its verdicts."""
        if self._fingerprint is None:
            return None
        return f"definition:{self._definition_id}:{self._fingerprint.isoformat()}"

    async def check(self, prompt: str, **validate_kwargs: Any) -> GuardrailCheck:
        """Run the guardrail over ``prompt``, in a thread, under a deadline.

        Every failure becomes `GuardrailsNotReachableError`, so an in-process
        guardrail is governed by the same fail-open and fail-closed handling as a
        remote one and the caller needs no second branch. The message names the
        definition and the exception's type and nothing else, because the
        caller's fail-open arm logs it; the public detail is generic, and a
        caller that knows the profile replaces it with one that names it.

        ``validate_kwargs`` are the mandate's own per-check arguments, which the
        remote path sends in its request body, so the same policy field means the
        same thing on both backends. They are not validated against the catalog
        here: an argument this guardrail does not take makes it unevaluable, the
        same as any other failure to run, rather than being refused before the
        deadline that bounds it.
        """
        try:
            output = await _in_a_thread(
                lambda: AnyGuardrail.evaluate(self._guardrail_name, self._guardrail, prompt, **validate_kwargs),
                seconds=_CHECK_TIMEOUT_SECONDS,
            )
        except Exception as exc:  # noqa: BLE001 - see the module docstring: the message is never logged
            raise GuardrailsNotReachableError(
                f"guardrail definition {self._definition_id} failed to run: {type(exc).__name__}",
                public_detail="guardrail could not be evaluated",
            ) from exc

        # `evaluate` returns whatever the guardrail's own `validate` returned, and
        # its type says that can be a list. No guardrail an organization may
        # define returns one for a single prompt, so a list is an answer this
        # code does not understand rather than one to take the first element of:
        # picking [0] would hide a per-message verdict set behind a verdict that
        # looks whole. Refusing it puts the request through the caller's
        # mode-aware handling, which is the right posture for "unreadable".
        if not isinstance(output, GuardrailOutput):
            raise GuardrailsNotReachableError(
                f"guardrail definition {self._definition_id} returned {type(output).__name__}, not one verdict",
                public_detail="guardrail could not be evaluated",
            )
        # Only a category the guardrail decided fired: `triggered` is None where it
        # reports a score and no verdict, which says nothing about why it flagged.
        return GuardrailCheck(
            valid=output.valid,
            explanation=output.explanation,
            score=readable_score(output.score),
            categories=tuple(category.name for category in output.categories if category.triggered is True),
        )


def handle(organization_id: uuid.UUID, definition_id: uuid.UUID) -> OrganizationGuardrailHandle | None:
    """The built guardrail for this definition, or None when this worker holds none.

    A plain dictionary lookup. None covers every reason at once, which is the
    right shape: disabled, deleted and failed to build are one answer to a
    request, and the caller has to treat them alike.
    """
    entry = _held.get((organization_id, definition_id))
    if entry is None or entry.guardrail is None:
        return None
    return OrganizationGuardrailHandle(
        definition_id, GuardrailName(entry.guardrail_name), entry.guardrail, fingerprint=entry.fingerprint
    )


def build_state(organization_id: uuid.UUID, definition_id: uuid.UUID, updated_at: datetime) -> BuildState:
    """What this worker holds for the version of the definition stamped ``updated_at``.

    Separate from :func:`handle` because the two audiences differ: a request only
    needs to know whether a check can run, while an admin reading their own row
    needs "saved, but not running" told apart from "not saved here yet".

    The stamp is the whole point and not a convenience. This worker may hold a
    guardrail built from arguments the row no longer has, and answering "built"
    for it would report the health of a definition nobody is looking at. A held
    entry whose fingerprint has moved on is therefore `pending`, which is also
    what a worker says while it catches up with a write another one served.
    """
    entry = _held.get((organization_id, definition_id))
    if entry is None or entry.fingerprint != updated_at:
        return "pending"
    return _state_of(entry)


def build_refusal(organization_id: uuid.UUID, definition_id: uuid.UUID, updated_at: datetime) -> str | None:
    """Why this worker refused to build the version of the definition stamped ``updated_at``, if it did.

    Only a refusal under one of the definition store's rules, never a vendor's
    error, which can repeat what it was sent.
    """
    entry = _held.get((organization_id, definition_id))
    if entry is None or entry.fingerprint != updated_at:
        return None
    return entry.refusal


def _state_of(entry: _Held) -> BuildState:
    """The two answers a held entry can give. Never `pending`: it is held."""
    return "built" if entry.guardrail is not None else "failed"


def runner_is_stale(ttl: float = GUARDRAIL_RUNNER_REFRESH_SECONDS) -> bool:
    """Whether the cache has never loaded or has outlived ``ttl``."""
    return _loaded_at is None or (time.monotonic() - _loaded_at) >= ttl


def reset_guardrail_runner() -> None:
    """Drop everything held and give the threads back (shutdown, tests).

    The pool is rebuilt on the next call rather than kept, because this also runs
    between two lifespans of the same app object in the test suite, and a pool
    that outlived the shutdown that dropped its guardrails would be holding
    threads for work nothing can ask for any more.
    """
    global _loaded_at, _threads  # noqa: PLW0603

    _held.clear()
    _loaded_at = None
    if _threads is not None:
        _threads.shutdown(wait=False, cancel_futures=True)
        _threads = None


async def load_guardrail_runner_at_startup(*, own_credentials_required: bool = False) -> None:
    """Build what this worker will serve, before it serves anything.

    ``own_credentials_required`` is ``organization_guardrails_need_own_credentials``,
    which every definition is judged by from here on, whether written or built.

    A failure is logged rather than raised, the posture
    `load_org_provider_keys_at_startup` takes: an organization's guardrails are
    additive to the deployment's own, and a gateway that boots holding none is
    better than one that refuses to boot because a vendor's constructor did.
    """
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
    """Rebuild what moved, forever, so another worker's write arrives here too.

    Every error is swallowed and retried on the next tick, so a database blip
    cannot kill the refresher and freeze what this worker holds. Cancelled at
    shutdown.
    """
    while True:
        await asyncio.sleep(interval)
        try:
            await _refresh_on_a_session_of_its_own()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Organization guardrail rebuild failed; retrying in %ss", interval, exc_info=True)


async def _refresh_on_a_session_of_its_own() -> None:
    """What the startup load and the refresher call: a refresh with nothing shared.

    Split from the refresh itself so the read can be pointed at a caller's Unit
    of Work, which is what a test does and what a write path that rebuilds one
    entry will want.
    """
    async with create_unit_of_work() as uow:
        await refresh_guardrail_runner(uow)


async def rebuild_definition(uow: UnitOfWork, organization_id: uuid.UUID, definition_id: uuid.UUID) -> BuildState:
    """Bring this worker back in step with one definition's row, and say what it holds.

    What a write calls once its transaction has committed. The row is the truth
    and this cache is a copy of it, so the write is never rolled back for a
    build: the outcome is reported instead, and an admin learns at the moment
    they pressed Save that a definition saved but is not running.

    One row rather than :func:`refresh_guardrail_runner`'s whole pass, because a
    write is about one definition and an unrelated organization's slow vendor
    has no business inside somebody's PATCH. It also builds under the shorter
    deadline for the same reason.

    A row that is gone or disabled drops what was held, which is what stops a
    guardrail on the worker that served the write rather than thirty seconds
    later. Every other worker converges on the refresher's tick, so the answer
    here is this worker's and is honest only about this worker.

    Nothing here is raised at the caller. The write it follows has already
    committed, so failing it would report a save that happened as one that did
    not; an unreadable row answers `pending` and the refresher catches up. It is
    the posture `routes/providers.py::_apply_write` takes after a credential
    write, for the same reason.
    """
    try:
        async with uow:
            row = await OrganizationGuardrailDefinitionRepository(uow).get_in_organization(
                definition_id, organization_id
            )
    except Exception:  # noqa: BLE001 - the write has committed; see the docstring
        logger.warning("Could not reread definition %s to rebuild it; converges on the tick", definition_id)
        return "pending"

    key = (organization_id, definition_id)
    if row is None or not row.enabled:
        _held.pop(key, None)
        return "pending"

    entry = _held.get(key)
    if entry is not None and entry.fingerprint == row.updated_at:
        return _state_of(entry)

    built = await _build(row, seconds=_WRITE_BUILD_TIMEOUT_SECONDS)
    if built is None:
        _held.pop(key, None)
        return "pending"
    _held[key] = built
    return _state_of(built)


async def refresh_guardrail_runner(uow: UnitOfWork) -> None:
    """Read every enabled definition and build the ones this worker does not hold.

    The read is one query and its block closes before the first build, so no
    vendor call is ever made with a database transaction open. The rows outlive
    it because the session factory sets ``expire_on_commit=False`` and this
    table declares no relationship, so nothing here loads lazily.
    """
    global _loaded_at  # noqa: PLW0603

    async with uow:
        rows = await OrganizationGuardrailDefinitionRepository(uow).list_enabled_in_every_organization()

    rebuilt: dict[tuple[uuid.UUID, uuid.UUID], _Held] = {}
    for row in rows:
        key = (row.organization_id, row.id)
        entry = _held.get(key)
        if entry is not None and entry.fingerprint == row.updated_at:
            rebuilt[key] = entry
            continue
        # A build that did not finish is left out rather than recorded, which is
        # what makes the next tick try it again. Dropping any older entry with
        # it is deliberate: the row moved, so what this worker held was built
        # from arguments the row no longer has.
        built = await _build(row)
        if built is not None:
            rebuilt[key] = built

    _held.clear()
    _held.update(rebuilt)
    _loaded_at = time.monotonic()


async def _build(definition: OrganizationGuardrailDefinition, *, seconds: float | None = None) -> _Held | None:
    """Construct one definition's guardrail, or say what this worker learned instead.

    One row this deployment cannot build must not cost the others theirs, so a
    failure is returned as a state a later read reports rather than raised at
    whoever asked for the refresh.

    ``None`` is the third answer and not a failure: the build did not finish
    inside its deadline, so nothing was learned about the definition. A failure
    is held until the row changes, deliberately, so recording a deadline as one
    would take the definition out of service until an admin edited it. The
    caller leaves the entry unheld and tries again.

    ``seconds`` overrides the deadline for a caller somebody is waiting on.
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
            # A row saved before the rule it breaks existed: refused here, not dialed.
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
        guardrail = await _in_a_thread(
            lambda: _create(GuardrailName(definition.guardrail_name), arguments),
            seconds=seconds if seconds is not None else _BUILD_TIMEOUT_SECONDS,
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
        return _Held(fingerprint=definition.updated_at, guardrail_name=definition.guardrail_name, guardrail=None)
    return _Held(fingerprint=definition.updated_at, guardrail_name=definition.guardrail_name, guardrail=guardrail)


# What a pinned vendor client waits for, matching the vendor SDKs' own order of magnitude.
_PINNED_CLIENT_TIMEOUT = httpx.Timeout(60.0, connect=5.0)


def _create(name: GuardrailName, arguments: dict[str, Any]) -> Guardrail:
    """Build a definition's guardrail, dialing an address the definition names through the pinned client.

    An organization admin wrote that address, so where the vendor's SDK takes an
    HTTP client it gets :class:`OwnedEndpointSyncTransport`: every request
    resolves the host again, refuses it unless every address is public, connects
    to the address it checked and follows no redirect. watsonx takes a prebuilt
    ``APIClient``, which sends its sign-in, project lookup and detection through
    the client it is given; OpenAI moderation's client is rebuilt on one with
    ``with_options``. The other vendors that take an address (Alinia, Lakera,
    Patronus, Azure Prompt Shields, Azure Content Safety) build their own
    connection, follow redirects and expose no client to hand over, so their
    address is held to the vendor's own hosts instead, when saved and again by
    the stored-row check before this runs. An address the operator's environment
    supplies is not the tenant's, and is left as the vendor reads it.
    """
    if name is GuardrailName.WATSONX_GUARDIAN and arguments.get("url") and "api_client" not in arguments:
        arguments = _watsonx_on_a_pinned_client(arguments)
    guardrail = AnyGuardrail.create(name, **arguments)
    if isinstance(guardrail, OpenaiModeration) and arguments.get("base_url"):
        # Typed for httpx2 only, but the SDK takes an httpx client as well (its legacy-client branch).
        guardrail.client = guardrail.client.with_options(http_client=_pinned_client())  # type: ignore[arg-type]
    return guardrail


def _pinned_client() -> httpx.Client:
    return httpx.Client(transport=OwnedEndpointSyncTransport(), timeout=_PINNED_CLIENT_TIMEOUT, follow_redirects=False)


def _watsonx_on_a_pinned_client(arguments: dict[str, Any]) -> dict[str, Any]:
    """``arguments`` with watsonx's credentials turned into an ``APIClient`` on the pinned client.

    From the definition alone: it names its own ``url``, so the operator's
    ``WATSONX_*`` variables must not fill a gap and travel there. The stored-row
    check refuses such a definition before this runs; this refuses it again.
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
        httpx_client=_pinned_client(),
    )
    remaining = {k: v for k, v in arguments.items() if k not in {"api_key", "url", "project_id", "space_id"}}
    return {**remaining, "api_client": api_client}


def _safe_reason(exc: BaseException) -> str:
    """What may be said about a failure, which is its type and almost never its text.

    `ImportError` is the exception. Its message is upstream's own constant install
    hint, it names the extra a deployment is missing rather than anything the
    organization supplied, and it is the one build failure an operator can fix.
    """
    return f"{type(exc).__name__}: {exc}" if isinstance(exc, ImportError) else type(exc).__name__


async def _in_a_thread(call: Callable[[], _T], *, seconds: float) -> _T:
    """Run a blocking any-guardrail call on this module's own threads, under a deadline.

    A deadline that passes abandons the answer, it does not stop the work: the
    thread runs to the end and its result is dropped. That is what the bound on
    the pool is for, and why nothing here treats a timeout as having freed a
    thread.
    """
    loop = asyncio.get_running_loop()
    return await asyncio.wait_for(loop.run_in_executor(_thread_pool(), call), seconds)


def _max_threads() -> int:
    """How wide the pool is, from the environment, defaulting to `_DEFAULT_MAX_THREADS`.

    Read through ``otari_env`` rather than a ``GatewayConfig``, which this module
    has nowhere to take one from: it is a process-global cache reached from a
    lifespan worker and from a write, and neither hands it a config. That is what
    ``ENV_BRIDGED_FIELDS`` is for, so a value set in ``config.yml`` arrives here
    as ``OTARI_GUARDRAIL_THREAD_POOL_SIZE``.

    Startup validation has already refused a value that is not an integer or is
    below one, so reaching either branch below means the variable was set in the
    environment around this process rather than through the config. Say so and
    carry on: a malformed pool size is not a reason to stop building guardrails.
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
    """This module's executor, built on first use.

    Not the process-wide default one, which `services/file_extractors` shares
    through ``asyncio.to_thread``: a burst of guardrail checks saturating it
    would stall an unrelated upload's text extraction.
    """
    global _threads  # noqa: PLW0603

    if _threads is None:
        _threads = ThreadPoolExecutor(max_workers=_max_threads(), thread_name_prefix="otari-guardrail")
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
    "runner_is_stale",
]
