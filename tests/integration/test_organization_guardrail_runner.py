"""What the guardrail runner holds after a refresh, and what a second refresh redoes.

The build of one definition is covered next door in
`tests/unit/test_organization_guardrail_runner.py`. What needs rows, and so
needs to be here, is the diff: which entries survive a tick untouched, which are
rebuilt, and which are dropped. That is the part that decides whether a worker
does real vendor I/O twice a minute or almost none.

any-guardrail is stubbed. A build here is a counter, so "was this rebuilt" is a
question the test can actually ask.
"""

from __future__ import annotations

import asyncio
import ipaddress
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from any_guardrail import GuardrailName
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.guardrails import OrganizationGuardrailDefinition
from gateway.models.tenancy import Organization
from gateway.repositories.tenancy import OrganizationGuardrailDefinitionRepository, OrganizationRepository
from gateway.services.tenancy import organization_guardrail_runner as runner

pytestmark = pytest.mark.asyncio

# A public IP literal, so nothing here depends on a resolver.
VENDOR_ENDPOINT = "https://api.lakera.ai/v2/guard"


@pytest.fixture(autouse=True)
def _vendor_hosts_resolve_publicly(monkeypatch: pytest.MonkeyPatch) -> None:
    """The definitions here name Lakera's own host, which a build checks again; no test here should need DNS."""

    async def public(_host: str) -> list[object]:
        return [ipaddress.ip_address("93.184.216.34")]

    monkeypatch.setattr("gateway.services.url_safety._resolve_all_async", public)


@pytest.fixture(autouse=True)
def _empty_runner() -> Any:
    runner.reset_guardrail_runner()
    yield
    runner.reset_guardrail_runner()


class _Built:
    """One constructed guardrail. Identity is what the diff test compares."""


@pytest.fixture
def builds(monkeypatch: pytest.MonkeyPatch) -> list[GuardrailName]:
    """Replace any-guardrail with a stub, returning the log of builds it did."""
    done: list[GuardrailName] = []

    class _Stub:
        @staticmethod
        def create(guardrail_name: GuardrailName, **_kwargs: Any) -> Any:
            done.append(guardrail_name)
            return _Built()

    monkeypatch.setattr(runner, "AnyGuardrail", _Stub)
    return done


async def _organization(db: AsyncSession, *, slug: str) -> Organization:
    return await OrganizationRepository(db).create_organization(name=slug.title(), slug=slug, created_by_user_id=None)


async def _definition(
    db: AsyncSession, organization: Organization, *, name: str, enabled: bool = True, endpoint: str = VENDOR_ENDPOINT
) -> OrganizationGuardrailDefinition:
    definition = OrganizationGuardrailDefinition(
        organization_id=organization.id,
        name=name,
        guardrail_name="lakera_guard",
        # The key in the plain column, which a build reads the same way: a definition naming its
        # own endpoint has to carry its own key.
        create_kwargs={"endpoint": endpoint, "api_key": "lakera-key"},
        encrypted_create_secrets=None,
        enabled=enabled,
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )
    db.add(definition)
    await db.flush()
    return definition


async def _refresh(db: AsyncSession) -> None:
    await runner.refresh_guardrail_runner(UnitOfWork(db))


async def test_a_refresh_holds_every_organizations_enabled_definitions(
    async_db: AsyncSession, builds: list[GuardrailName]
) -> None:
    """One pass over the deployment, and the disabled row is not built at all."""
    first = await _organization(async_db, slug="runner-holds-one")
    second = await _organization(async_db, slug="runner-holds-two")
    held = await _definition(async_db, first, name="held")
    off = await _definition(async_db, first, name="off", enabled=False)
    elsewhere = await _definition(async_db, second, name="held")

    await _refresh(async_db)

    assert runner.build_state(first.id, held.id, held.updated_at) == "built"
    assert runner.build_state(second.id, elsewhere.id, elsewhere.updated_at) == "built"
    assert runner.build_state(first.id, off.id, off.updated_at) == "pending"
    assert len(builds) == 2


async def test_a_second_refresh_rebuilds_nothing_that_did_not_move(
    async_db: AsyncSession, builds: list[GuardrailName]
) -> None:
    """The whole point of the fingerprint. Twice a minute, per worker, forever."""
    organization = await _organization(async_db, slug="runner-steady")
    definition = await _definition(async_db, organization, name="held")

    await _refresh(async_db)
    first_object = runner._held[(organization.id, definition.id)].guardrail
    await _refresh(async_db)

    assert len(builds) == 1
    assert runner._held[(organization.id, definition.id)].guardrail is first_object


async def test_a_definition_that_was_written_to_is_rebuilt(async_db: AsyncSession, builds: list[GuardrailName]) -> None:
    """``updated_at`` carries every write, so the fingerprint needs no second column."""
    organization = await _organization(async_db, slug="runner-edited")
    definition = await _definition(async_db, organization, name="held")

    await _refresh(async_db)
    definition.updated_at = definition.updated_at + timedelta(seconds=1)
    await async_db.flush()
    await _refresh(async_db)

    assert len(builds) == 2


async def test_a_definition_that_was_disabled_is_dropped(async_db: AsyncSession, builds: list[GuardrailName]) -> None:
    """A kill switch that left the built client in memory would not be one."""
    organization = await _organization(async_db, slug="runner-disabled")
    definition = await _definition(async_db, organization, name="held")

    await _refresh(async_db)
    definition.enabled = False
    await async_db.flush()
    await _refresh(async_db)

    assert runner.handle(organization.id, definition.id) is None
    assert runner.build_state(organization.id, definition.id, definition.updated_at) == "pending"


async def test_a_definition_that_was_deleted_is_dropped(async_db: AsyncSession, builds: list[GuardrailName]) -> None:
    """Nothing points at it any more, so nothing should hold its vendor client."""
    organization = await _organization(async_db, slug="runner-deleted")
    definition = await _definition(async_db, organization, name="held")
    definition_id = definition.id

    await _refresh(async_db)
    await async_db.delete(definition)
    await async_db.flush()
    await _refresh(async_db)

    assert runner.build_state(organization.id, definition_id, datetime.now(UTC)) == "pending"


async def test_one_row_that_will_not_build_does_not_cost_the_others_theirs(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The posture that matters at startup: a bad row must not take the boot down."""
    organization = await _organization(async_db, slug="runner-mixed")
    good = await _definition(async_db, organization, name="good")
    bad = await _definition(async_db, organization, name="bad", endpoint="https://93.184.216.35/broken")

    class _Stub:
        @staticmethod
        def create(guardrail_name: GuardrailName, **kwargs: Any) -> Any:
            del guardrail_name
            if kwargs["endpoint"].endswith("/broken"):
                raise RuntimeError("vendor is unhappy")
            return _Built()

    monkeypatch.setattr(runner, "AnyGuardrail", _Stub)

    await _refresh(async_db)

    assert runner.build_state(organization.id, good.id, good.updated_at) == "built"
    assert runner.build_state(organization.id, bad.id, bad.updated_at) == "failed"
    assert runner.handle(organization.id, bad.id) is None


async def test_a_build_that_ran_out_of_time_is_tried_again_on_the_next_tick(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The distinction the deadline exists to make: unfinished is not failed.

    A failed build is held until the row changes, so a timeout recorded as one
    would take a definition out of service until an admin edited it for no
    reason. Nothing is held, and the next tick tries again.
    """
    organization = await _organization(async_db, slug="slow-vendor")
    await _definition(async_db, organization, name="lakera")

    attempts = 0

    def _outlast_the_deadline(guardrail_name: GuardrailName, **_kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            time.sleep(0.5)
        return _Built()

    class _Stub:
        create = staticmethod(_outlast_the_deadline)

    monkeypatch.setattr(runner, "AnyGuardrail", _Stub)
    monkeypatch.setattr(runner, "_BUILD_TIMEOUT_SECONDS", 0.05)

    await _refresh(async_db)
    assert runner._held == {}

    monkeypatch.setattr(runner, "_BUILD_TIMEOUT_SECONDS", 20.0)
    await _refresh(async_db)

    assert len(runner._held) == 1
    assert next(iter(runner._held.values())).guardrail is not None


async def test_a_build_that_failed_is_not_tried_again(async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> None:
    """The other half of the same rule, so the retry above cannot quietly widen."""
    organization = await _organization(async_db, slug="bad-credential")
    await _definition(async_db, organization, name="lakera")

    attempts = 0

    def _explode(_guardrail_name: GuardrailName, **_kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        raise RuntimeError("vendor refused the key")

    class _Stub:
        create = staticmethod(_explode)

    monkeypatch.setattr(runner, "AnyGuardrail", _Stub)

    await _refresh(async_db)
    await _refresh(async_db)

    assert attempts == 1
    assert next(iter(runner._held.values())).guardrail is None


# --------------------------------------------------------------------------- #
# Rebuilding one definition, which is what a write asks for
# --------------------------------------------------------------------------- #


async def test_one_definition_is_rebuilt_without_touching_the_others(
    async_db: AsyncSession, builds: list[GuardrailName]
) -> None:
    """A write is about one row, and an unrelated organization's vendor is not dialed for it."""
    mine = await _organization(async_db, slug="mine")
    theirs = await _organization(async_db, slug="theirs")
    definition = await _definition(async_db, mine, name="lakera")
    await _definition(async_db, theirs, name="lakera")

    state = await runner.rebuild_definition(UnitOfWork(async_db), mine.id, definition.id)

    assert state == "built"
    assert len(builds) == 1
    assert list(runner._held) == [(mine.id, definition.id)]


async def test_a_rebuild_reports_a_failure_rather_than_raising(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The write is already committed, so the build's outcome is news, not an error."""
    organization = await _organization(async_db, slug="bad-key")
    definition = await _definition(async_db, organization, name="lakera")

    class _Stub:
        @staticmethod
        def create(_guardrail_name: GuardrailName, **_kwargs: Any) -> Any:
            raise RuntimeError("vendor refused the key")

    monkeypatch.setattr(runner, "AnyGuardrail", _Stub)

    assert await runner.rebuild_definition(UnitOfWork(async_db), organization.id, definition.id) == "failed"


async def test_a_rebuild_that_runs_out_of_time_is_pending_rather_than_failed(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An admin waits ten seconds at most, and a slow vendor is not a broken definition."""
    organization = await _organization(async_db, slug="slow")
    definition = await _definition(async_db, organization, name="lakera")

    class _Stub:
        @staticmethod
        def create(_guardrail_name: GuardrailName, **_kwargs: Any) -> Any:
            time.sleep(0.5)
            return _Built()

    monkeypatch.setattr(runner, "AnyGuardrail", _Stub)
    monkeypatch.setattr(runner, "_WRITE_BUILD_TIMEOUT_SECONDS", 0.05)

    assert await runner.rebuild_definition(UnitOfWork(async_db), organization.id, definition.id) == "pending"
    assert runner._held == {}


async def test_a_rebuild_of_a_disabled_definition_drops_what_was_held(
    async_db: AsyncSession, builds: list[GuardrailName]
) -> None:
    """Turning a definition off has to stop the guardrail on the worker that served the write."""
    organization = await _organization(async_db, slug="switched-off")
    definition = await _definition(async_db, organization, name="lakera")
    await _refresh(async_db)
    assert runner.handle(organization.id, definition.id) is not None

    definition.enabled = False
    await async_db.flush()

    assert await runner.rebuild_definition(UnitOfWork(async_db), organization.id, definition.id) == "pending"
    assert runner.handle(organization.id, definition.id) is None


async def test_a_rebuild_of_a_deleted_definition_drops_what_was_held(
    async_db: AsyncSession, builds: list[GuardrailName]
) -> None:
    organization = await _organization(async_db, slug="deleted")
    definition = await _definition(async_db, organization, name="lakera")
    await _refresh(async_db)
    definition_id = definition.id

    await async_db.delete(definition)
    await async_db.flush()

    assert await runner.rebuild_definition(UnitOfWork(async_db), organization.id, definition_id) == "pending"
    assert runner.handle(organization.id, definition_id) is None


async def test_a_rebuild_will_not_reach_another_organizations_definition(
    async_db: AsyncSession, builds: list[GuardrailName]
) -> None:
    """The tenant predicate is the repository's, so a leaked id alone builds nothing."""
    theirs = await _organization(async_db, slug="not-yours")
    definition = await _definition(async_db, theirs, name="lakera")

    state = await runner.rebuild_definition(UnitOfWork(async_db), uuid.uuid4(), definition.id)

    assert state == "pending"
    assert builds == []


async def test_a_rebuild_of_an_unchanged_row_builds_nothing_again(
    async_db: AsyncSession, builds: list[GuardrailName]
) -> None:
    """A write that changed no column leaves the stamp alone, so the vendor is not dialed twice."""
    organization = await _organization(async_db, slug="untouched")
    definition = await _definition(async_db, organization, name="lakera")
    await _refresh(async_db)
    assert len(builds) == 1

    assert await runner.rebuild_definition(UnitOfWork(async_db), organization.id, definition.id) == "built"
    assert len(builds) == 1


async def test_a_definition_this_worker_never_held_is_not_a_handle(async_db: AsyncSession) -> None:
    """A request must not be able to mistake "not loaded here" for "not mandated"."""
    organization = await _organization(async_db, slug="runner-empty")

    assert runner.handle(organization.id, uuid.uuid4()) is None


# --------------------------------------------------------------------------- #
# A held failure, and a write that lands during a refresh
# --------------------------------------------------------------------------- #


def _failing_once(monkeypatch: pytest.MonkeyPatch) -> list[GuardrailName]:
    """The first build meets a network error that is not a ``TimeoutError``, and later ones work."""
    attempts: list[GuardrailName] = []

    class _Stub:
        @staticmethod
        def create(guardrail_name: GuardrailName, **_kwargs: Any) -> Any:
            attempts.append(guardrail_name)
            if len(attempts) == 1:
                raise httpx.ConnectTimeout("the vendor was unreachable")
            return _Built()

    monkeypatch.setattr(runner, "AnyGuardrail", _Stub)
    return attempts


async def test_a_failed_build_is_tried_again_once_its_delay_has_passed(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    organization = await _organization(async_db, slug="blip")
    definition = await _definition(async_db, organization, name="lakera")
    attempts = _failing_once(monkeypatch)

    await _refresh(async_db)
    await _refresh(async_db)
    assert len(attempts) == 1
    assert runner.build_state(organization.id, definition.id, definition.updated_at) == "failed"

    monkeypatch.setattr(runner, "_FAILED_BUILD_RETRY_SECONDS", 0.0, raising=False)
    await _refresh(async_db)

    assert len(attempts) == 2
    assert runner.build_state(organization.id, definition.id, definition.updated_at) == "built"


async def test_a_rebuild_tries_a_failure_again_once_its_delay_has_passed(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    organization = await _organization(async_db, slug="blip-rebuild")
    definition = await _definition(async_db, organization, name="lakera")
    _failing_once(monkeypatch)

    assert await runner.rebuild_definition(UnitOfWork(async_db), organization.id, definition.id) == "failed"
    monkeypatch.setattr(runner, "_FAILED_BUILD_RETRY_SECONDS", 0.0, raising=False)

    assert await runner.rebuild_definition(UnitOfWork(async_db), organization.id, definition.id) == "built"


async def test_a_refusal_under_the_definition_rules_is_not_tried_again(
    async_db: AsyncSession, builds: list[GuardrailName], monkeypatch: pytest.MonkeyPatch
) -> None:
    organization = await _organization(async_db, slug="refused")
    definition = await _definition(async_db, organization, name="lakera", endpoint="http://127.0.0.1/guard")
    monkeypatch.setattr(runner, "_FAILED_BUILD_RETRY_SECONDS", 0.0, raising=False)

    await _refresh(async_db)
    held = runner._held[(organization.id, definition.id)]
    await _refresh(async_db)

    assert held.refusal is not None
    assert runner._held[(organization.id, definition.id)] is held
    assert builds == []


@pytest.mark.parametrize("write", ["rewritten", "deleted", "created"])
async def test_a_refresh_keeps_what_a_write_changed_while_it_was_building(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch, write: str
) -> None:
    organization = await _organization(async_db, slug=f"raced-{write}")
    written = await _definition(async_db, organization, name="written")
    organization_id, written_id = organization.id, written.id
    building, finish = threading.Event(), threading.Event()

    class _Stub:
        @staticmethod
        def create(_guardrail_name: GuardrailName, **kwargs: Any) -> Any:
            if kwargs["api_key"] == "slow-key":
                building.set()
                finish.wait(10)
            return _Built()

    monkeypatch.setattr(runner, "AnyGuardrail", _Stub)
    await _refresh(async_db)
    slow = await _definition(async_db, organization, name="slow")
    slow.create_kwargs = {"endpoint": VENDOR_ENDPOINT, "api_key": "slow-key"}
    await async_db.commit()

    async with AsyncSession(async_db.bind, expire_on_commit=False) as refreshing:
        refresh = asyncio.create_task(runner.refresh_guardrail_runner(UnitOfWork(refreshing)))
        try:
            assert await asyncio.to_thread(building.wait, 10)
            if write == "rewritten":
                written.updated_at = datetime.now(UTC)
            elif write == "deleted":
                await async_db.delete(written)
            else:
                written = await _definition(async_db, organization, name="new")
                written_id = written.id
            await async_db.commit()
            await runner.rebuild_definition(UnitOfWork(async_db), organization_id, written_id)
            expected = runner._held.get((organization_id, written_id))
        finally:
            finish.set()
            await refresh

    assert (expected is None) is (write == "deleted")
    assert runner._held.get((organization_id, written_id)) is expected


def _first_build_waits(
    monkeypatch: pytest.MonkeyPatch, *, then_raises: type[Exception] | None = None
) -> tuple[threading.Event, threading.Event]:
    """The first build blocks until released; returns the events that say it started and let it finish."""
    building, finish = threading.Event(), threading.Event()
    builds: list[GuardrailName] = []

    class _Stub:
        @staticmethod
        def create(guardrail_name: GuardrailName, **_kwargs: Any) -> Any:
            builds.append(guardrail_name)
            if len(builds) == 1:
                building.set()
                finish.wait(10)
                if then_raises is not None:
                    raise then_raises("the vendor was unreachable")
            return _Built()

    monkeypatch.setattr(runner, "AnyGuardrail", _Stub)
    return building, finish


@pytest.mark.parametrize("failure", [httpx.ConnectError, TimeoutError], ids=["failed", "timed-out"])
@pytest.mark.parametrize("slower", ["save", "refresh"])
async def test_a_build_that_goes_wrong_does_not_replace_a_good_one_of_the_same_version(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch, slower: str, failure: type[Exception]
) -> None:
    organization = await _organization(async_db, slug="same-version")
    definition = await _definition(async_db, organization, name="lakera")
    organization_id, definition_id, updated_at = organization.id, definition.id, definition.updated_at
    await async_db.commit()
    building, finish = _first_build_waits(monkeypatch, then_raises=failure)

    async def build(source: str, db: AsyncSession) -> None:
        if source == "save":
            await runner.rebuild_definition(UnitOfWork(db), organization_id, definition_id)
        else:
            await runner.refresh_guardrail_runner(UnitOfWork(db))

    async with AsyncSession(async_db.bind, expire_on_commit=False) as other:
        slow = asyncio.create_task(build(slower, other))
        try:
            assert await asyncio.to_thread(building.wait, 10)
            await build("refresh" if slower == "save" else "save", async_db)
        finally:
            finish.set()
            await slow

    assert runner.build_state(organization_id, definition_id, updated_at) == "built"


@pytest.mark.parametrize("write", ["rewritten", "disabled"])
async def test_a_slow_save_does_not_undo_a_later_one(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch, write: str
) -> None:
    organization = await _organization(async_db, slug=f"overtaken-{write}")
    definition = await _definition(async_db, organization, name="lakera")
    organization_id, definition_id = organization.id, definition.id
    await async_db.commit()
    building, finish = _first_build_waits(monkeypatch)

    async with AsyncSession(async_db.bind, expire_on_commit=False) as other:
        slow = asyncio.create_task(runner.rebuild_definition(UnitOfWork(other), organization_id, definition_id))
        try:
            assert await asyncio.to_thread(building.wait, 10)
            if write == "rewritten":
                definition.updated_at = datetime.now(UTC)
            else:
                definition.enabled = False
            await async_db.commit()
            await runner.rebuild_definition(UnitOfWork(async_db), organization_id, definition_id)
        finally:
            finish.set()
            await slow

    if write == "rewritten":
        assert runner.build_state(organization_id, definition_id, definition.updated_at) == "built"
    else:
        assert runner.handle(organization_id, definition_id) is None


def _the_next_reread_answers_late(monkeypatch: pytest.MonkeyPatch) -> tuple[asyncio.Event, asyncio.Event]:
    """Returns the events that say the next reread has its row, and let it answer."""
    read, answer = asyncio.Event(), asyncio.Event()
    original = OrganizationGuardrailDefinitionRepository.get_in_organization

    async def get(self: Any, *args: Any, **kwargs: Any) -> Any:
        row = await original(self, *args, **kwargs)
        if not read.is_set():
            read.set()
            await answer.wait()
        return row

    monkeypatch.setattr(OrganizationGuardrailDefinitionRepository, "get_in_organization", get)
    return read, answer


@pytest.mark.parametrize("answered", ["while the enable builds", "after the enable built", "after a refresh built"])
async def test_a_disable_read_late_does_not_drop_the_enable_that_followed(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch, answered: str
) -> None:
    organization = await _organization(async_db, slug="re-enabled")
    definition = await _definition(async_db, organization, name="lakera", enabled=False)
    organization_id, definition_id = organization.id, definition.id
    await async_db.commit()
    building, finish = _first_build_waits(monkeypatch)
    if answered != "while the enable builds":
        finish.set()
    read, answer = _the_next_reread_answers_late(monkeypatch)

    async with AsyncSession(async_db.bind, expire_on_commit=False) as other:
        disable = asyncio.create_task(runner.rebuild_definition(UnitOfWork(other), organization_id, definition_id))
        await asyncio.wait_for(read.wait(), 10)
        definition.enabled = True
        definition.updated_at = datetime.now(UTC)
        await async_db.commit()
        if answered == "after a refresh built":
            await _refresh(async_db)
        enable = asyncio.create_task(runner.rebuild_definition(UnitOfWork(async_db), organization_id, definition_id))
        try:
            if answered == "while the enable builds":
                assert await asyncio.to_thread(building.wait, 10)
            else:
                await enable
            answer.set()
            await disable
        finally:
            answer.set()
            finish.set()
            await enable

    assert runner.handle(organization_id, definition_id) is not None


@pytest.mark.parametrize("write", ["rewritten", "disabled"])
async def test_a_reread_does_not_answer_with_the_sessions_older_copy(
    async_db: AsyncSession, builds: list[GuardrailName], write: str
) -> None:
    organization = await _organization(async_db, slug=f"own-copy-{write}")
    definition = await _definition(async_db, organization, name="lakera", enabled=write != "disabled")
    organization_id, definition_id = organization.id, definition.id
    await async_db.commit()

    async with AsyncSession(async_db.bind, expire_on_commit=False) as other:
        theirs = await other.get_one(OrganizationGuardrailDefinition, definition_id)
        theirs.enabled = True
        theirs.updated_at = datetime.now(UTC)
        await other.commit()
        latest = theirs.updated_at
        await runner.rebuild_definition(UnitOfWork(other), organization_id, definition_id)

    await runner.rebuild_definition(UnitOfWork(async_db), organization_id, definition_id)

    assert runner.build_state(organization_id, definition_id, latest) == "built"
    assert len(builds) == 1


async def test_a_refresh_builds_past_a_definition_that_is_still_building(
    async_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = await _organization(async_db, slug="builds-slowly")
    second = await _organization(async_db, slug="builds-at-once")
    await _definition(async_db, first, name="slow")
    await _definition(async_db, second, name="quick")
    await async_db.commit()
    release, both = threading.Event(), threading.Event()
    lock, started = threading.Lock(), 0

    class _Stub:
        @staticmethod
        def create(_guardrail_name: GuardrailName, **_kwargs: Any) -> Any:
            nonlocal started
            with lock:
                started += 1
                if started == 2:
                    both.set()
            release.wait(10)
            return _Built()

    monkeypatch.setattr(runner, "AnyGuardrail", _Stub)
    refresh = asyncio.create_task(_refresh(async_db))
    try:
        assert await asyncio.to_thread(both.wait, 5)
    finally:
        release.set()
        await refresh

    assert len(runner._held) == 2
