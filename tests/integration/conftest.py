import asyncio
import functools
import os
import socket
import sys
import threading
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol, cast
from unittest.mock import patch

import pytest
import pytest_asyncio
import uvicorn
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine, MetaData, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session, sessionmaker
from testcontainers.postgres import PostgresContainer

ROOT = Path(__file__).resolve().parent.parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if "gateway" in sys.modules:
    del sys.modules["gateway"]

from _roster_support import SeededMember, SeedMember, operator_organization_id, write_member_rows
from gateway.api.deps import auth as auth_deps
from gateway.api.deps import (
    build_hosted_provider_service,
    build_invitation_link,
    build_unavailable_model_reporter,
    get_membership_listener,
    set_config,
)
from gateway.api.routes.models import new_listing_cache
from gateway.container import build_container
from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.db import get_db
from gateway.main import create_app, install_rate_limits
from gateway.metrics import REGISTRY
from gateway.models.tenancy import DashboardSession, OrganizationMemberRole
from gateway.models.tenancy import User as TenancyUser
from gateway.rate_limit import RateLimiter
from gateway.services.budgets import reserve_budget
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token
from gateway.services.feedback import new_feedback_rate_limiter
from gateway.services.providers import new_platform_connect_rate_limiter
from gateway.services.tools import WebSearchBackend
from gateway.types.key_scope import END_USER_SCOPES, KeyScope, KeyScopeSet

MODEL_NAME = "gemini:gemini-2.5-flash"
# Every scope a key that is not a service key may hold, for a test of something other than scopes.
ALL_KEY_SCOPES_HELD = KeyScopeSet.checked((s for s in KeyScope if s not in END_USER_SCOPES), is_service_key=False)
# The same scopes as a request body names them.
ALL_KEY_SCOPES = ALL_KEY_SCOPES_HELD.stored
# Every scope, which only a service key may hold.
ALL_SERVICE_KEY_SCOPES = [scope.value for scope in KeyScope]


def all_scopes(settings: dict[str, Any]) -> list[str]:
    """Every scope a key created with ``settings`` may hold."""
    return ALL_SERVICE_KEY_SCOPES if settings.get("is_service_key") else ALL_KEY_SCOPES


# The ``fake`` search instance ``serve_search_on_fake`` serves the in-loop search on, and the fetch instance it may
# enrich its hits through.
FAKE_SEARCH = "fake-search"
FAKE_FETCH = "fake-fetch"


@contextmanager
def held_reservations() -> Iterator[list[Decimal]]:
    """Every amount a pass-through request reserved before calling the provider."""
    held: list[Decimal] = []

    async def capture(*args: Any, **kwargs: Any) -> Any:
        held.append(Decimal(str(args[2])))
        return await reserve_budget(*args, **kwargs)

    with patch("gateway.api.routes._passthrough.reserve_budget", side_effect=capture):
        yield held


def alembic_config(database_url: str) -> Config:
    """An Alembic config pointed at a test database."""
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).parent.parent.parent / "alembic"))
    config.set_main_option("sqlalchemy.url", database_url)
    config.attributes["configure_logger"] = False
    return config


@dataclass(frozen=True)
class _ResetPlan:
    """What it takes to put a migrated database back the way the migrations left it."""

    all_tables: str
    superuser: bool
    used_tables: str
    used_sequences: str
    seeds: tuple[tuple[str, tuple[dict[str, Any], ...]], ...]


_SCHEMA_READY: set[str] = set()
_RESET_PLANS: dict[str, _ResetPlan] = {}
_RESET_ENGINES: dict[str, Engine] = {}


def _reset_engine(database_url: str) -> Engine:
    """One sync engine per database, kept for the whole session.

    Every test resets its database, so the alternative is building and disposing
    an engine (and its connection) once per test for statements that take
    milliseconds. Sync only: an async engine belongs to the event loop that
    opened its connections, and each test runs in a new one.
    """
    engine = _RESET_ENGINES.get(database_url)
    if engine is None:
        engine = create_engine(database_url, pool_pre_ping=True)
        _RESET_ENGINES[database_url] = engine
    return engine


def _build_reset_plan(database_url: str) -> _ResetPlan:
    """Record the schema's tables, in an order safe to reinsert, and whatever the migrations seeded."""
    with _reset_engine(database_url).connect() as conn:
        metadata = MetaData()
        metadata.reflect(conn)
        # A seeded row in a child table can reference a seeded row in a parent table, so
        # reinsertion needs that same order. Table-name order gives no such guarantee.
        # NOTE: ``organization`` and ``user`` reference each other, so no foreign-key order exists
        # for that pair and SQLAlchemy warns and orders them by name, which seeds them in the
        # direction they need.
        tables = [table.name for table in metadata.sorted_tables if table.name != "alembic_version"]
        seeds = tuple(
            (table, rows)
            for table in tables
            if (rows := tuple(dict(row) for row in conn.execute(text(f'SELECT * FROM "{table}"')).mappings()))
        )
        sequences = conn.execute(text("SELECT relname FROM pg_class WHERE relkind = 'S'")).scalars().all()
        superuser = conn.execute(text("SELECT current_setting('is_superuser')")).scalar_one() == "on"
    return _ResetPlan(
        all_tables=", ".join(f'"{table}"' for table in tables),
        superuser=superuser,
        used_tables=" UNION ALL ".join(f"SELECT '{table}' WHERE EXISTS (SELECT FROM \"{table}\")" for table in tables),
        used_sequences=" UNION ALL ".join(
            f"SELECT '{sequence}' FROM \"{sequence}\" WHERE is_called" for sequence in sequences
        ),
        seeds=seeds,
    )


def _run_alembic_migrations(database_url: str) -> None:
    """Build the test schema, once per database per session.

    Every test wants the same schema, and building it is what this suite mostly
    spends its time on. Each xdist worker owns its own database (see
    ``postgres_url``), so "already migrated" is a fact this process can hold on
    to; ``reset_database`` is what hands every test an empty one.

    Still called by the modules that build a client on a config of their own, so
    that a module run by itself gets its schema; the calls after the first are
    the short-circuit.
    """
    if database_url in _SCHEMA_READY:
        return
    command.upgrade(alembic_config(database_url), "head")
    _SCHEMA_READY.add(database_url)
    _RESET_PLANS[database_url] = _build_reset_plan(database_url)


def reset_database(database_url: str) -> None:
    """Empty every table a test used and put the migration-seeded rows back.

    The ``replica`` role skips the foreign-key triggers, so the deletes need no order. Only a
    superuser can take it; any other role truncates every table, which is slower.
    """
    plan = _RESET_PLANS[database_url]
    with _reset_engine(database_url).begin() as conn:
        if plan.superuser:
            # Waits for a transaction the last test left open, whose rows are not visible until it ends.
            conn.execute(text(f"LOCK TABLE {plan.all_tables} IN ACCESS EXCLUSIVE MODE"))
            conn.execute(text("SET LOCAL session_replication_role = replica"))
            for table in conn.execute(text(plan.used_tables)).scalars().all():
                conn.execute(text(f'DELETE FROM "{table}"'))
            for sequence in conn.execute(text(plan.used_sequences)).scalars().all():
                conn.execute(text(f'ALTER SEQUENCE "{sequence}" RESTART'))
        else:
            conn.execute(text(f"TRUNCATE {plan.all_tables} RESTART IDENTITY CASCADE"))
        for table, rows in plan.seeds:
            columns = list(rows[0])
            column_list = ", ".join(f'"{column}"' for column in columns)
            placeholders = ", ".join(f":{column}" for column in columns)
            conn.execute(
                text(f'INSERT INTO "{table}" ({column_list}) VALUES ({placeholders})'),
                [dict(row) for row in rows],
            )


def _to_async_url(database_url: str) -> str:
    if database_url.startswith("postgresql+psycopg2://"):
        return database_url.replace("postgresql+psycopg2://", "postgresql+asyncpg://", 1)
    if database_url.startswith("postgresql://"):
        return database_url.replace("postgresql://", "postgresql+asyncpg://", 1)
    if database_url.startswith("sqlite:///") and not database_url.startswith("sqlite+aiosqlite"):
        return database_url.replace("sqlite:///", "sqlite+aiosqlite:///", 1)
    return database_url


class DisposeOverride(Protocol):
    def __call__(self, client: TestClient | None = None) -> None: ...


def build_async_session_override(
    database_url: str,
) -> tuple[Callable[[], AsyncGenerator[AsyncSession, None]], DisposeOverride]:
    """Return an async get_db override for ad-hoc FastAPI apps."""

    async_engine = create_async_engine(_to_async_url(database_url), pool_pre_ping=True)
    # Emptied on dispose: FastAPI caches every override it calls, for good, and with it whatever the override holds.
    session_factory = [async_sessionmaker(async_engine, expire_on_commit=False)]
    disposed = False

    async def override_get_db() -> AsyncGenerator[AsyncSession, None]:
        async with session_factory[0]() as session:
            yield session

    async def close_engine() -> None:
        await async_engine.dispose()

    def dispose(client: TestClient | None = None) -> None:
        nonlocal disposed
        session_factory.clear()
        if disposed:
            return
        disposed = True
        if client is not None and client.portal is not None:
            client.portal.call(close_engine)
        else:
            dispose_async_engine(async_engine)

    return override_get_db, dispose


def _worker_database_url(server_url: str) -> Generator[str]:
    """Give this xdist worker a database of its own on ``server_url``.

    The schema outlives each test, so two workers sharing one database would be
    resetting it out from under each other. Under ``-n auto`` without
    ``TEST_DATABASE_URL`` each worker gets its own Postgres container anyway; a
    worker-suffixed database extends the same isolation to a shared server, which
    is the arrangement AGENTS.md points at when Docker is unavailable.

    One suite per server, though: a second one starting up picks the same names
    and drops these databases mid-run.
    """
    worker = os.getenv("PYTEST_XDIST_WORKER", "master")
    url = make_url(server_url)
    database = f"{url.database or 'postgres'}_{worker}"
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{database}" WITH (FORCE)'))
            conn.execute(text(f'CREATE DATABASE "{database}"'))
        yield url.set(database=database).render_as_string(hide_password=False)
    finally:
        for engine in _RESET_ENGINES.values():
            engine.dispose()
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{database}" WITH (FORCE)'))
        admin.dispose()


@pytest.fixture(scope="session")
def postgres_url() -> Generator[str]:
    """Get PostgreSQL URL from environment or start temporary container."""
    if url := os.getenv("TEST_DATABASE_URL"):
        yield from _worker_database_url(url)
    else:
        postgres = PostgresContainer("postgres:17", username="test", password="test", dbname="test_db")  # noqa: S106
        postgres.start()
        try:
            yield from _worker_database_url(postgres.get_connection_url())
        finally:
            postgres.stop()


@pytest.fixture(autouse=True)
def clean_database(postgres_url: str) -> None:
    """Hand every test the empty, migrated database the suite promises.

    Autouse and at setup rather than teardown, so it also covers the modules that
    build a client on a config of their own, and so a test that dies mid-way
    cannot leave its rows for the next one.
    """
    _run_alembic_migrations(postgres_url)
    reset_database(postgres_url)


def _trace_span_counts() -> dict[str, float]:
    return {
        f"{sample.name}{sample.labels}": sample.value
        for metric in REGISTRY.collect()
        if metric.name.startswith("gateway_trace_")
        for sample in metric.samples
        if not sample.name.endswith(("_created", "_bucket", "_sum"))
    }


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call() -> Generator[None]:
    """Say what became of the spans a test recorded, which pytest shows only where it failed.

    The writer drops a timed-out batch without a log line, so a test that finds no span cannot tell a drop from a
    late write. Read as the test body ends, before the client's shutdown flushes or drops what is still waiting.
    """
    before = _trace_span_counts()
    try:
        yield
    finally:
        for name, value in _trace_span_counts().items():
            if value != before.get(name, 0):
                print(f"{name}: {value - before.get(name, 0):+g}")


@pytest.fixture
def public_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve every hostname to a public address, so a tenant's ``api_base`` passes the address check without DNS.

    An address literal is never resolved, so a test naming a private one still sees it refused.
    """
    import ipaddress

    from gateway.services.web_retrieval_network import SystemAddressResolver

    async def resolve(self: SystemAddressResolver, host: str, port: int) -> tuple[ipaddress.IPv4Address, ...]:
        return (ipaddress.IPv4Address("1.1.1.1"),)

    monkeypatch.setattr(SystemAddressResolver, "resolve", resolve)


@pytest.fixture
def unpriced_builtin_fetch(postgres_url: str, clean_database: None) -> None:
    """A database whose ``builtin_fetch`` has no price: a migration gives it 0 on a fresh one."""
    with _reset_engine(postgres_url).begin() as conn:
        conn.execute(text("DELETE FROM model_pricing WHERE kind = 'fetch' AND model_key = 'builtin_fetch'"))


@pytest.fixture
def test_db(postgres_url: str, clean_database: None) -> Generator[Session]:
    """Create a test database session."""
    engine = create_engine(postgres_url, pool_pre_ping=True)
    testing_session_local = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = testing_session_local()

    try:
        yield db
    finally:
        db.close()
        engine.dispose()


@pytest_asyncio.fixture
async def async_db(postgres_url: str, clean_database: None) -> AsyncGenerator[AsyncSession, None]:
    """Create an async test database session."""
    async_engine = create_async_engine(_to_async_url(postgres_url), pool_pre_ping=True)
    async_session_factory = async_sessionmaker(async_engine, expire_on_commit=False)

    try:
        async with async_session_factory() as session:
            yield session
    finally:
        await async_engine.dispose()


@pytest.fixture
def db_session(test_config: GatewayConfig) -> Generator[Session]:
    """Create a standalone DB session for verifying state outside the test client."""
    engine = create_engine(test_config.database_url, pool_pre_ping=True)
    session = sessionmaker(autocommit=False, autoflush=False, bind=engine)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture
def db_session_factory(test_config: GatewayConfig) -> Generator[Callable[[], Session]]:
    """Hand out fresh standalone DB sessions for verifying state outside the client.

    Some tests read DB state at several points around a request, or poll while a
    background writer commits usage logs; each read needs its own session so it
    observes the latest committed rows rather than a cached identity map. This
    owns one engine for the test and centralizes the boilerplate those tests used
    to hand-roll (create_engine / sessionmaker / dispose) at each call site.
    """
    engine = create_engine(test_config.database_url, pool_pre_ping=True)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def make_session() -> Session:
        return factory()

    try:
        yield make_session
    finally:
        engine.dispose()


@pytest.fixture(scope="session")
def test_config(postgres_url: str) -> GatewayConfig:
    """Create a test configuration."""
    return shared_test_config(postgres_url, declared_test_providers())


def shared_test_config(postgres_url: str, providers: dict[str, dict[str, Any]]) -> GatewayConfig:
    """The shared configuration, declaring ``providers``.

    A module about organization-scoped keys overrides ``test_config`` with this and
    no providers, because a declared instance would shadow the organization's key.
    """
    return GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        host="127.0.0.1",
        port=8000,
        auto_migrate=False,
        # The bulk of the suite predates require_pricing and exercises models
        # without configuring pricing. Keep the permissive baseline here; the
        # fail-closed require_pricing=True behavior is covered by dedicated tests
        # that build their own config (see test_require_pricing.py).
        require_pricing=False,
        providers=providers,
        # The suite exercises providers: entries as config.yml serves them;
        # test_configured_provider_import.py turns the copy on.
        import_configured_providers=False,
        # Tests that attach files drive ingestion themselves, so no background worker races them.
        vector_store_ingestion_enabled=False,
    )


def declared_test_providers() -> dict[str, dict[str, Any]]:
    """The providers the shared config declares, so a request naming one reaches the mocked provider call.

    A provider nothing declares is refused before dispatch, whatever its SDK
    variable holds, keyless and ambient-credential providers included, which are
    declared here with no key. The keys are placeholders, except gemini's, which
    takes a real one from the environment where CI supplies it for the live
    completion tests.
    A test about an undeclared provider, or about an organization's own key (which
    a declared instance would shadow), builds a config without these.
    """
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "test-gemini-key"
    providers: dict[str, dict[str, Any]] = {name: {"api_key": f"test-{name}-key"} for name in _DECLARED_TEST_PROVIDERS}
    providers["gemini"] = {"api_key": gemini_key}
    providers.update({name: {} for name in _DECLARED_KEYLESS_TEST_PROVIDERS})
    # A project is configuration Vertex AI's client needs, not a credential.
    providers["vertexai"] = {"project": "test-project"}
    return providers


_DECLARED_TEST_PROVIDERS = ("openai", "anthropic", "cohere", "mistral", "together", "groq", "voyage")
_DECLARED_KEYLESS_TEST_PROVIDERS = ("ollama", "vllm", "bedrock", "sagemaker")


_APPS: list[tuple[GatewayConfig, FastAPI]] = []
_APP_CACHE_SIZE = 8


def app_for(config: GatewayConfig) -> FastAPI:
    """An app for ``config``, built once per worker per distinct config.

    ``create_app`` is where a test's setup time goes: FastAPI analyzes every
    route's signature and builds its pydantic adapters on each call, which is
    most of a second on a CI runner, for thousands of tests. Everything it
    derives from the config it derives from the config's content, so an app
    built for an equal config is the same app; what differs per test is redone
    here. The lifespan still runs per test (``TestClient`` enters it), so the
    database-backed startup and the cache resets at shutdown are as fresh as
    they were.

    The match is by value against a snapshot taken before the build, because a
    booted app mutates the config it holds (runtime-setting and provider
    overlays land on it). The app is then pointed at the caller's object, the
    way ``create_app`` would have: ``app.state.config`` is what ``get_config``
    and the lifespan read, and ``set_config`` is the process-wide fallback. A
    test that flips a flag on its own config mid-test is therefore still seen.
    """
    for snapshot, app in _APPS:
        if snapshot == config:
            break
    else:
        snapshot = config.model_copy(deep=True)
        app = create_app(config)
        _APPS.append((snapshot, app))
        del _APPS[:-_APP_CACHE_SIZE]
    app.state.config = config
    set_config(config)
    _refresh_process_state(app, config)
    return app


def _refresh_process_state(app: FastAPI, config: GatewayConfig) -> None:
    """Redo the part of ``create_app`` that a test can observe across boots.

    The lifespan does not touch these, so on a reused app they would carry one
    test's state into the next: the login limiter counts calls per client IP
    and the test client always has the same one, a fixture may rebind a port on
    the container, and a test that registers an in-flight entry by hand and
    fails before finishing it would leave it for the next one. The registry is
    cleared in place rather than replaced, because the middleware holds the one
    ``create_app`` built and finishes entries on it.
    """
    app.state.inflight.clear()
    if app.state.request_traces is not None:
        app.state.request_traces.clear()
    app.state.login_rate_limiter = (
        RateLimiter(config.dashboard_login_rate_limit_per_minute)
        if config.dashboard_login_rate_limit_per_minute is not None
        else None
    )
    app.state.public_auth_rate_limiter = (
        RateLimiter(config.dashboard_login_rate_limit_per_minute)
        if config.dashboard_login_rate_limit_per_minute is not None
        else None
    )
    app.state.verification_failure_rate_limiter = (
        RateLimiter(config.dashboard_login_rate_limit_per_minute)
        if config.dashboard_login_rate_limit_per_minute is not None
        else None
    )
    app.state.feedback_rate_limiter = new_feedback_rate_limiter() if config.feedback_enabled else None
    app.state.platform_connect_rate_limiter = new_platform_connect_rate_limiter()
    # Built on first use and caching each issuer's signing keys, so a test's stub must not serve the next test.
    app.state.federated_token_verifier = None
    app.state.container = build_container(
        config.bootstrap,
        config=config,
        membership_listener=get_membership_listener,
        hosted_provider_service=functools.partial(build_hosted_provider_service, config=config),
        signup_invite=functools.partial(build_invitation_link, config=config),
    )
    app.state.unavailable_model_reporter = build_unavailable_model_reporter(config)
    # Holds a task on the loop of the test that built it. Nothing is kept, so a test that changes
    # something and lists with an API key reads the change; calls in flight still share a build.
    app.state.models_listing = new_listing_cache(ttl_seconds=0.0)
    install_rate_limits(app, config)


def drain_last_used_bumps(client: TestClient) -> None:
    """Wait for the ``last_used_at`` writes that requests so far scheduled off their request path."""

    async def drain() -> None:
        await asyncio.gather(*auth_deps._bump_tasks)

    client.portal.call(drain)  # type: ignore[union-attr]


def dispose_async_engine(async_engine: AsyncEngine) -> None:
    """Close an async engine's connections from synchronous teardown."""
    try:
        asyncio.run(async_engine.dispose())
    except RuntimeError:
        loop = asyncio.new_event_loop()
        loop.run_until_complete(async_engine.dispose())
        loop.close()


@contextmanager
def app_test_client(app: FastAPI, database_url: str, *, base_url: str = "http://testserver") -> Iterator[TestClient]:
    """A client whose database engine is closed on its own event loop before the client exits."""
    override_get_db, dispose_override = build_async_session_override(database_url)
    # Assigned rather than updated: a shared app must not keep an earlier boot's override.
    app.dependency_overrides = {get_db: override_get_db}
    try:
        with TestClient(app, base_url=base_url) as client:
            try:
                yield client
            finally:
                dispose_override(client)
    finally:
        dispose_override()


def build_test_client(config: GatewayConfig, *, base_url: str = "http://testserver") -> Generator[TestClient]:
    """Boot an app on the worker's database and hand back a client for it.

    Where a test client that owns its database lifecycle is assembled: the schema
    is already built and ``clean_database`` has already emptied it, which is why
    nothing here migrates or drops. Modules that need a client on a config of
    their own ``yield from`` this rather than restating it. A handful still build
    an app inline through ``build_async_session_override``; those never touched
    the schema, so they were left alone.

    ``base_url`` is the address requests are sent to, which sets the scheme the
    server sees.
    """
    _run_alembic_migrations(config.database_url)
    app = app_for(config)
    with app_test_client(app, config.database_url, base_url=base_url) as test_client:
        yield test_client


@pytest.fixture
def client(test_config: GatewayConfig, clean_database: None) -> Generator[TestClient]:
    """A client on a freshly booted app for the shared config.

    Freshly booted, not freshly built: the app object is shared for the worker's
    lifetime (``app_for``), and only the lifespan runs per test. Whatever the
    lifespan sets on ``app.state`` is per test; anything else put on the app
    outlives the test unless ``_refresh_process_state`` redoes it.
    """
    yield from build_test_client(test_config)


def serve_search_tools(monkeypatch: pytest.MonkeyPatch, config: GatewayConfig, tools: dict[str, Any]) -> None:
    """Make ``tools`` the deployment's search instances for one test, whether its app has booted or not.

    They are set as the config's baseline too: the overlay rebuilds the map from
    the baseline at each boot and each refresh, and a boot with no baseline
    takes the map as one, so instances set in the map alone would be dropped by
    a refresh, or kept for every later test on the worker's shared config.
    """
    monkeypatch.setattr(config, "search_tools", tools)
    monkeypatch.setattr(config, "_search_tool_baseline", tools)


@pytest.fixture
def serve_search_on_fake(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Serve the in-loop search on the ``fake`` search instance ``FAKE_SEARCH``, named in ``web_search_default_tool``.

    Call it with the instance's options; with ``fetch``, the options of the
    ``fake`` fetch instance ``FAKE_FETCH`` that enriches its hits; and with
    ``extract=False`` for a search that reads no pages.

    It sets the instances once the client has booted, on the config its app
    reads, and sets them as that config's baseline too. The overlay rebuilds
    the maps from the baseline at each boot and each refresh, and the worker's
    shared ``test_config`` keeps the baseline it first boots with, so an
    instance set before the boot would reach every later test, and one set only
    in the maps would be dropped by a refresh during the test.
    """
    config: GatewayConfig = cast(FastAPI, client.app).state.config

    def serve(
        options: dict[str, Any] | None = None, *, fetch: dict[str, Any] | None = None, extract: bool = True
    ) -> None:
        search: dict[str, Any] = {"provider": "fake", "options": options or {}}
        if fetch is not None:
            search["fetch_tool"] = FAKE_FETCH
            fetch_tools = {FAKE_FETCH: {"provider": "fake", "options": fetch}}
            monkeypatch.setattr(config, "fetch_tools", fetch_tools)
            monkeypatch.setattr(config, "_fetch_tool_baseline", fetch_tools)
        serve_search_tools(monkeypatch, config, {FAKE_SEARCH: search})
        monkeypatch.setattr(config, "web_search_default_tool", FAKE_SEARCH)
        if not extract:
            monkeypatch.setattr(config, "web_search_extract", False)

    return serve


def price_fake_search(client: TestClient, headers: dict[str, str], *, per_million: float) -> dict[str, Any]:
    """Price calls to ``FAKE_SEARCH`` at its own row, at ``per_million`` USD per million calls."""
    response = client.post(
        f"{API_ROOT}/pricing",
        json={
            "kind": "search",
            "model_key": FAKE_SEARCH,
            "input_price_per_million": per_million,
            "output_price_per_million": 0.0,
        },
        headers=headers,
    )
    assert response.status_code == 200, response.text
    priced: dict[str, Any] = response.json()
    return priced


def admitted_search_spy() -> Any:
    """A spy on each search the library backend runs once its call cap and the request's budget admitted it."""
    return patch.object(WebSearchBackend, "_call", autospec=True, side_effect=WebSearchBackend._call)


@pytest.fixture
def master_key_header(test_config: GatewayConfig) -> dict[str, str]:
    """Return authentication header with master key."""
    header_name = API_KEY_HEADER
    return {header_name: f"Bearer {test_config.master_key}"}


@pytest.fixture
def api_key_obj(client: TestClient, master_key_header: dict[str, str]) -> dict[str, Any]:
    """Create a test API key holding every scope a key that is not a service key may, and return its details."""
    response = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "test-key", "scopes": ALL_KEY_SCOPES},
        headers=master_key_header,
    )
    assert response.status_code == 200
    result: dict[str, Any] = response.json()
    return result


@pytest.fixture
def api_key_header(test_config: GatewayConfig, api_key_obj: dict[str, Any]) -> dict[str, str]:
    """Return authentication header with API key."""
    header_name = API_KEY_HEADER
    return {header_name: f"Bearer {api_key_obj['key']}"}


@pytest.fixture
def test_user(client: TestClient, master_key_header: dict[str, str]) -> dict[str, Any]:
    """Create a test user."""
    response = client.post(
        f"{API_ROOT}/users",
        json={"user_id": "test-user", "alias": "Test User"},
        headers=master_key_header,
    )
    assert response.status_code == 200
    result: dict[str, Any] = response.json()
    return result


@pytest.fixture
def responses_request_body(test_user: dict[str, Any]) -> dict[str, Any]:
    """A minimal /api/v1/responses request body. Shared so endpoint and
    provider-error-classification tests can both use it."""
    return {
        "model": "openai:gpt-4o-mini",
        "input": {"type": "text", "text": "Hello"},
        "user": test_user["user_id"],
    }


@pytest.fixture
def messages_request_body() -> dict[str, Any]:
    """A minimal /api/v1/messages request body. Shared so endpoint and
    provider-error-classification tests can both use it."""
    return {
        "model": "anthropic:claude-3-5-sonnet",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 1024,
    }


@pytest.fixture
def test_messages() -> list[dict[str, str]]:
    """Return test messages for completion requests."""
    return [{"role": "user", "content": "Say 'hello' and nothing else"}]


@pytest.fixture
def test_messages_with_longer_response() -> list[dict[str, str]]:
    """Return test messages for completion requests with usage."""
    return [{"role": "user", "content": "Tell me a brief story"}]


@pytest.fixture
def model_pricing(client: TestClient, master_key_header: dict[str, str]) -> dict[str, Any]:
    """Create model pricing for gemini-2.5-flash."""
    response = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": MODEL_NAME,
            "input_price_per_million": 0.075,
            "output_price_per_million": 0.30,
        },
        headers=master_key_header,
    )
    assert response.status_code == 200
    result: dict[str, Any] = response.json()
    return result


@dataclass
class LiveServer:
    """Holds information about a running test server."""

    url: str
    api_key: str


@pytest.fixture
def live_server(test_config: GatewayConfig, api_key_obj: dict[str, Any]) -> Generator[LiveServer]:
    """Start a live uvicorn server and yield its URL and API key."""
    # Find an available port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    app = create_app(test_config)

    server_config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(server_config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    for _ in range(50):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                break
        except OSError:
            time.sleep(0.1)

    try:
        yield LiveServer(url=f"http://127.0.0.1:{port}", api_key=api_key_obj["key"])
    finally:
        server.should_exit = True
        thread.join(timeout=5)


@pytest.fixture
def seed_member(db_session: Session, client: TestClient, master_key_header: dict[str, str]) -> SeedMember:
    """Put a member at an address into the operator's organization, writing the rows directly.

    Yields a function taking the address and the role, for a test that needs a
    member to exist before the behavior it covers runs.

    The organization is resolved once, here, rather than per call, because a
    dashboard session set later in the test would otherwise answer for its own
    organization instead of the operator's.
    """
    organization_id = operator_organization_id(client, master_key_header)

    def _seed(*, email: str, role: OrganizationMemberRole = "member") -> SeededMember:
        return write_member_rows(db_session, email=email, organization_id=organization_id, role=role)

    return _seed


@pytest.fixture
def signed_in_member(db_session: Session, client: TestClient, seed_member: SeedMember) -> Callable[..., TenancyUser]:
    """Seed a member and sign the client in as them, returning the identity it signed in as.

    Yields a function taking the address and the role, for a test that acts as
    an ordinary member rather than as the operator.

    NOTE: The client keeps the cookie for the rest of the test, so a later
    request made without clearing it speaks for this member and not the
    operator, whatever credential it carries.

    NOTE: The address is verified, unlike the one :func:`seed_member` leaves.
    Signing in refuses an unverified address, and every path that mints a
    session stamps it, so a member holding one has always verified. It stays
    unproved, which is the state a claim through a shared link leaves.
    """

    def _signed_in(*, email: str, role: OrganizationMemberRole = "member") -> TenancyUser:
        seeded = seed_member(email=email, role=role)
        identity = db_session.get(TenancyUser, seeded.user_id)
        assert identity is not None
        token = f"session-{uuid.uuid4().hex}"
        now = datetime.now(UTC)
        identity.email_verified_at = now
        db_session.add(
            DashboardSession(
                token_hash=hash_session_token(token),
                user_id=identity.id,
                created_at=now,
                expires_at=now + timedelta(hours=1),
            )
        )
        db_session.commit()
        client.cookies.set(SESSION_COOKIE_NAME, token)
        return identity

    return _signed_in
