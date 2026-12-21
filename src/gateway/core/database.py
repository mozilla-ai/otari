"""Async database initialization helpers."""

from __future__ import annotations

import asyncio
import contextlib
import ssl
import time
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from inspect import signature
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import asyncpg  # type: ignore[import-untyped]
from alembic import command
from alembic.config import Config
from sqlalchemy import column, event, inspect, literal, select, table
from sqlalchemy.engine import URL, Connection, make_url
from sqlalchemy.exc import DataError, DisconnectionError, IntegrityError, OperationalError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from gateway.core.change_audit import install_change_audit
from gateway.core.config import GatewayConfig
from gateway.log_config import logger
from gateway.metrics import REGISTRY, Collector, GaugeMetricFamily

_engine: AsyncEngine | None = None
_SessionLocal: async_sessionmaker[AsyncSession] | None = None
_log_engine: AsyncEngine | None = None
_LogSessionLocal: async_sessionmaker[AsyncSession] | None = None

# How long a SQLite connection waits for a held lock before raising
# "database is locked", in milliseconds.
_SQLITE_BUSY_TIMEOUT_MS = 5000

# Drivers this gateway can be pointed at, mapped to the sync driver Alembic
# needs for the same database. Both are declared dependencies. A bare
# ``postgresql`` is named explicitly because SQLAlchemy 2.1 resolves it to
# psycopg 3, which is not installed.
_ASYNC_TO_SYNC_DRIVER = {
    "sqlite+aiosqlite": "sqlite",
    "postgresql+asyncpg": "postgresql+psycopg2",
    "postgresql": "postgresql+psycopg2",
}

# The libpq ``sslmode`` values, in asyncpg's spelling. Every one is a string
# asyncpg reads itself, so it keeps libpq's meaning unchanged; a CA file that a
# verifying mode names is the only thing that needs an SSLContext.
_SSLMODES = frozenset({"disable", "allow", "prefer", "require", "verify-ca", "verify-full"})

# The modes that check the server's certificate, and so are the only ones a CA
# file has anything to say to.
_VERIFYING_SSLMODES = frozenset({"require", "verify-ca", "verify-full"})

# What a URL may carry without mapping: the three translated here, the dialect's
# own ``prepared_statement_cache_size``, and the parameters ``asyncpg.connect``
# itself declares. Every other key is libpq's, and asyncpg would either raise on
# it at the first checkout or read it as something else, so it is refused at
# startup where the operator is still reading the log.
_MAPPED_QUERY_PARAMS = frozenset({"sslmode", "sslrootcert", "application_name"})
_ASYNC_CONNECT_PARAMS = frozenset(signature(asyncpg.connect).parameters)
_DRIVER_QUERY_PARAMS = _ASYNC_CONNECT_PARAMS | frozenset({"prepared_statement_cache_size"})

# What an asyncpg URL's query may carry that libpq will not take: the asyncpg
# dialect's own options, and two asyncpg spellings of libpq parameters. psycopg2
# hands every query key to libpq, which fails the connection outright on one it
# does not know ("invalid connection option").
_ASYNC_ONLY_QUERY_PARAMS = frozenset(
    {
        "prepared_statement_cache_size",
        "statement_cache_size",
        "max_cached_statement_lifetime",
        "max_cacheable_statement_size",
        "command_timeout",
        "direct_tls",
        "server_settings",
        "connection_class",
        "record_class",
    }
)
_ASYNC_TO_LIBPQ_QUERY_PARAMS = {"ssl": "sslmode", "timeout": "connect_timeout"}

# PostgreSQL 17's direct TLS selects its protocol by ALPN, and asyncpg sets this
# on the contexts it builds, so one built here does the same.
_ALPN_PROTOCOLS = ["postgresql"]


def _ssl_context(sslmode: str, sslrootcert: str) -> ssl.SSLContext:
    """The asyncpg ``ssl`` argument for a libpq ``sslmode`` that verifies and the CA file it names.

    asyncpg gets the same result from ``sslrootcert`` on the DSN, so the context
    is built the way ``asyncpg.connect_utils`` builds it: the chain checked at
    ``require`` and ``verify-ca``, and the host name as well at ``verify-full``.
    """

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = sslmode == "verify-full"
    context.verify_mode = ssl.CERT_REQUIRED
    try:
        context.load_verify_locations(cafile=sslrootcert)
    except (OSError, ssl.SSLError) as exc:
        # The reason names the file and the failure, never the URL around it.
        msg = f"database_url sets sslrootcert={sslrootcert}, which could not be read as a CA file: {exc}"
        raise ValueError(msg) from exc
    if ssl.HAS_ALPN:
        context.set_alpn_protocols(_ALPN_PROTOCOLS)
    return context


def _to_async_url(database_url: str) -> tuple[str, dict[str, Any]]:
    """Convert a sync SQLAlchemy URL into its async equivalent."""

    url: URL = make_url(database_url)
    connect_args: dict[str, Any] = {}
    drivername = url.drivername

    if drivername.startswith("sqlite"):
        async_url = url.set(drivername="sqlite+aiosqlite")
        connect_args["check_same_thread"] = False
        return async_url.render_as_string(hide_password=False), connect_args

    if drivername in {"postgresql", "postgresql+psycopg2"}:
        query = dict(url.query)
        unknown = sorted(set(query) - _DRIVER_QUERY_PARAMS - _MAPPED_QUERY_PARAMS)
        if unknown:
            msg = (
                f"database_url carries PostgreSQL parameters this gateway does not translate for asyncpg: "
                f"{', '.join(unknown)}. Supported: "
                f"{', '.join(sorted(_MAPPED_QUERY_PARAMS | {'prepared_statement_cache_size'}))}, "
                "and any parameter asyncpg.connect accepts."
            )
            raise ValueError(msg)
        sslmode = query.pop("sslmode", None)
        if sslmode is not None and sslmode not in _SSLMODES:
            msg = f"database_url sets sslmode={sslmode}, which is not one of: {', '.join(sorted(_SSLMODES))}."
            raise ValueError(msg)
        sslrootcert = query.pop("sslrootcert", None)
        if isinstance(sslrootcert, tuple):
            sslrootcert = sslrootcert[-1]
        # A mode the URL names is carried as one, never the default, so it cannot
        # be overridden by PGSSLMODE behind the operator's back.
        if sslrootcert and sslmode in _VERIFYING_SSLMODES:
            connect_args["ssl"] = _ssl_context(sslmode, sslrootcert)
        elif sslmode is not None:
            # A string asyncpg reads itself, kept on the URL so the engine and
            # Alembic share one run of the same translation.
            query["ssl"] = sslmode
        application_name = query.pop("application_name", None)
        if isinstance(application_name, tuple):
            application_name = application_name[-1]
        async_url = url.set(drivername="postgresql+asyncpg", query=query)
        if application_name:
            # Merged with the statement timeout the engine adds, not replacing it.
            connect_args["server_settings"] = {"application_name": application_name}
        return async_url.render_as_string(hide_password=False), connect_args

    if drivername == "postgresql+asyncpg":
        return database_url, connect_args

    return database_url, connect_args


def to_sync_url(database_url: str) -> str:
    """Convert an async SQLAlchemy URL into its sync equivalent.

    Alembic builds a synchronous engine, so an async URL reaches it as a driver
    it cannot run and fails with ``MissingGreenlet``. The app engine accepts
    either form (see :func:`_to_async_url`), so the documented
    ``sqlite+aiosqlite://`` URL must not be the one thing that breaks startup.

    A bare ``postgresql://`` gains its psycopg2 driver; any other URL that is
    already synchronous, or whose driver has no async counterpart here, is
    returned unchanged. An asyncpg URL's query is rewritten for libpq, so an
    option only asyncpg understands cannot fail the sync connection.
    """

    url: URL = make_url(database_url)
    sync_drivername = _ASYNC_TO_SYNC_DRIVER.get(url.drivername)
    if sync_drivername is None:
        return database_url
    query = dict(url.query)
    if url.drivername == "postgresql+asyncpg":
        for name in _ASYNC_ONLY_QUERY_PARAMS:
            query.pop(name, None)
        for async_name, libpq_name in _ASYNC_TO_LIBPQ_QUERY_PARAMS.items():
            if async_name in query:
                query[libpq_name] = query.pop(async_name)
    return url.set(drivername=sync_drivername, query=query).render_as_string(hide_password=False)


def sqlite_database_file(database_url: str) -> Path | None:
    """The file a SQLite ``database_url`` names, or ``None`` for any other database.

    An in-memory database and a ``file:`` URI name no file a key could sit beside.
    """
    url: URL = make_url(database_url)
    database = url.database
    if (
        not url.drivername.startswith("sqlite")
        or not database
        or database == ":memory:"
        or database.startswith("file:")
    ):
        return None
    return Path(database)


async def holds_encrypted_secrets() -> bool:
    """Whether any row holds a value sealed with the secret key, which is every ``encrypted_*`` column.

    Read from the database's own schema rather than the models, so it answers for
    the tables that exist, whichever revision they are at.
    """
    if _engine is None:
        msg = "Database not initialized. Call init_db() first."
        raise RuntimeError(msg)
    async with _engine.connect() as connection:
        return await connection.run_sync(_holds_encrypted_secrets)


def _holds_encrypted_secrets(connection: Connection) -> bool:
    inspector = inspect(connection)
    for table_name in inspector.get_table_names():
        for reflected in inspector.get_columns(table_name):
            name = reflected["name"]
            if not name.startswith("encrypted_"):
                continue
            sealed = select(literal(1)).select_from(table(table_name)).where(column(name).is_not(None)).limit(1)
            if connection.execute(sealed).first() is not None:
                return True
    return False


def shipped_alembic_dir() -> Path:
    """The `alembic/` directory beside the source tree, as the image lays it out."""
    return Path(__file__).resolve().parents[3] / "alembic"


def _run_migrations(database_url: str) -> None:
    alembic_cfg = Config()
    alembic_cfg.set_main_option("script_location", str(shipped_alembic_dir()))
    # set_main_option stores the value in a configparser.ConfigParser, whose
    # interpolation treats a lone "%" as the start of a variable reference. A
    # URL-decoded password containing "%" (e.g. from an encoded "+") then
    # fails with "invalid interpolation syntax" before any migration runs.
    # Doubling it is configparser's own documented escape for a literal "%".
    alembic_cfg.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    alembic_cfg.attributes["configure_logger"] = False
    command.upgrade(alembic_cfg, "head")


def _configure_sqlite_pragmas(engine: AsyncEngine) -> None:
    """Apply per-connection SQLite pragmas.

    ``foreign_keys`` enforces referential integrity. ``journal_mode=WAL`` lets
    readers and the single writer proceed concurrently instead of blocking each
    other, and ``busy_timeout`` makes a connection wait for a held lock rather
    than immediately raising "database is locked". Together the latter two
    remove the lock-contention races that otherwise surface as intermittent HTTP
    500s (e.g. an auth lookup colliding with a key-creation write).
    """
    sync_engine = engine.sync_engine

    @event.listens_for(sync_engine, "connect")
    def _set_sqlite_pragma(dbapi_connection: Any, _: Any) -> None:  # noqa: ANN001, ANN202
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS}")
        cursor.close()


def _begin_sqlite_transactions(engine: AsyncEngine) -> None:
    """Begin a SQLite transaction before a savepoint that would otherwise open one.

    The driver begins a transaction only before a write, so a savepoint opened
    before any write is the outermost transaction: releasing it commits, and a
    later rollback cannot undo it. Beginning first makes the savepoint nest, as it
    does on PostgreSQL. Only that case changes: beginning every transaction at its
    start instead would hold each session's reads in a transaction, and a write
    after another session's commit would then fail at once as "database is
    locked" rather than wait.
    """

    @event.listens_for(engine.sync_engine, "savepoint")
    def _begin_before_savepoint(connection: Any, _name: str) -> None:  # noqa: ANN001, ANN202
        """Begin unless a write already began the transaction."""
        if not connection.connection.driver_connection.in_transaction:
            connection.exec_driver_sql("BEGIN")


# What a database call can raise once a client-side ``command_timeout`` is set.
#
# asyncpg raises a bare ``asyncio.TimeoutError`` (``builtins.TimeoutError`` on
# 3.11+) when a command exceeds it, and SQLAlchemy's asyncpg dialect translates
# only asyncpg's own exception classes, so it would propagate untranslated past
# every ``except SQLAlchemyError`` arm in the codebase. Those arms are what turn
# a database failure into a 503 rather than a 500, release a budget hold rather
# than leaking it, and roll a usage-log write back rather than dropping it.
#
# ``_install_timeout_translation`` closes that for statements. It cannot close
# it for *connect*: SQLAlchemy only wraps DBAPI errors raised while opening a
# connection, so a ``db_connect_timeout`` still surfaces as a plain
# ``TimeoutError``. Handlers on the request path therefore catch both.
DATABASE_ERRORS: tuple[type[BaseException], ...] = (SQLAlchemyError, TimeoutError)

# The database refusing a row for what it holds, as opposed to being unreachable:
# trying again changes nothing, and the other rows written with it may be fine.
DATA_ERRORS: tuple[type[BaseException], ...] = (IntegrityError, DataError)


def database_refusal(exc: BaseException) -> tuple[str | None, str | None]:
    """The SQLSTATE (or SQLite error name) and the constraint name a refused statement carries.

    Read from the driver's own fields, never from the message, which carries the
    statement's bound parameters. SQLite names no constraint, so the second value
    is None there.
    """
    orig = getattr(exc, "orig", None)
    # asyncpg's own exception, under SQLAlchemy's adapter, is the most specific.
    driver = getattr(orig, "__cause__", None) or orig
    diag = getattr(orig, "diag", None)  # psycopg
    code = getattr(orig, "sqlstate", None) or getattr(orig, "pgcode", None) or getattr(orig, "sqlite_errorname", None)
    constraint = getattr(driver, "constraint_name", None) or getattr(diag, "constraint_name", None)
    return code, constraint


def describe_database_error(exc: BaseException) -> str:
    """Name a database error by its classes, SQLSTATE and constraint, never its message.

    The message carries the statement's bound parameters, and PostgreSQL's
    DETAIL for a constraint failure carries the row itself, so ``str(exc)`` (or a
    logged traceback, which prints it) can put a stored credential in a log line.
    What is kept here tells a lock timeout from a duplicate from a lost
    connection, which is what an operator reading the log needs.
    """
    orig = getattr(exc, "orig", None)
    driver = getattr(orig, "__cause__", None) or orig
    code, constraint = database_refusal(exc)
    parts = [type(exc).__name__]
    if driver is not None and type(driver).__name__ != type(exc).__name__:
        parts.append(type(driver).__name__)
    if code:
        parts.append(f"sqlstate={code}")
    if constraint:
        parts.append(f"constraint={constraint}")
    return " ".join(parts)


def translate_timeout_error(context: Any) -> None:
    """Re-raise a bare command timeout as a ``SQLAlchemyError``.

    A SQLAlchemy ``handle_error`` listener. Anything that is already a
    ``SQLAlchemyError``, or is not a timeout at all, is left alone: re-wrapping
    would erase the distinction between an ``IntegrityError`` and an
    ``OperationalError`` that callers switch on.
    """
    original = context.original_exception
    if isinstance(original, TimeoutError) and not isinstance(original, SQLAlchemyError):
        raise OperationalError("database statement timed out (db_command_timeout)", None, original) from original


def _install_timeout_translation(engine: AsyncEngine) -> None:
    """Normalize what a statement on *engine* can raise.

    One listener per engine rather than a widened ``except`` at each of the
    ~80 call sites: the exception type a statement can raise is a property of
    how the engine is configured, so the engine is where it is normalized.
    """
    event.listen(engine.sync_engine, "handle_error", translate_timeout_error)


# A connection checked in more recently than this is handed out without a ping.
# What the ping catches is a socket the server or a NAT closed while it sat idle,
# which takes minutes of idleness, while a request checks a connection out and
# back in several times: with asyncpg each ping is BEGIN, a statement and
# ROLLBACK, so pinging every checkout was three round trips per commit.
PING_AFTER_IDLE_SEC = 5.0
_CHECKED_IN_AT = "otari_checked_in_at"


def _install_idle_ping(engine: AsyncEngine) -> None:
    """Ping a pooled connection on checkout only when it has sat idle.

    SQLAlchemy's custom pessimistic disconnect recipe: a checkout listener that
    raises ``DisconnectionError`` has the pool discard the connection and check
    out another, as ``pool_pre_ping`` does for a failed ping.
    """
    pool = engine.sync_engine.pool
    dialect = engine.sync_engine.dialect

    def _stamp(_dbapi_connection: Any, record: Any, *_: Any) -> None:
        record.info[_CHECKED_IN_AT] = time.monotonic()

    def _ping_if_idle(dbapi_connection: Any, record: Any, _proxy: Any) -> None:
        checked_in_at = record.info.get(_CHECKED_IN_AT)
        if checked_in_at is not None and time.monotonic() - checked_in_at < PING_AFTER_IDLE_SEC:
            return
        try:
            dialect.do_ping(dbapi_connection)
        except (dialect.loaded_dbapi.Error, OSError, TimeoutError) as exc:
            raise DisconnectionError("pooled connection failed its ping") from exc

    event.listen(pool, "connect", _stamp)
    event.listen(pool, "checkin", _stamp)
    event.listen(pool, "checkout", _ping_if_idle)


async def release_session(session: AsyncSession) -> bool:
    """End *session*'s transaction so its connection goes back to the pool.

    The gateway's request path reads the API key, the billed user and its
    budget, the organization's guardrails and the workspace's tool rows on the
    request-scoped session from :func:`get_db`. That session opens a
    transaction on its first statement and holds its connection until something
    ends it, and ``get_db`` only closes it when the request is over. Called
    before dispatching upstream, this keeps one pooled connection from being
    pinned for the whole provider call, which would make
    ``db_pool_size + db_max_overflow`` a ceiling on concurrent *provider calls*
    rather than on concurrent database work. Past that ceiling a request waits
    ``db_pool_timeout`` and is then refused by the authentication dependency,
    whose database-error arm reports a pool timeout as an authentication
    outage.

    Commits rather than closes, so the session stays usable: settlement and the
    failure-row write that follow dispatch simply check a connection back out.
    Safe to commit because the session factory sets ``expire_on_commit=False``
    and no ORM ``relationship()`` is declared anywhere, so nothing the caller
    already loaded is reloaded afterwards.

    Returns whether the transaction was committed. A failure is not raised: the
    caller is about to reach the provider, and losing a request that passed
    every gate because the connection could not be handed back early is the
    worse outcome. The session is rolled back in that case, because a failed
    commit leaves it unusable and the settlement writes after dispatch would
    otherwise raise ``PendingRollbackError`` on it.
    """
    try:
        await session.commit()
    except DATABASE_ERRORS as exc:
        logger.warning("Could not release the database connection before dispatch: %s", describe_database_error(exc))
        with contextlib.suppress(*DATABASE_ERRORS):
            await session.rollback()
        return False
    return True


REQUEST_POOL = "request"
LOG_POOL = "log"

# The configured ``max_overflow`` of each live pool, by pool name. ``QueuePool``
# has no public accessor for it, and the gateway is the side that chose the
# value, so it is recorded here at :func:`init_db` time rather than read back
# off the pool.
_pool_max_overflow: dict[str, int] = {}


@runtime_checkable
class _CountingPool(Protocol):
    """The counters a ``QueuePool`` keeps and a ``NullPool`` does not."""

    def checkedout(self) -> int: ...
    def checkedin(self) -> int: ...
    def overflow(self) -> int: ...
    def size(self) -> int: ...


@dataclass(frozen=True, slots=True)
class PoolStats:
    """A point-in-time reading of one engine's connection pool."""

    checked_out: int
    checked_in: int
    overflow: int
    size: int
    max_overflow: int

    @property
    def capacity(self) -> int:
        """The most connections this pool will ever hand out at once."""
        return self.size + self.max_overflow


def _engine_pool_stats(engine: AsyncEngine | None, max_overflow: int) -> PoolStats | None:
    """Read *engine*'s pool.

    Returns ``None`` when there is no pool to read: no engine yet, or a pool
    with no counters (``NullPool``, which SQLite uses).
    """
    if engine is None:
        return None
    pool = engine.pool
    if not isinstance(pool, _CountingPool):
        return None
    # ``QueuePool`` reports a negative overflow until it has opened its base
    # connections.
    overflow = max(pool.overflow(), 0)
    return PoolStats(
        checked_out=pool.checkedout(),
        checked_in=pool.checkedin(),
        overflow=overflow,
        size=pool.size(),
        max_overflow=max_overflow,
    )


def pool_stats() -> dict[str, PoolStats]:
    """Pool stats for every active engine, keyed by pool name.

    A pool with nothing to report is omitted, so the result is empty before
    :func:`init_db` runs and on SQLite.
    """
    readings = {
        REQUEST_POOL: _engine_pool_stats(_engine, _pool_max_overflow.get(REQUEST_POOL, 0)),
        LOG_POOL: _engine_pool_stats(_log_engine, _pool_max_overflow.get(LOG_POOL, 0)),
    }
    return {name: stats for name, stats in readings.items() if stats is not None}


class _PoolCollector(Collector):
    """Publish the connection-pool counters at scrape time.

    A collector rather than gauges refreshed on a timer: the counters are
    already maintained by SQLAlchemy, so every scrape reads the live pool with
    no way to lag it, and a pool that reports nothing emits no series at all
    rather than leaving a stale value behind.
    """

    def collect(self) -> Iterator[GaugeMetricFamily]:
        checked_out = GaugeMetricFamily(
            "gateway_db_pool_connections_checked_out",
            "Pooled database connections currently checked out",
            labels=["pool"],
        )
        idle = GaugeMetricFamily(
            "gateway_db_pool_connections_idle",
            "Pooled database connections checked in and available",
            labels=["pool"],
        )
        overflow = GaugeMetricFamily(
            "gateway_db_pool_overflow_connections",
            "Database connections open beyond the base pool size",
            labels=["pool"],
        )
        capacity = GaugeMetricFamily(
            "gateway_db_pool_capacity",
            "Most database connections the pool will hand out at once (size plus max overflow)",
            labels=["pool"],
        )
        for name, stats in pool_stats().items():
            checked_out.add_metric([name], stats.checked_out)
            idle.add_metric([name], stats.checked_in)
            overflow.add_metric([name], stats.overflow)
            capacity.add_metric([name], stats.capacity)
        yield checked_out
        yield idle
        yield overflow
        yield capacity


REGISTRY.register(_PoolCollector())


def engine_kwargs(
    config: GatewayConfig,
    *,
    connect_args: dict[str, Any],
    is_sqlite: bool,
    pool_size: int | None = None,
    max_overflow: int | None = None,
) -> dict[str, Any]:
    """Build ``create_async_engine`` kwargs for this deployment's database.

    ``connect_args`` is copied, not adopted, so two engines built from the same
    parsed URL cannot rewrite each other's arguments. ``pool_size`` /
    ``max_overflow`` override the configured request-pool sizes for a secondary
    pool; PostgreSQL only, since SQLite runs on ``NullPool``.

    The PostgreSQL arm adds the timeouts that otherwise do not exist anywhere on
    the database path. A ping on checkout is what keeps a connection the server
    has closed from being handed to a request (``_install_idle_ping``, which
    PostgreSQL uses in place of ``pool_pre_ping``), but the ping is itself a
    statement: on a socket that went away without a FIN, which managed
    PostgreSQL and the NAT in front of it do to idle connections routinely, it
    blocks on TCP retransmission rather than failing. With no ``command_timeout``
    that wait is the operating system's to end, minutes later, and every request
    behind it is waiting on a pool slot the whole time. ``pool_recycle`` retires
    connections before they get old enough to be in that state at all.
    """
    # Copied, never mutated in place: two engines are built from one set of
    # parsed URL arguments, and the first has already captured the reference by
    # the time the second is built.
    args = dict(connect_args)
    # A database error's message would otherwise carry the statement's bound
    # parameters, stored credentials included, into every log line that prints it.
    kwargs: dict[str, Any] = {"connect_args": args, "hide_parameters": True}
    if is_sqlite:
        kwargs["pool_pre_ping"] = True
        kwargs["poolclass"] = NullPool
        return kwargs

    kwargs["pool_size"] = config.db_pool_size if pool_size is None else pool_size
    kwargs["max_overflow"] = config.db_max_overflow if max_overflow is None else max_overflow
    kwargs["pool_timeout"] = config.db_pool_timeout
    if config.db_pool_recycle >= 0:
        kwargs["pool_recycle"] = config.db_pool_recycle

    args["timeout"] = config.db_connect_timeout
    if config.db_command_timeout > 0:
        args["command_timeout"] = config.db_command_timeout
    if config.db_statement_timeout_ms > 0:
        # Server-side backstop for the client-side ``command_timeout`` above:
        # this one still ends the statement when the client is the wedged half.
        # Configured to fire after it, so the translated client-side error is
        # the one callers normally see.
        server_settings = dict(args.get("server_settings") or {})
        server_settings.setdefault("statement_timeout", str(config.db_statement_timeout_ms))
        args["server_settings"] = server_settings
    return kwargs


def init_db(config: GatewayConfig) -> None:
    """Initialize async database engine and optionally run migrations."""

    global _engine, _SessionLocal, _log_engine, _LogSessionLocal  # noqa: PLW0603

    database_url = config.database_url
    async_url, connect_args = _to_async_url(database_url)

    is_sqlite = async_url.startswith("sqlite+aiosqlite")

    _engine = create_async_engine(
        async_url,
        **engine_kwargs(config, connect_args=connect_args, is_sqlite=is_sqlite),
    )
    _install_timeout_translation(_engine)
    install_change_audit()
    if not is_sqlite:
        _install_idle_ping(_engine)
    _SessionLocal = async_sessionmaker(_engine, expire_on_commit=False)
    _pool_max_overflow[REQUEST_POOL] = config.db_max_overflow

    if is_sqlite:
        _configure_sqlite_pragmas(_engine)
        _begin_sqlite_transactions(_engine)
        # No second engine on SQLite. It would gain nothing (``NullPool``
        # ignores ``db_log_pool_size``) and would cost something: a second set
        # of connections to the same file, contending for its single writer
        # without the busy timeout and foreign-key pragmas configured above.
        # SQLite is the default for a bare run and for the OSS edition smoke
        # test, so that would be an intermittent "database is locked" on the
        # most common path.
        _log_engine = None
        _LogSessionLocal = _SessionLocal
    else:
        # Usage logging gets a pool of its own. It shares the request pool's
        # database, but not its contention: a saturated request pool used to
        # time the writer out too, and a dropped usage row is unrecoverable.
        # Metering is how spend, budgets and the activity log are reconstructed
        # afterwards, so it must not be the first thing a busy gateway loses.
        # Small and with no overflow, because the writer batches and is never a
        # source of bursts.
        _log_engine = create_async_engine(
            async_url,
            **engine_kwargs(
                config,
                connect_args=connect_args,
                is_sqlite=is_sqlite,
                pool_size=config.db_log_pool_size,
                max_overflow=0,
            ),
        )
        _install_timeout_translation(_log_engine)
        _install_idle_ping(_log_engine)
        _LogSessionLocal = async_sessionmaker(_log_engine, expire_on_commit=False)
        _pool_max_overflow[LOG_POOL] = 0

    if config.auto_migrate:
        _run_migrations(database_url)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency that yields an AsyncSession."""

    if _SessionLocal is None:
        msg = "Database not initialized. Call init_db() first."
        raise RuntimeError(msg)

    async with _SessionLocal() as session:
        yield session


@asynccontextmanager
async def create_session() -> AsyncIterator[AsyncSession]:
    """Async context manager for creating sessions outside request scope."""

    if _SessionLocal is None:
        msg = "Database not initialized. Call init_db() first."
        raise RuntimeError(msg)

    async with _SessionLocal() as session:
        yield session


@asynccontextmanager
async def create_log_session() -> AsyncIterator[AsyncSession]:
    """Session for the usage-log writer, on the metering pool.

    Falls back to the request pool when :func:`init_db` has not run, which is
    only the case in tests that construct a writer directly.
    """
    factory = _LogSessionLocal or _SessionLocal
    if factory is None:
        msg = "Database not initialized. Call init_db() first."
        raise RuntimeError(msg)

    async with factory() as session:
        yield session


def _take_engines() -> list[AsyncEngine]:
    """Forget the active engines and hand them to the caller to dispose."""

    global _engine, _SessionLocal, _log_engine, _LogSessionLocal  # noqa: PLW0603

    engines = [engine for engine in (_engine, _log_engine) if engine is not None]
    _engine = None
    _SessionLocal = None
    _log_engine = None
    _LogSessionLocal = None
    _pool_max_overflow.clear()
    return engines


async def dispose_db() -> None:
    """Close the active engines' pooled connections at shutdown.

    Without this the pools live until garbage collection, on an event loop
    that is by then closed; every connection then goes down with a warning
    instead of a close, and holds its server slot until then.
    """
    for engine in _take_engines():
        await engine.dispose()


def reset_db() -> None:
    """Dispose the active engine so it can be re-initialized (testing helper)."""

    engines = _take_engines()
    if not engines:
        return

    async def _dispose_all() -> None:
        for engine in engines:
            await engine.dispose()

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(_dispose_all())
    else:
        loop.create_task(_dispose_all())


__all__ = [
    "DATABASE_ERRORS",
    "LOG_POOL",
    "REQUEST_POOL",
    "PoolStats",
    "create_log_session",
    "create_session",
    "dispose_db",
    "engine_kwargs",
    "get_db",
    "init_db",
    "pool_stats",
    "release_session",
    "reset_db",
    "translate_timeout_error",
]
