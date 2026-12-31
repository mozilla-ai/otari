from __future__ import annotations

import asyncio
import contextlib
import ssl
import time
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from inspect import signature
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import parse_qs, unquote, urlsplit

import asyncpg  # type: ignore[import-untyped]
from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from alembic.util import CommandError
from sqlalchemy import column, event, inspect, literal, select, table
from sqlalchemy.engine import URL, Connection, make_url
from sqlalchemy.exc import (
    ArgumentError,
    DataError,
    DisconnectionError,
    IntegrityError,
    OperationalError,
    SQLAlchemyError,
)
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool
from sqlalchemy.util import asbool

from gateway.core.change_audit import install_change_audit
from gateway.core.config import GatewayConfig
from gateway.core.endpoint_urls import redact_url_secrets
from gateway.core.lock_tracking import install_lock_tracking
from gateway.log_config import logger
from gateway.metrics import REGISTRY, Collector, GaugeMetricFamily

_engine: AsyncEngine | None = None
_SessionLocal: async_sessionmaker[AsyncSession] | None = None
_log_engine: AsyncEngine | None = None
_LogSessionLocal: async_sessionmaker[AsyncSession] | None = None

_SQLITE_BUSY_TIMEOUT_MS = 5000

# A bare ``postgresql`` is named explicitly because SQLAlchemy 2.1 resolves it to psycopg 3, which
# is not installed.
_ASYNC_TO_SYNC_DRIVER = {
    "sqlite+aiosqlite": "sqlite",
    "postgresql+asyncpg": "postgresql+psycopg2",
    "postgresql": "postgresql+psycopg2",
}

# Every mode is a string asyncpg reads itself with libpq's meaning; only a CA file named by a
# verifying mode needs an SSLContext.
_SSLMODES = frozenset({"disable", "allow", "prefer", "require", "verify-ca", "verify-full"})

_VERIFYING_SSLMODES = frozenset({"require", "verify-ca", "verify-full"})

# Any other key is libpq's and asyncpg would raise on it at first checkout or misread it, so it is
# refused at startup.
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
    """The context is built as asyncpg.connect_utils builds it: chain checked at require and verify-
    ca, host name too at verify-full.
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
            # Counted, not named: this message carries no text from the URL.
            msg = (
                f"database_url carries {len(unknown)} PostgreSQL parameter(s) this gateway does not translate for "
                f"asyncpg. Supported: {', '.join(sorted(_MAPPED_QUERY_PARAMS | {'prepared_statement_cache_size'}))}, "
                "and any parameter asyncpg.connect accepts. Percent-encode any special character in its password."
            )
            raise ValueError(msg)
        sslmode = query.pop("sslmode", None)
        if sslmode is not None and sslmode not in _SSLMODES:
            msg = f"database_url sets an sslmode that is not one of: {', '.join(sorted(_SSLMODES))}."
            raise ValueError(msg)
        sslrootcert = query.pop("sslrootcert", None)
        if isinstance(sslrootcert, tuple):
            sslrootcert = sslrootcert[-1]
        # A mode the URL names is carried as one, so PGSSLMODE cannot override it behind the
        # operator's back.
        if sslrootcert and sslmode in _VERIFYING_SSLMODES:
            connect_args["ssl"] = _ssl_context(sslmode, sslrootcert)
        elif sslmode is not None:
            query["ssl"] = sslmode
        application_name = query.pop("application_name", None)
        if isinstance(application_name, tuple):
            application_name = application_name[-1]
        async_url = url.set(drivername="postgresql+asyncpg", query=query)
        if application_name:
            connect_args["server_settings"] = {"application_name": application_name}
        return async_url.render_as_string(hide_password=False), connect_args

    if drivername == "postgresql+asyncpg":
        return database_url, connect_args

    return database_url, connect_args


def to_sync_url(database_url: str) -> str:
    """Alembic builds a synchronous engine, so an async URL reaches it as a driver it cannot run and
    fails with MissingGreenlet. An asyncpg URL's query is rewritten for libpq, which psycopg2 hands
    every key to.
    """

    url: URL = make_url(database_url)
    sync_drivername = _ASYNC_TO_SYNC_DRIVER.get(url.drivername)
    if sync_drivername is None:
        return database_url
    query = dict(url.query)
    if url.drivername in {"postgresql", "postgresql+asyncpg"}:
        for name in _ASYNC_ONLY_QUERY_PARAMS:
            query.pop(name, None)
        for async_name, libpq_name in _ASYNC_TO_LIBPQ_QUERY_PARAMS.items():
            if async_name in query:
                query.setdefault(libpq_name, query.pop(async_name))
    return url.set(drivername=sync_drivername, query=query).render_as_string(hide_password=False)


def redact_database_url(database_url: str) -> str:
    """Mask a database URL's password and query values for a diagnostic.

    urlsplit reads a "#" or "?" in an unquoted password as the start of the fragment or query and
    leaves the rest of the password in clear, so the URL is rendered from the parts SQLAlchemy
    parses the way the engine does before the generic redaction masks the query.
    """
    try:
        rendered = make_url(database_url).render_as_string(hide_password=True)
    except (ArgumentError, ValueError):
        if "#" in database_url or "?" in database_url:
            return "***"
        return redact_url_secrets(database_url)
    return redact_url_secrets(rendered)


def _sqlite_uri_file(database_url: str) -> Path | None:
    """The file of a ``file:`` URL, which SQLite reads as a URI only with ``uri=true``."""
    url: URL = make_url(database_url)
    database = url.database or ""
    if not url.drivername.startswith("sqlite") or not database.startswith("file:"):
        return None
    if not asbool(url.query.get("uri", False)):
        return Path(database)
    uri = urlsplit(database)
    path = unquote(uri.path)
    in_memory = path == ":memory:" or "memory" in (url.query.get("mode"), *parse_qs(uri.query).get("mode", []))
    return None if in_memory or not path else Path(path)


def sqlite_database_file(database_url: str) -> Path | None:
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


def _alembic_config(database_url: str) -> Config:
    alembic_cfg = Config()
    alembic_cfg.set_main_option("script_location", str(shipped_alembic_dir()))
    # set_main_option uses ConfigParser interpolation, so a lone "%" in a URL-decoded password must
    # be doubled or migrations fail.
    alembic_cfg.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    alembic_cfg.attributes["configure_logger"] = False
    return alembic_cfg


def _run_migrations(database_url: str) -> None:
    command.upgrade(_alembic_config(database_url), "head")


def _configure_sqlite_pragmas(engine: AsyncEngine) -> None:
    """WAL and busy_timeout remove lock-contention races that otherwise surface as intermittent HTTP
    500s.
    """
    sync_engine = engine.sync_engine

    @event.listens_for(sync_engine, "connect")
    def _set_sqlite_pragma(dbapi_connection: Any, _: Any) -> None:  # noqa: ANN001, ANN202
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS}")
        # SQLite's own lower() folds ASCII only, where PostgreSQL's folds "É" too. An index on
        # lower() would need rebuilding here; no migration creates one.
        dbapi_connection.create_function(
            "lower", 1, lambda value: None if value is None else str.lower(str(value)), deterministic=True
        )
        cursor.close()


def _begin_sqlite_transactions(engine: AsyncEngine) -> None:
    """The driver begins a transaction only before a write, so a savepoint opened first would be the
    outermost and its release would commit.
    """

    @event.listens_for(engine.sync_engine, "savepoint")
    def _begin_before_savepoint(connection: Any, _name: str) -> None:  # noqa: ANN001, ANN202
        if not connection.connection.driver_connection.in_transaction:
            connection.exec_driver_sql("BEGIN")


# SQLAlchemy does not translate asyncpg's bare TimeoutError, and db_connect_timeout stays a plain
# TimeoutError, so handlers catch both.
DATABASE_ERRORS: tuple[type[BaseException], ...] = (SQLAlchemyError, TimeoutError)
# asyncpg's refused or reset connection arrives as a bare OSError, as a provider's connection errors also do,
# so this is only for a block whose one I/O is the database.
DATABASE_IO_ERRORS: tuple[type[BaseException], ...] = (*DATABASE_ERRORS, OSError)

# The database refused the row itself: retrying changes nothing, and other rows written with it may
# be fine.
DATA_ERRORS: tuple[type[BaseException], ...] = (IntegrityError, DataError)


def database_refusal(exc: BaseException) -> tuple[str | None, str | None]:
    """Read from the driver's own fields, never the message, which carries the statement's bound
    parameters; SQLite names no constraint.
    """
    orig = getattr(exc, "orig", None)
    # asyncpg's own exception, under SQLAlchemy's adapter, is the most specific.
    driver = getattr(orig, "__cause__", None) or orig
    diag = getattr(orig, "diag", None)
    code = getattr(orig, "sqlstate", None) or getattr(orig, "pgcode", None) or getattr(orig, "sqlite_errorname", None)
    constraint = getattr(driver, "constraint_name", None) or getattr(diag, "constraint_name", None)
    return code, constraint


def describe_database_error(exc: BaseException) -> str:
    """The message and PostgreSQL's DETAIL carry bound parameters and the row itself, so str(exc)
    could put a stored credential in a log line.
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
    """Anything already a SQLAlchemyError is left alone: re-wrapping would erase the
    IntegrityError/OperationalError distinction callers use.
    """
    original = context.original_exception
    if isinstance(original, TimeoutError) and not isinstance(original, SQLAlchemyError):
        raise OperationalError("database statement timed out (db_command_timeout)", None, original) from original


def _install_timeout_translation(engine: AsyncEngine) -> None:
    event.listen(engine.sync_engine, "handle_error", translate_timeout_error)


# Pinging every checkout cost three round trips per commit under asyncpg; the ping only catches
# sockets closed while idle.
PING_AFTER_IDLE_SEC = 5.0
_CHECKED_IN_AT = "otari_checked_in_at"


def _install_idle_ping(engine: AsyncEngine) -> None:
    """Raising DisconnectionError from a checkout listener makes the pool discard the connection and
    check out another.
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
    """Commits so the request session does not pin a pooled connection for the whole provider call;
    safe because expire_on_commit=False.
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

# QueuePool has no public accessor for max_overflow, so it is recorded at init_db time.
_pool_max_overflow: dict[str, int] = {}


@runtime_checkable
class _CountingPool(Protocol):
    def checkedout(self) -> int: ...
    def checkedin(self) -> int: ...
    def overflow(self) -> int: ...
    def size(self) -> int: ...


@dataclass(frozen=True, slots=True)
class PoolStats:
    checked_out: int
    checked_in: int
    overflow: int
    size: int
    max_overflow: int

    @property
    def capacity(self) -> int:
        return self.size + self.max_overflow


def _engine_pool_stats(engine: AsyncEngine | None, max_overflow: int) -> PoolStats | None:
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
    readings = {
        REQUEST_POOL: _engine_pool_stats(_engine, _pool_max_overflow.get(REQUEST_POOL, 0)),
        LOG_POOL: _engine_pool_stats(_log_engine, _pool_max_overflow.get(LOG_POOL, 0)),
    }
    return {name: stats for name, stats in readings.items() if stats is not None}


class _PoolCollector(Collector):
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
    """The ping on checkout blocks on TCP retransmission when a socket vanished without a FIN, so
    command_timeout and pool_recycle are needed.
    """
    # Copied, never mutated: two engines are built from one set of parsed URL arguments and the
    # first already holds the reference.
    args = dict(connect_args)
    # Without this a database error's message carries the statement's bound parameters, stored
    # credentials included, into logs.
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
        # Server-side backstop that fires after the client-side command_timeout, so callers normally
        # see the translated client error.
        server_settings = dict(args.get("server_settings") or {})
        server_settings.setdefault("statement_timeout", str(config.db_statement_timeout_ms))
        args["server_settings"] = server_settings
    return kwargs


def init_db(config: GatewayConfig) -> None:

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
    install_lock_tracking()
    if not is_sqlite:
        _install_idle_ping(_engine)
    _SessionLocal = async_sessionmaker(_engine, expire_on_commit=False)
    _pool_max_overflow[REQUEST_POOL] = config.db_max_overflow

    if is_sqlite:
        _configure_sqlite_pragmas(_engine)
        _begin_sqlite_transactions(_engine)
        # No second engine on SQLite: NullPool ignores db_log_pool_size and a second connection set
        # would contend for the single writer.
        _log_engine = None
        _LogSessionLocal = _SessionLocal
    else:
        # Usage logging gets its own small pool without overflow, so a saturated request pool cannot
        # drop usage rows, which are unrecoverable.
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


def _shipped_scripts() -> ScriptDirectory:
    alembic_cfg = Config()
    alembic_cfg.set_main_option("script_location", str(shipped_alembic_dir()))
    return ScriptDirectory.from_config(alembic_cfg)


_ENCODE_PASSWORD = "Special characters in the password must be percent-encoded."
_MIGRATE_FIRST = (
    "A worker never migrates: start an API instance of the same version, or run `otari migrate`, then start the "
    "worker again."
)
_SERVE_MIGRATE_FIRST = "Run `otari migrate` or start without `--no-auto-migrate`."
_URL_UNUSABLE = (
    f"database_url could not be read, or asks for something Otari does not support. Use a postgresql:// or sqlite:// "
    f"URL. {_ENCODE_PASSWORD}"
)

_SchemaCaller = Literal["worker", "serve", "check"]


def _with_guidance(condition: str, caller: _SchemaCaller) -> str:
    if caller == "worker":
        return f"{condition} {_MIGRATE_FIRST}"
    if caller == "serve":
        return f"{condition} {_SERVE_MIGRATE_FIRST}"
    return condition


def _root_error(exc: BaseException) -> BaseException:
    orig = getattr(exc, "orig", None)
    return getattr(orig, "__cause__", None) or orig or exc


def _connection_problem(exc: Exception) -> str:
    root = _root_error(exc)
    name = type(root).__name__
    if isinstance(root, TimeoutError):
        return f"The database did not answer in time ({name})."
    if str(getattr(root, "sqlstate", None) or "").startswith("28"):
        return f"The database refused the login ({name}). {_ENCODE_PASSWORD}"
    # What asyncpg raises for a URL it cannot use, a port out of range included.
    if isinstance(root, ValueError | TypeError | OverflowError):
        return f"{_URL_UNUSABLE} ({name})"
    return (
        f"Could not connect to the database ({name}). Check the host, port and name in database_url. {_ENCODE_PASSWORD}"
    )


async def schema_problem(
    config: GatewayConfig,
    *,
    revision: str = "head",
    allow_ahead: bool = False,
    caller: _SchemaCaller = "worker",
    scripts: ScriptDirectory | None = None,
) -> str | None:
    """What keeps a process that never migrates from starting, or None.

    Every answer is a fixed sentence, with an exception's class name at most: an exception's own text can quote the
    URL, password included.
    """
    script = scripts or _shipped_scripts()
    target = {rev.revision for rev in script.get_revisions(revision) if rev is not None}
    if not target:
        msg = f"No migrations found for target revision {revision!r}."
        raise CommandError(msg)

    database_url = config.database_url
    try:
        file = sqlite_database_file(database_url) or _sqlite_uri_file(database_url)
        if file is not None and not file.exists():
            # Connecting would create it.
            return _with_guidance("The SQLite file named in database_url does not exist.", caller)
        async_url, connect_args = _to_async_url(database_url)
        is_sqlite = async_url.startswith("sqlite+aiosqlite")
        # An engine of its own, which reads the URL and its timeouts as the app's does.
        kwargs = engine_kwargs(config, connect_args=connect_args, is_sqlite=is_sqlite)
        for key in ("pool_size", "max_overflow", "pool_timeout", "pool_recycle"):
            kwargs.pop(key, None)
        kwargs["poolclass"] = NullPool
        engine = create_async_engine(async_url, **kwargs)
    except Exception as exc:
        return f"{_URL_UNUSABLE} ({type(exc).__name__})"

    connected = False
    try:
        async with engine.connect() as connection:
            connected = True
            found = await connection.run_sync(lambda sync: set(MigrationContext.configure(sync).get_current_heads()))
    except Exception as exc:
        if connected:
            return (
                f"Connected to the database but could not read its schema version ({type(_root_error(exc)).__name__})."
            )
        return _connection_problem(exc)
    finally:
        with suppress(Exception):
            await engine.dispose()

    if not found:
        return _with_guidance("The database has no Otari schema yet.", caller)
    known = {rev.revision for rev in script.walk_revisions()}
    unknown = found - known
    known_heads = found - unknown
    if known_heads:
        applied = {rev.revision for head in known_heads for rev in script.iterate_revisions(head, "base")}
        if not target.issubset(applied):
            return _with_guidance("The database schema is older than this version needs.", caller)
    if unknown:
        if allow_ahead:
            return None
        return (
            "The database is at a schema version this version does not know. If a newer version migrated it, "
            "upgrade the worker to that version."
        )
    return None


async def get_db() -> AsyncGenerator[AsyncSession, None]:

    if _SessionLocal is None:
        msg = "Database not initialized. Call init_db() first."
        raise RuntimeError(msg)

    async with _SessionLocal() as session:
        yield session


@asynccontextmanager
async def create_session() -> AsyncIterator[AsyncSession]:

    if _SessionLocal is None:
        msg = "Database not initialized. Call init_db() first."
        raise RuntimeError(msg)

    async with _SessionLocal() as session:
        yield session


@asynccontextmanager
async def create_log_session() -> AsyncIterator[AsyncSession]:
    factory = _LogSessionLocal or _SessionLocal
    if factory is None:
        msg = "Database not initialized. Call init_db() first."
        raise RuntimeError(msg)

    async with factory() as session:
        yield session


def _take_engines() -> list[AsyncEngine]:

    global _engine, _SessionLocal, _log_engine, _LogSessionLocal  # noqa: PLW0603

    engines = [engine for engine in (_engine, _log_engine) if engine is not None]
    _engine = None
    _SessionLocal = None
    _log_engine = None
    _LogSessionLocal = None
    _pool_max_overflow.clear()
    return engines


async def dispose_db() -> None:
    """Without this the pools outlive the event loop, so connections drop with a warning and hold
    their server slot.
    """
    for engine in _take_engines():
        await engine.dispose()


def reset_db() -> None:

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
    "DATABASE_IO_ERRORS",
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
