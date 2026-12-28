"""Check or wait until the database has applied this image's Alembic migrations.

Used by `otari migrate --check` (for example in a Kubernetes init container
when pods run with `--no-auto-migrate` and a separate Job applies migrations).
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from alembic.util import CommandError
from sqlalchemy import Connection, create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import NullPool

from gateway.core.database import redact_database_url, shipped_alembic_dir, sqlite_database_file, to_sync_url
from gateway.core.migration_chain import tables_the_chain_creates

_URL_PATTERN = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s\"'<>]+")


def _redact_urls_in_text(text: str) -> str:
    return _URL_PATTERN.sub(lambda match: redact_database_url(match.group(0)), text)


class MigrationState(StrEnum):
    """Outcome of comparing the database's applied revisions against the image."""

    READY = "ready"
    AHEAD = "ahead"
    PENDING = "pending"
    FOREIGN = "foreign"
    UNREACHABLE = "unreachable"


@dataclass(frozen=True)
class MigrationCheckOutcome:
    """Result of one schema-readiness check."""

    state: MigrationState
    message: str
    current_heads: tuple[str, ...] = ()
    target_revisions: tuple[str, ...] = ()

    @property
    def is_ready(self) -> bool:
        """Whether a pod running this image may start against the database."""
        return self.state in (MigrationState.READY, MigrationState.AHEAD)


@dataclass(frozen=True)
class DatabaseState:
    """What one short-lived connection reads: the stamped revisions and the table names."""

    current_heads: tuple[str, ...] = ()
    tables: frozenset[str] = frozenset()


def alembic_script_directory(alembic_dir: Path | None = None) -> ScriptDirectory:
    """Load the Alembic script directory shipped with this package."""
    alembic_cfg = Config()
    alembic_cfg.set_main_option("script_location", str(alembic_dir or shipped_alembic_dir()))
    return ScriptDirectory.from_config(alembic_cfg)


def resolve_target_revisions(scripts: ScriptDirectory, revision: str = "head") -> tuple[str, ...]:
    """Resolve a target revision specifier (such as ``head``) to concrete revision IDs."""
    resolved = tuple(rev.revision for rev in scripts.get_revisions(revision) if rev is not None)
    if not resolved:
        msg = f"No migrations found for target revision {revision!r}."
        raise CommandError(msg)
    return resolved


def _connect_args(database_url: str, timeout_s: float | None) -> dict[str, Any]:
    """Bound the connection attempt by ``timeout_s``, so a stalled host cannot outlast
    ``--timeout``.

    psycopg2 takes whole seconds; SQLite connects to a file and has no equivalent.
    """
    if timeout_s is None:
        return {}
    if not make_url(to_sync_url(database_url)).drivername.startswith("postgresql"):
        return {}
    return {"connect_args": {"connect_timeout": max(1, math.ceil(timeout_s))}}


def _cap_statement_timeout(connection: Connection, timeout_s: float | None, started: float) -> None:
    """Bound the reads by what the connection left of the attempt budget.

    Without this the connection and the reads would each get the whole budget.
    """
    if timeout_s is None or connection.dialect.name != "postgresql":
        return
    remaining_ms = max(1, math.ceil((timeout_s - (time.monotonic() - started)) * 1000))
    connection.execute(text(f"SET statement_timeout = {remaining_ms}"))


def read_database_state(database_url: str, *, timeout_s: float | None = None) -> DatabaseState:
    """Read the stamped revision heads and the table names over a short-lived connection."""
    sqlite_file = sqlite_database_file(database_url)
    # Opening a SQLite URL creates the file, and the init container must not become the first
    # writer of the database the migration Job owns.
    if sqlite_file is not None and sqlite_file.parent.is_dir() and not sqlite_file.exists():
        return DatabaseState()
    # NullPool avoids holding idle connections across init-container poll intervals
    # and stays friendly to PgBouncer transaction pooling.
    started = time.monotonic()
    engine = create_engine(
        to_sync_url(database_url),
        poolclass=NullPool,
        **_connect_args(database_url, timeout_s),
    )
    try:
        with engine.connect() as connection:
            _cap_statement_timeout(connection, timeout_s, started)
            heads = MigrationContext.configure(connection).get_current_heads()
            tables = frozenset(inspect(connection).get_table_names())
        return DatabaseState(current_heads=heads, tables=tables)
    finally:
        engine.dispose()


def assess_migrations(
    state: DatabaseState,
    scripts: ScriptDirectory,
    revision: str = "head",
) -> MigrationCheckOutcome:
    """Compare the database's state against the target revision in ``scripts``."""
    target_revs = resolve_target_revisions(scripts, revision)
    current_heads = state.current_heads
    if not current_heads:
        return MigrationCheckOutcome(
            state=MigrationState.PENDING,
            message=f"database has no migrations applied yet (target: {', '.join(target_revs)})",
            current_heads=current_heads,
            target_revisions=target_revs,
        )

    known = {script.revision for script in scripts.walk_revisions()}
    known_heads = [head for head in current_heads if head in known]
    unknown = sorted(set(current_heads) - known)

    # A head this image does not ship cannot be walked, so a missing revision is only
    # provable from the heads that can be: a newer release's database looks ahead, not behind.
    applied = {script.revision for head in known_heads for script in scripts.iterate_revisions(head, "base")}
    missing = [rev for rev in target_revs if rev not in applied] if known_heads else []
    if missing:
        target_chain = {script.revision for rev in target_revs for script in scripts.iterate_revisions(rev, "base")}
        return MigrationCheckOutcome(
            state=MigrationState.PENDING,
            message=(
                f"{len(target_chain - applied)} migration(s) pending "
                f"(current: {', '.join(sorted(current_heads))}, target: {', '.join(target_revs)})"
            ),
            current_heads=current_heads,
            target_revisions=target_revs,
        )

    if unknown:
        # Alembic records only the current head, not full history. During a rolling
        # deploy or rollback an older image sees a revision ID it does not ship, and
        # the tables this chain creates are what tell otari's newer database apart from
        # another application's, which must not be reported ready.
        if state.tables & tables_the_chain_creates(scripts):
            return MigrationCheckOutcome(
                state=MigrationState.AHEAD,
                message=(
                    f"database is at revision(s) {', '.join(unknown)}, which are not in this image "
                    "(likely migrated by a newer release)"
                ),
                current_heads=current_heads,
                target_revisions=target_revs,
            )
        return MigrationCheckOutcome(
            state=MigrationState.FOREIGN,
            message=(
                f"database is stamped with revision(s) {', '.join(unknown)}, which are not otari's, and holds "
                "none of the tables otari's migrations create. Point OTARI_DATABASE_URL at otari's own database."
            ),
            current_heads=current_heads,
            target_revisions=target_revs,
        )

    return MigrationCheckOutcome(
        state=MigrationState.READY,
        message=f"database is up to date at revision(s) {', '.join(sorted(current_heads))}",
        current_heads=current_heads,
        target_revisions=target_revs,
    )


def _attempt_timeout(connect_timeout_s: float | None, remaining_s: float | None) -> float | None:
    """What one attempt may take: the configured connect timeout, capped by the check's budget."""
    if remaining_s is None:
        return connect_timeout_s
    if connect_timeout_s is None:
        return remaining_s
    return min(connect_timeout_s, remaining_s)


def wait_for_migrations(
    database_url: str,
    *,
    revision: str = "head",
    timeout_s: float = 0.0,
    interval_s: float = 5.0,
    connect_timeout_s: float | None = None,
    scripts: ScriptDirectory | None = None,
    read_state: Callable[[float | None], DatabaseState] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    on_wait: Callable[[MigrationCheckOutcome], None] | None = None,
) -> MigrationCheckOutcome:
    """Poll until the database reaches ``revision`` or ``timeout_s`` elapses.

    Each attempt is bounded by what is left of the budget, so ``timeout_s`` limits the whole check
    rather than only the sleeps between attempts. ``timeout_s=0`` checks once.
    """
    script_dir = scripts or alembic_script_directory()
    # Validate the requested target revision before opening any database connection.
    resolve_target_revisions(script_dir, revision)
    reader = read_state or (lambda attempt_timeout: read_database_state(database_url, timeout_s=attempt_timeout))

    start = monotonic()
    while True:
        remaining = None if timeout_s <= 0 else max(0.0, timeout_s - (monotonic() - start))
        attempt_timeout = _attempt_timeout(connect_timeout_s, remaining)
        try:
            outcome = assess_migrations(reader(attempt_timeout), script_dir, revision)
        except (SQLAlchemyError, OSError) as exc:
            first_line = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            outcome = MigrationCheckOutcome(
                state=MigrationState.UNREACHABLE,
                message=f"database not reachable: {_redact_urls_in_text(first_line)}",
            )

        # A database stamped by another application will not become otari's by waiting.
        if outcome.is_ready or outcome.state is MigrationState.FOREIGN:
            return outcome

        elapsed = monotonic() - start
        if elapsed >= timeout_s:
            return outcome

        if on_wait is not None:
            on_wait(outcome)

        budget_left = timeout_s - elapsed
        sleep_for = min(interval_s, budget_left)
        sleep(sleep_for)
        # A sleep that used the last of the budget leaves no time to open another connection.
        if sleep_for >= budget_left:
            return outcome
