"""Check or wait until the database has applied this image's Alembic migrations.

Used by `otari migrate --check` (for example in a Kubernetes init container
when pods run with `--no-auto-migrate` and a separate Job applies migrations).
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from alembic.util import CommandError
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

from gateway.core.database import to_sync_url
from gateway.services.url_safety import redact_url_secrets

_URL_PATTERN = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s\"'<>]+")


def _redact_urls_in_text(text: str) -> str:
    return _URL_PATTERN.sub(lambda match: redact_url_secrets(match.group(0)), text)


class MigrationState(StrEnum):
    """Outcome of comparing the database's applied revisions against the image."""

    READY = "ready"
    AHEAD = "ahead"
    PENDING = "pending"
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


def alembic_script_directory(alembic_dir: Path | None = None) -> ScriptDirectory:
    """Load the Alembic script directory shipped with this package."""
    script_dir = alembic_dir or (Path(__file__).resolve().parents[3] / "alembic")
    alembic_cfg = Config()
    alembic_cfg.set_main_option("script_location", str(script_dir))
    return ScriptDirectory.from_config(alembic_cfg)


def resolve_target_revisions(scripts: ScriptDirectory, revision: str = "head") -> tuple[str, ...]:
    """Resolve a target revision specifier (such as ``head``) to concrete revision IDs."""
    resolved = tuple(rev.revision for rev in scripts.get_revisions(revision) if rev is not None)
    if not resolved:
        msg = f"No migrations found for target revision {revision!r}."
        raise CommandError(msg)
    return resolved


def read_current_heads(database_url: str) -> tuple[str, ...]:
    """Read the stamped revision heads from the database using a short-lived connection."""
    # NullPool avoids holding idle connections across init-container poll intervals
    # and stays friendly to PgBouncer transaction pooling.
    engine = create_engine(to_sync_url(database_url), poolclass=NullPool)
    try:
        with engine.connect() as connection:
            return MigrationContext.configure(connection).get_current_heads()
    finally:
        engine.dispose()


def assess_migrations(
    current_heads: tuple[str, ...],
    scripts: ScriptDirectory,
    revision: str = "head",
) -> MigrationCheckOutcome:
    """Compare the database's current heads against the target revision in ``scripts``."""
    target_revs = resolve_target_revisions(scripts, revision)
    if not current_heads:
        return MigrationCheckOutcome(
            state=MigrationState.PENDING,
            message=f"database has no migrations applied yet (target: {', '.join(target_revs)})",
            current_heads=current_heads,
            target_revisions=target_revs,
        )

    known = {script.revision for script in scripts.walk_revisions()}
    unknown = sorted(set(current_heads) - known)
    if unknown:
        # Alembic records only the current head, not full history. During a rolling
        # deploy or rollback an older image sees a revision ID it does not ship;
        # treating it as ahead lets existing pods keep starting against the newer schema.
        return MigrationCheckOutcome(
            state=MigrationState.AHEAD,
            message=(
                f"database is at revision(s) {', '.join(unknown)}, which are not in this image "
                "(likely migrated by a newer release)"
            ),
            current_heads=current_heads,
            target_revisions=target_revs,
        )

    applied = {script.revision for head in current_heads for script in scripts.iterate_revisions(head, "base")}
    missing = [rev for rev in target_revs if rev not in applied]
    if not missing:
        return MigrationCheckOutcome(
            state=MigrationState.READY,
            message=f"database is up to date at revision(s) {', '.join(sorted(current_heads))}",
            current_heads=current_heads,
            target_revisions=target_revs,
        )

    target_chain = {script.revision for rev in target_revs for script in scripts.iterate_revisions(rev, "base")}
    pending_count = len(target_chain - applied)
    return MigrationCheckOutcome(
        state=MigrationState.PENDING,
        message=(
            f"{pending_count} migration(s) pending "
            f"(current: {', '.join(sorted(current_heads))}, target: {', '.join(target_revs)})"
        ),
        current_heads=current_heads,
        target_revisions=target_revs,
    )


def wait_for_migrations(
    database_url: str,
    *,
    revision: str = "head",
    timeout_s: float = 0.0,
    interval_s: float = 5.0,
    scripts: ScriptDirectory | None = None,
    read_heads: Callable[[], tuple[str, ...]] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    on_wait: Callable[[MigrationCheckOutcome], None] | None = None,
) -> MigrationCheckOutcome:
    """Poll until the database reaches ``revision`` or ``timeout_s`` elapses."""
    script_dir = scripts or alembic_script_directory()
    # Validate the requested target revision before opening any database connection.
    resolve_target_revisions(script_dir, revision)
    reader = read_heads or (lambda: read_current_heads(database_url))

    start = monotonic()
    while True:
        try:
            heads = reader()
            outcome = assess_migrations(heads, script_dir, revision)
        except Exception as exc:  # noqa: BLE001
            first_line = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            outcome = MigrationCheckOutcome(
                state=MigrationState.UNREACHABLE,
                message=f"database not reachable: {_redact_urls_in_text(first_line)}",
            )

        if outcome.is_ready:
            return outcome

        elapsed = monotonic() - start
        if elapsed >= timeout_s:
            return outcome

        if on_wait is not None:
            on_wait(outcome)

        remaining = timeout_s - elapsed
        sleep(min(interval_s, max(0.0, remaining)))
