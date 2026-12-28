"""Unit tests for `gateway.core.migration_check` and `otari migrate --check`."""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from alembic.util import CommandError
from click.testing import CliRunner
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

import gateway.cli as gateway_cli
from gateway.core.config import GatewayConfig
from gateway.core.migration_check import (
    DatabaseState,
    MigrationCheckOutcome,
    MigrationState,
    _cap_statement_timeout,
    alembic_script_directory,
    assess_migrations,
    read_database_state,
    wait_for_migrations,
)

# The first revision creates a table, so `tables_the_chain_creates` sees a chain table
# and the ahead/foreign split can be exercised on the synthetic scripts.
_FIRST_REVISION = (
    "from alembic import op\n"
    'revision = "rev1"\n'
    "down_revision = None\n"
    'def upgrade():\n    op.create_table("widgets")\n'
    "def downgrade(): pass\n"
)


def _make_scripts(tmp_path: Path) -> ScriptDirectory:
    versions = tmp_path / "versions"
    versions.mkdir()
    (versions / "0001_first.py").write_text(_FIRST_REVISION, encoding="utf-8")
    (versions / "0002_second.py").write_text(
        'revision = "rev2"\ndown_revision = "rev1"\ndef upgrade(): pass\ndef downgrade(): pass\n',
        encoding="utf-8",
    )
    cfg = Config()
    cfg.set_main_option("script_location", str(tmp_path))
    return ScriptDirectory.from_config(cfg)


def test_assess_migrations_ready_at_head(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    outcome = assess_migrations(DatabaseState(current_heads=("rev2",), tables=frozenset({"widgets"})), scripts)
    assert outcome.state is MigrationState.READY
    assert outcome.is_ready is True
    assert outcome.current_heads == ("rev2",)
    assert outcome.target_revisions == ("rev2",)


def test_assess_migrations_ready_when_past_explicit_target(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    outcome = assess_migrations(DatabaseState(current_heads=("rev2",)), scripts, revision="rev1")
    assert outcome.state is MigrationState.READY
    assert outcome.is_ready is True


def test_assess_migrations_pending_when_behind(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    outcome = assess_migrations(DatabaseState(current_heads=("rev1",)), scripts)
    assert outcome.state is MigrationState.PENDING
    assert outcome.is_ready is False
    assert "1 migration(s) pending" in outcome.message


def test_assess_migrations_pending_when_empty(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    outcome = assess_migrations(DatabaseState(), scripts)
    assert outcome.state is MigrationState.PENDING
    assert outcome.is_ready is False
    assert "no migrations applied yet" in outcome.message


def test_assess_migrations_ahead_when_newer_revision_present(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    outcome = assess_migrations(
        DatabaseState(current_heads=("rev3_newer",), tables=frozenset({"widgets"})),
        scripts,
    )
    assert outcome.state is MigrationState.AHEAD
    assert outcome.is_ready is True
    assert "rev3_newer" in outcome.message


def test_assess_migrations_foreign_when_no_chain_table_exists(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    outcome = assess_migrations(
        DatabaseState(current_heads=("django_20240101",), tables=frozenset({"django_migrations"})),
        scripts,
    )
    assert outcome.state is MigrationState.FOREIGN
    assert outcome.is_ready is False
    assert "django_20240101" in outcome.message


def test_assess_migrations_pending_when_unknown_head_beside_behind_head(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    outcome = assess_migrations(
        DatabaseState(current_heads=("rev1", "future_rev"), tables=frozenset({"widgets"})),
        scripts,
    )
    assert outcome.state is MigrationState.PENDING
    assert outcome.is_ready is False
    assert "1 migration(s) pending" in outcome.message


def test_assess_migrations_rejects_unknown_target_revision(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    with pytest.raises(CommandError):
        assess_migrations(DatabaseState(current_heads=("rev2",)), scripts, revision="does_not_exist")


def test_wait_for_migrations_polls_until_ready(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    responses: list[DatabaseState | Exception] = [
        OSError("connection refused to postgresql://user:supersecret@db:5432/otari"),
        DatabaseState(current_heads=("rev1",)),
        DatabaseState(current_heads=("rev2",)),
    ]
    now = [0.0]
    slept: list[float] = []
    waits: list[MigrationCheckOutcome] = []

    def reader(_attempt_timeout: float | None) -> DatabaseState:
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    outcome = wait_for_migrations(
        "sqlite:///unused.db",
        timeout_s=30.0,
        interval_s=5.0,
        scripts=scripts,
        read_state=reader,
        sleep=fake_sleep,
        monotonic=lambda: now[0],
        on_wait=waits.append,
    )

    assert outcome.state is MigrationState.READY
    assert outcome.is_ready is True
    assert slept == [5.0, 5.0]
    assert [item.state for item in waits] == [MigrationState.UNREACHABLE, MigrationState.PENDING]
    assert "supersecret" not in waits[0].message


def test_wait_for_migrations_returns_at_once_for_a_foreign_database(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    slept: list[float] = []

    outcome = wait_for_migrations(
        "sqlite:///unused.db",
        timeout_s=30.0,
        interval_s=5.0,
        scripts=scripts,
        read_state=lambda _attempt_timeout: DatabaseState(current_heads=("foreign_rev",), tables=frozenset({"other"})),
        sleep=slept.append,
        monotonic=lambda: 0.0,
    )

    assert outcome.state is MigrationState.FOREIGN
    assert slept == []


def test_wait_for_migrations_does_not_mask_unexpected_errors(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)

    def broken_reader(_attempt_timeout: float | None) -> DatabaseState:
        raise RuntimeError("a bug in the check, not a database outage")

    with pytest.raises(RuntimeError):
        wait_for_migrations(
            "sqlite:///unused.db",
            timeout_s=1.0,
            scripts=scripts,
            read_state=broken_reader,
            monotonic=lambda: 0.0,
        )


def test_wait_for_migrations_times_out_when_still_pending(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    now = [0.0]
    slept: list[float] = []

    def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    outcome = wait_for_migrations(
        "sqlite:///unused.db",
        timeout_s=12.0,
        interval_s=5.0,
        scripts=scripts,
        read_state=lambda _attempt_timeout: DatabaseState(current_heads=("rev1",)),
        sleep=fake_sleep,
        monotonic=lambda: now[0],
    )

    assert outcome.state is MigrationState.PENDING
    assert outcome.is_ready is False
    assert slept == [5.0, 5.0, 2.0]


def test_read_database_state_bounds_the_postgres_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def fake_create_engine(url: object, **kwargs: object) -> object:
        seen.update(kwargs)
        msg = "not connecting in this test"
        raise OSError(msg)

    monkeypatch.setattr("gateway.core.migration_check.create_engine", fake_create_engine)

    with pytest.raises(OSError):
        read_database_state("postgresql+asyncpg://user:pw@localhost:5432/otari", timeout_s=10.0)
    assert seen["connect_args"] == {"connect_timeout": 10}


def test_read_database_state_with_async_sqlite_url(tmp_path: Path) -> None:
    db_file = tmp_path / "schema.db"
    async_url = f"sqlite+aiosqlite:///{db_file}"
    assert read_database_state(async_url) == DatabaseState()

    sync_engine = create_engine(f"sqlite:///{db_file}")
    try:
        with sync_engine.begin() as conn:
            conn.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)"))
            conn.execute(text("INSERT INTO alembic_version (version_num) VALUES ('rev2')"))
    finally:
        sync_engine.dispose()

    assert read_database_state(async_url) == DatabaseState(
        current_heads=("rev2",),
        tables=frozenset({"alembic_version"}),
    )


def test_read_database_state_reports_operational_error(tmp_path: Path) -> None:
    with pytest.raises((OperationalError, OSError)):
        read_database_state(f"sqlite:///{tmp_path / 'missing-dir' / 'schema.db'}")


def test_shipped_alembic_directory_resolves_head() -> None:
    scripts = alembic_script_directory()
    outcome = assess_migrations(DatabaseState(current_heads=tuple(scripts.get_heads())), scripts)
    assert outcome.state is MigrationState.READY
    assert outcome.is_ready is True


def test_cli_migrate_check_exits_zero_when_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        gateway_cli,
        "load_config",
        lambda _path=None: GatewayConfig(database_url="sqlite:///test.db"),
    )
    called: dict[str, object] = {}

    def fake_wait(
        database_url: str,
        *,
        revision: str,
        timeout_s: float,
        interval_s: float,
        connect_timeout_s: float | None,
        on_wait: object,
    ) -> MigrationCheckOutcome:
        called.update(
            database_url=database_url,
            revision=revision,
            timeout_s=timeout_s,
            interval_s=interval_s,
            connect_timeout_s=connect_timeout_s,
        )
        return MigrationCheckOutcome(state=MigrationState.READY, message="up to date")

    monkeypatch.setattr("gateway.core.migration_check.wait_for_migrations", fake_wait)

    result = CliRunner().invoke(
        gateway_cli.migrate,
        ["--check", "--timeout", "30", "--interval", "2", "--revision", "head"],
    )

    assert result.exit_code == 0, result.output
    assert "Migration check passed: up to date" in result.output
    assert called == {
        "database_url": "sqlite:///test.db",
        "revision": "head",
        "timeout_s": 30.0,
        "interval_s": 2.0,
        "connect_timeout_s": 10.0,
    }


def test_cli_migrate_check_exits_nonzero_when_pending(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        gateway_cli,
        "load_config",
        lambda _path=None: GatewayConfig(database_url="sqlite:///test.db"),
    )
    monkeypatch.setattr(
        "gateway.core.migration_check.wait_for_migrations",
        lambda *_args, **_kwargs: MigrationCheckOutcome(
            state=MigrationState.PENDING,
            message="2 migration(s) pending",
        ),
    )

    result = CliRunner().invoke(gateway_cli.migrate, ["--check", "--timeout", "10"])

    assert result.exit_code == 1
    assert "Migration check failed after 10s: 2 migration(s) pending" in result.output


def test_cli_migrate_check_foreign_database_fails_without_claiming_a_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        gateway_cli,
        "load_config",
        lambda _path=None: GatewayConfig(database_url="sqlite:///test.db"),
    )
    monkeypatch.setattr(
        "gateway.core.migration_check.wait_for_migrations",
        lambda *_args, **_kwargs: MigrationCheckOutcome(
            state=MigrationState.FOREIGN,
            message="database is stamped with revision(s) other_app, which are not otari's",
        ),
    )

    result = CliRunner().invoke(gateway_cli.migrate, ["--check", "--timeout", "10"])

    assert result.exit_code == 1
    assert "Migration check failed: database is stamped" in result.output
    assert "after 10s" not in result.output


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["--check", "--timeout", "-1"], "--timeout"),
        (["--check", "--interval", "0"], "--interval"),
        # Click reads both of these as floats, and neither bound rejects them.
        (["--check", "--timeout", "nan"], "--timeout"),
        (["--check", "--timeout", "inf"], "--timeout"),
        (["--check", "--interval", "nan"], "--interval"),
    ],
)
def test_cli_migrate_check_rejects_invalid_timing_flags(
    monkeypatch: pytest.MonkeyPatch, args: list[str], expected: str
) -> None:
    monkeypatch.setattr(
        gateway_cli,
        "load_config",
        lambda _path=None: GatewayConfig(database_url="sqlite:///test.db"),
    )
    result = CliRunner().invoke(gateway_cli.migrate, args)
    assert result.exit_code != 0
    assert expected in result.output


@pytest.mark.parametrize("flag", ["--timeout", "--interval"])
def test_cli_migrate_rejects_timing_flags_without_check(monkeypatch: pytest.MonkeyPatch, flag: str) -> None:
    monkeypatch.setattr(
        gateway_cli,
        "load_config",
        lambda _path=None: GatewayConfig(database_url="sqlite:///test.db"),
    )
    result = CliRunner().invoke(gateway_cli.migrate, [flag, "30"])
    assert result.exit_code != 0
    assert "only applies with --check" in result.output


def test_wait_for_migrations_bounds_each_attempt_by_the_remaining_budget(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    now = [0.0]
    attempts: list[float | None] = []

    def reader(attempt_timeout: float | None) -> DatabaseState:
        attempts.append(attempt_timeout)
        now[0] += 4.0
        return DatabaseState(current_heads=("rev1",))

    def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    outcome = wait_for_migrations(
        "sqlite:///unused.db",
        timeout_s=10.0,
        interval_s=5.0,
        connect_timeout_s=10.0,
        scripts=scripts,
        read_state=reader,
        sleep=fake_sleep,
        monotonic=lambda: now[0],
    )

    assert outcome.state is MigrationState.PENDING
    # The first attempt gets the configured connect timeout; the slow read and the sleep leave the
    # second only the last second of the budget.
    assert attempts == [10.0, 1.0]


def test_wait_for_migrations_single_check_keeps_the_configured_connect_timeout(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    attempts: list[float | None] = []

    def reader(attempt_timeout: float | None) -> DatabaseState:
        attempts.append(attempt_timeout)
        return DatabaseState(current_heads=("rev1",))

    outcome = wait_for_migrations(
        "sqlite:///unused.db",
        timeout_s=0.0,
        scripts=scripts,
        connect_timeout_s=10.0,
        read_state=reader,
        sleep=lambda _seconds: pytest.fail("a single check must not sleep"),
        monotonic=lambda: 0.0,
    )

    assert outcome.state is MigrationState.PENDING
    assert attempts == [10.0]


def test_read_database_state_does_not_create_a_missing_sqlite_file(tmp_path: Path) -> None:
    db_file = tmp_path / "absent.db"

    assert read_database_state(f"sqlite:///{db_file}") == DatabaseState()
    assert not db_file.exists()


def test_cli_migrate_check_masks_a_password_urlsplit_misreads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        gateway_cli,
        "load_config",
        lambda _path=None: GatewayConfig(database_url="postgresql://user:fake#pass@db:5432/otari?sslmode=require"),
    )
    monkeypatch.setattr(
        "gateway.core.migration_check.wait_for_migrations",
        lambda *_args, **_kwargs: MigrationCheckOutcome(state=MigrationState.READY, message="up to date"),
    )

    result = CliRunner().invoke(gateway_cli.migrate, ["--check"])

    assert result.exit_code == 0, result.output
    assert "fake#pass" not in result.output
    assert "Checking migrations on: postgresql://user:***@db:5432/otari?sslmode=***" in result.output


def test_statement_timeout_gets_what_the_connection_left_of_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeConnection:
        class dialect:
            name = "postgresql"

        def __init__(self) -> None:
            self.executed: list[str] = []

        def execute(self, statement: object) -> None:
            self.executed.append(str(statement))

    connection: Any = FakeConnection()
    monkeypatch.setattr("gateway.core.migration_check.time", types.SimpleNamespace(monotonic=lambda: 103.0))

    _cap_statement_timeout(connection, 10.0, 100.0)

    assert connection.executed == ["SET statement_timeout = 7000"]


def test_statement_timeout_leaves_a_read_the_budget_that_is_left(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeConnection:
        class dialect:
            name = "postgresql"

        def __init__(self) -> None:
            self.executed: list[str] = []

        def execute(self, statement: object) -> None:
            self.executed.append(str(statement))

    connection: Any = FakeConnection()
    monkeypatch.setattr("gateway.core.migration_check.time", types.SimpleNamespace(monotonic=lambda: 112.0))

    _cap_statement_timeout(connection, 10.0, 100.0)

    # The connection used more than the budget, so the read is cut off instead of starting over.
    assert connection.executed == ["SET statement_timeout = 1"]


def test_wait_for_migrations_starts_no_attempt_after_the_budget_runs_out(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    now = [0.0]
    attempts: list[float | None] = []

    def reader(attempt_timeout: float | None) -> DatabaseState:
        attempts.append(attempt_timeout)
        return DatabaseState(current_heads=("rev1",))

    def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    outcome = wait_for_migrations(
        "sqlite:///unused.db",
        timeout_s=10.0,
        interval_s=10.0,
        connect_timeout_s=10.0,
        scripts=scripts,
        read_state=reader,
        sleep=fake_sleep,
        monotonic=lambda: now[0],
    )

    assert outcome.state is MigrationState.PENDING
    # The sleep uses the whole budget, so no connection is opened with 0s of budget left.
    assert attempts == [10.0]
