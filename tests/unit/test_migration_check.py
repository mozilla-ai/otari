"""Unit tests for `gateway.core.migration_check` and `otari migrate --check`."""

from __future__ import annotations

from pathlib import Path

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from alembic.util import CommandError
from click.testing import CliRunner
from sqlalchemy import create_engine, text

import gateway.cli as gateway_cli
from gateway.core.config import GatewayConfig
from gateway.core.migration_check import (
    MigrationCheckOutcome,
    MigrationState,
    alembic_script_directory,
    assess_migrations,
    read_current_heads,
    wait_for_migrations,
)


def _make_scripts(tmp_path: Path) -> ScriptDirectory:
    versions = tmp_path / "versions"
    versions.mkdir()
    (versions / "0001_first.py").write_text(
        'revision = "rev1"\ndown_revision = None\ndef upgrade(): pass\ndef downgrade(): pass\n',
        encoding="utf-8",
    )
    (versions / "0002_second.py").write_text(
        'revision = "rev2"\ndown_revision = "rev1"\ndef upgrade(): pass\ndef downgrade(): pass\n',
        encoding="utf-8",
    )
    cfg = Config()
    cfg.set_main_option("script_location", str(tmp_path))
    return ScriptDirectory.from_config(cfg)


def test_assess_migrations_ready_at_head(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    outcome = assess_migrations(("rev2",), scripts)
    assert outcome.state is MigrationState.READY
    assert outcome.is_ready is True
    assert outcome.current_heads == ("rev2",)
    assert outcome.target_revisions == ("rev2",)


def test_assess_migrations_ready_when_past_explicit_target(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    outcome = assess_migrations(("rev2",), scripts, revision="rev1")
    assert outcome.state is MigrationState.READY
    assert outcome.is_ready is True


def test_assess_migrations_pending_when_behind(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    outcome = assess_migrations(("rev1",), scripts)
    assert outcome.state is MigrationState.PENDING
    assert outcome.is_ready is False
    assert "1 migration(s) pending" in outcome.message


def test_assess_migrations_pending_when_empty(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    outcome = assess_migrations((), scripts)
    assert outcome.state is MigrationState.PENDING
    assert outcome.is_ready is False
    assert "no migrations applied yet" in outcome.message


def test_assess_migrations_ahead_when_newer_revision_present(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    outcome = assess_migrations(("rev3_newer",), scripts)
    assert outcome.state is MigrationState.AHEAD
    assert outcome.is_ready is True
    assert "rev3_newer" in outcome.message


def test_assess_migrations_rejects_unknown_target_revision(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    with pytest.raises(CommandError):
        assess_migrations(("rev2",), scripts, revision="does_not_exist")


def test_wait_for_migrations_polls_until_ready(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    responses: list[tuple[str, ...] | Exception] = [
        RuntimeError("connection refused to postgresql://user:supersecret@db:5432/otari"),
        ("rev1",),
        ("rev2",),
    ]
    now = [0.0]
    slept: list[float] = []
    waits: list[MigrationCheckOutcome] = []

    def reader() -> tuple[str, ...]:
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
        read_heads=reader,
        sleep=fake_sleep,
        monotonic=lambda: now[0],
        on_wait=waits.append,
    )

    assert outcome.state is MigrationState.READY
    assert outcome.is_ready is True
    assert slept == [5.0, 5.0]
    assert [item.state for item in waits] == [MigrationState.UNREACHABLE, MigrationState.PENDING]
    assert "supersecret" not in waits[0].message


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
        read_heads=lambda: ("rev1",),
        sleep=fake_sleep,
        monotonic=lambda: now[0],
    )

    assert outcome.state is MigrationState.PENDING
    assert outcome.is_ready is False
    assert slept == [5.0, 5.0, 2.0]


def test_read_current_heads_with_async_sqlite_url(tmp_path: Path) -> None:
    db_file = tmp_path / "schema.db"
    async_url = f"sqlite+aiosqlite:///{db_file}"
    assert read_current_heads(async_url) == ()

    sync_engine = create_engine(f"sqlite:///{db_file}")
    try:
        with sync_engine.begin() as conn:
            conn.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)"))
            conn.execute(text("INSERT INTO alembic_version (version_num) VALUES ('rev2')"))
    finally:
        sync_engine.dispose()

    assert read_current_heads(async_url) == ("rev2",)


def test_shipped_alembic_directory_resolves_head() -> None:
    scripts = alembic_script_directory()
    outcome = assess_migrations(tuple(scripts.get_heads()), scripts)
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
        on_wait: object,
    ) -> MigrationCheckOutcome:
        called.update(
            database_url=database_url,
            revision=revision,
            timeout_s=timeout_s,
            interval_s=interval_s,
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


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["--check", "--timeout", "-1"], "--timeout"),
        (["--check", "--interval", "0"], "--interval"),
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
