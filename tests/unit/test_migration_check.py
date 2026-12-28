"""Unit tests for shared schema_problem(), otari migrate --check, and otari serve --no-auto-migrate."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from pathlib import Path

import pytest
import uvicorn
from alembic.config import Config
from alembic.script import ScriptDirectory
from alembic.util import CommandError
from click.testing import CliRunner

import gateway.cli as gateway_cli
from gateway.core.config import GatewayConfig
from gateway.core.database import schema_problem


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


def _sqlite_with_revisions(tmp_path: Path, revisions: tuple[str, ...]) -> Path:
    db_path = tmp_path / "test.db"
    conn = sqlite3.connect(db_path)
    with conn:
        conn.execute("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL PRIMARY KEY)")
        conn.executemany("INSERT INTO alembic_version (version_num) VALUES (?)", [(rev,) for rev in revisions])
    conn.close()
    return db_path


@pytest.mark.asyncio
async def test_schema_problem_ready_at_head(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    db_path = _sqlite_with_revisions(tmp_path, ("rev2",))
    config = GatewayConfig(database_url=f"sqlite:///{db_path}")

    assert await schema_problem(config, allow_ahead=True, caller="check", scripts=scripts) is None


@pytest.mark.asyncio
async def test_schema_problem_ready_past_explicit_target(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    db_path = _sqlite_with_revisions(tmp_path, ("rev2",))
    config = GatewayConfig(database_url=f"sqlite:///{db_path}")

    assert await schema_problem(config, revision="rev1", allow_ahead=True, caller="check", scripts=scripts) is None


@pytest.mark.asyncio
async def test_schema_problem_pending_when_behind(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    db_path = _sqlite_with_revisions(tmp_path, ("rev1",))
    config = GatewayConfig(database_url=f"sqlite:///{db_path}")

    problem = await schema_problem(config, allow_ahead=True, caller="check", scripts=scripts)
    assert problem == "The database schema is older than this version needs."


@pytest.mark.asyncio
async def test_schema_problem_pending_when_empty(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    db_path = _sqlite_with_revisions(tmp_path, ())
    config = GatewayConfig(database_url=f"sqlite:///{db_path}")

    problem = await schema_problem(config, allow_ahead=True, caller="check", scripts=scripts)
    assert problem == "The database has no Otari schema yet."


@pytest.mark.asyncio
async def test_schema_problem_ready_when_ahead_and_allowed(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    db_path = _sqlite_with_revisions(tmp_path, ("rev3_newer",))
    config = GatewayConfig(database_url=f"sqlite:///{db_path}")

    assert await schema_problem(config, allow_ahead=True, caller="check", scripts=scripts) is None
    assert await schema_problem(config, allow_ahead=False, caller="worker", scripts=scripts) is not None


@pytest.mark.asyncio
async def test_schema_problem_pending_when_unknown_head_beside_behind_head(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    db_path = _sqlite_with_revisions(tmp_path, ("rev1", "future_rev"))
    config = GatewayConfig(database_url=f"sqlite:///{db_path}")

    problem = await schema_problem(config, allow_ahead=True, caller="check", scripts=scripts)
    assert problem == "The database schema is older than this version needs."


@pytest.mark.asyncio
async def test_schema_problem_rejects_unknown_target_revision_without_connecting(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    db_path = tmp_path / "does_not_exist.db"
    config = GatewayConfig(database_url=f"sqlite:///{db_path}")

    with pytest.raises(CommandError):
        await schema_problem(config, revision="does_not_exist", allow_ahead=True, caller="check", scripts=scripts)
    assert not db_path.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url_template",
    [
        "sqlite:///{path}",
        "sqlite:///file:{path}?uri=true",
    ],
)
async def test_schema_problem_refuses_missing_sqlite_file_without_creating_it(
    tmp_path: Path, url_template: str
) -> None:
    scripts = _make_scripts(tmp_path)
    db_path = tmp_path / "missing.db"
    config = GatewayConfig(database_url=url_template.format(path=db_path))

    problem = await schema_problem(config, allow_ahead=True, caller="check", scripts=scripts)
    assert problem == "The SQLite file named in database_url does not exist."
    assert not db_path.exists()


@pytest.mark.asyncio
async def test_schema_problem_serve_guidance(tmp_path: Path) -> None:
    scripts = _make_scripts(tmp_path)
    db_path = _sqlite_with_revisions(tmp_path, ("rev1",))
    config = GatewayConfig(database_url=f"sqlite:///{db_path}")

    problem = await schema_problem(config, allow_ahead=True, caller="serve", scripts=scripts)
    assert problem is not None
    assert "older than this version needs" in problem
    assert "otari migrate" in problem
    assert "--no-auto-migrate" in problem


def test_wait_for_schema_polls_until_ready() -> None:
    responses: list[str | None] = ["db unreachable", "schema behind", None]
    now = [0.0]
    slept: list[float] = []
    waits: list[str] = []
    budgets: list[float | None] = []

    def fake_check(attempt_timeout: float | None) -> str | None:
        budgets.append(attempt_timeout)
        return responses.pop(0)

    def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    result = gateway_cli._wait_for_schema(
        GatewayConfig(),
        timeout_s=30.0,
        interval_s=5.0,
        check=fake_check,
        sleep=fake_sleep,
        monotonic=lambda: now[0],
        on_wait=waits.append,
    )

    assert result is None
    assert slept == [5.0, 5.0]
    assert waits == ["db unreachable", "schema behind"]
    assert budgets == [30.0, 25.0, 20.0]


def test_wait_for_schema_single_check_never_sleeps() -> None:
    budgets: list[float | None] = []

    def fake_check(attempt_timeout: float | None) -> str | None:
        budgets.append(attempt_timeout)
        return "schema behind"

    result = gateway_cli._wait_for_schema(
        GatewayConfig(),
        timeout_s=0.0,
        check=fake_check,
        sleep=lambda _seconds: pytest.fail("a single check must not sleep"),
        monotonic=lambda: 0.0,
    )

    assert result == "schema behind"
    assert budgets == [None]


def test_wait_for_schema_times_out_and_caps_sleep_to_remaining_budget() -> None:
    now = [0.0]
    slept: list[float] = []
    budgets: list[float | None] = []

    def fake_check(attempt_timeout: float | None) -> str | None:
        budgets.append(attempt_timeout)
        return "still pending"

    def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    result = gateway_cli._wait_for_schema(
        GatewayConfig(),
        timeout_s=12.0,
        interval_s=5.0,
        check=fake_check,
        sleep=fake_sleep,
        monotonic=lambda: now[0],
    )

    assert result == "still pending"
    assert slept == [5.0, 5.0, 2.0]
    assert budgets == [12.0, 7.0, 2.0]


def test_database_problem_bounds_hung_schema_check(monkeypatch: pytest.MonkeyPatch) -> None:
    async def hung(*_args: object, **_kwargs: object) -> str | None:
        await asyncio.sleep(10.0)
        return None

    monkeypatch.setattr(gateway_cli, "schema_problem", hung)

    problem = gateway_cli._database_problem(
        GatewayConfig(),
        allow_ahead=True,
        caller="check",
        timeout_s=0.05,
    )

    assert problem == "The database did not answer in time (TimeoutError)."


def test_cli_migrate_check_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        gateway_cli,
        "load_config",
        lambda _path=None: GatewayConfig(database_url="postgresql://user:fake#pass@db:5432/otari?sslmode=require"),
    )
    monkeypatch.setattr(gateway_cli, "_database_problem", lambda *_args, **_kwargs: None)

    result = CliRunner().invoke(gateway_cli.migrate, ["--check"])

    assert result.exit_code == 0, result.output
    assert "fake#pass" not in result.output
    assert "Checking migrations on: postgresql://user:***@db:5432/otari?sslmode=***" in result.output
    assert "Migration check passed." in result.output


def test_cli_migrate_check_failure_includes_timeout_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gateway_cli, "load_config", lambda _path=None: GatewayConfig())
    monkeypatch.setattr(
        gateway_cli,
        "_database_problem",
        lambda *_args, **_kwargs: "The database has no Otari schema yet.",
    )
    now = [0.0]

    def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr(time, "sleep", fake_sleep)
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    result = CliRunner().invoke(gateway_cli.migrate, ["--check", "--timeout", "5", "--interval", "1"])

    assert result.exit_code == 1
    assert "Migration check failed after 5s: The database has no Otari schema yet." in result.output


def test_cli_migrate_check_invalid_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gateway_cli, "load_config", lambda _path=None: GatewayConfig())

    def raise_unknown(*_args: object, **_kwargs: object) -> str | None:
        raise CommandError("No migrations found for target revision 'missing'.")

    monkeypatch.setattr(gateway_cli, "_database_problem", raise_unknown)

    result = CliRunner().invoke(gateway_cli.migrate, ["--check", "--revision", "missing"])

    assert result.exit_code == 1
    assert "Migration check failed: No migrations found for target revision 'missing'." in result.output


@pytest.mark.parametrize("args", [["--timeout", "10"], ["--interval", "2"]])
def test_cli_migrate_rejects_timing_flags_without_check(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> None:
    monkeypatch.setattr(gateway_cli, "load_config", lambda _path=None: GatewayConfig())

    result = CliRunner().invoke(gateway_cli.migrate, args)

    assert result.exit_code == 2
    assert "only applies with --check" in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["--check", "--timeout", "-1"],
        ["--check", "--timeout", "nan"],
        ["--check", "--timeout", "inf"],
        ["--check", "--interval", "0"],
        ["--check", "--interval", "nan"],
        ["--check", "--interval", "inf"],
    ],
)
def test_cli_migrate_rejects_invalid_timings(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> None:
    monkeypatch.setattr(gateway_cli, "load_config", lambda _path=None: GatewayConfig())

    result = CliRunner().invoke(gateway_cli.migrate, args)

    assert result.exit_code == 2


def test_cli_migrate_check_does_not_leak_url_secrets_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    secret_url = "postgresql://otari:SUPERSECRET@127.0.0.1:1/otari?password=ALSOSECRET"
    monkeypatch.setattr(gateway_cli, "load_config", lambda _path=None: GatewayConfig(database_url=secret_url))

    result = CliRunner().invoke(gateway_cli.migrate, ["--check"])

    assert result.exit_code == 1
    assert "SUPERSECRET" not in result.output
    assert "ALSOSECRET" not in result.output


def test_cli_serve_no_auto_migrate_fails_fast_when_schema_behind(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        gateway_cli,
        "load_config",
        lambda _path=None: GatewayConfig(master_key="sk-test", database_url="postgresql://u:sekret@db/otari"),
    )
    monkeypatch.setattr(gateway_cli, "setup_logger", lambda level: None)
    called: list[str] = []
    monkeypatch.setattr("gateway.main.create_app", lambda _config: called.append("create_app"))
    monkeypatch.setattr(uvicorn, "run", lambda *_args, **_kwargs: called.append("uvicorn"))
    monkeypatch.setattr(
        gateway_cli,
        "_database_problem",
        lambda _config, **_kwargs: "The database schema is older than this version needs.",
    )

    result = CliRunner().invoke(gateway_cli.serve, ["--no-auto-migrate"])

    assert result.exit_code == 1
    assert "older than this version needs" in result.output
    assert "sekret" not in result.output
    assert called == []


def test_cli_serve_no_auto_migrate_starts_when_ready_or_ahead(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, object]] = []

    def fake_problem(_config: GatewayConfig, **kwargs: object) -> str | None:
        seen.append(kwargs)
        return None

    monkeypatch.setattr(gateway_cli, "load_config", lambda _path=None: GatewayConfig(master_key="sk-test"))
    monkeypatch.setattr(gateway_cli, "setup_logger", lambda level: None)
    monkeypatch.setattr("gateway.main.create_app", lambda _config: object())
    monkeypatch.setattr(uvicorn, "run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(gateway_cli, "_database_problem", fake_problem)

    result = CliRunner().invoke(gateway_cli.serve, ["--no-auto-migrate"])

    assert result.exit_code == 0, result.output
    assert seen == [{"allow_ahead": True, "caller": "serve"}]


def test_cli_serve_skips_schema_check_when_auto_migrate_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        gateway_cli,
        "load_config",
        lambda _path=None: GatewayConfig(master_key="sk-test", auto_migrate=True),
    )
    monkeypatch.setattr(gateway_cli, "setup_logger", lambda level: None)
    monkeypatch.setattr("gateway.main.create_app", lambda _config: object())
    monkeypatch.setattr(uvicorn, "run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        gateway_cli,
        "_database_problem",
        lambda *_args, **_kwargs: pytest.fail("should not check schema when auto_migrate is enabled"),
    )

    result = CliRunner().invoke(gateway_cli.serve, [])

    assert result.exit_code == 0, result.output
