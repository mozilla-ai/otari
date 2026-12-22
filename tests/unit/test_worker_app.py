"""``otari worker``: the process that ingests and serves nothing but its probes and metrics."""

import asyncio
import logging
import os
import signal
import socket
import sqlite3
import threading
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import asyncpg  # type: ignore[import-untyped]
import pytest
import uvicorn
from click.testing import CliRunner
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from gateway import cli as gateway_cli
from gateway import main as gateway_main
from gateway.api.deps import get_db
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.database import _run_migrations, dispose_db
from gateway.log_config import logger as gateway_logger
from gateway.main import create_app
from gateway.services.vector_stores._ingestion import FilesNotHandedBackError

_HEALTH = f"{API_ROOT}/health"

_OVERLAY = """
from fastapi import APIRouter
from gateway.container import RouterContribution
from gateway.ports.entitlement_port import EntitlementPort

router = APIRouter()

@router.get("/overlay-probe")
async def probe() -> str:
    return "overlay"

class Grants:
    def __init__(self, session): ...

    async def entitlements(self):
        return {"probe"}

def register(container):
    container.bind(EntitlementPort, Grants)
    container.contribute_router(RouterContribution(capability="probe", router=router))
"""


@pytest.fixture
def database(tmp_path: Path) -> Path:
    path = tmp_path / "otari.db"
    _run_migrations(f"sqlite:///{path}")
    return path


def _config(database: Path, **settings: Any) -> GatewayConfig:
    return GatewayConfig(database_url=f"sqlite:///{database}", auto_migrate=False, **settings)


@pytest.fixture
def ingestion(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[], None]]:
    """Ingestion that runs until the test ends it, as an error escaping its loops would."""
    ended: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []

    async def until_ended(*_args: Any) -> None:
        event = asyncio.Event()
        ended.append((asyncio.get_running_loop(), event))
        await event.wait()
        raise RuntimeError

    def end() -> None:
        loop, event = ended[0]
        loop.call_soon_threadsafe(event.set)

    monkeypatch.setattr(gateway_main, "run_vector_store_ingestion", until_ended)
    yield end


def _served(app: FastAPI) -> set[str]:
    paths = set()
    for route in cast(Any, app).routes:
        inner = getattr(route, "original_router", None)
        prefix = route.include_context.prefix if inner is not None else ""
        paths |= {prefix + each.path for each in (inner.routes if inner is not None else [route])}
    return paths


def test_a_worker_serves_its_probes_and_metrics_and_nothing_else(database: Path, ingestion: Callable[[], None]) -> None:
    app = create_app(_config(database, master_key="sk-test-master", enable_metrics=True), worker_only=True)

    with TestClient(app) as client:
        assert client.get(_HEALTH).json() == {"status": "healthy"}
        assert client.get(f"{_HEALTH}/liveness").status_code == 200
        ready = client.get(f"{_HEALTH}/readiness")
        assert (ready.status_code, ready.json()["ingestion"]) == (200, "running")
        assert client.get("/metrics").status_code == 200
        for path in (
            "/",
            f"{API_ROOT}/bootstrap",
            f"{API_ROOT}/models",
            f"{API_ROOT}/openapi.json",
            "/mcp",
            "/v1/models",
        ):
            assert client.get(path).status_code == 404, path

    assert _served(app) == {_HEALTH, f"{_HEALTH}/liveness", f"{_HEALTH}/readiness", "/metrics"}


def test_a_worker_without_metrics_serves_its_probes_alone(database: Path) -> None:
    app = create_app(_config(database, master_key="sk-test-master"), worker_only=True)

    assert _served(app) == {_HEALTH, f"{_HEALTH}/liveness", f"{_HEALTH}/readiness"}


def test_a_worker_whose_loops_ended_fails_every_probe(database: Path, ingestion: Callable[[], None]) -> None:
    app = create_app(_config(database, master_key="sk-test-master"), worker_only=True)

    with TestClient(app) as client:
        assert client.portal is not None
        assert client.get(_HEALTH).status_code == 200
        ingestion()
        client.portal.call(asyncio.wait, set(app.state.app_worker_tasks))

        for path in ("", "/liveness", "/readiness"):
            answered = client.get(f"{_HEALTH}{path}")
            assert (answered.status_code, answered.json()["detail"]["ingestion"]) == (503, "stopped"), path


def test_a_database_outage_fails_readiness_and_not_liveness(database: Path, ingestion: Callable[[], None]) -> None:
    class Unreachable:
        async def execute(self, _statement: Any) -> None:
            raise OperationalError("", {}, Exception())

    app = create_app(_config(database, master_key="sk-test-master"), worker_only=True)
    app.dependency_overrides[get_db] = Unreachable

    with TestClient(app) as client:
        assert client.get(f"{_HEALTH}/readiness").status_code == 503
        assert client.get(f"{_HEALTH}/liveness").status_code == 200
        assert client.get(_HEALTH).status_code == 200


def test_an_overlays_routes_are_not_served_by_a_worker(
    database: Path, ingestion: Callable[[], None], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "worker_overlay.py").write_text(_OVERLAY)
    monkeypatch.syspath_prepend(str(tmp_path))
    settings: dict[str, Any] = {"master_key": "sk-test-master", "bootstrap": "worker_overlay:register"}

    answers = {}
    for worker_only in (False, True):
        with TestClient(create_app(_config(database, **settings), worker_only=worker_only)) as client:
            assert client.get(_HEALTH).status_code == 200
            answers[worker_only] = client.get(f"{API_ROOT}/overlay-probe").status_code

    assert answers == {False: 200, True: 404}


def test_a_worker_whose_loops_ended_cleans_up_and_exits_with_an_error(
    database: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    disposed: list[bool] = []

    async def fail(*_args: Any) -> None:
        raise RuntimeError

    async def record() -> None:
        disposed.append(True)
        await dispose_db()

    monkeypatch.setattr(gateway_main, "run_vector_store_ingestion", fail)
    monkeypatch.setattr(gateway_main, "dispose_db", record)
    monkeypatch.setattr(gateway_cli, "_exit_within", lambda *_args: None)
    config = _config(database, master_key="sk-test-master", host="127.0.0.1", port=0)

    with pytest.raises(SystemExit) as stopped:
        gateway_cli._run_worker(create_app(config, worker_only=True), config, logging.INFO)

    assert (stopped.value.code, disposed) == (1, [True])


@pytest.mark.parametrize(("stopped", "code"), [("loops-ended", 1), ("ctrl-c", 0)])
def test_a_worker_does_not_wait_for_a_thread_that_never_returns(
    database: Path, monkeypatch: pytest.MonkeyPatch, stopped: str, code: int
) -> None:
    released = threading.Event()
    left: list[int] = []
    servers: list[uvicorn.Server] = []

    class Recorded(gateway_cli._WorkerServer):
        def __init__(self, config: uvicorn.Config) -> None:
            super().__init__(config)
            servers.append(self)

    async def ingest(*_args: Any) -> None:
        asyncio.get_running_loop().run_in_executor(None, released.wait)
        while not servers[0].started:
            await asyncio.sleep(0.001)
        if stopped == "loops-ended":
            raise RuntimeError
        signal.raise_signal(signal.SIGINT)
        await asyncio.Event().wait()

    def leave(code: int) -> None:
        left.append(code)
        released.set()

    monkeypatch.setattr(gateway_main, "run_vector_store_ingestion", ingest)
    monkeypatch.setattr(gateway_cli, "_WorkerServer", Recorded)
    monkeypatch.setattr(gateway_cli, "_EXIT_SECONDS", 0.05)
    monkeypatch.setattr(os, "_exit", leave)
    monkeypatch.setattr(logging, "shutdown", lambda *_args: None)
    config = _config(database, master_key="sk-test-master", host="127.0.0.1", port=0)

    with pytest.raises(SystemExit) as exited:
        gateway_cli._run_worker(create_app(config, worker_only=True), config, logging.INFO)

    assert (left, exited.value.code) == ([code], code)


@pytest.mark.parametrize("sent", [signal.SIGTERM, signal.SIGINT])
@pytest.mark.parametrize(("handed_back", "code"), [(True, 0), (False, 1)])
def test_a_stopped_worker_exits_with_an_error_only_if_a_file_was_not_handed_back(
    database: Path, monkeypatch: pytest.MonkeyPatch, sent: signal.Signals, handed_back: bool, code: int
) -> None:
    servers: list[uvicorn.Server] = []

    class Recorded(gateway_cli._WorkerServer):
        def __init__(self, config: uvicorn.Config) -> None:
            super().__init__(config)
            servers.append(self)

    async def ingest(*_args: Any) -> None:
        while not servers[0].started:
            await asyncio.sleep(0.001)
        signal.raise_signal(sent)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if handed_back:
                raise
            raise FilesNotHandedBackError from None

    monkeypatch.setattr(gateway_main, "run_vector_store_ingestion", ingest)
    monkeypatch.setattr(gateway_cli, "_WorkerServer", Recorded)
    monkeypatch.setattr(gateway_cli, "_exit_within", lambda *_args: None)
    config = _config(database, master_key="sk-test-master", host="127.0.0.1", port=0)
    before = signal.getsignal(signal.SIGTERM)

    exited = 0
    try:
        gateway_cli._run_worker(create_app(config, worker_only=True), config, logging.INFO)
    except SystemExit as stopped:
        exited = int(stopped.code or 0)

    assert (exited, signal.getsignal(signal.SIGTERM)) == (code, before)


def test_an_ordinary_stop_does_not_count_as_ingestion_ending(database: Path, ingestion: Callable[[], None]) -> None:
    app = create_app(_config(database, master_key="sk-test-master"), worker_only=True)
    ended: list[bool] = []
    app.state.on_ingestion_ended = lambda: ended.append(True)

    with TestClient(app):
        pass

    assert ended == []


def _set_revision(database: Path, revision: str | None) -> None:
    connection = sqlite3.connect(database)
    with connection:
        if revision is None:
            connection.execute("DELETE FROM alembic_version")
        else:
            connection.execute("UPDATE alembic_version SET version_num = ?", (revision,))
    connection.close()


@pytest.mark.parametrize(
    ("revision", "advice", "wrong"),
    [
        (None, "no Otari schema yet", "upgrade the worker"),
        ("012b723efd0d", "older than this version needs", "upgrade the worker"),
        ("a-later-one", "upgrade the worker", "otari migrate"),
    ],
)
def test_a_worker_refuses_a_database_at_another_version_in_one_line(
    database: Path, monkeypatch: pytest.MonkeyPatch, revision: str | None, advice: str, wrong: str
) -> None:
    _set_revision(database, revision)

    result, started = _start(monkeypatch, _config(database))

    assert (result.exit_code, len(result.output.splitlines())) == (1, 1)
    assert advice in result.output and wrong not in result.output
    assert started.keys() == {"log_level"}


@pytest.mark.parametrize(
    "url", ["sqlite:///missing.db", "sqlite+aiosqlite:///missing.db", "sqlite:///file:missing.db?uri=true"]
)
def test_a_worker_refuses_a_missing_sqlite_file_without_creating_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    monkeypatch.chdir(tmp_path)

    result, _started = _start(monkeypatch, GatewayConfig(database_url=url))

    assert result.exit_code == 1
    assert "does not exist" in result.output
    assert "missing.db" not in result.output
    assert list(tmp_path.iterdir()) == []


_LOCAL = "127.0.0.1:1/otari"


@pytest.mark.parametrize("scheme", ["postgresql", "postgresql+asyncpg", "postgresql+psycopg2"])
@pytest.mark.parametrize(
    "rest",
    [
        f"otari:MARKER@{_LOCAL}",
        f"otari:p@MARKER@{_LOCAL}",
        f"otari:p@ss:MARKER@{_LOCAL}",
        f"otari:p/MARKER@{_LOCAL}",
        f"otari:p#MARKER@{_LOCAL}",
        f"otari:p%MARKER@{_LOCAL}",
        f"otari:p[MARKER]@{_LOCAL}",
        f"otari:p@[MARKER@{_LOCAL}",
        f"otari:p@x?MARKER=@{_LOCAL}",
        f"otari:p@x?MARKER@{_LOCAL}",
        "otari:p@127.0.0.1:MARKER/otari",
        "otari:p@127.0.0.1:99999/MARKER",
        "otari:p@MARKER..invalid/otari",
        f"otari:p@{_LOCAL}?host=MARKER..invalid",
        f"otari:p@{_LOCAL}?port=MARKER",
        f"otari@{_LOCAL}?password=p&MARKER=x",
        *(
            f"otari:p@{_LOCAL}?{name}=MARKER"
            for name in (
                *("ssl", "sslmode", "sslcert", "application_name", "prepared_statement_cache_size", "timeout"),
                *("command_timeout", "statement_cache_size", "passfile", "server_settings", "target_session_attrs"),
                *("direct_tls", "krbsrvname", "loop", "dsn", "connection_class", "record_class", "service"),
            )
        ),
        f"otari:p@{_LOCAL}?sslmode=verify-full&sslrootcert=/MARKER",
        f"otari:p@{_LOCAL}?ssl=require&ssl=MARKER",
    ],
)
def test_no_text_of_an_unusable_database_url_is_printed(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, scheme: str, rest: str
) -> None:
    _assert_refused_without_the_marker(monkeypatch, caplog, f"{scheme}://{rest}")


@pytest.mark.parametrize(
    "url",
    [
        "",
        "MARKER",
        "MARKER://otari:p@127.0.0.1/otari",
        "mysql://otari:MARKER@127.0.0.1/otari",
        "postgres://otari:MARKER@127.0.0.1/otari",
        "postgresql+MARKER://otari:p@127.0.0.1/otari",
        "sqlite:///MARKER.db",
        "sqlite:////MARKER/otari.db",
        "sqlite:///file:MARKER.db?uri=true",
        "sqlite:///file::memory:?uri=MARKER",
        "sqlite:///:memory:?timeout=MARKER",
        "sqlite:///:memory:?MARKER=1",
    ],
)
def test_no_text_of_another_kind_of_database_url_is_printed(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path, url: str
) -> None:
    monkeypatch.chdir(tmp_path)
    _assert_refused_without_the_marker(monkeypatch, caplog, url)


def _assert_refused_without_the_marker(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, url: str
) -> None:
    monkeypatch.setattr(gateway_logger, "propagate", True)

    with caplog.at_level(logging.DEBUG):
        result, started = _start(
            monkeypatch, GatewayConfig(database_url=url, db_connect_timeout=2), "--log-level=debug"
        )

    printed = result.output + result.stderr + caplog.text
    assert (result.exit_code, len(result.output.splitlines())) == (1, 1), result.output
    assert "marker" not in printed.lower()
    assert "Traceback" not in printed
    assert "uvicorn" not in started


def test_a_drivers_own_logs_warnings_and_threads_are_not_printed_by_the_check(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    recwarn: pytest.WarningsRecorder,
) -> None:
    failing = threading.Event()

    def fail_late() -> None:
        failing.wait(0.05)
        raise RuntimeError("MARKER")

    async def loud(_config: GatewayConfig) -> None:
        logging.getLogger("asyncpg").critical("MARKER")
        warnings.warn("MARKER", stacklevel=1)
        threading.Thread(target=fail_late).start()

    monkeypatch.setattr(gateway_cli, "schema_problem", loud)

    assert gateway_cli._database_problem(GatewayConfig()) is None

    assert (caplog.text, capsys.readouterr().err, recwarn.list) == ("", "", [])
    logging.getLogger("asyncpg").critical("after")
    assert "after" in caplog.text


def test_an_interrupted_check_exits_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    class Exited(BaseException): ...

    def leave(code: int) -> None:
        raise Exited(code)

    async def interrupted(_config: GatewayConfig) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(gateway_cli, "schema_problem", interrupted)
    monkeypatch.setattr(os, "_exit", leave)

    with pytest.raises(Exited) as exited:
        gateway_cli._database_problem(GatewayConfig())

    assert exited.value.args == (130,)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (asyncpg.InvalidPasswordError("MARKER"), "refused the login (InvalidPasswordError)"),
        (ConnectionRefusedError("MARKER"), "Could not connect to the database (ConnectionRefusedError)"),
        (TimeoutError("MARKER"), "did not answer in time (TimeoutError)"),
        (OverflowError("MARKER"), "database_url could not be read"),
    ],
)
def test_a_failed_connection_is_told_by_its_kind(
    monkeypatch: pytest.MonkeyPatch, error: Exception, message: str
) -> None:
    async def fail(*_args: Any, **_kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(asyncpg, "connect", fail)

    result, _started = _start(monkeypatch, GatewayConfig(database_url="postgresql://otari:p@127.0.0.1/otari"))

    assert message in result.output
    assert "MARKER" not in result.output


def test_the_schema_check_gives_up_on_a_database_that_never_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.create_server(("127.0.0.1", 0)) as silent:
        url = f"postgresql://otari:p@127.0.0.1:{silent.getsockname()[1]}/otari"
        result, _started = _start(monkeypatch, GatewayConfig(database_url=url, db_connect_timeout=0.1))

    assert result.exit_code == 1
    assert "did not answer in time" in result.output


def test_a_worker_creates_no_credentials(database: Path, ingestion: Callable[[], None]) -> None:
    """The first API instance prints them, and a worker that got there first would keep them in its own log."""
    with TestClient(create_app(_config(database), worker_only=True)):
        pass

    connection = sqlite3.connect(database)
    assert connection.execute("SELECT count(*) FROM api_keys").fetchone() == (0,)
    connection.close()


def test_a_worker_with_another_master_key_signs_nobody_out(
    database: Path, ingestion: Callable[[], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(*_args: Any) -> None:
        pytest.fail("a worker must not revoke dashboard sessions")

    monkeypatch.setattr(gateway_main, "revoke_sessions_on_master_key_change", refuse)
    with TestClient(create_app(_config(database, master_key="sk-another-master"), worker_only=True)):
        pass


def _start(monkeypatch: pytest.MonkeyPatch, config: GatewayConfig, *args: str) -> tuple[Any, dict[str, Any]]:
    started: dict[str, Any] = {}

    def fake_create_app(config: GatewayConfig, **kwargs: Any) -> object:
        started.update(config=config, **kwargs)
        return SimpleNamespace(state=SimpleNamespace())

    class Server:
        started = True
        exit_code = 0

        def end(self) -> None: ...

        def __init__(self, config: uvicorn.Config) -> None:
            started.update(uvicorn=config)

        def run(self) -> None: ...

    monkeypatch.setattr(gateway_cli, "load_config", lambda _path=None: config)
    monkeypatch.setattr(gateway_cli, "setup_logger", lambda level: started.update(log_level=level))
    monkeypatch.setattr("gateway.main.create_app", fake_create_app)
    monkeypatch.setattr(gateway_cli, "_WorkerServer", Server)
    return CliRunner().invoke(gateway_cli.worker, list(args), env={"DATABASE_URL": None}), started


@pytest.mark.parametrize(("settings", "expected"), [({}, 8), ({"vector_store_ingestion_concurrency": 2}, 2)])
def test_a_worker_takes_eight_files_at_once_unless_told_otherwise(
    database: Path, monkeypatch: pytest.MonkeyPatch, settings: dict[str, Any], expected: int
) -> None:
    result, started = _start(monkeypatch, _config(database, **settings))

    assert result.exit_code == 0, result.output
    assert started["config"].vector_store_ingestion_concurrency == expected


def test_worker_options_reach_an_app_that_never_migrates(database: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result, started = _start(
        monkeypatch,
        GatewayConfig(auto_migrate=True),
        *("--host", "127.0.0.1", "--port", "9100", "--database-url", f"sqlite:///{database}", "--log-level", "debug"),
    )

    assert result.exit_code == 0, result.output
    config = started["config"]
    assert (started["worker_only"], config.auto_migrate, config.database_url) == (True, False, f"sqlite:///{database}")
    assert (started["uvicorn"].host, started["uvicorn"].port) == ("127.0.0.1", 9100)
    assert started["uvicorn"].timeout_graceful_shutdown == 2
    assert started["log_level"] == logging.DEBUG


@pytest.mark.parametrize(("args", "port"), [((), 9200), (("--port", "0"), 0)])
def test_a_worker_listens_on_any_free_port_when_given_zero(
    database: Path, monkeypatch: pytest.MonkeyPatch, args: tuple[str, ...], port: int
) -> None:
    result, started = _start(monkeypatch, _config(database, port=9200), *args)

    assert result.exit_code == 0, result.output
    assert started["uvicorn"].port == port


def test_a_worker_with_ingestion_off_refuses_to_start(monkeypatch: pytest.MonkeyPatch) -> None:
    result, started = _start(monkeypatch, GatewayConfig(vector_store_ingestion_enabled=False))

    assert result.exit_code == 1
    assert "OTARI_VECTOR_STORE_INGESTION_ENABLED=true" in result.output
    assert "uvicorn" not in started
