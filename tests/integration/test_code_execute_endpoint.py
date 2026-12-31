"""``POST /api/v1/code/execute``: running code in the sandbox without a model.

The port is faked at the composition root, so the real admission, backend,
container registry, budget and usage row run, and only the sandbox itself is
stood in for: what it was asked to run, and how long it was given, is recorded,
and what it answers is set per test.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
from collections.abc import AsyncIterator, Generator
from contextlib import asynccontextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.adapters.billing_adapter import NullBillingAdapter
from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.api.routes import code_execution
from gateway.api.routes._passthrough import resolve_passthrough_user_id
from gateway.api.routes.code_execution import SANDBOX_RUNS_NO_PYTHON_DETAIL
from gateway.core.config import (
    API_KEY_HEADER,
    API_ROOT,
    COST_USD_HEADER,
    PRICING_SOURCE_HEADER,
    GatewayConfig,
    SandboxEnvironmentConfig,
)
from gateway.core.error_codes import BUDGET_EXCEEDED, ERROR_CODE_HEADER, INSUFFICIENT_FUNDS
from gateway.models.budgets import BudgetReservation
from gateway.models.usage import UsageLog
from gateway.models.users import User
from gateway.ports.billing_port import InsufficientFundsError
from gateway.ports.code_execution_port import (
    SandboxFileEntry,
    SandboxNotReachableError,
    SandboxSessionGoneError,
    SandboxUnavailableError,
)
from gateway.services.budgets import ReservationHandle, reconcile_reservation, refund_reservation
from gateway.services.code_execution import CONTAINER_ID_PREFIX, SandboxContainerRegistry
from gateway.services.log_writer import SingleLogWriter
from gateway.services.tools._code_execution_admission import SANDBOX_NOT_ENABLED_DETAIL, DeclaredCodeExecution
from gateway.types.code_execution import CodeExecutionResult, ResultBlock

from ._interrupts import HELD_USER, Request, capped_key, claimed_containers, ending_badly, holdings
from .conftest import ALL_SERVICE_KEY_SCOPES

_SANDBOX_URL = "http://127.0.0.1:9999/sandbox"
_ENDPOINT = f"{API_ROOT}/code/execute"
_USAGE_LABEL = "/v1/code/execute"


class _FakeSession:
    def __init__(self, port: _FakePort, session_id: str) -> None:
        self._port = port
        self.session_id = session_id
        self.holds_across_requests = True

    def discard(self) -> None:
        self.holds_across_requests = False

    async def execute(self, code: str, *, language: str, timeout_s: float) -> ResultBlock:
        self._port.executed.append(
            {"code": code, "language": language, "timeout_s": timeout_s, "session": self.session_id}
        )
        if self._port.unreachable:
            raise SandboxNotReachableError("connect failed")
        self._port.workspace.update(self._port.writes)
        return ResultBlock(type="code_execution_tool_result", content=self._port.result)

    async def put_file(self, path: str, data: bytes, *, mime_type: str) -> None:
        self._port.seeded[path] = data
        self._port.workspace[path] = data

    async def list_files(self) -> list[SandboxFileEntry]:
        return [SandboxFileEntry(path=path, size_bytes=len(data)) for path, data in self._port.workspace.items()]

    async def read_file(self, path: str, *, budget_bytes: int) -> AsyncIterator[bytes]:
        yield self._port.workspace[path]


class _FakePort:
    label = "fake-provider"
    languages: tuple[str, ...] = ("python",)

    def __init__(self) -> None:
        self.opened: list[dict[str, Any]] = []
        self.executed: list[dict[str, Any]] = []
        self.gone: set[str] = set()
        self.unreachable = False
        # The provider down before a session opens, as against one that fails a run.
        self.unreachable_on_open = False
        self.result = CodeExecutionResult(stdout="2\n", stderr="", return_code=0)
        # What uploads were put in the working directory, what is in it, and what the next run writes there.
        self.seeded: dict[str, bytes] = {}
        self.workspace: dict[str, bytes] = {}
        self.writes: dict[str, bytes] = {}

    @asynccontextmanager
    async def open_session(
        self,
        *,
        image: str | None = None,
        timeout_s: float,
        session_ttl_s: float,
        resume: str | None = None,
        keep_alive_s: float | None = None,
    ) -> AsyncIterator[_FakeSession]:
        del session_ttl_s
        self.opened.append({"image": image, "timeout_s": timeout_s, "resume": resume, "keep_alive_s": keep_alive_s})
        if resume is not None and resume in self.gone:
            raise SandboxSessionGoneError(f"{resume} is gone")
        if self.unreachable_on_open:
            raise SandboxNotReachableError("connect failed")
        yield _FakeSession(self, resume or f"sbx-{len(self.opened)}")


@pytest.fixture
def port(monkeypatch: pytest.MonkeyPatch) -> Generator[_FakePort]:
    monkeypatch.setenv("OTARI_SANDBOX_URL", _SANDBOX_URL)
    fake = _FakePort()
    with patch("gateway.container.build_code_execution_port", new=lambda _config, **_kwargs: fake):
        yield fake


@pytest.fixture
def tmp_file_store(client: TestClient, tmp_path: Path) -> None:
    """Point the app's blob store at a temp dir (the default writes to cwd)."""
    cast(Any, client.app).state.file_store = LocalDirFileStore(str(tmp_path))


def _rows(client: TestClient, master_key_header: dict[str, str], user_id: str) -> list[dict[str, Any]]:
    resp = client.get(
        f"{API_ROOT}/usage", params={"user_id": user_id, "endpoint": _USAGE_LABEL}, headers=master_key_header
    )
    assert resp.status_code == 200, resp.text
    return [dict(row) for row in resp.json()]


def _price(
    client: TestClient, master_key_header: dict[str, str], per_million: float, key: str = "otari:code_execution"
) -> None:
    """A flat per-run rate: the stored rate is USD per million runs."""
    resp = client.post(
        f"{API_ROOT}/pricing",
        json={
            "model_key": key,
            "input_price_per_million": per_million,
            "output_price_per_million": 0.0,
        },
        headers=master_key_header,
    )
    assert resp.status_code in (200, 201), resp.text


def _set_policy(client: TestClient, master_key_header: dict[str, str], **policy: Any) -> None:
    workspace_id = client.get(f"{API_ROOT}/workspaces", headers=master_key_header).json()["data"][0]["id"]
    resp = client.put(
        f"{API_ROOT}/workspaces/{workspace_id}/code-execution-policy", json=policy, headers=master_key_header
    )
    assert resp.status_code == 200, resp.text


def test_runs_the_code_as_sent_and_bills_the_run(
    client: TestClient,
    port: _FakePort,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    _price(client, master_key_header, 5000.0)
    code = "x = 1 + 1\nprint( x )  # spacing kept\n"

    resp = client.post(_ENDPOINT, json={"code": code}, headers=api_key_header)

    assert resp.status_code == 200, resp.text
    assert resp.json() == {
        "object": "code_execution.result",
        "stdout": "2\n",
        "stderr": "",
        "return_code": 0,
        "files": [],
    }
    assert [run["code"] for run in port.executed] == [code], "the code reaches the sandbox byte for byte"
    assert "Otari-Container-Id" not in resp.headers, "a run that asked for no container holds none"
    assert (resp.headers[COST_USD_HEADER], resp.headers[PRICING_SOURCE_HEADER]) == ("0.005000", "deployment")
    assert port.opened[0]["keep_alive_s"] is None
    (row,) = _rows(client, master_key_header, api_key_obj["user_id"])
    assert (row["model"], row["provider"], row["status"]) == ("code_execution", "otari", "success")
    assert row["cost"] == pytest.approx(0.005)


def test_code_that_fails_is_still_billed(
    client: TestClient,
    port: _FakePort,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    _price(client, master_key_header, 5000.0)
    port.result = CodeExecutionResult(stdout="", stderr="ZeroDivisionError", return_code=1)

    resp = client.post(_ENDPOINT, json={"code": "1 / 0"}, headers=api_key_header)

    assert resp.status_code == 200, resp.text
    assert (resp.json()["stderr"], resp.json()["return_code"]) == ("ZeroDivisionError", 1)
    assert resp.headers[COST_USD_HEADER] == "0.005000"
    (row,) = _rows(client, master_key_header, api_key_obj["user_id"])
    assert row["status"] == "success"
    assert row["cost"] == pytest.approx(0.005), "the sandbox ran the code, whatever it did"


def test_uploads_are_put_in_the_sandbox_and_written_files_come_back(
    client: TestClient, port: _FakePort, api_key_header: dict[str, str], tmp_file_store: None
) -> None:
    upload = client.post(
        f"{API_ROOT}/files",
        headers=api_key_header,
        files={"file": ("data.csv", b"a,b\n1,2\n", "text/csv")},
        data={"purpose": "user_data"},
    )
    assert upload.status_code == 200, upload.text
    port.writes = {"chart.png": b"png-bytes"}

    resp = client.post(
        _ENDPOINT, json={"code": "make_chart()", "file_ids": [upload.json()["id"]]}, headers=api_key_header
    )

    assert resp.status_code == 200, resp.text
    assert port.seeded == {"data.csv": b"a,b\n1,2\n"}
    (written,) = resp.json()["files"]
    assert written["filename"] == "chart.png", "the upload is not reported as something the run wrote"
    content = client.get(f"{API_ROOT}/files/{written['file_id']}/content", headers=api_key_header)
    assert content.status_code == 200, content.text
    assert content.content == b"png-bytes"


def test_staging_an_upload_needs_files_read(
    client: TestClient,
    port: _FakePort,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    master_key_header: dict[str, str],
    tmp_file_store: None,
) -> None:
    """A run can print what it is given, so a key that may not read a file may not stage it."""
    upload = client.post(
        f"{API_ROOT}/files",
        headers=api_key_header,
        files={"file": ("data.csv", b"a,b\n1,2\n", "text/csv")},
        data={"purpose": "user_data"},
    )
    assert upload.status_code == 200, upload.text
    narrowed = client.patch(
        f"{API_ROOT}/keys/{api_key_obj['id']}", json={"scopes": ["code:execute"]}, headers=master_key_header
    )
    assert narrowed.status_code == 200, narrowed.text

    resp = client.post(
        _ENDPOINT,
        json={"code": "print(open('data.csv').read())", "file_ids": [upload.json()["id"]]},
        headers=api_key_header,
    )

    assert resp.status_code == 403, resp.text
    assert "'files:read'" in resp.json()["detail"]
    assert resp.headers["WWW-Authenticate"] == 'Bearer error="insufficient_scope", scope="files:read"'
    assert resp.headers["Otari-Error-Code"] == "key_scope_missing"
    assert port.opened == []


def test_resuming_a_container_needs_files_read(
    client: TestClient,
    port: _FakePort,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    master_key_header: dict[str, str],
    tmp_file_store: None,
) -> None:
    """A held container keeps what a run staged in it, so resuming one reaches those files again."""
    upload = client.post(
        f"{API_ROOT}/files",
        headers=api_key_header,
        files={"file": ("data.csv", b"a,b\n1,2\n", "text/csv")},
        data={"purpose": "user_data"},
    )
    assert upload.status_code == 200, upload.text
    staged = client.post(
        _ENDPOINT,
        json={"code": "x = 1", "file_ids": [upload.json()["id"]], "container": "auto"},
        headers=api_key_header,
    )
    assert staged.status_code == 200, staged.text
    container_id = staged.headers["Otari-Container-Id"]
    narrowed = client.patch(
        f"{API_ROOT}/keys/{api_key_obj['id']}", json={"scopes": ["code:execute"]}, headers=master_key_header
    )
    assert narrowed.status_code == 200, narrowed.text

    resumed = client.post(_ENDPOINT, json={"code": "print(1)", "container": container_id}, headers=api_key_header)

    assert resumed.status_code == 403, resumed.text
    assert "'files:read'" in resumed.json()["detail"]
    assert resumed.headers["WWW-Authenticate"] == 'Bearer error="insufficient_scope", scope="files:read"'
    assert resumed.headers["Otari-Error-Code"] == "key_scope_missing"


def test_an_upload_the_caller_cannot_reach_is_a_400(
    client: TestClient, port: _FakePort, api_key_header: dict[str, str], tmp_file_store: None
) -> None:
    resp = client.post(_ENDPOINT, json={"code": "print(1)", "file_ids": ["file-nope"]}, headers=api_key_header)

    assert resp.status_code == 400, resp.text
    assert "file-nope" in resp.json()["detail"]
    assert port.opened == []


def test_a_service_key_reads_back_what_an_end_users_run_wrote(
    client: TestClient, port: _FakePort, master_key_header: dict[str, str], tmp_file_store: None
) -> None:
    """The key names the end user on the upload, the run and the download, and owns nothing of theirs itself."""
    key = client.post(
        f"{API_ROOT}/keys",
        json={
            "key_name": "code-service",
            "user_id": "code-service",
            "is_service_key": True,
            "scopes": ALL_SERVICE_KEY_SCOPES,
        },
        headers=master_key_header,
    ).json()
    headers = {API_KEY_HEADER: f"Bearer {key['key']}"}
    upload = client.post(
        f"{API_ROOT}/files",
        headers=headers,
        files={"file": ("data.csv", b"a,b\n1,2\n", "text/csv")},
        data={"purpose": "user_data", "user": "fxa-123"},
    )
    assert upload.status_code == 200, upload.text
    port.writes = {"chart.png": b"png-bytes"}

    resp = client.post(
        _ENDPOINT, json={"code": "print(1)", "file_ids": [upload.json()["id"]], "user": "fxa-123"}, headers=headers
    )

    assert resp.status_code == 200, resp.text
    assert port.seeded == {"data.csv": b"a,b\n1,2\n"}
    (written,) = resp.json()["files"]
    url = f"{API_ROOT}/files/{written['file_id']}/content"
    assert client.get(url, headers=headers, params={"user": "fxa-123"}).content == b"png-bytes"
    assert client.get(url, headers=headers).status_code == 404


def test_auto_holds_the_sandbox_and_its_id_runs_there_again(
    client: TestClient, port: _FakePort, api_key_header: dict[str, str]
) -> None:
    first = client.post(_ENDPOINT, json={"code": "x = 2", "container": "auto"}, headers=api_key_header)

    assert first.status_code == 200, first.text
    assert COST_USD_HEADER not in first.headers, "an unpriced run names no cost"
    assert PRICING_SOURCE_HEADER not in first.headers
    container_id = first.headers["Otari-Container-Id"]
    assert container_id.startswith(CONTAINER_ID_PREFIX)
    assert first.headers["Otari-Container-Expires-At"]

    second = client.post(_ENDPOINT, json={"code": "print(x)", "container": container_id}, headers=api_key_header)

    assert second.status_code == 200, second.text
    assert second.headers["Otari-Container-Id"] == container_id
    assert port.opened[1]["resume"] == "sbx-1", "the second run resumed the first one's sandbox"


def test_failed_container_record_keeps_the_result_without_resume_headers(
    client: TestClient, port: _FakePort, api_key_header: dict[str, str]
) -> None:
    with patch.object(SandboxContainerRegistry, "record", side_effect=RuntimeError("registry unavailable")) as record:
        response = client.post(_ENDPOINT, json={"code": "print(2)", "container": "auto"}, headers=api_key_header)

    record.assert_awaited_once()
    assert len(port.executed) == 1
    assert response.status_code == 200, response.text
    assert response.json()["stdout"] == "2\n"
    assert "Otari-Container-Id" not in response.headers
    assert "Otari-Container-Expires-At" not in response.headers


def test_failed_container_refresh_releases_the_previous_claim(
    client: TestClient, port: _FakePort, api_key_header: dict[str, str]
) -> None:
    first = client.post(_ENDPOINT, json={"code": "x = 2", "container": "auto"}, headers=api_key_header)
    container_id = first.headers["Otari-Container-Id"]
    body = {"code": "print(x)", "container": container_id}
    with patch.object(SandboxContainerRegistry, "record", side_effect=RuntimeError("registry unavailable")):
        response = client.post(_ENDPOINT, json=body, headers=api_key_header)

    assert response.status_code == 200, response.text
    assert "Otari-Container-Id" not in response.headers
    assert "Otari-Container-Expires-At" not in response.headers
    resumed = client.post(_ENDPOINT, json=body, headers=api_key_header)
    assert resumed.status_code == 200, resumed.text
    assert resumed.headers["Otari-Container-Id"] == container_id
    assert port.opened[-1]["resume"] == "sbx-1"


def test_an_unknown_container_is_refused_before_any_sandbox_is_leased(
    client: TestClient, port: _FakePort, api_key_header: dict[str, str]
) -> None:
    resp = client.post(
        _ENDPOINT, json={"code": "print(1)", "container": f"{CONTAINER_ID_PREFIX}nope"}, headers=api_key_header
    )

    assert resp.status_code == 400, resp.text
    assert "has expired or does not exist" in resp.json()["detail"]
    assert port.opened == []


def test_a_container_the_provider_lost_is_a_400_and_is_forgotten(
    client: TestClient, port: _FakePort, api_key_header: dict[str, str]
) -> None:
    first = client.post(_ENDPOINT, json={"code": "x = 2", "container": "auto"}, headers=api_key_header)
    container_id = first.headers["Otari-Container-Id"]
    port.gone.add("sbx-1")

    lost = client.post(_ENDPOINT, json={"code": "print(x)", "container": container_id}, headers=api_key_header)
    again = client.post(_ENDPOINT, json={"code": "print(x)", "container": container_id}, headers=api_key_header)

    assert lost.status_code == 400, lost.text
    assert container_id in lost.json()["detail"]
    assert again.status_code == 400, again.text
    assert len(port.opened) == 2, "the forgotten id is refused at admission, without asking the provider again"


def test_a_workspace_with_code_execution_off_is_refused(
    client: TestClient,
    port: _FakePort,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    _set_policy(client, master_key_header, enabled=False)

    resp = client.post(_ENDPOINT, json={"code": "print(1)"}, headers=api_key_header)

    assert resp.status_code == 403, resp.text
    assert resp.json()["detail"] == SANDBOX_NOT_ENABLED_DETAIL
    assert port.opened == []
    (row,) = _rows(client, master_key_header, api_key_obj["user_id"])
    assert (row["status"], row["status_code"]) == ("error", 403)


def test_the_workspace_ceiling_and_the_request_narrow_the_timeout(
    client: TestClient, port: _FakePort, api_key_header: dict[str, str], master_key_header: dict[str, str]
) -> None:
    _set_policy(client, master_key_header, enabled=True, exec_timeout_s=20)

    client.post(_ENDPOINT, json={"code": "print(1)"}, headers=api_key_header)
    client.post(_ENDPOINT, json={"code": "print(1)", "timeout_seconds": 5}, headers=api_key_header)
    client.post(_ENDPOINT, json={"code": "print(1)", "timeout_seconds": 600}, headers=api_key_header)

    assert [run["timeout_s"] for run in port.executed] == [20.0, 5.0, 20.0]


def test_no_sandbox_is_a_400(client: TestClient, api_key_header: dict[str, str]) -> None:
    resp = client.post(_ENDPOINT, json={"code": "print(1)"}, headers=api_key_header)

    assert resp.status_code == 400, resp.text
    assert "no sandbox is configured" in resp.json()["detail"]


def test_an_unpriced_run_is_refused_where_pricing_is_required(
    client: TestClient,
    port: _FakePort,
    test_config: GatewayConfig,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(test_config, "require_pricing", True)

    resp = client.post(_ENDPOINT, json={"code": "print(1)"}, headers=api_key_header)

    assert resp.status_code == 402, resp.text
    assert "otari:code_execution" in resp.json()["detail"]
    assert COST_USD_HEADER not in resp.headers, "a refused run was not charged"
    assert port.opened == []


def test_a_sandbox_that_runs_no_python_is_refused_before_anything_is_reserved(
    client: TestClient, port: _FakePort, api_key_header: dict[str, str]
) -> None:
    port.languages = ("bash",)

    resp = client.post(_ENDPOINT, json={"code": "print(1)"}, headers=api_key_header)

    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == SANDBOX_RUNS_NO_PYTHON_DETAIL
    assert port.opened == []


def test_a_run_without_funds_is_refused_before_the_sandbox_with_no_cost(
    client: TestClient,
    port: _FakePort,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    _price(client, master_key_header, 5000.0)
    with patch(
        "gateway.api.routes.code_execution.admit_deployment_paid",
        new=AsyncMock(side_effect=InsufficientFundsError(Decimal(0), reason="plan_stopped")),
    ):
        resp = client.post(_ENDPOINT, json={"code": "print(1)"}, headers=api_key_header)

    assert resp.status_code == 402, resp.text
    assert resp.headers[ERROR_CODE_HEADER] == INSUFFICIENT_FUNDS
    assert COST_USD_HEADER not in resp.headers
    assert PRICING_SOURCE_HEADER not in resp.headers
    assert port.opened == []
    (row,) = _rows(client, master_key_header, api_key_obj["user_id"])
    assert row["error_code"] == INSUFFICIENT_FUNDS
    assert row["error_reason"] == resp.headers["Otari-Error-Reason"] == "plan_stopped"


def test_an_unreachable_sandbox_is_a_502_and_refunds_the_hold(
    client: TestClient,
    port: _FakePort,
    master_key_header: dict[str, str],
    db_session_factory: Any,
) -> None:
    _price(client, master_key_header, 5000.0)
    created = client.post(f"{API_ROOT}/users", json={"user_id": "sandbox-down"}, headers=master_key_header)
    assert created.status_code == 200, created.text
    port.unreachable = True

    resp = client.post(_ENDPOINT, json={"code": "print(1)", "user": "sandbox-down"}, headers=master_key_header)

    assert resp.status_code == 502, resp.text
    assert "connect failed" not in resp.text
    assert COST_USD_HEADER not in resp.headers, "a run the sandbox never took is refunded, so it names no cost"
    (row,) = _rows(client, master_key_header, "sandbox-down")
    assert (row["status"], row["status_code"]) == ("error", 502)
    session = db_session_factory()
    try:
        reserved = session.execute(
            text("SELECT reserved FROM users WHERE user_id = :user"), {"user": "sandbox-down"}
        ).scalar_one()
    finally:
        session.close()
    assert float(reserved) == 0.0


def test_the_master_key_must_name_a_user(
    client: TestClient, port: _FakePort, master_key_header: dict[str, str]
) -> None:
    resp = client.post(_ENDPOINT, json={"code": "print(1)"}, headers=master_key_header)

    assert resp.status_code == 400, resp.text
    assert port.opened == []


def test_empty_code_is_a_422(client: TestClient, api_key_header: dict[str, str]) -> None:
    resp = client.post(_ENDPOINT, json={"code": ""}, headers=api_key_header)

    assert resp.status_code == 422, resp.text


def test_whitespace_only_code_is_a_422(client: TestClient, api_key_header: dict[str, str]) -> None:
    resp = client.post(_ENDPOINT, json={"code": "  \n\t "}, headers=api_key_header)

    assert resp.status_code == 422, resp.text


def test_a_resume_the_sandbox_cannot_take_gives_its_claim_back(
    client: TestClient, port: _FakePort, api_key_header: dict[str, str]
) -> None:
    """A session that never opened leaves no claim behind, so the container is not busy once the provider is back."""
    first = client.post(_ENDPOINT, json={"code": "x = 2", "container": "auto"}, headers=api_key_header)
    container_id = first.headers["Otari-Container-Id"]
    body = {"code": "print(x)", "container": container_id}

    port.unreachable_on_open = True
    down = client.post(_ENDPOINT, json=body, headers=api_key_header)
    port.unreachable_on_open = False
    back = client.post(_ENDPOINT, json=body, headers=api_key_header)

    assert down.status_code == 502, down.text
    assert back.status_code == 200, back.text
    assert back.headers["Otari-Container-Id"] == container_id


def test_runs_are_counted_by_the_usage_views_tool_filter_and_breakdown(
    client: TestClient,
    port: _FakePort,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    _price(client, master_key_header, 5000.0)
    client.post(_ENDPOINT, json={"code": "print(1)"}, headers=api_key_header)
    port.unreachable = True
    client.post(_ENDPOINT, json={"code": "print(1)"}, headers=api_key_header)
    user_id = api_key_obj["user_id"]

    filtered = client.get(
        f"{API_ROOT}/usage", params={"user_id": user_id, "tool": "code_execution"}, headers=master_key_header
    )
    summary = client.get(
        f"{API_ROOT}/usage/summary", params={"dimensions": "tool", "user_id": user_id}, headers=master_key_header
    )

    assert filtered.status_code == 200, filtered.text
    assert len(filtered.json()) == 2
    assert summary.status_code == 200, summary.text
    (row,) = summary.json()["by_tool"]
    assert (row["tool"], row["calls"], row["errors"]) == ("code_execution", 1, 1)
    assert row["cost"] == pytest.approx(0.005)


def test_a_service_key_bills_the_end_user_it_names(
    client: TestClient, port: _FakePort, master_key_header: dict[str, str]
) -> None:
    """``user`` on a service key's run names an end user, created with the key's end-user budget."""
    budget = client.post(
        f"{API_ROOT}/budgets", json={"request_limit": 1, "budget_duration_sec": 86400}, headers=master_key_header
    ).json()
    key = client.post(
        f"{API_ROOT}/keys",
        json={
            "scopes": ALL_SERVICE_KEY_SCOPES,
            "key_name": "code-service",
            "user_id": "code-service",
            "is_service_key": True,
            "end_user_budget_id": budget["budget_id"],
        },
        headers=master_key_header,
    ).json()
    headers = {API_KEY_HEADER: f"Bearer {key['key']}"}

    first = client.post(_ENDPOINT, json={"code": "print(1)", "user": "fxa-123"}, headers=headers)
    second = client.post(_ENDPOINT, json={"code": "print(1)", "user": "fxa-123"}, headers=headers)
    other = client.post(_ENDPOINT, json={"code": "print(1)", "user": "fxa-456"}, headers=headers)

    assert first.status_code == 200, first.text
    assert second.status_code == 403, second.text
    assert other.status_code == 200, other.text
    users = client.get(f"{API_ROOT}/users", params={"parent_user_id": "code-service"}, headers=master_key_header).json()
    end_user = next(user for user in users if user["external_id"] == "fxa-123")
    assert end_user["budget_id"] == budget["budget_id"]
    rows = _rows(client, master_key_header, end_user["user_id"])
    assert sorted(row["status"] for row in rows) == ["error", "success"]
    assert _rows(client, master_key_header, "code-service") == [], "the key's owner is billed for nothing"


def test_a_budget_on_a_run_naming_no_end_user_is_refused(
    client: TestClient, port: _FakePort, api_key_header: dict[str, str]
) -> None:
    headers = {**api_key_header, "Otari-End-User-Budget": "any-budget"}

    refused = client.post(_ENDPOINT, json={"code": "print(1)"}, headers=headers)

    assert refused.status_code == 400, refused.text
    assert refused.headers["Otari-Error-Code"] == "end_user_budget_without_end_user"
    assert port.executed == []


_ENVIRONMENTS = f"{API_ROOT}/code/environments"


@pytest.fixture
def environments(test_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Offer two environments, ``python`` the deployment's default, ``python-data`` described by the operator."""
    monkeypatch.setattr(test_config, "sandbox_session_image", "python")
    monkeypatch.setattr(test_config, "sandbox_allowed_session_images", "python-data")
    monkeypatch.setattr(
        test_config,
        "sandbox_environments",
        {"python-data": SandboxEnvironmentConfig(label="Python data", description="pandas and numpy, 2 vCPU")},
    )


def test_a_named_environment_runs_in_its_image_at_its_own_price(
    client: TestClient,
    port: _FakePort,
    environments: None,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
) -> None:
    _price(client, master_key_header, 5000.0)
    _price(client, master_key_header, 9000.0, key="otari:code_execution:python-data")

    named = client.post(_ENDPOINT, json={"code": "print(1)", "environment": "python-data"}, headers=api_key_header)
    unnamed = client.post(_ENDPOINT, json={"code": "print(1)"}, headers=api_key_header)

    assert named.status_code == 200, named.text
    assert [opened["image"] for opened in port.opened] == ["python-data", "python"]
    assert named.headers[COST_USD_HEADER] == "0.009000"
    assert unnamed.headers[COST_USD_HEADER] == "0.005000", "an environment with no row of its own takes the tool's"
    costs = sorted(row["cost"] for row in _rows(client, master_key_header, api_key_obj["user_id"]))
    assert costs == [pytest.approx(0.005), pytest.approx(0.009)]


def test_an_environment_the_gateway_does_not_offer_is_a_400(
    client: TestClient, port: _FakePort, environments: None, api_key_header: dict[str, str]
) -> None:
    resp = client.post(_ENDPOINT, json={"code": "print(1)", "environment": "ruby"}, headers=api_key_header)

    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == (
        f"Environment 'ruby' is not offered on this gateway. GET {API_ROOT}/code/environments lists those it offers."
    )
    assert port.opened == []


def test_an_environment_other_than_the_workspaces_pin_is_refused(
    client: TestClient,
    port: _FakePort,
    environments: None,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
) -> None:
    _set_policy(client, master_key_header, enabled=True, image="python-data")

    refused = client.post(_ENDPOINT, json={"code": "print(1)", "environment": "python"}, headers=api_key_header)
    pinned = client.post(_ENDPOINT, json={"code": "print(1)"}, headers=api_key_header)

    assert refused.status_code == 403, refused.text
    assert "'python-data' only" in refused.json()["detail"]
    assert pinned.status_code == 200, pinned.text
    assert [opened["image"] for opened in port.opened] == ["python-data"]


def test_a_held_container_keeps_its_environment_and_refuses_another(
    client: TestClient,
    port: _FakePort,
    environments: None,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
) -> None:
    _price(client, master_key_header, 5000.0)
    _price(client, master_key_header, 9000.0, key="otari:code_execution:python-data")
    first = client.post(
        _ENDPOINT, json={"code": "x = 2", "container": "auto", "environment": "python-data"}, headers=api_key_header
    )
    container_id = first.headers["Otari-Container-Id"]

    mismatch = client.post(
        _ENDPOINT, json={"code": "print(x)", "container": container_id, "environment": "python"}, headers=api_key_header
    )
    resumed = client.post(_ENDPOINT, json={"code": "print(x)", "container": container_id}, headers=api_key_header)

    assert mismatch.status_code == 400, mismatch.text
    assert mismatch.json()["detail"].startswith(
        f"Container '{container_id}' runs in the environment 'python-data', not 'python'."
    )
    assert resumed.status_code == 200, "the refusal gave the container back"
    assert resumed.headers[COST_USD_HEADER] == "0.009000", "a resumed sandbox is priced as the environment it runs"
    assert len(port.opened) == 2


def test_a_held_container_with_no_recorded_environment_refuses_a_named_one(
    client: TestClient,
    port: _FakePort,
    test_config: GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
) -> None:
    """A sandbox started with no image runs in a template the gateway cannot name, so it cannot be priced as one."""
    _price(client, master_key_header, 5000.0)
    _price(client, master_key_header, 9000.0, key="otari:code_execution:python-data")
    first = client.post(_ENDPOINT, json={"code": "x = 2", "container": "auto"}, headers=api_key_header)
    container_id = first.headers["Otari-Container-Id"]
    monkeypatch.setattr(test_config, "sandbox_allowed_session_images", "python-data")

    named = client.post(
        _ENDPOINT,
        json={"code": "print(x)", "container": container_id, "environment": "python-data"},
        headers=api_key_header,
    )
    resumed = client.post(_ENDPOINT, json={"code": "print(x)", "container": container_id}, headers=api_key_header)

    assert named.status_code == 400, named.text
    assert named.json()["detail"].startswith(
        f"Container '{container_id}' was created without a recorded environment, so it cannot run as 'python-data'."
    )
    assert "None" not in named.json()["detail"]
    assert resumed.status_code == 200, "the refusal gave the container back"
    assert resumed.headers[COST_USD_HEADER] == "0.005000"
    assert [opened["image"] for opened in port.opened] == [None, None]


def test_the_environment_listing_describes_and_prices_each_offered_environment(
    client: TestClient,
    port: _FakePort,
    environments: None,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
) -> None:
    _price(client, master_key_header, 9000.0, key="otari:code_execution:python-data")

    resp = client.get(_ENVIRONMENTS, headers=api_key_header)

    assert resp.status_code == 200, resp.text
    assert resp.json() == {
        "object": "list",
        "data": [
            {
                "object": "code_execution.environment",
                "name": "python",
                "label": "python",
                "description": None,
                "price_per_run": None,
                "default": True,
            },
            {
                "object": "code_execution.environment",
                "name": "python-data",
                "label": "Python data",
                "description": "pandas and numpy, 2 vCPU",
                "price_per_run": pytest.approx(0.009),
                "default": False,
            },
        ],
    }


def test_the_listing_falls_back_to_the_tools_price(
    client: TestClient,
    port: _FakePort,
    environments: None,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
) -> None:
    _price(client, master_key_header, 5000.0)

    data = client.get(_ENVIRONMENTS, headers=api_key_header).json()["data"]

    assert [env["price_per_run"] for env in data] == [pytest.approx(0.005), pytest.approx(0.005)]


def test_the_listing_follows_the_workspaces_pin_and_its_switch(
    client: TestClient,
    port: _FakePort,
    environments: None,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
) -> None:
    _set_policy(client, master_key_header, enabled=True, image="python-data")
    pinned = client.get(_ENVIRONMENTS, headers=api_key_header).json()["data"]
    _set_policy(client, master_key_header, enabled=False)
    off = client.get(_ENVIRONMENTS, headers=api_key_header).json()["data"]

    assert [(env["name"], env["default"]) for env in pinned] == [("python-data", True)]
    assert off == []


def test_a_master_key_lists_the_deployments_environments_whatever_a_workspace_sets(
    client: TestClient,
    port: _FakePort,
    environments: None,
    master_key_header: dict[str, str],
) -> None:
    _set_policy(client, master_key_header, enabled=False)

    data = client.get(_ENVIRONMENTS, headers=master_key_header).json()["data"]

    assert [(env["name"], env["default"]) for env in data] == [("python", True), ("python-data", False)]


def test_a_gateway_with_no_sandbox_lists_no_environment(
    client: TestClient, environments: None, api_key_header: dict[str, str]
) -> None:
    resp = client.get(_ENVIRONMENTS, headers=api_key_header)

    assert resp.status_code == 200, resp.text
    assert resp.json() == {"object": "list", "data": []}


def test_the_listing_needs_a_key(client: TestClient, port: _FakePort) -> None:
    assert client.get(_ENVIRONMENTS).status_code == 401


def test_the_listing_pages_in_the_operators_order(
    client: TestClient, port: _FakePort, environments: None, api_key_header: dict[str, str]
) -> None:
    first = client.get(_ENVIRONMENTS, params={"limit": 1}, headers=api_key_header).json()["data"]
    second = client.get(_ENVIRONMENTS, params={"skip": 1, "limit": 1}, headers=api_key_header).json()["data"]
    past = client.get(_ENVIRONMENTS, params={"skip": 2}, headers=api_key_header).json()["data"]

    assert [env["name"] for env in first] == ["python"]
    assert [(env["name"], env["default"]) for env in second] == [("python-data", False)]
    assert past == []


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 1001}, {"skip": -1}])
def test_the_listing_refuses_a_page_out_of_range(
    client: TestClient, port: _FakePort, environments: None, api_key_header: dict[str, str], params: dict[str, int]
) -> None:
    assert client.get(_ENVIRONMENTS, params=params, headers=api_key_header).status_code == 422


def test_a_run_cancelled_while_it_is_recorded_is_still_charged(
    client: TestClient,
    port: _FakePort,
    master_key_header: dict[str, str],
    db_session_factory: Any,
) -> None:
    _price(client, master_key_header, 5000.0)
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 100.0}, headers=master_key_header).json()
    created = client.post(
        f"{API_ROOT}/users",
        json={"user_id": "stopped", "budget_id": budget["budget_id"]},
        headers=master_key_header,
    )
    assert created.status_code == 200, created.text
    requests: list[asyncio.Task[Any] | None] = []
    execute, put = _FakeSession.execute, SingleLogWriter.put

    async def executing(session: _FakeSession, code: str, **kwargs: Any) -> ResultBlock:
        requests.append(asyncio.current_task())
        return await execute(session, code, **kwargs)

    async def cancelling_put(writer: SingleLogWriter, log: UsageLog) -> bool:
        (request,) = requests
        assert request is not None
        request.cancel()
        await asyncio.sleep(0.05)
        return await put(writer, log)

    with (
        patch.object(_FakeSession, "execute", executing),
        patch.object(SingleLogWriter, "put", cancelling_put),
        pytest.raises((asyncio.CancelledError, concurrent.futures.CancelledError)),
    ):
        client.post(_ENDPOINT, json={"code": "print(1)", "user": "stopped"}, headers=master_key_header)

    session = db_session_factory()
    try:
        spend, reserved = session.execute(
            text("SELECT spend, reserved FROM users WHERE user_id = :user"), {"user": "stopped"}
        ).one()
    finally:
        session.close()
    assert (spend, reserved) == (Decimal("0.005"), 0)
    (row,) = _rows(client, master_key_header, "stopped")
    assert row["status"] == "success"


# Each await between the container claim and the answer: (owner, name, the call that is stopped,
# whether that call lands before the stop). From "outputs" on, the command has run.
_RUN_AWAITS: dict[str, tuple[Any, str, int, bool]] = {
    "claim": (DeclaredCodeExecution, "admit", 1, True),
    "rate": (code_execution, "resolve_tool_rate", 1, False),
    "reserve": (code_execution, "reserve_budget", 1, True),
    "funds-gate": (NullBillingAdapter, "require_funds_on_deposit", 1, False),
    "commit": (code_execution, "release_session", 1, True),
    "execute": (_FakeSession, "execute", 1, False),
    "error-row": (SingleLogWriter, "put", 1, False),
    "outputs": (_FakeSession, "list_files", 2, False),
    "close": (SandboxContainerRegistry, "record", 1, False),
    "record": (SingleLogWriter, "put", 1, False),
}
_RAN = {"outputs", "close", "record"}


@pytest.mark.parametrize(
    ("awaited", "how"),
    [
        *((awaited, "cancelled") for awaited in _RUN_AWAITS),
        ("execute", "twice"),
        ("error-row", "twice"),
    ],
)
def test_a_run_stopped_part_way_holds_nothing_and_is_charged_once_it_ran(
    client: TestClient,
    port: _FakePort,
    master_key_header: dict[str, str],
    db_session_factory: Any,
    tmp_file_store: None,
    awaited: str,
    how: str,
) -> None:
    _price(client, master_key_header, 5000.0)
    headers = capped_key(client, master_key_header)
    first = client.post(_ENDPOINT, json={"code": "print(1)", "container": "auto"}, headers=headers)
    assert first.status_code == 200, first.text
    resumed = {"code": "print(1)", "container": first.headers["Otari-Container-Id"]}
    spent, _ = holdings(db_session_factory)
    port.unreachable = awaited == "error-row"
    request = Request()
    owner, name, nth, landed = _RUN_AWAITS[awaited]
    stopped = request.stopping(getattr(owner, name), nth=nth, landed=landed)
    undoing: Any = refund_reservation
    if how == "twice":
        undoing = request.stopping(undoing)

    with (
        patch.object(
            code_execution,
            "resolve_passthrough_user_id",
            request.remembering(resolve_passthrough_user_id),
        ),
        patch.object(owner, name, stopped),
        patch.object(code_execution, "refund_reservation", undoing),
        ending_badly(),
    ):
        client.post(_ENDPOINT, json=resumed, headers=headers)

    assert request.stopped == (2 if how == "twice" else 1)
    spend, statuses = holdings(db_session_factory)
    charged = awaited in _RAN
    assert spend - spent == (Decimal("0.005") if charged else 0)
    before_reserving = awaited in {"claim", "rate"}
    expected = ["settled"] if before_reserving else ["settled", "settled" if charged else "released"]
    assert sorted(statuses) == sorted(expected)
    assert claimed_containers(db_session_factory) == 0


@pytest.mark.parametrize(
    ("failure", "status_code"),
    [(SandboxNotReachableError("listing failed"), 502), (SandboxUnavailableError(), 503)],
    ids=["unreachable", "unavailable"],
)
def test_a_run_whose_output_cannot_be_fetched_is_not_charged(
    client: TestClient,
    port: _FakePort,
    master_key_header: dict[str, str],
    db_session_factory: Any,
    tmp_file_store: None,
    failure: SandboxNotReachableError,
    status_code: int,
) -> None:
    _price(client, master_key_header, 5000.0)
    headers = capped_key(client, master_key_header)
    spent, _ = holdings(db_session_factory)

    async def lost_after_the_run(_session: _FakeSession) -> list[SandboxFileEntry]:
        if not port.executed:
            return []
        raise failure

    with patch.object(_FakeSession, "list_files", lost_after_the_run):
        response = client.post(_ENDPOINT, json={"code": "print(1)"}, headers=headers)

    assert response.status_code == status_code, response.text
    assert len(port.executed) == 1
    spend, statuses = holdings(db_session_factory)
    assert (spend - spent, statuses) == (Decimal(0), ["released"])
    (row,) = _rows(client, master_key_header, "held")
    assert (row["status"], row["status_code"], row["cost"]) == ("error", status_code, None)
    assert row["billing_meters"] == {"tools": {"code_execution": {"billed": 0, "errors": 1}}}


@pytest.mark.parametrize("unsaved", ["usage-row", "charge"])
def test_a_cancelled_run_whose_charge_cannot_be_saved_gives_its_hold_back(
    client: TestClient,
    port: _FakePort,
    master_key_header: dict[str, str],
    db_session_factory: Any,
    tmp_file_store: None,
    unsaved: str,
) -> None:
    _price(client, master_key_header, 5000.0)
    headers = capped_key(client, master_key_header)
    first = client.post(_ENDPOINT, json={"code": "print(1)", "container": "auto"}, headers=headers)
    assert first.status_code == 200, first.text
    resumed = {"code": "print(1)", "container": first.headers["Otari-Container-Id"]}
    spent, _ = holdings(db_session_factory)
    request = Request()
    owner, name = (SingleLogWriter, "put") if unsaved == "usage-row" else (code_execution, "reconcile_reservation")
    down = AsyncMock(side_effect=OperationalError("COMMIT", {}, Exception("down")))

    with (
        patch.object(code_execution, "resolve_passthrough_user_id", request.remembering(resolve_passthrough_user_id)),
        patch.object(SandboxContainerRegistry, "record", request.stopping(SandboxContainerRegistry.record)),
        patch.object(owner, name, down),
        ending_badly(),
    ):
        client.post(_ENDPOINT, json=resumed, headers=headers)

    assert request.stopped == 1
    spend, statuses = holdings(db_session_factory)
    assert (spend - spent, sorted(statuses)) == (Decimal(0), ["released", "settled"])
    assert claimed_containers(db_session_factory) == 0


def test_a_refund_that_fails_still_frees_the_resumed_container(
    client: TestClient,
    port: _FakePort,
    master_key_header: dict[str, str],
    db_session_factory: Any,
    tmp_file_store: None,
) -> None:
    _price(client, master_key_header, 5000.0)
    headers = capped_key(client, master_key_header)
    first = client.post(_ENDPOINT, json={"code": "print(1)", "container": "auto"}, headers=headers)
    assert first.status_code == 200, first.text
    resumed = {"code": "print(1)", "container": first.headers["Otari-Container-Id"]}
    request = Request()
    gate = NullBillingAdapter.require_funds_on_deposit

    async def broken(db: AsyncSession, handle: ReservationHandle) -> None:
        await db.execute(text("SELECT 1/0"))

    with (
        patch.object(code_execution, "resolve_passthrough_user_id", request.remembering(resolve_passthrough_user_id)),
        patch.object(NullBillingAdapter, "require_funds_on_deposit", request.stopping(gate)),
        patch.object(code_execution, "refund_reservation", broken),
        ending_badly(),
    ):
        client.post(_ENDPOINT, json=resumed, headers=headers)

    assert request.stopped == 1
    assert claimed_containers(db_session_factory) == 0


def _held(db_session_factory: Any, user_id: str) -> tuple[Decimal, Decimal, list[str]]:
    with db_session_factory() as db:
        spend, reserved = db.execute(select(User.spend, User.reserved).where(User.user_id == user_id)).one()
        statuses = db.scalars(select(BudgetReservation.status).where(BudgetReservation.user_id == user_id))
        return spend, reserved, sorted(statuses)


@pytest.mark.parametrize("budgeted", [True, False], ids=["budgeted", "no-budget"])
@pytest.mark.parametrize(
    ("lands", "cancelled"),
    [
        *((lands, cancelled) for lands in ((False,), (True,), (False, False), (True, True)) for cancelled in (0, 1)),
        ((False, False), 2),
        ((True, True), 2),
    ],
)
def test_a_run_whose_charge_reports_failure_is_charged_once_or_given_back(
    client: TestClient,
    port: _FakePort,
    master_key_header: dict[str, str],
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    db_session_factory: Any,
    budgeted: bool,
    lands: tuple[bool, ...],
    cancelled: int,
) -> None:
    _price(client, master_key_header, 5000.0)
    headers = capped_key(client, master_key_header) if budgeted else api_key_header
    user_id = HELD_USER if budgeted else api_key_obj["user_id"]
    request = Request()
    reconcile = reconcile_reservation
    failing = list(lands)
    stops = cancelled

    async def flaky(db: AsyncSession, handle: ReservationHandle, cost: Decimal) -> None:
        nonlocal stops
        if stops:
            stops -= 1
            await request.cancel()
        if not failing:
            await reconcile(db, handle, cost)
            return
        if failing.pop(0):
            await reconcile(db, handle, cost)
        raise OperationalError("COMMIT", {}, Exception("connection lost"))

    with (
        patch.object(code_execution, "resolve_passthrough_user_id", request.remembering(resolve_passthrough_user_id)),
        patch.object(code_execution, "reconcile_reservation", flaky),
        ending_badly(),
    ):
        client.post(_ENDPOINT, json={"code": "print(1)"}, headers=headers)

    spend, reserved, statuses = _held(db_session_factory, user_id)
    charged = len(lands) == 1 or any(lands)
    assert (spend, reserved) == (Decimal("0.005") if charged else Decimal(0), Decimal(0))
    # A user with no budget holds nothing, so only the charge itself writes a ledger row.
    assert statuses == (["settled"] if charged else ["released"] if budgeted else [])


def test_a_charge_tried_again_is_keyed_so_the_payer_takes_it_once(
    client: TestClient, port: _FakePort, master_key_header: dict[str, str], api_key_header: dict[str, str]
) -> None:
    _price(client, master_key_header, 5000.0)
    reconcile = reconcile_reservation
    calls = 0

    async def lost_once(db: AsyncSession, handle: ReservationHandle, cost: Decimal) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OperationalError("COMMIT", {}, Exception("connection lost"))
        await reconcile(db, handle, cost)

    with (
        patch.object(NullBillingAdapter, "charge", AsyncMock()) as charge,
        patch.object(code_execution, "reconcile_reservation", lost_once),
    ):
        resp = client.post(_ENDPOINT, json={"code": "print(1)"}, headers=api_key_header)

    assert resp.status_code == 200, resp.text
    keys = [call.kwargs["idempotency_key"] for call in charge.await_args_list]
    assert len(keys) == 2
    assert keys[0] is not None
    assert keys[0] == keys[1]


def _refusals(db_session_factory: Any) -> list[tuple[str, int | None, str | None, str | None]]:
    with db_session_factory() as db:
        rows = db.scalars(select(UsageLog).where(UsageLog.endpoint == _USAGE_LABEL))
        return [(row.status, row.status_code, row.error_code, row.user_id) for row in rows]


def test_a_run_refused_over_budget_is_recorded(
    client: TestClient, port: _FakePort, master_key_header: dict[str, str], db_session_factory: Any
) -> None:
    _price(client, master_key_header, 5000.0)
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 0.001}, headers=master_key_header).json()
    user = {"user_id": "broke", "budget_id": budget["budget_id"]}
    assert client.post(f"{API_ROOT}/users", json=user, headers=master_key_header).status_code == 200

    resp = client.post(_ENDPOINT, json={"code": "print(1)", "user": "broke"}, headers=master_key_header)

    assert resp.status_code == 403, resp.text
    assert _refusals(db_session_factory) == [("error", 403, BUDGET_EXCEEDED, "broke")]
    assert port.executed == []


def test_a_run_naming_another_keys_user_is_recorded_against_the_key(
    client: TestClient,
    port: _FakePort,
    api_key_header: dict[str, str],
    api_key_obj: dict[str, Any],
    db_session_factory: Any,
) -> None:
    resp = client.post(_ENDPOINT, json={"code": "print(1)", "user": "someone-else"}, headers=api_key_header)

    assert resp.status_code == 403, resp.text
    code = resp.headers.get(ERROR_CODE_HEADER)
    assert _refusals(db_session_factory) == [("error", 403, code, api_key_obj["user_id"])]
    assert port.executed == []
