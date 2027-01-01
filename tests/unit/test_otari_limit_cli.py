"""`otari limit`: show, lower and set apply at once, raising goes through the browser, and exit codes say which."""

import contextlib
import io
import json
import os
import signal
import sys
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner

from otari_agent import _approval as otari_approval
from otari_agent import limit as otari_limit
from otari_agent import setup as otari_setup
from otari_agent.limit import limit
from otari_agent.setup import KeyStore, SetupError

URL = "https://api.otari.example"
OLD_KEY = "otk_v1_us_old-secret-value"
NEW_KEY = "otk_v1_us_new-secret-value"
REAL_CLIENT = httpx.Client
GATEWAY_SHARED_MESSAGE = (
    "This key's spending limit is a budget it shares with other keys or members, so only an admin can change it "
    "in the dashboard. Nothing was changed."
)


class Gateway:
    """The routes `otari limit` reads and writes, answered from one key's cap."""

    def __init__(
        self,
        cap: float | None,
        spent: float = 0.0,
        *,
        refuses_the_route: bool = False,
        reads_cap: bool = True,
        broken_put: bool = False,
        shared: bool = False,
        enforces: bool = True,
        budget_status: int | None = None,
    ) -> None:
        self.cap = cap
        # False is a deployment whose budget strategy is disabled: it accepts a limit and lists none.
        self.enforces = enforces
        self.budget_status = budget_status
        self.spent = spent
        self.refuses_the_route = refuses_the_route
        self.broken_put = broken_put
        self.shared = shared
        # False is a key without the usage:read scope: it works, but the budget route answers 403.
        self.reads_cap = reads_cap
        self.seen: list[tuple[str, str]] = []
        self.revoked: list[str] = []
        self.valid = {OLD_KEY}

    def _budget(self) -> dict[str, Any]:
        if self.cap is None or not self.enforces:
            return {"budgets_enforced": True, "remaining_usd": None, "limits": []}
        left = round(self.cap - self.spent, 6)
        limit = {"scope": "api_token", "limit_usd": self.cap, "used_usd": self.spent, "remaining_usd": left}
        return {"budgets_enforced": True, "remaining_usd": left, "limits": [limit]}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.seen.append((request.method, path))
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        if path.endswith("/key/budget") and request.method == "GET":
            if token not in self.valid:
                return httpx.Response(401, json={"detail": "Invalid API key"})
            if self.budget_status is not None:
                return httpx.Response(self.budget_status, json={"detail": "try later"})
            if not self.reads_cap:
                return httpx.Response(403, json={"detail": "This key lacks the usage:read scope"})
            return httpx.Response(200, json=self._budget())
        if path.endswith("/key/budget/limit"):
            if self.broken_put:
                return httpx.Response(500, json={"detail": "the ledger is unavailable"})
            if self.refuses_the_route:
                return httpx.Response(403, json={"detail": "missing scope"})
            if self.shared:
                return httpx.Response(409, json={"detail": GATEWAY_SHARED_MESSAGE, "code": "key_limit_shared"})
            wanted = json.loads(request.content)["limit_usd"]
            if self.cap is not None and wanted > self.cap:
                return httpx.Response(403, json={"detail": "needs approval", "code": "key_limit_needs_approval"})
            self.cap = wanted
            return httpx.Response(200, json=self._budget())
        if path.endswith("/oauth/apps/revoke"):
            self.revoked.append(request.content.decode().removeprefix("token="))
            self.valid.discard(self.revoked[-1])
            return httpx.Response(200)
        return httpx.Response(404)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OTARI_SETUP_HOME", str(tmp_path))
    monkeypatch.setenv("OTARI_SETUP_NO_KEYCHAIN", "1")
    monkeypatch.delenv("OTARI_URL", raising=False)
    return tmp_path


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Callable[[Gateway], Gateway]:
    def install(gateway: Gateway) -> Gateway:
        monkeypatch.setattr(
            httpx, "Client", lambda **options: REAL_CLIENT(transport=httpx.MockTransport(gateway), **options)
        )
        return gateway

    return install


def _run(*arguments: str) -> Any:
    return CliRunner().invoke(limit, ["--url", URL, *arguments])


def _stored(key: str = OLD_KEY) -> KeyStore:
    store = KeyStore(URL)
    store.save(key)
    return store


def test_no_amount_shows_the_limit_and_what_is_left(home: Path, serve: Callable[[Gateway], Gateway]) -> None:
    _stored()
    serve(Gateway(cap=10, spent=2.5))

    result = _run()

    assert result.exit_code == 0, result.output
    assert result.output.strip() == "$7.50 of $10.00 left on this key"
    assert OLD_KEY not in result.output


def test_json_show_is_one_object_without_the_key(home: Path, serve: Callable[[Gateway], Gateway]) -> None:
    _stored()
    serve(Gateway(cap=10, spent=2.5))

    result = _run("--json")

    assert json.loads(result.output) == {
        "ok": True,
        "status": "ok",
        "action": "show",
        "limit_usd": 10.0,
        "remaining_usd": 7.5,
        "previous_limit_usd": None,
    }
    assert OLD_KEY not in result.output


def test_a_key_with_no_limit_says_so(home: Path, serve: Callable[[Gateway], Gateway]) -> None:
    _stored()
    serve(Gateway(cap=None))

    assert _run().output.strip() == "No spending limit on this key."


def test_lowering_applies_at_once_and_prints_what_is_left(home: Path, serve: Callable[[Gateway], Gateway]) -> None:
    _stored()
    gateway = serve(Gateway(cap=10, spent=1))

    result = _run("4")

    assert result.exit_code == 0, result.output
    assert result.output.strip() == "Limit lowered to $4.00. $3.00 of $4.00 left on this key."
    assert gateway.cap == 4
    assert gateway.revoked == []
    assert KeyStore(URL).load() == OLD_KEY


def test_setting_a_first_limit_applies_at_once(home: Path, serve: Callable[[Gateway], Gateway]) -> None:
    _stored()
    gateway = serve(Gateway(cap=None))

    result = _run("$5", "--json")

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["action"] == "set"
    assert gateway.cap == 5


def test_raising_runs_the_browser_approval_and_replaces_the_key(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _stored()
    gateway = serve(Gateway(cap=10, spent=1))
    asked: dict[str, Any] = {}

    def approve(client: httpx.Client, url: str, **options: Any) -> tuple[str, list[str], str]:
        asked.update(options)
        options["say"]("  Approved in the browser.")
        gateway.cap = float(options["limit"])
        gateway.valid.add(NEW_KEY)
        return NEW_KEY, ["inference:run", "usage:read"], f"{URL}/keys"

    monkeypatch.setattr(otari_limit, "approve_key", approve)
    monkeypatch.setattr(otari_limit, "require_cli_app", lambda *_: None)
    # The new key reads its own cap, so the gateway answers for it once it is stored.
    result = _run("25", "--no-browser", "--wait")

    notice = "Raising the limit creates a new key with the new limit and revokes this one. Approve it in the browser."
    assert result.exit_code == 0, result.output
    assert result.output.index(notice) < result.output.index("Approved in the browser.")
    assert asked["limit"] == "25"
    assert asked["open_browser"] is False
    assert store.load() == NEW_KEY
    assert "while online to save its model list for the new key" in result.output
    assert gateway.revoked == [OLD_KEY]
    assert "Limit is now $25.00." in result.output
    assert "The new key starts with the full $25.00" in result.output
    assert OLD_KEY not in result.output
    assert NEW_KEY not in result.output
    assert ("PUT", "/api/v1/key/budget/limit") not in gateway.seen


def test_a_raise_that_worked_is_not_failed_by_an_unreadable_balance(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _stored()
    gateway = serve(Gateway(cap=10, spent=1))

    def approve(client: httpx.Client, url: str, **options: Any) -> tuple[str, list[str], str]:
        gateway.cap = float(options["limit"])
        gateway.valid.add(NEW_KEY)
        gateway.budget_status = 503  # the new key's first read of its balance fails
        return NEW_KEY, ["inference:run", "usage:read"], f"{URL}/keys"

    monkeypatch.setattr(otari_limit, "approve_key", approve)
    monkeypatch.setattr(otari_limit, "require_cli_app", lambda *_: None)
    result = _run("25", "--no-browser", "--wait", "--json")

    assert result.exit_code == 0, result.output
    assert store.load() == NEW_KEY
    assert gateway.revoked == [OLD_KEY]
    outcome = json.loads(result.stdout)
    assert outcome["action"] == "raised"
    assert outcome["limit_usd"] == 25.0
    assert outcome["remaining_usd"] is None
    assert outcome["balance_known"] is False


def test_raising_in_json_mode_keeps_stdout_to_one_object(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stored()
    gateway = serve(Gateway(cap=10))

    def approve(client: httpx.Client, url: str, **options: Any) -> tuple[str, list[str], str]:
        gateway.cap = 20.0
        gateway.valid.add(NEW_KEY)
        return NEW_KEY, [], ""

    monkeypatch.setattr(otari_limit, "approve_key", approve)
    monkeypatch.setattr(otari_limit, "require_cli_app", lambda *_: None)

    result = CliRunner().invoke(limit, ["--url", URL, "20", "--json", "--wait"])

    body = json.loads(result.stdout)
    assert (body["action"], body["limit_usd"], body["previous_limit_usd"], body["old_key_revoked"]) == (
        "raised",
        20.0,
        10.0,
        True,
    )
    assert NEW_KEY not in result.stdout + result.stderr


def test_a_declined_approval_keeps_the_old_key_and_exits_3(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _stored()
    gateway = serve(Gateway(cap=10))

    def decline(*_: Any, **__: Any) -> None:
        raise SetupError("Approval denied in the browser. Nothing was created.", reason="denied")

    monkeypatch.setattr(otari_limit, "approve_key", decline)
    monkeypatch.setattr(otari_limit, "require_cli_app", lambda *_: None)

    result = _run("20", "--json", "--wait")

    assert result.exit_code == 3
    body = json.loads(result.stdout)
    assert (body["ok"], body["reason"], body["next"]) == (False, "denied", "otari limit 20")
    assert "Approval denied in the browser." in body["message"]
    assert body["message"].endswith("otari limit 20")
    assert store.load() == OLD_KEY
    assert gateway.revoked == []
    assert gateway.cap == 10


def test_a_timed_out_approval_exits_4(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stored()
    gateway = serve(Gateway(cap=10))

    def timeout(*_: Any, **__: Any) -> None:
        raise SetupError("Approval timed out after 5m 00s. Nothing was created.", reason="timeout")

    monkeypatch.setattr(otari_limit, "approve_key", timeout)
    monkeypatch.setattr(otari_limit, "require_cli_app", lambda *_: None)

    result = _run("20", "--wait")

    assert result.exit_code == 4
    assert "Approval timed out." in result.output
    assert result.output.rstrip().endswith("otari limit 20")
    assert gateway.cap == 10


def test_a_refused_approval_exits_8(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stored()
    gateway = serve(Gateway(cap=10))

    def refuse(*_: Any, **__: Any) -> None:
        raise SetupError("The approval did not come from this setup run. Nothing was stored.", reason="refused")

    monkeypatch.setattr(otari_limit, "approve_key", refuse)
    monkeypatch.setattr(otari_limit, "require_cli_app", lambda *_: None)

    result = _run("20", "--json", "--wait")

    assert result.exit_code == 8
    assert json.loads(result.stdout)["reason"] == "refused"
    assert gateway.cap == 10


def test_a_key_that_cannot_lower_itself_falls_back_to_the_browser(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stored()
    gateway = serve(Gateway(cap=10, refuses_the_route=True))
    asked: list[str] = []

    def approve(client: httpx.Client, url: str, **options: Any) -> tuple[str, list[str], str]:
        asked.append(options["limit"])
        gateway.valid.add(NEW_KEY)
        gateway.cap = 3.0
        return NEW_KEY, [], ""

    monkeypatch.setattr(otari_limit, "approve_key", approve)
    monkeypatch.setattr(otari_limit, "require_cli_app", lambda *_: None)

    result = _run("3", "--wait")

    assert result.exit_code == 0, result.output
    assert asked == ["3"]


def test_a_machine_that_was_never_set_up_exits_1(home: Path, serve: Callable[[Gateway], Gateway]) -> None:
    serve(Gateway(cap=10))

    result = _run("5")

    assert result.exit_code == 1
    assert "otari setup" in result.output


def test_a_stored_key_the_gateway_rejects_exits_1(home: Path, serve: Callable[[Gateway], Gateway]) -> None:
    _stored("otk_v1_us_revoked")
    serve(Gateway(cap=10))

    result = _run("--json")

    assert result.exit_code == 1
    body = json.loads(result.output)
    assert (body["ok"], body["reason"], body["next"]) == (False, "not_set_up", "otari setup")
    assert body["message"].endswith("otari setup")


def test_without_an_address_it_says_to_set_up(home: Path) -> None:
    result = CliRunner().invoke(limit, [])

    assert result.exit_code == 1
    assert "otari setup" in result.output


@pytest.mark.parametrize("amount", ["0", "-3", "abc", "nan"])
def test_an_amount_that_is_not_a_positive_figure_is_a_usage_error(home: Path, amount: str) -> None:
    result = _run(amount)

    assert result.exit_code == 2


def test_a_key_that_may_not_read_its_limit_still_works(home: Path, serve: Callable[[Gateway], Gateway]) -> None:
    serve(Gateway(cap=5, reads_cap=False))
    _stored()

    result = _run("--json")

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["limit_known"] is False


def test_a_key_that_may_not_read_its_limit_can_still_lower_it(home: Path, serve: Callable[[Gateway], Gateway]) -> None:
    gateway = serve(Gateway(cap=5, reads_cap=False))
    _stored()

    result = _run("3")

    assert result.exit_code == 0, result.output
    assert gateway.cap == 3


def test_an_unreachable_gateway_exits_5_with_the_next_command(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stored()

    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route to host", request=request)

    monkeypatch.setattr(
        httpx, "Client", lambda **options: REAL_CLIENT(transport=httpx.MockTransport(unreachable), **options)
    )

    result = _run("5", "--json")

    body = json.loads(result.stdout)
    assert result.exit_code == 5
    assert (body["ok"], body["reason"], body["next"]) == (False, "unreachable", "otari status")
    assert "Could not reach Otari" in body["message"]
    assert body["message"].endswith("otari status")


WAITER_PID = 424242


class Waiter:
    """Stands in for the background `otari limit --wait` a detached raise starts."""

    def __init__(self) -> None:
        self.argvs: list[list[str]] = []
        self.pid = WAITER_PID

    def __call__(self, argv: list[str], **options: Any) -> Any:
        self.argvs.append(list(argv))
        # A real child takes the liveness lock before it records anything.
        _hold_waiter_lock()
        otari_setup._record_pending("limit", URL, argv[4])(f"{URL}/approve/abc", "2999-01-01T00:00:00+00:00")
        return self

    def poll(self) -> int | None:
        return None


class DeadWaiter(Waiter):
    """A child that dies before writing the link, recording why."""

    def __call__(self, argv: list[str], **options: Any) -> Any:
        self.argvs.append(list(argv))
        # What a real `limit --wait` records when Otari is down: the next step is checking the connection.
        otari_setup._finish_waiter(
            ok=False, reason="unreachable", message="Could not reach Otari.", next="otari status", op="limit"
        )
        return self

    def poll(self) -> int | None:
        return 1


def _spawn_with(monkeypatch: pytest.MonkeyPatch, waiter: Waiter) -> None:
    """Make the detached raise use this stand-in child instead of a real process."""
    monkeypatch.setattr(otari_approval, "spawn_waiter", lambda argv, log: waiter(argv))


HELD_LOCKS: list[int] = []


def _hold_waiter_lock() -> int:
    """Hold the liveness lock a live waiter holds, for this test process."""
    descriptor = otari_setup._waiter_lock()  # noqa: SLF001
    HELD_LOCKS.append(descriptor)
    return descriptor


def _release_waiter_locks() -> None:
    while HELD_LOCKS:
        with contextlib.suppress(OSError):
            os.close(HELD_LOCKS.pop())


@pytest.fixture(autouse=True)
def _forget_waiter_locks() -> Iterator[None]:
    """Each test starts with no lock this process thinks it holds."""
    otari_approval._WAITER_LOCKS.clear()  # noqa: SLF001
    yield
    _release_waiter_locks()
    otari_approval._WAITER_LOCKS.clear()  # noqa: SLF001


@pytest.fixture
def waiters(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    """Record every signal sent to a waiter, and free its lock when it is signalled."""
    signals: list[int] = []

    def kill(pid: int, number: int) -> None:
        signals.append(number)
        _release_waiter_locks()

    monkeypatch.setattr(os, "kill", kill)
    yield signals
    _release_waiter_locks()


def _no_approval(*_: Any, **__: Any) -> None:
    raise AssertionError("a detached raise must not approve in this process")


def test_a_raise_with_stdout_not_a_terminal_hands_it_to_a_background_limit_wait(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    _stored()
    serve(Gateway(cap=10))
    waiter = Waiter()
    _spawn_with(monkeypatch, waiter)
    monkeypatch.setattr(otari_limit, "approve_key", _no_approval)

    result = _run("25")

    assert result.exit_code == 0, result.output
    assert waiter.argvs == [[sys.executable, "-m", "otari_agent.cli", "limit", "25", "--wait", "--url", URL]]
    assert "Raising the limit creates a new key with the new limit and revokes this one." in result.output
    assert f"{URL}/approve/abc" in result.output
    assert "Approve this in the browser. The new limit applies once you approve;" in result.output
    assert KeyStore(URL).load() == OLD_KEY


def test_a_detached_raise_in_json_mode_prints_one_pending_object(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    _stored()
    serve(Gateway(cap=10))
    _spawn_with(monkeypatch, Waiter())

    result = _run("25", "--json")

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "ok": True,
        "status": "pending",
        "approval_url": f"{URL}/approve/abc",
        "expires_at": "2999-01-01T00:00:00+00:00",
        "next": "otari status",
    }


def test_the_background_raise_keeps_no_browser_and_json(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    _stored()
    serve(Gateway(cap=10))
    waiter = Waiter()
    _spawn_with(monkeypatch, waiter)

    result = _run("25", "--no-browser", "--json")

    assert result.exit_code == 0, result.output
    assert waiter.argvs[0][-2:] == ["--no-browser", "--json"]


def test_a_second_raise_while_an_approval_is_pending_prints_the_same_link(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    _stored()
    serve(Gateway(cap=10))
    _hold_waiter_lock()
    otari_setup._record_pending("limit", URL, "25")(f"{URL}/approve/pending", "2999-01-01T00:00:00+00:00")
    started: list[list[str]] = []
    monkeypatch.setattr(otari_approval, "spawn_waiter", lambda argv, log: started.append(list(argv)))

    result = _run("25")

    assert result.exit_code == 0, result.output
    assert started == []
    assert f"{URL}/approve/pending" in result.output


def test_lowering_never_hands_off(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stored()
    gateway = serve(Gateway(cap=10))
    monkeypatch.setattr(otari_approval, "spawn_waiter", _no_approval)

    result = _run("4")

    assert result.exit_code == 0, result.output
    assert gateway.cap == 4


def test_the_wait_child_records_a_raise_it_completed(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stored()
    gateway = serve(Gateway(cap=10))

    def approve(client: httpx.Client, url: str, **options: Any) -> tuple[str, list[str], str]:
        options["record_link"](f"{URL}/approve/abc", "2999-01-01T00:00:00+00:00")
        gateway.cap = 25.0
        gateway.valid.add(NEW_KEY)
        return NEW_KEY, ["inference:run"], ""

    monkeypatch.setattr(otari_limit, "approve_key", approve)
    monkeypatch.setattr(otari_limit, "require_cli_app", lambda *_: None)

    result = _run("25", "--wait")

    assert result.exit_code == 0, result.output
    last = json.loads(otari_setup.result_path().read_text())
    assert (last["ok"], last["reason"]) == (True, None)
    assert last["message"].startswith("Limit is now $25.00.")
    assert not otari_setup._pending_path().exists()


def test_the_wait_child_records_a_refusal(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stored()
    serve(Gateway(cap=10))

    def refuse(*_: Any, **__: Any) -> None:
        raise SetupError("The approval did not come from this setup run. Nothing was stored.", reason="refused")

    monkeypatch.setattr(otari_limit, "approve_key", refuse)
    monkeypatch.setattr(otari_limit, "require_cli_app", lambda *_: None)

    result = _run("25", "--wait")

    assert result.exit_code == 8
    last = json.loads(otari_setup.result_path().read_text())
    assert (last["ok"], last["reason"]) == (False, "refused")


def test_a_background_raise_that_does_not_start_says_so(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    _stored()
    serve(Gateway(cap=10))
    _spawn_with(monkeypatch, DeadWaiter())

    result = _run("25", "--json")

    assert result.exit_code == 5
    body = json.loads(result.stdout)
    assert body["reason"] == "unreachable"
    assert "Could not reach Otari." in body["message"]
    assert body["message"].endswith("Run: otari status")


def test_the_pending_note_says_how_long_the_link_works(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    _stored()
    serve(Gateway(cap=10))
    _spawn_with(monkeypatch, Waiter())
    monkeypatch.setattr(otari_limit, "APPROVAL_TIMEOUT_SEC", 900)

    result = _run("25")

    assert result.exit_code == 0, result.output
    assert "(the link works for 15 minutes)." in result.output


def test_the_background_raise_keeps_an_expiration_the_caller_named(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    _stored()
    serve(Gateway(cap=10))
    waiter = Waiter()
    _spawn_with(monkeypatch, waiter)

    result = _run("25", "--expiration", "1-year")

    assert result.exit_code == 0, result.output
    assert waiter.argvs[0][-2:] == ["--expiration", "1-year"]


# --------------------------------------------------------------------------- failures, pending and the next step


def test_a_shared_limit_is_refused_and_never_sent_to_the_browser(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stored()
    gateway = serve(Gateway(cap=10, shared=True))
    monkeypatch.setattr(
        otari_limit, "approve_key", lambda *_a, **_k: pytest.fail("a shared limit must not ask for a new key")
    )

    result = _run("4")

    assert result.exit_code == 8
    assert GATEWAY_SHARED_MESSAGE in result.output
    assert "browser" not in result.output
    assert gateway.cap == 10
    assert gateway.revoked == []
    assert KeyStore(URL).load() == OLD_KEY


def test_a_shared_limit_in_json_mode_prints_one_failure_object(home: Path, serve: Callable[[Gateway], Gateway]) -> None:
    _stored()
    serve(Gateway(cap=10, shared=True))

    result = _run("4", "--json")

    assert result.exit_code == 8
    body = json.loads(result.stdout)
    assert body["ok"] is False
    assert (body["reason"], body["next"]) == ("limit_shared", "otari status")
    assert body["message"].startswith(GATEWAY_SHARED_MESSAGE)


def test_a_shared_limit_without_a_gateway_message_uses_the_default_text(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stored()
    gateway = serve(Gateway(cap=10, shared=True))
    monkeypatch.setattr(otari_limit, "_error_detail", lambda _response: None)

    result = _run("4", "--json")

    assert result.exit_code == 8
    assert json.loads(result.stdout)["message"].startswith(otari_limit.SHARED_MESSAGE)
    assert gateway.cap == 10


def test_a_limit_change_that_the_gateway_fails_in_json_mode_prints_one_object(
    home: Path, serve: Callable[[Gateway], Gateway]
) -> None:
    _stored()
    serve(Gateway(cap=10, broken_put=True))

    result = _run("4", "--json")

    assert result.exit_code == 1
    body = json.loads(result.stdout)
    assert (body["ok"], body["reason"], body["next"]) == (False, "failed", "otari limit 4")
    assert "HTTP 500" in body["message"]


def test_a_keychain_that_will_not_store_the_new_key_in_json_mode_prints_one_object(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stored()
    gateway = serve(Gateway(cap=10))
    gateway.valid.add(NEW_KEY)

    def approve(client: httpx.Client, url: str, **options: Any) -> tuple[str, list[str], str]:
        gateway.cap = 20.0
        return NEW_KEY, [], ""

    monkeypatch.setattr(otari_limit, "approve_key", approve)
    monkeypatch.setattr(otari_limit, "require_cli_app", lambda *_: None)

    def refuse(self: KeyStore, key: str) -> None:
        raise SetupError("Could not store the key in your Keychain. Set OTARI_SETUP_NO_KEYCHAIN=1 to use a file.")

    monkeypatch.setattr(KeyStore, "save", refuse)

    result = _run("20", "--json", "--wait")

    assert result.exit_code == 1
    body = json.loads(result.stdout)
    assert (body["ok"], body["reason"], body["next"]) == (False, "failed", "otari limit 20")
    assert "Could not store the key" in body["message"]


def test_a_foreground_raise_records_no_pending_approval(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stored()
    gateway = serve(Gateway(cap=10))
    seen: dict[str, Any] = {}

    def approve(client: httpx.Client, url: str, **options: Any) -> tuple[str, list[str], str]:
        seen.update(options)
        gateway.cap = 25.0
        gateway.valid.add(NEW_KEY)
        return NEW_KEY, [], ""

    monkeypatch.setattr(otari_limit, "approve_key", approve)
    monkeypatch.setattr(otari_limit, "require_cli_app", lambda *_: None)

    class _Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(sys, "stdout", _Terminal())

    command = otari_limit.limit.callback
    assert command is not None
    command(usd="25", url=URL, no_browser=True, expiration="30-days", wait=False, no_wait=False, as_json=False)

    assert seen["record_link"] is None
    assert not otari_setup._pending_path().exists()


def test_a_failed_background_raise_records_the_command_that_tries_again(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stored()
    serve(Gateway(cap=10))

    def decline(*_: Any, **__: Any) -> None:
        raise SetupError("Approval denied in the browser. Nothing was created.", reason="denied")

    monkeypatch.setattr(otari_limit, "approve_key", decline)
    monkeypatch.setattr(otari_limit, "require_cli_app", lambda *_: None)

    result = _run("25", "--wait")

    assert result.exit_code == 3
    last = json.loads(otari_setup.result_path().read_text())
    assert (last["ok"], last["reason"], last["next"]) == (False, "denied", "otari limit 25")


def test_a_pending_raise_for_another_amount_is_replaced(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    _stored()
    serve(Gateway(cap=10))
    _hold_waiter_lock()
    old = otari_approval.waiter_record("limit", URL, "25", WAITER_PID)
    old["url"] = f"{URL}/approve/pending"
    otari_setup._write_private(otari_setup._pending_path(), json.dumps(old))
    waiter = Waiter()
    _spawn_with(monkeypatch, waiter)

    result = _run("30")

    assert result.exit_code == 0, result.output
    assert waiters == [signal.SIGTERM]
    assert len(waiter.argvs) == 1
    assert waiter.argvs[0][4] == "30"


# --------------------------------------------------------------------------- review fixes


def test_a_key_that_cannot_lower_itself_hands_the_approval_to_the_background(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    _stored()
    serve(Gateway(cap=10, refuses_the_route=True))
    waiter = Waiter()
    _spawn_with(monkeypatch, waiter)
    monkeypatch.setattr(otari_limit, "approve_key", _no_approval)

    result = _run("3")

    assert result.exit_code == 0, result.output
    assert waiter.argvs == [[sys.executable, "-m", "otari_agent.cli", "limit", "3", "--wait", "--url", URL]]
    assert f"{URL}/approve/abc" in result.output


def test_a_waiting_limit_that_finds_another_waiter_alive_says_so(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stored()
    serve(Gateway(cap=10))
    monkeypatch.setattr(otari_limit, "waiter_lock", _always_busy)

    result = _run("25", "--json", "--wait")

    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    body = json.loads(result.stdout)
    assert (body["ok"], body["reason"], body["next"]) == (False, "failed", "otari status")
    assert "Another otari approval is already waiting" in body["message"]
    assert not otari_setup.result_path().exists()


def _always_busy() -> int:
    raise BlockingIOError


def test_a_failed_background_raise_names_its_next_command_once(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stored()
    serve(Gateway(cap=10))

    class Unreachable(DeadWaiter):
        def __call__(self, argv: list[str], **options: Any) -> Any:
            self.argvs.append(list(argv))
            otari_setup._finish_waiter(
                ok=False,
                reason="unreachable",
                message=f"Could not reach Otari at {URL}. Run: otari status",
                next="otari status",
                op="limit",
            )
            return self

    _spawn_with(monkeypatch, Unreachable())

    result = _run("50", "--json")

    body = json.loads(result.stdout)
    assert body["message"].count("Run:") == 1
    assert body["next"] == "otari status"


def test_a_foreground_wait_records_nothing_for_status(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stored()
    serve(Gateway(cap=10))

    class _Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(sys, "stdout", _Terminal())

    command = otari_limit.limit.callback
    assert command is not None
    command(usd=None, url=URL, no_browser=True, expiration="30-days", wait=True, no_wait=False, as_json=False)

    assert not otari_setup.result_path().exists()
    assert not otari_setup._pending_path().exists()


def test_a_change_made_here_replaces_a_failed_background_result(
    home: Path, serve: Callable[[Gateway], Gateway]
) -> None:
    _stored()
    serve(Gateway(cap=10))
    otari_setup._finish_waiter(ok=False, reason="denied", message="Approval denied.", next="otari limit 50", op="limit")

    result = _run("5")

    assert result.exit_code == 0, result.output
    last = json.loads(otari_setup.result_path().read_text())
    assert (last["ok"], last["op"]) == (True, "limit")


def test_a_raise_is_refused_while_a_setup_approval_is_pending(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    _stored()
    serve(Gateway(cap=10))
    _hold_waiter_lock()
    link = f"{URL}/approve/setup"
    otari_setup._record_pending("setup", URL)(link, "2999-01-01T00:00:00+00:00")
    waiter = Waiter()
    _spawn_with(monkeypatch, waiter)

    result = _run("25", "--json")

    assert result.exit_code == 1
    body = json.loads(result.stdout)
    assert (body["ok"], body["reason"], body["next"]) == (False, "other_approval_pending", link)
    assert body["message"].endswith(f"then run this again: {link}")
    assert "otari setup" in body["message"]
    assert waiter.argvs == []
    assert waiters == []


def test_a_limit_the_gateway_saved_but_does_not_enforce_is_reported_not_replaced(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _stored()
    gateway = serve(Gateway(cap=None, enforces=False))
    monkeypatch.setattr(otari_limit, "approve_key", lambda *_, **__: pytest.fail("no approval should start"))

    result = _run("5", "--json")

    assert result.exit_code == 0, result.output
    body = json.loads(result.output)
    assert (body["action"], body["limit_usd"], body["enforced"]) == ("set", 5.0, False)
    assert gateway.cap == 5
    assert gateway.revoked == []
    assert store.load() == OLD_KEY

    text = _run("4")

    assert "but this Otari does not enforce spending limits on this key." in text.output


@pytest.mark.parametrize("status", [429, 500, 502, 503])
def test_a_gateway_outage_is_not_blamed_on_the_key(
    home: Path, serve: Callable[[Gateway], Gateway], status: int
) -> None:
    _stored()
    serve(Gateway(cap=10, budget_status=status))

    result = _run("5", "--json")

    assert result.exit_code == 5, result.output
    body = json.loads(result.output)
    assert (body["reason"], body["next"]) == ("unreachable", "otari status")
    assert f"HTTP {status}" in body["message"]
    assert "no longer works" not in body["message"]


def test_a_replacement_key_brings_its_own_expiry_and_manage_link(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stored()
    gateway = serve(Gateway(cap=10, spent=1))
    otari_setup.update_manifest(
        url=URL,
        expires_at="2099-01-01T00:00:00+00:00",
        manage_url=f"{URL}/keys/old",
        opencode_snapshot="old",
        picker_snapshots={"codex": "old"},
        environment_picker={"ids": ["old"]},
    )

    def approve(client: httpx.Client, url: str, **options: Any) -> tuple[str, list[str], str]:
        gateway.cap = float(options["limit"])
        gateway.valid.add(NEW_KEY)
        options["issued"]["expires_in"] = 7 * 24 * 3600
        return NEW_KEY, ["inference:run", "usage:read"], f"{URL}/keys/new"

    monkeypatch.setattr(otari_limit, "approve_key", approve)
    monkeypatch.setattr(otari_limit, "require_cli_app", lambda *_: None)

    result = _run("25", "--no-browser", "--wait")

    assert result.exit_code == 0, result.output
    manifest = otari_setup._read_manifest()  # noqa: SLF001
    assert manifest["manage_url"] == f"{URL}/keys/new"
    assert not ({"opencode_snapshot", "picker_snapshots", "environment_picker"} & manifest.keys())
    left = datetime.fromisoformat(manifest["expires_at"]) - datetime.now(UTC)
    assert timedelta(days=6) < left <= timedelta(days=7)
