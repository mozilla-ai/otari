"""`otari limit`: show, lower and set apply at once, raising goes through the browser, and exit codes say which."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner

from otari_agent import limit as otari_limit
from otari_agent.limit import limit
from otari_agent.setup import KeyStore, SetupError

URL = "https://api.otari.example"
OLD_KEY = "otk_v1_us_old-secret-value"
NEW_KEY = "otk_v1_us_new-secret-value"
REAL_CLIENT = httpx.Client


class Gateway:
    """The routes `otari limit` reads and writes, answered from one key's cap."""

    def __init__(
        self, cap: float | None, spent: float = 0.0, *, refuses_the_route: bool = False, reads_cap: bool = True
    ) -> None:
        self.cap = cap
        self.spent = spent
        self.refuses_the_route = refuses_the_route
        # False is a key without the usage:read scope: it works, but the budget route answers 403.
        self.reads_cap = reads_cap
        self.seen: list[tuple[str, str]] = []
        self.revoked: list[str] = []
        self.valid = {OLD_KEY}

    def _budget(self) -> dict[str, Any]:
        if self.cap is None:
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
            if not self.reads_cap:
                return httpx.Response(403, json={"detail": "This key lacks the usage:read scope"})
            return httpx.Response(200, json=self._budget())
        if path.endswith("/key/budget/limit"):
            if self.refuses_the_route:
                return httpx.Response(403, json={"detail": "missing scope"})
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

    monkeypatch.setattr(otari_limit, "_approve", approve)
    monkeypatch.setattr(otari_limit, "_require_cli_app", lambda *_: None)
    # The new key reads its own cap, so the gateway answers for it once it is stored.
    result = _run("25", "--no-browser")

    notice = "Raising the limit creates a new key with the new limit and revokes this one. Approve it in the browser."
    assert result.exit_code == 0, result.output
    assert result.output.index(notice) < result.output.index("Approved in the browser.")
    assert asked["limit"] == "25"
    assert asked["open_browser"] is False
    assert store.load() == NEW_KEY
    assert gateway.revoked == [OLD_KEY]
    assert "Limit is now $25.00." in result.output
    assert OLD_KEY not in result.output
    assert NEW_KEY not in result.output
    assert ("PUT", "/api/v1/key/budget/limit") not in gateway.seen


def test_raising_in_json_mode_keeps_stdout_to_one_object(
    home: Path, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stored()
    gateway = serve(Gateway(cap=10))

    def approve(client: httpx.Client, url: str, **options: Any) -> tuple[str, list[str], str]:
        gateway.cap = 20.0
        gateway.valid.add(NEW_KEY)
        return NEW_KEY, [], ""

    monkeypatch.setattr(otari_limit, "_approve", approve)
    monkeypatch.setattr(otari_limit, "_require_cli_app", lambda *_: None)

    result = CliRunner().invoke(limit, ["--url", URL, "20", "--json"])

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

    monkeypatch.setattr(otari_limit, "_approve", decline)
    monkeypatch.setattr(otari_limit, "_require_cli_app", lambda *_: None)

    result = _run("20", "--json")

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

    monkeypatch.setattr(otari_limit, "_approve", timeout)
    monkeypatch.setattr(otari_limit, "_require_cli_app", lambda *_: None)

    result = _run("20")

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

    monkeypatch.setattr(otari_limit, "_approve", refuse)
    monkeypatch.setattr(otari_limit, "_require_cli_app", lambda *_: None)

    result = _run("20", "--json")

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

    monkeypatch.setattr(otari_limit, "_approve", approve)
    monkeypatch.setattr(otari_limit, "_require_cli_app", lambda *_: None)

    result = _run("3")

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
