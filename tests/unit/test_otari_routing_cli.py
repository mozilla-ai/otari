import json
import shutil
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import click
import httpx
import pytest
from click.testing import CliRunner

from otari_agent import routing as otari_routing
from otari_agent import setup as otari_setup
from otari_agent.claude_code_paths import claude_user_settings_path
from otari_agent.routing import TIERS, pick_candidates, routing
from otari_agent.setup import KeyStore, logout, status

URL = "https://api.otari.example"
KEY = "otk_v1_us_routing-secret-value"
NEW_KEY = "otk_v1_us_routing-new-secret"
REAL_CLIENT = httpx.Client
MODELS = [("alibaba/qwen3.8-27b", 0.4), ("deepseek/deepseek-v4-pro", 3.0), ("openai/gpt-oss-120b", 1.0)]


class Gateway:
    def __init__(
        self,
        *,
        router: bool = True,
        scoped: bool = True,
        revokes: bool = True,
        limits: list[dict[str, Any]] | None = None,
    ) -> None:
        self.limits = limits or []
        self.drops: set[str] = set()
        self.statuses: dict[str, int] = {}
        self.router = router
        self.scoped = scoped
        self.revokes = revokes
        self.asked: list[dict[str, Any]] = []
        self.revoked: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        if any(path.endswith(suffix) for suffix in self.drops):
            raise httpx.ConnectError("connection dropped")
        for suffix, code in self.statuses.items():
            if path.endswith(suffix):
                return httpx.Response(code, json={"detail": "try later"})
        if path.endswith("/routing/recommend"):
            if not self.scoped and token == KEY:
                return httpx.Response(403, json={"detail": "This key lacks the agents:write scope"})
            body = json.loads(request.content)
            if not body:
                return httpx.Response(422, json={"detail": []})
            if not self.router:
                return httpx.Response(400, json={"detail": "No subagent router is switched on"})
            self.asked.append(body)
            pick = next(iter(body["candidates"])) if body.get("candidates") else "haiku"
            return httpx.Response(200, json={"model": pick, "reason": f"{pick} with 82%", "decision_id": "d1"})
        if path.endswith("/models"):
            data = [{"id": name, "pricing": {"input_price_per_million": price}} for name, price in MODELS]
            return httpx.Response(200, json={"data": data})
        if path.endswith("/key/budget"):
            return httpx.Response(200, json={"limits": self.limits})
        if path.endswith("/oauth/apps/revoke"):
            self.revoked.append(request.content.decode().removeprefix("token="))
            return httpx.Response(200 if self.revokes else 503)
        return httpx.Response(404)


class Tools:
    def __init__(self, pi_dir: Path) -> None:
        self.calls: list[tuple[list[str], str | None]] = []
        self.pi_dir = pi_dir
        self.plugins: set[str] = set()
        self.marketplaces: set[str] = set()
        self.failing: set[str] = set()

    def __call__(self, argv: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append((list(argv), options.get("input")))
        if " ".join(argv[:3]) in self.failing:
            return subprocess.CompletedProcess(argv, 1, "", "Failed to save sensitive plugin options to secure storage")
        if argv[:3] == ["claude", "plugin", "list"]:
            return subprocess.CompletedProcess(argv, 0, json.dumps([{"id": name} for name in self.plugins]), "")
        if argv[:3] == ["claude", "plugin", "install"]:
            self.plugins.add(argv[3])
        if argv[:3] == ["claude", "plugin", "uninstall"]:
            self.plugins.discard(argv[3])
        if argv[:4] == ["claude", "plugin", "marketplace", "list"]:
            listed = [{"name": name} for name in sorted(self.marketplaces)]
            return subprocess.CompletedProcess(argv, 0, json.dumps(listed), "")
        if argv[:4] == ["claude", "plugin", "marketplace", "add"]:
            self.marketplaces.add(otari_routing.MARKETPLACE_NAME)
            self._write_marketplaces()
        if argv[:4] == ["claude", "plugin", "marketplace", "remove"]:
            if argv[4] not in self.marketplaces:
                return subprocess.CompletedProcess(argv, 1, json.dumps({"failureCode": "not_configured"}), "")
            self.marketplaces.discard(argv[4])
            self._write_marketplaces()
        if argv[:2] == ["pi", "--version"]:
            return subprocess.CompletedProcess(argv, 0, "1.7.0\n", "")
        if argv[:2] in (["pi", "install"], ["pi", "remove"]):
            path = self.pi_dir / "settings.json"
            settings = json.loads(path.read_text()) if path.exists() else {}
            packages = settings.setdefault("packages", [])
            if argv[1] == "install":
                packages.append(argv[2])
            else:
                packages.remove(argv[2])
            path.write_text(json.dumps(settings))
        return subprocess.CompletedProcess(argv, 0, "{}", "")

    def _write_marketplaces(self) -> None:
        path = claude_user_settings_path()
        settings = json.loads(path.read_text()) if path.exists() else {}
        known = settings.setdefault("extraKnownMarketplaces", {})
        if otari_routing.MARKETPLACE_NAME in self.marketplaces:
            known[otari_routing.MARKETPLACE_NAME] = {"source": {"source": "directory", "path": "/tmp/otari"}}
        else:
            known.pop(otari_routing.MARKETPLACE_NAME, None)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings, indent=2) + "\n")

    def argvs(self) -> list[list[str]]:
        return [argv for argv, _ in self.calls]


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OTARI_SETUP_HOME", str(tmp_path))
    monkeypatch.setenv("OTARI_SETUP_NO_KEYCHAIN", "1")
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "pi"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.delenv("OTARI_URL", raising=False)
    monkeypatch.delenv("OTARI_ROUTER_MARKETPLACE", raising=False)
    (tmp_path / "pi").mkdir()
    KeyStore(URL).save(KEY)
    otari_setup.update_manifest(url=URL, files=[])
    return tmp_path


@pytest.fixture
def tools(home: Path, monkeypatch: pytest.MonkeyPatch) -> Tools:
    fake = Tools(home / "pi")
    monkeypatch.setattr(otari_routing, "_run", fake)
    monkeypatch.setattr(subprocess, "run", fake)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    return fake


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Callable[[Gateway], Gateway]:
    def install(gateway: Gateway) -> Gateway:
        monkeypatch.setattr(
            httpx, "Client", lambda **options: REAL_CLIENT(transport=httpx.MockTransport(gateway), **options)
        )
        return gateway

    return install


def _manifest(home: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((home / ".config" / "otari" / "setup.json").read_text())
    return loaded


def _pi_settings(home: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((home / "pi" / "settings.json").read_text())
    return loaded


def test_candidates_are_the_cheapest_the_middle_and_the_dearest_served_model() -> None:
    assert pick_candidates(MODELS, None) == {
        "alibaba/qwen3.8-27b": TIERS[0],
        "openai/gpt-oss-120b": TIERS[1],
        "deepseek/deepseek-v4-pro": TIERS[2],
    }


def test_two_candidates_are_the_simple_and_the_hard_one() -> None:
    assert pick_candidates([("a/cheap", 1.0), ("b/dear", 2.0)], None) == {"a/cheap": TIERS[0], "b/dear": TIERS[2]}
    assert pick_candidates(MODELS, ["x/one", "y/two"]) == {"x/one": TIERS[0], "y/two": TIERS[2]}


def test_claude_code_gets_the_plugin_and_its_key_through_stdin(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]
) -> None:
    gateway = serve(Gateway())

    result = CliRunner().invoke(routing, ["on", "--tool", "claude-code"])

    assert result.exit_code == 0, result.output
    assert gateway.asked[0]["harness"] == "claude-code"
    assert "candidates" not in gateway.asked[0]
    assert ["claude", "plugin", "marketplace", "add", "mozilla-ai/otari", "--json"] in tools.argvs()
    assert ["claude", "plugin", "install", "otari-router@otari", "--config", f"otari_url={URL}", "--json"] in (
        tools.argvs()
    )
    configure = next(stdin for argv, stdin in tools.calls if "configure" in argv)
    assert json.loads(configure or "") == {"otari_url": URL, "otari_api_key": KEY}
    assert all(KEY not in " ".join(argv) for argv in tools.argvs())
    assert KEY not in result.output
    assert ["simple", "haiku"] in [line.split() for line in result.output.splitlines()]
    assert _manifest(home)["routing"] == {
        "claude-code": {"plugin": "otari-router@otari", "preinstalled": False, "marketplace_preinstalled": False}
    }


def test_nothing_is_installed_when_no_router_would_answer(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]
) -> None:
    serve(Gateway(router=False))

    result = CliRunner().invoke(routing, ["on"])

    assert result.exit_code == 1
    assert "no subagent router switched on" in result.output
    assert f"{URL}/admin/recommender" in result.output
    assert not [argv for argv in tools.argvs() if argv[:2] != ["pi", "--version"]]
    assert "routing" not in _manifest(home)


def test_pi_gets_its_extensions_and_candidates_merged_into_its_own_settings(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]
) -> None:
    (home / "pi" / "settings.json").write_text(json.dumps({"packages": ["npm:pi-subagents"], "theme": "dark"}))
    gateway = serve(Gateway())

    result = CliRunner().invoke(routing, ["on", "--tool", "pi"])

    assert result.exit_code == 0, result.output
    assert gateway.asked[0]["harness"] == "pi"
    assert list(gateway.asked[0]["candidates"]) == [name for name, _ in sorted(MODELS, key=lambda item: item[1])]
    assert ["pi", "install", "npm:@mozilla-ai/pi-otari"] in tools.argvs()
    assert ["pi", "install", "npm:pi-subagents"] not in tools.argvs()
    settings = _pi_settings(home)
    assert settings["theme"] == "dark"
    assert settings["packages"] == ["npm:pi-subagents", "npm:@mozilla-ai/pi-otari"]
    assert settings["otari"]["subagentRouting"]["enabled"] is True
    assert _manifest(home)["routing"]["pi"]["installed"] == ["npm:@mozilla-ai/pi-otari"]


@pytest.mark.parametrize("extra", [[], ["--json"]])
def test_pi_routing_rejects_malformed_package_metadata(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], extra: list[str]
) -> None:
    package = home / "pi" / "npm" / "node_modules" / "@mozilla-ai" / "pi-otari" / "package.json"
    package.parent.mkdir(parents=True)
    package.write_text("{invalid")
    original = {"packages": list(otari_routing.PI_EXTENSIONS)}
    (home / "pi" / "settings.json").write_text(json.dumps(original))
    serve(Gateway())

    result = CliRunner().invoke(routing, ["on", "--tool", "pi", *extra])

    assert result.exit_code != 0 and "is not valid JSON" in result.output
    assert _pi_settings(home) == original
    assert ["pi", "update", "npm:@mozilla-ai/pi-otari"] not in tools.argvs()


def test_an_old_pi_otari_is_updated_to_one_that_takes_catalog_ids(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]
) -> None:
    package = home / "pi" / "npm" / "node_modules" / "@mozilla-ai" / "pi-otari" / "package.json"
    package.parent.mkdir(parents=True)
    package.write_text(json.dumps({"version": "0.7.3"}))
    (home / "pi" / "settings.json").write_text(json.dumps({"packages": list(otari_routing.PI_EXTENSIONS)}))
    serve(Gateway())

    result = CliRunner().invoke(routing, ["on", "--tool", "pi"])

    assert result.exit_code == 0, result.output
    assert ["pi", "update", "npm:@mozilla-ai/pi-otari"] in tools.argvs()


def test_off_removes_only_what_on_added(home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]) -> None:
    (home / "pi" / "settings.json").write_text(json.dumps({"packages": ["npm:pi-subagents"], "otari": {"x": 1}}))
    serve(Gateway())
    CliRunner().invoke(routing, ["on"])

    result = CliRunner().invoke(routing, ["off"])

    assert result.exit_code == 0, result.output
    assert ["claude", "plugin", "uninstall", "otari-router@otari", "--json"] in tools.argvs()
    assert ["pi", "remove", "npm:@mozilla-ai/pi-otari"] in tools.argvs()
    assert _pi_settings(home) == {"packages": ["npm:pi-subagents"], "otari": {"x": 1}}
    assert "routing" not in _manifest(home)


def test_off_keeps_a_plugin_the_user_already_had(home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]) -> None:
    tools.plugins.add("otari-router@otari")
    serve(Gateway())
    assert CliRunner().invoke(routing, ["on", "--tool", "claude-code"]).exit_code == 0

    result = CliRunner().invoke(routing, ["off"])

    assert result.exit_code == 0, result.output
    assert "otari-router@otari" in tools.plugins


def test_a_plugin_that_cannot_take_its_key_is_not_left_installed(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]
) -> None:
    tools.failing.add("claude plugin configure")
    serve(Gateway())

    result = CliRunner().invoke(routing, ["on", "--tool", "claude-code"])

    assert result.exit_code != 0
    assert "secure storage" in result.output
    assert "otari-router@otari" not in tools.plugins
    assert tools.marketplaces == set()
    assert "routing" not in _manifest(home)


def test_a_pi_on_that_cannot_roll_back_names_what_is_left(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]
) -> None:
    first, second = otari_routing.PI_EXTENSIONS[:2]
    tools.failing.update({f"pi install {second}", f"pi remove {first}"})
    serve(Gateway())

    result = CliRunner().invoke(routing, ["on", "--tool", "pi"])

    assert result.exit_code != 0
    assert f"Run: pi remove {first}" in result.output


def test_a_second_on_that_fails_leaves_the_working_plugin_alone(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]
) -> None:
    """The plugin already worked before this run, and the record still says routing is on."""
    serve(Gateway())
    assert CliRunner().invoke(routing, ["on", "--tool", "claude-code"]).exit_code == 0
    tools.failing.add("claude plugin configure")

    result = CliRunner().invoke(routing, ["on", "--tool", "claude-code"])

    assert result.exit_code != 0
    assert tools.plugins == {"otari-router@otari"}
    assert json.loads(CliRunner().invoke(status, ["--json"]).output)["routing"] == ["claude-code"]


def test_a_second_on_still_lets_off_remove_what_the_first_added(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]
) -> None:
    serve(Gateway())
    CliRunner().invoke(routing, ["on"])
    CliRunner().invoke(routing, ["on"])

    result = CliRunner().invoke(routing, ["off"])

    assert result.exit_code == 0, result.output
    assert "otari-router@otari" not in tools.plugins
    assert _pi_settings(home).get("packages") == []


def test_every_tool_runs_with_stdin_closed(home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]) -> None:
    serve(Gateway())
    CliRunner().invoke(routing, ["on"])

    assert tools.calls
    assert all(stdin is not None for _, stdin in tools.calls)


def test_a_key_without_router_access_is_replaced_after_approval(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = serve(Gateway(scoped=False))
    approved: list[dict[str, Any]] = []

    def approve(*_: Any, **options: Any) -> tuple[str, list[str], str]:
        approved.append(options)
        return NEW_KEY, ["inference:run", "agents:write"], ""

    monkeypatch.setattr(otari_routing, "approve_key", approve)
    monkeypatch.setattr(otari_routing, "require_cli_app", lambda *_: None)

    result = CliRunner().invoke(routing, ["on", "--tool", "claude-code", "--no-browser"])

    assert result.exit_code == 0, result.output
    assert approved[0]["open_browser"] is False
    assert KeyStore(URL).load() == NEW_KEY
    assert "while online to save its model list for the new key" in result.output
    assert gateway.revoked == [KEY]
    configure = [stdin for argv, stdin in tools.calls if "configure" in argv]
    assert json.loads(configure[-1] or "")["otari_api_key"] == NEW_KEY


def test_a_key_approved_without_router_access_is_revoked_before_the_error(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A live key nobody stores is never revoked by logout, so the failed approval takes it back."""
    gateway = serve(Gateway(scoped=False))

    def approve(*_: Any, **options: Any) -> tuple[str, list[str], str]:
        return NEW_KEY, ["inference:run"], ""

    monkeypatch.setattr(otari_routing, "approve_key", approve)
    monkeypatch.setattr(otari_routing, "require_cli_app", lambda *_: None)

    result = CliRunner().invoke(routing, ["on", "--tool", "claude-code", "--no-browser"])

    assert result.exit_code == 1, result.output
    assert "no access to the subagent router" in result.output
    assert gateway.revoked == [NEW_KEY]
    assert KeyStore(URL).load() == KEY


def test_a_key_approved_without_router_access_says_where_to_revoke_it_when_that_fails(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(Gateway(scoped=False, revokes=False))

    def approve(*_: Any, **options: Any) -> tuple[str, list[str], str]:
        return NEW_KEY, ["inference:run"], "https://api.otari.example/keys"

    monkeypatch.setattr(otari_routing, "approve_key", approve)
    monkeypatch.setattr(otari_routing, "require_cli_app", lambda *_: None)

    result = CliRunner().invoke(routing, ["on", "--tool", "claude-code", "--no-browser"])

    assert result.exit_code == 1, result.output
    assert NEW_KEY not in result.output
    assert "https://api.otari.example/keys" in result.output


@pytest.mark.parametrize(
    ("limit", "remaining", "asked"),
    [(10, 0.2, "0.20"), (10, 5.001, "5.01"), (10, 10, "10.00"), (10, 0, "0.01"), (10, -0.5, "0.01")],
)
def test_the_replacement_key_is_asked_for_what_is_left_not_the_old_limit(
    home: Path,
    tools: Tools,
    serve: Callable[[Gateway], Gateway],
    monkeypatch: pytest.MonkeyPatch,
    limit: float,
    remaining: float,
    asked: str,
) -> None:
    cap = {"scope": "api_token", "limit_usd": limit, "remaining_usd": remaining}
    serve(Gateway(scoped=False, limits=[cap]))
    approved: list[dict[str, Any]] = []

    def approve(*_: Any, **options: Any) -> tuple[str, list[str], str]:
        approved.append(options)
        return NEW_KEY, ["inference:run", "agents:write"], ""

    monkeypatch.setattr(otari_routing, "approve_key", approve)
    monkeypatch.setattr(otari_routing, "require_cli_app", lambda *_: None)

    result = CliRunner().invoke(routing, ["on", "--tool", "claude-code", "--no-browser"])

    assert result.exit_code == 0, result.output
    assert approved[0]["limit"] == asked


@pytest.mark.parametrize("body", ["[]", "{}", '"x"', '{"limits": 5}', "not json"])
def test_a_limit_in_an_unreadable_answer_is_not_taken_for_no_limit(body: str) -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, text=body)))

    with client, pytest.raises(click.ClickException, match="cannot read"):
        otari_routing._own_limit(client, URL, KEY, lambda *_: None)  # noqa: SLF001


def test_a_key_that_cannot_read_its_limit_is_told_to_set_one_on_the_page(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = serve(Gateway(scoped=False))
    gateway.statuses["/key/budget"] = 403
    approved: list[dict[str, Any]] = []

    def approve(*_: Any, **options: Any) -> tuple[str, list[str], str]:
        approved.append(options)
        return NEW_KEY, ["inference:run", "agents:write"], ""

    monkeypatch.setattr(otari_routing, "approve_key", approve)
    monkeypatch.setattr(otari_routing, "require_cli_app", lambda *_: None)

    result = CliRunner().invoke(routing, ["on", "--tool", "claude-code", "--no-browser"])

    assert result.exit_code == 0, result.output
    assert approved[0]["limit"] is None
    assert "cannot read its own spending limit" in result.output


@pytest.mark.parametrize("status", [408, 429, 500, 503])
def test_a_limit_that_cannot_be_read_right_now_asks_for_no_new_key(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    """Going on would replace a capped key with one that has no limit."""
    gateway = serve(Gateway(scoped=False))
    gateway.statuses["/key/budget"] = status
    approved: list[int] = []

    def approve(*_: Any, **__: Any) -> tuple[str, list[str], str]:
        approved.append(1)
        return NEW_KEY, ["inference:run", "agents:write"], ""

    monkeypatch.setattr(otari_routing, "approve_key", approve)
    monkeypatch.setattr(otari_routing, "require_cli_app", lambda *_: None)

    result = CliRunner().invoke(routing, ["on", "--tool", "claude-code", "--no-browser"])

    assert result.exit_code != 0
    assert approved == []
    assert f"answered HTTP {status} for this key's spending limit" in result.output
    assert KeyStore(URL).load() == KEY
    assert gateway.revoked == []


@pytest.mark.parametrize("status", [429, 500, 503])
def test_a_gateway_that_fails_the_model_list_is_unreachable_and_nothing_is_changed(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], status: int
) -> None:
    gateway = serve(Gateway())
    gateway.statuses["/models"] = status

    result = CliRunner().invoke(routing, ["on", "--tool", "pi"])

    assert result.exit_code == 5, result.output
    assert "Try again in a moment" in result.output
    assert tools.calls == []
    assert "routing" not in _manifest(home)


def test_a_rejected_key_on_the_model_list_asks_for_a_new_setup(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]
) -> None:
    gateway = serve(Gateway())
    gateway.statuses["/models"] = 401

    result = CliRunner().invoke(routing, ["on", "--tool", "pi"])

    assert result.exit_code == 1, result.output
    assert "Run otari setup again" in result.output


@pytest.mark.parametrize("dropped", ["/models", "/routing/recommend"])
def test_a_dropped_connection_is_unreachable_not_a_traceback(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], dropped: str
) -> None:
    gateway = serve(Gateway())
    gateway.drops.add(dropped)

    result = CliRunner().invoke(routing, ["on", "--tool", "pi"])

    assert result.exit_code == 5, result.output
    assert "Could not reach Otari" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_a_dropped_connection_while_reading_the_budget_is_unreachable(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = serve(Gateway(scoped=False))
    gateway.drops.add("/key/budget")
    monkeypatch.setattr(otari_routing, "require_cli_app", lambda *_: None)

    result = CliRunner().invoke(routing, ["on", "--tool", "claude-code", "--no-browser"])

    assert result.exit_code == 5, result.output
    assert "Could not reach Otari" in result.output


def test_a_new_key_reaches_the_plugin(home: Path, tools: Tools) -> None:
    otari_setup.update_manifest(routing={"claude-code": {"plugin": "otari-router@otari", "preinstalled": False}})

    otari_setup.claude_router_key(NEW_KEY)

    argv, stdin = tools.calls[-1]
    assert argv[:4] == ["claude", "plugin", "configure", "otari-router@otari"]
    assert json.loads(stdin or "") == {"otari_api_key": NEW_KEY}


def test_a_new_key_is_not_handed_to_a_plugin_that_was_never_installed(home: Path, tools: Tools) -> None:
    otari_setup.claude_router_key(NEW_KEY)

    assert tools.calls == []


def test_a_pi_remove_that_fails_keeps_the_record_and_says_so(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(Gateway())
    assert CliRunner().invoke(routing, ["on", "--tool", "pi"]).exit_code == 0

    def remove_fails(argv: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        if argv[:2] == ["pi", "remove"]:
            return subprocess.CompletedProcess(argv, 1, "", "permission denied")
        return tools(argv, **options)

    monkeypatch.setattr(otari_routing, "_run", remove_fails)

    result = CliRunner().invoke(routing, ["off"])

    assert "Could not fully remove routing from pi" in result.output
    assert "Removing npm:@mozilla-ai/pi-otari from pi failed" in result.output
    assert "pi" in _manifest(home)["routing"]
    assert _pi_settings(home).get("packages") == list(otari_routing.PI_EXTENSIONS)


def test_a_pi_remove_that_fails_on_a_package_already_gone_does_not_block_off(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A package removed by hand is not worth keeping the record for."""
    serve(Gateway())
    assert CliRunner().invoke(routing, ["on", "--tool", "pi"]).exit_code == 0
    (home / "pi" / "settings.json").write_text(json.dumps({"packages": []}))

    def remove_fails(argv: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        if argv[:2] == ["pi", "remove"]:
            return subprocess.CompletedProcess(argv, 1, "", "package not installed")
        return tools(argv, **options)

    monkeypatch.setattr(otari_routing, "_run", remove_fails)

    result = CliRunner().invoke(routing, ["off"])

    assert result.exit_code == 0, result.output
    assert "pi" not in (_manifest(home).get("routing") or {})


def test_logout_turns_routing_off(home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]) -> None:
    serve(Gateway())
    CliRunner().invoke(routing, ["on", "--tool", "claude-code"])

    result = CliRunner().invoke(logout, [])

    assert result.exit_code == 0, result.output
    assert ["claude", "plugin", "uninstall", "otari-router@otari", "--json"] in tools.argvs()
    assert "Subagent routing is off in Claude Code." in result.output


def test_logout_does_not_report_off_for_a_tool_it_could_not_clean(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plugin is still installed, and logout deletes the record that would remove it."""
    serve(Gateway())
    assert CliRunner().invoke(routing, ["on", "--tool", "claude-code"]).exit_code == 0
    installed = set(tools.plugins)

    def uninstall_fails(argv: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        if argv[:3] == ["claude", "plugin", "uninstall"]:
            return subprocess.CompletedProcess(argv, 1, "", "still in use")
        return tools(argv, **options)

    monkeypatch.setattr(otari_routing, "_run", uninstall_fails)

    result = CliRunner().invoke(logout, [], catch_exceptions=False)

    assert "Subagent routing is off in" not in result.output
    assert "Could not fully remove routing from Claude Code" in result.output
    assert "Finish it with: claude plugin uninstall otari-router@otari" in result.output
    assert "Finish it with: claude plugin marketplace remove otari" in result.output
    assert set(tools.plugins) == installed


def test_logout_names_the_pi_command_when_it_could_not_remove_a_package(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(Gateway())
    assert CliRunner().invoke(routing, ["on", "--tool", "pi"]).exit_code == 0

    def remove_fails(argv: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        if argv[:2] == ["pi", "remove"]:
            return subprocess.CompletedProcess(argv, 1, "", "permission denied")
        return tools(argv, **options)

    monkeypatch.setattr(otari_routing, "_run", remove_fails)

    result = CliRunner().invoke(logout, [], catch_exceptions=False)

    assert "Subagent routing is off in" not in result.output
    for extension in otari_routing.PI_EXTENSIONS:
        assert f"Finish it with: pi remove {extension}" in result.output


def test_logout_still_revokes_the_key_when_claude_cannot_be_started(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = serve(Gateway())
    assert CliRunner().invoke(routing, ["on", "--tool", "claude-code"]).exit_code == 0

    def broken(argv: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        raise OSError("Exec format error")

    monkeypatch.setattr(otari_routing, "_run", broken)

    result = CliRunner().invoke(logout, [])

    assert result.exit_code == 0, result.output
    assert KeyStore(URL).load() is None
    assert gateway.revoked == [KEY]
    assert "Finish it with: claude plugin uninstall otari-router@otari" in result.output


def test_logout_still_revokes_the_key_when_pi_settings_cannot_be_read(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]
) -> None:
    gateway = serve(Gateway())
    assert CliRunner().invoke(routing, ["on", "--tool", "pi"]).exit_code == 0
    (home / "pi" / "settings.json").write_text("{not json")

    result = CliRunner().invoke(logout, [])

    assert result.exit_code == 0, result.output
    assert KeyStore(URL).load() is None
    assert gateway.revoked == [KEY]
    for extension in otari_routing.PI_EXTENSIONS:
        assert f"Finish it with: pi remove {extension}" in result.output


def _without(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None if name in names else f"/usr/bin/{name}")


def test_logout_still_revokes_when_pi_was_uninstalled(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = serve(Gateway())
    assert CliRunner().invoke(routing, ["on", "--tool", "pi"]).exit_code == 0
    _without(monkeypatch, "pi")
    tools.calls.clear()

    result = CliRunner().invoke(logout, [])

    assert result.exit_code == 0, result.output
    assert gateway.revoked == [KEY]
    assert "pi is not installed" in result.output
    assert "Subagent routing is off in" not in result.output
    assert not any(argv[0] == "pi" for argv in tools.argvs())
    assert not (home / ".config" / "otari" / "setup.json").exists()


def test_logout_still_revokes_when_pi_settings_are_not_json(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]
) -> None:
    gateway = serve(Gateway())
    assert CliRunner().invoke(routing, ["on", "--tool", "pi"]).exit_code == 0
    (home / "pi" / "settings.json").write_text("{not json")

    result = CliRunner().invoke(logout, [])

    assert result.exit_code == 0, result.output
    assert gateway.revoked == [KEY]
    assert "Could not fully remove routing from pi" in result.output
    assert "is not valid JSON" in result.output


def test_logout_still_revokes_when_claude_code_was_uninstalled(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = serve(Gateway())
    assert CliRunner().invoke(routing, ["on", "--tool", "claude-code"]).exit_code == 0
    _without(monkeypatch, "claude")

    result = CliRunner().invoke(logout, [])

    assert result.exit_code == 0, result.output
    assert gateway.revoked == [KEY]
    assert "Claude Code is not installed" in result.output
    assert "Subagent routing is off in" not in result.output


def test_off_skips_a_tool_that_is_no_longer_installed(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(Gateway())
    assert CliRunner().invoke(routing, ["on", "--tool", "pi"]).exit_code == 0
    _without(monkeypatch, "pi")

    result = CliRunner().invoke(routing, ["off"])

    assert result.exit_code == 0, result.output
    assert "pi is not installed" in result.output
    assert "Subagent routing is off in" not in result.output
    assert "routing" not in _manifest(home)


def test_off_keeps_the_record_of_a_tool_it_could_not_clean(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]
) -> None:
    serve(Gateway())
    assert CliRunner().invoke(routing, ["on", "--tool", "pi"]).exit_code == 0
    (home / "pi" / "settings.json").write_text("{not json")

    result = CliRunner().invoke(routing, ["off"])

    assert result.exit_code == 0, result.output
    assert "Could not fully remove routing from pi" in result.output
    assert "pi" in _manifest(home)["routing"]


def test_status_names_where_routing_is_on(home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]) -> None:
    serve(Gateway())
    CliRunner().invoke(routing, ["on", "--tool", "pi"])

    result = CliRunner().invoke(status, ["--json"])

    assert json.loads(result.output)["routing"] == ["pi"]


def test_the_output_says_which_model_takes_which_task_and_how_to_change_them(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]
) -> None:
    serve(Gateway())

    result = CliRunner().invoke(routing, ["on"])

    assert result.exit_code == 0, result.output
    lines = [line.split() for line in result.output.splitlines()]
    assert [["simple", "haiku"], ["moderate", "sonnet"], ["hard", "opus"]] == [
        line for line in lines[lines.index(["Claude", "Code"]) + 1 :][:3]
    ]
    assert ["simple", "alibaba/qwen3.8-27b"] in lines
    assert ["moderate", "openai/gpt-oss-120b"] in lines
    assert ["hard", "deepseek/deepseek-v4-pro"] in lines
    change = "otari routing on --tool pi --models alibaba/qwen3.8-27b,openai/gpt-oss-120b,deepseek/deepseek-v4-pro"
    assert change in result.output


def test_a_model_named_twice_counts_once(home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]) -> None:
    serve(Gateway())

    result = CliRunner().invoke(routing, ["on", "--tool", "pi", "--models", "a/1,a/1"])

    assert result.exit_code == 2
    assert "simple, moderate, hard" in result.output
    assert not tools.calls


def test_more_than_three_models_are_refused(home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]) -> None:
    serve(Gateway())

    result = CliRunner().invoke(routing, ["on", "--tool", "pi", "--models", "a/1,b/2,c/3,d/4"])

    assert result.exit_code == 2
    assert "simple, moderate, hard" in result.output
    assert not tools.calls


def test_off_removes_the_marketplace_routing_added(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]
) -> None:
    serve(Gateway())
    CliRunner().invoke(routing, ["on", "--tool", "claude-code"])
    settings = claude_user_settings_path()
    assert json.loads(settings.read_text())["extraKnownMarketplaces"]

    result = CliRunner().invoke(routing, ["off"])

    assert result.exit_code == 0, result.output
    assert ["claude", "plugin", "marketplace", "remove", "otari", "--json"] in tools.argvs()
    assert tools.marketplaces == set()
    assert "extraKnownMarketplaces" not in json.loads(settings.read_text())


def test_off_keeps_a_marketplace_the_user_already_had(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]
) -> None:
    tools.marketplaces.add("otari")
    serve(Gateway())
    CliRunner().invoke(routing, ["on", "--tool", "claude-code"])

    result = CliRunner().invoke(routing, ["off"])

    assert result.exit_code == 0, result.output
    assert not [argv for argv in tools.argvs() if argv[:4] == ["claude", "plugin", "marketplace", "remove"]]
    assert tools.marketplaces == {"otari"}


def test_off_removes_a_marketplace_a_record_from_before_the_flag_implies(home: Path, tools: Tools) -> None:
    otari_setup.update_manifest(routing={"claude-code": {"plugin": "otari-router@otari", "preinstalled": False}})
    tools.marketplaces.add("otari")

    result = CliRunner().invoke(routing, ["off"])

    assert result.exit_code == 0, result.output
    assert tools.marketplaces == set()


def test_off_keeps_the_marketplace_an_old_record_shows_the_users_plugin_needs(home: Path, tools: Tools) -> None:
    otari_setup.update_manifest(routing={"claude-code": {"plugin": "otari-router@otari", "preinstalled": True}})
    tools.marketplaces.add("otari")
    tools.plugins.add("otari-router@otari")

    result = CliRunner().invoke(routing, ["off"])

    assert result.exit_code == 0, result.output
    assert tools.marketplaces == {"otari"}
    assert tools.plugins == {"otari-router@otari"}


def test_on_counts_a_marketplace_list_it_cannot_read_as_known(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(Gateway())

    def list_fails(argv: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        if argv[:4] == ["claude", "plugin", "marketplace", "list"]:
            return subprocess.CompletedProcess(argv, 1, "", "unknown option --json")
        return tools(argv, **options)

    monkeypatch.setattr(otari_routing, "_run", list_fails)
    CliRunner().invoke(routing, ["on", "--tool", "claude-code"])

    result = CliRunner().invoke(routing, ["off"])

    assert result.exit_code == 0, result.output
    assert tools.marketplaces == {"otari"}


def test_on_counts_a_plugin_list_it_cannot_read_as_preinstalled(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keeping a plugin Otari installed beats removing one the user already had."""
    serve(Gateway())
    tools.plugins.add(otari_routing.PLUGIN)

    def list_fails(argv: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        if argv[:3] == ["claude", "plugin", "list"]:
            return subprocess.CompletedProcess(argv, 1, "", "unknown option --json")
        return tools(argv, **options)

    monkeypatch.setattr(otari_routing, "_run", list_fails)

    assert CliRunner().invoke(routing, ["on", "--tool", "claude-code"]).exit_code == 0
    monkeypatch.setattr(otari_routing, "_run", tools)
    result = CliRunner().invoke(routing, ["off"], catch_exceptions=False)

    assert result.exit_code == 0, result.output
    assert otari_routing.PLUGIN in tools.plugins


def test_logout_removes_the_marketplace_routing_added(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]
) -> None:
    serve(Gateway())
    CliRunner().invoke(routing, ["on", "--tool", "claude-code"])

    result = CliRunner().invoke(logout, [])

    assert result.exit_code == 0, result.output
    assert tools.marketplaces == set()


def test_off_keeps_marketplaces_the_user_added_themselves(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]
) -> None:
    settings = claude_user_settings_path()
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"extraKnownMarketplaces": {"other": {"source": {}}}}))
    serve(Gateway())
    CliRunner().invoke(routing, ["on", "--tool", "claude-code"])

    result = CliRunner().invoke(routing, ["off"])

    assert result.exit_code == 0, result.output
    assert json.loads(settings.read_text())["extraKnownMarketplaces"] == {"other": {"source": {}}}


def test_a_replaced_key_that_would_not_revoke_is_not_reported_revoked(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(Gateway(scoped=False, revokes=False))
    monkeypatch.setattr(otari_routing, "approve_key", lambda *_, **__: (NEW_KEY, ["agents:write"], ""))
    monkeypatch.setattr(otari_routing, "require_cli_app", lambda *_: None)

    result = CliRunner().invoke(routing, ["on", "--tool", "claude-code", "--no-browser"])

    assert result.exit_code == 0, result.output
    assert KeyStore(URL).load() == NEW_KEY
    assert "The old one was revoked" not in result.output
    assert "The old one is still valid: revoke it in the dashboard." in result.output


@pytest.mark.parametrize("entry", ["npm:@mozilla-ai/pi-otari@0.9.2", {"source": "npm:@mozilla-ai/pi-otari"}])
def test_a_pi_otari_the_user_already_had_is_neither_reinstalled_nor_removed(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], entry: str | dict[str, str]
) -> None:
    (home / "pi" / "settings.json").write_text(json.dumps({"packages": [entry]}))
    serve(Gateway())

    on = CliRunner().invoke(routing, ["on", "--tool", "pi"])
    off = CliRunner().invoke(routing, ["off"])

    assert on.exit_code == 0, on.output
    assert off.exit_code == 0, off.output
    assert ["pi", "install", "npm:@mozilla-ai/pi-otari"] not in tools.argvs()
    assert ["pi", "remove", "npm:@mozilla-ai/pi-otari"] not in tools.argvs()
    assert entry in _pi_settings(home)["packages"]


def test_a_pi_install_that_half_succeeds_leaves_the_rest_for_off_to_remove(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next `on` skips the extension already there, so nothing would ever record it."""
    serve(Gateway())

    def second_install_fails(argv: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        if argv[:3] == ["pi", "install", otari_routing.PI_EXTENSIONS[1]]:
            return subprocess.CompletedProcess(argv, 1, "", "no network")
        return tools(argv, **options)

    monkeypatch.setattr(otari_routing, "_run", second_install_fails)

    failed = CliRunner().invoke(routing, ["on", "--tool", "pi"])

    assert failed.exit_code != 0, failed.output
    monkeypatch.setattr(otari_routing, "_run", tools)

    result = CliRunner().invoke(routing, ["off"])

    assert result.exit_code == 0, result.output
    assert _pi_settings(home).get("packages") == []


def test_a_pi_otari_routing_installed_stays_once_setup_has_configured_pi(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway]
) -> None:
    serve(Gateway())
    CliRunner().invoke(routing, ["on", "--tool", "pi"])
    item, record = otari_setup._configure_pi(None, lambda *_: None)  # noqa: SLF001
    otari_setup._write_manifest(URL, [item], None, pi=record)  # noqa: SLF001

    off = CliRunner().invoke(routing, ["off"])

    assert off.exit_code == 0, off.output
    assert ["pi", "remove", "npm:@mozilla-ai/pi-otari"] not in tools.argvs()
    assert _manifest(home)["pi"]["installed"] == ["npm:@mozilla-ai/pi-otari"]


def test_a_key_minted_for_the_router_brings_its_own_expiry_and_manage_link(
    home: Path, tools: Tools, serve: Callable[[Gateway], Gateway], monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(Gateway(scoped=False))
    otari_setup.update_manifest(expires_at="2099-01-01T00:00:00+00:00", manage_url=f"{URL}/keys/old")

    def approve(*_: Any, **options: Any) -> tuple[str, list[str], str]:
        options["issued"]["expires_in"] = 3600
        return NEW_KEY, ["agents:write"], f"{URL}/keys/new"

    monkeypatch.setattr(otari_routing, "approve_key", approve)
    monkeypatch.setattr(otari_routing, "require_cli_app", lambda *_: None)

    result = CliRunner().invoke(routing, ["on", "--tool", "claude-code", "--no-browser"])

    assert result.exit_code == 0, result.output
    manifest = _manifest(home)
    assert manifest["manage_url"] == f"{URL}/keys/new"
    assert datetime.fromisoformat(manifest["expires_at"]) < datetime.now(UTC) + timedelta(hours=2)
