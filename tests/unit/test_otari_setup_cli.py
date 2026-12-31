"""`otari setup` and the commands that start a tool: what is written, what is run, and where the key is not."""

import contextlib
import hashlib
import io
import json
import os
import secrets
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import tomllib
import urllib.request
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import click
import httpx
import pytest
from click.testing import CliRunner

from otari_agent import _approval as otari_approval
from otari_agent import _codex_catalog, _common, _hermes, _opencode, task_budget
from otari_agent import _coding_models as picker_models
from otari_agent import routing as otari_routing
from otari_agent import setup as otari_setup
from otari_agent._common import read_manifest
from otari_agent._pi_tools import pi_otari_version
from otari_agent.cli import cli
from otari_agent.setup import KeyStore

# Idempotent: harmless once cli.py registers it itself.
cli.add_command(otari_setup.status)

URL = "https://api.otari.example"
KEY = "otk_v1_us_secret-value"
NEW_KEY = "otk_v1_us_new-key"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OTARI_SETUP_HOME", str(tmp_path))
    monkeypatch.setenv("OTARI_SETUP_NO_KEYCHAIN", "1")
    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.delenv("OPENCODE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("OPENCODE_CONFIG_CONTENT", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.delenv("OTARI_URL", raising=False)
    monkeypatch.delenv("OTARI_MODELS", raising=False)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / ".claude"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "pi"))
    return tmp_path


def test_the_key_file_is_owner_only_and_round_trips(home: Path) -> None:
    store = KeyStore(URL)
    store.save(KEY)
    path = home / ".config" / "otari" / "keys" / "api.otari.example.key"
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert store.load() == KEY
    store.forget()
    assert store.load() is None


def _tool_files(store: KeyStore) -> list[otari_setup.Configured]:
    models = ["vendor/model"]
    return [
        otari_setup._configure_claude_code(URL, store, models),  # noqa: SLF001
        otari_setup._configure_codex(URL, store, models),  # noqa: SLF001
        otari_setup._configure_opencode(_opencode.configuration(URL, {"vendor/model": {}}, models)),  # noqa: SLF001
    ]


def test_no_tool_file_holds_the_key(home: Path) -> None:
    store = KeyStore(URL)
    store.save(KEY)
    written = _tool_files(store)
    for item in written:
        for path in item.files:
            assert KEY not in path.read_text(encoding="utf-8")
            if sys.platform != "win32":
                assert stat.S_IMODE(path.stat().st_mode) & 0o077 == 0


def test_claude_code_gets_a_settings_file_of_its_own_that_reads_the_key_by_command(home: Path) -> None:
    store = KeyStore(URL)
    otari_setup._configure_claude_code(URL, store, ["vendor/model", "other/model"])  # noqa: SLF001
    settings = json.loads((home / ".claude" / "otari.json").read_text(encoding="utf-8"))
    assert settings["apiKeyHelper"] == store.helper()
    assert settings["env"]["ANTHROPIC_BASE_URL"] == f"{URL}/api"
    assert settings["env"]["ANTHROPIC_MODEL"] == "vendor/model"
    assert not (home / ".claude" / "settings.json").exists()


def _aliases(home: Path) -> dict[str, str]:
    env = json.loads((home / ".claude" / "otari.json").read_text(encoding="utf-8"))["env"]
    return {family: env[f"ANTHROPIC_DEFAULT_{family.upper()}_MODEL"] for family in ("opus", "sonnet", "haiku")}


def test_claude_codes_aliases_name_the_newest_served_model_of_each_claude_family(home: Path) -> None:
    served = [
        "z-ai/glm-5.3",
        "anthropic/claude-opus-4-8",
        "anthropic/claude-opus-5",
        "anthropic/claude-sonnet-4.6",
        "anthropic/claude-sonnet-5-5",
        "anthropic/claude-haiku-4-5-20251001",
        "anthropic/claude-haiku-4-6",
        "anthropic/claude-fable-5",
    ]
    otari_setup._configure_claude_code(URL, KeyStore(URL), ["z-ai/glm-5.3"], served)  # noqa: SLF001

    assert _aliases(home) == {
        "opus": "anthropic/claude-opus-5",
        "sonnet": "anthropic/claude-sonnet-5-5",
        "haiku": "anthropic/claude-haiku-4-6",
    }
    settings = json.loads((home / ".claude" / "otari.json").read_text(encoding="utf-8"))
    assert settings["env"]["ANTHROPIC_MODEL"] == "z-ai/glm-5.3"
    assert [option["model"] for option in settings["modelPicker"]["options"]] == ["z-ai/glm-5.3"]


def test_a_claude_family_the_workspace_does_not_serve_keeps_the_default_model(home: Path) -> None:
    served = ["z-ai/glm-5.3", "anthropic/claude-sonnet-5"]
    otari_setup._configure_claude_code(URL, KeyStore(URL), ["z-ai/glm-5.3"], served)  # noqa: SLF001

    assert _aliases(home) == {"opus": "z-ai/glm-5.3", "sonnet": "anthropic/claude-sonnet-5", "haiku": "z-ai/glm-5.3"}


def test_without_claude_models_every_alias_keeps_the_default_model(home: Path) -> None:
    otari_setup._configure_claude_code(URL, KeyStore(URL), ["z-ai/glm-5.3", "deepseek/deepseek-v4-pro"])  # noqa: SLF001

    assert _aliases(home) == dict.fromkeys(("opus", "sonnet", "haiku"), "z-ai/glm-5.3")


def test_setup_finds_claude_models_beyond_the_ones_it_offers(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    KeyStore(URL).save(KEY)
    filler = tuple(f"vendor/model-{n}" for n in range(55))
    _use_gateway(monkeypatch, models=("z-ai/glm-5.3", *filler, "anthropic/claude-opus-5"))

    result = CliRunner().invoke(cli, _fresh_setup_args())

    assert result.exit_code == 0, result.output
    assert _aliases(home)["opus"] == "anthropic/claude-opus-5"
    assert _aliases(home)["sonnet"] == "z-ai/glm-5.3"


def test_codex_gets_a_profile_file_whose_auth_is_a_command(home: Path) -> None:
    store = KeyStore(URL)
    otari_setup._configure_codex(URL, store, ["vendor/model"])  # noqa: SLF001
    profile = tomllib.loads((home / ".codex" / "otari.config.toml").read_text(encoding="utf-8"))
    provider = profile["model_providers"]["otari"]
    assert profile["model"] == "vendor/model"
    assert provider["base_url"] == f"{URL}/api/v1"
    assert provider["wire_api"] == "responses"
    assert [provider["auth"]["command"], *provider["auth"]["args"]] == store.helper_argv()
    assert not (home / ".codex" / "config.toml").exists()


def test_opencode_reads_the_key_from_the_environment(home: Path) -> None:
    _tool_files(KeyStore(URL))
    config = json.loads((home / ".config" / "otari" / "opencode.json").read_text(encoding="utf-8"))
    assert config["provider"]["otari"]["options"] == {"baseURL": f"{URL}/api/v1", "apiKey": "{env:OTARI_API_KEY}"}


@pytest.fixture
def launched(home: Path, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[str], dict[str, str]]]:
    """A machine `otari setup` has run on, with the hand-over to the tool recorded instead of made."""
    store = KeyStore(URL)
    store.save(KEY)
    written = _tool_files(store)
    otari_setup._write_manifest(URL, written, "vendor/model", key=KEY)  # noqa: SLF001
    _use_gateway(monkeypatch)
    calls: list[tuple[str, list[str], dict[str, str]]] = []
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(otari_setup, "_exec", lambda binary, argv, env: calls.append((binary, argv, env)))
    return calls


def test_otari_claude_starts_claude_code_with_its_otari_settings(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]]
) -> None:
    result = CliRunner().invoke(cli, ["claude", "-p", "hello", "--help"])
    assert result.exit_code == 0, result.output
    binary, argv, env = launched[0]
    assert binary == "claude"
    assert argv == ["claude", "--settings", str(home / ".claude" / "otari.json"), "-p", "hello", "--help"]
    assert "OTARI_API_KEY" not in env


@pytest.mark.parametrize("receipts", [True, False])
def test_otari_claude_reads_the_task_budget_before_it_starts_claude_code(
    home: Path,
    launched: list[tuple[str, list[str], dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
    receipts: bool,
) -> None:
    _common.update_manifest(receipts=receipts)
    monkeypatch.chdir(home)
    reads: list[tuple[Path, str | None, int]] = []
    monkeypatch.setattr(
        task_budget,
        "read_before_launch",
        lambda start, env: reads.append((start, env.get("OTARI_HOOK_REPORT_TASK"), len(launched))),
    )

    assert CliRunner().invoke(cli, ["claude"]).exit_code == 0

    assert reads == [(home.resolve(), "setup" if receipts else None, 0)]
    assert len(launched) == 1


def test_otari_codex_reads_no_task_budget(
    launched: list[tuple[str, list[str], dict[str, str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _common.update_manifest(receipts=True)
    reads: list[Path] = []
    monkeypatch.setattr(task_budget, "read_before_launch", lambda start, env: reads.append(start))

    assert CliRunner().invoke(cli, ["codex"]).exit_code == 0

    assert reads == []


def test_otari_codex_starts_codex_on_the_otari_profile(launched: list[tuple[str, list[str], dict[str, str]]]) -> None:
    assert CliRunner().invoke(cli, ["codex", "exec", "--full-auto"]).exit_code == 0
    binary, argv, _ = launched[0]
    assert binary == "codex" and argv[:2] == ["codex", "--profile"]
    assert argv[2].startswith("otari-") and argv[3:] == ["exec", "--full-auto"]


@pytest.mark.parametrize("major", [1, 2])
def test_opencode_setup_and_launch_agree_on_mixed_discovery_settings(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], monkeypatch: pytest.MonkeyPatch, major: int
) -> None:
    root = home / ".config" / "opencode"
    root.mkdir(parents=True, exist_ok=True)
    (root / "opencode.json").write_text(
        json.dumps(
            {
                "plugin": ["opencode-models-discovery"],
                "plugins": ["opencode-models-discovery"],
                "providers": {"otari": {"settings": {"modelsDiscovery": {"enabled": False}}}},
            }
        )
    )
    legacy = {"provider": {"otari": {"options": {"modelsDiscovery": {"enabled": True}}}}}
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", json.dumps(legacy))
    monkeypatch.setattr(_opencode, "major_version", lambda binary: major)
    runner = CliRunner()
    setup = runner.invoke(cli, _setup("opencode"))
    launch = runner.invoke(cli, ["opencode", "models"])
    assert setup.exit_code == launch.exit_code == 0 and launched
    for output in (setup.output, launch.stderr):
        assert ("modelsDiscovery.enabled" in output) == (major == 1)


def test_opencode_migration_notices_leave_user_files_and_model_output_alone(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]]
) -> None:
    root = home / ".config" / "opencode"
    (root / "plugins").mkdir(parents=True, exist_ok=True)
    metadata = root / "plugins" / "otari-metadata.js"
    metadata.write_text("throw new Error('do not run')")
    path = root / "opencode.jsonc"
    original = r"""{
      // Discovery was installed before the Otari launcher.
      "plugins": [["opencode-models-discovery@2.5.0", {}]],
      "providers": {"otari": {"settings": {
        "baseURL": "https://example.test/a/*b*/", "apiKey": "private-value",
        "modelsDiscovery": {"enabled": true, /* keep */},
      }}},
    }"""
    path.write_text(original)
    runner = CliRunner()
    setup = runner.invoke(cli, _setup("opencode"))
    assert setup.exit_code == 0, setup.output
    launch = runner.invoke(cli, ["opencode", "models"])
    assert launch.exit_code == 0 and launched
    for output in (setup.output, launch.stderr):
        assert "modelsDiscovery.enabled" in output and "otari-metadata.js" in output
        assert "private-value" not in output
    assert "modelsDiscovery" not in launch.stdout
    assert path.read_text() == original
    assert metadata.read_text() == "throw new Error('do not run')"


def test_otari_opencode_hands_opencode_the_key_and_its_config(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]]
) -> None:
    assert CliRunner().invoke(cli, ["opencode", "run", "hi"]).exit_code == 0
    binary, argv, env = launched[0]
    assert (binary, argv) == ("opencode", ["opencode", "run", "hi"])
    assert env["OTARI_API_KEY"] == KEY
    path = Path(env["OPENCODE_CONFIG"])
    assert path.parent == home / ".config" / "otari" / "opencode-launch"
    assert path.read_bytes() == (path.parent.parent / "opencode.json").read_bytes()
    assert KEY not in path.read_text()


def test_the_start_hint_names_otari_when_it_stays_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: "/opt/homebrew/bin/otari")
    assert otari_setup._invocation() == "otari"  # noqa: SLF001


def test_an_activated_venv_keeps_the_bare_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: f"{sys.prefix}/bin/otari")
    monkeypatch.setattr(otari_setup, "_ephemeral_env", lambda _: False)
    assert otari_setup._invocation() == "otari"  # noqa: SLF001


@pytest.mark.skipif(sys.platform == "win32", reason="builds another platform's paths, which Windows rewrites")
def test_a_uvx_run_names_its_own_script_by_absolute_path_and_never_an_unpublished_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = "/home/a b/.cache/uv/archive-v0/abc"
    monkeypatch.setattr(shutil, "which", lambda _: f"{env}/bin/otari")
    monkeypatch.setattr(sys, "argv", [f"{env}/bin/otari", "setup"])
    monkeypatch.setattr(sys, "platform", "linux")
    assert otari_setup._invocation() == f"'{env}/bin/otari'"  # noqa: SLF001
    assert "uvx" not in otari_setup._invocation()  # noqa: SLF001


@pytest.mark.skipif(sys.platform == "win32", reason="builds another platform's paths, which Windows rewrites")
def test_an_ephemeral_script_path_with_spaces_is_quoted_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setattr(sys, "argv", ["C:/Users/a b/archive-v0/Scripts/otari", "status"])
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os.path, "abspath", lambda path: str(path))
    assert otari_setup._invocation() == '"C:/Users/a b/archive-v0/Scripts/otari"'  # noqa: SLF001


def test_a_tool_is_not_started_before_setup_has_run(home: Path) -> None:
    result = CliRunner().invoke(cli, ["claude"])
    assert result.exit_code != 0
    assert "otari setup" in result.output


def test_setup_stops_before_the_browser_where_the_gateway_has_not_registered_the_cli() -> None:
    class Client:
        def get(self, url: str, params: dict[str, str]) -> httpx.Response:
            assert params["client_id"] == "otari-cli"
            return httpx.Response(404, json={"detail": "Not Found"})

    with pytest.raises(otari_setup.SetupError, match="otari-cli"):
        otari_setup._require_cli_app(Client(), URL)  # type: ignore[arg-type]  # noqa: SLF001


def test_setup_defaults_to_the_hosted_otari(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OTARI_URL", raising=False)
    assert otari_setup._resolve_url(None) == "https://api.otari.ai"  # noqa: SLF001


class _RevokeClient:
    """A stand-in for httpx.Client that answers the revoke call, or fails the way a dead network does."""

    answer: int | None = 200
    revoked: list[str] = []

    def __init__(self, **_: object) -> None: ...
    def __enter__(self) -> "_RevokeClient":
        return self

    def __exit__(self, *_: object) -> None: ...
    def post(self, url: str, data: dict[str, str]) -> httpx.Response:
        self.revoked.append(data["token"])
        if self.answer is None:
            raise httpx.ConnectError("offline")
        return httpx.Response(self.answer)


@pytest.fixture
def revoking(monkeypatch: pytest.MonkeyPatch) -> type[_RevokeClient]:
    monkeypatch.setattr(_RevokeClient, "answer", 200)
    monkeypatch.setattr(_RevokeClient, "revoked", [])
    monkeypatch.setattr(httpx, "Client", _RevokeClient)
    return _RevokeClient


def test_logout_removes_what_setup_wrote(home: Path, revoking: type[_RevokeClient]) -> None:
    store = KeyStore(URL)
    store.save(KEY)
    item = otari_setup._configure_codex(URL, store, ["vendor/model"])  # noqa: SLF001
    otari_setup._write_manifest(URL, [item], "vendor/model")  # noqa: SLF001

    result = CliRunner().invoke(cli, ["logout"])

    assert result.exit_code == 0
    assert revoking.revoked == [KEY]
    assert "The key is revoked and removed from this machine." in result.output
    assert store.load() is None
    assert not item.files[0].exists()


@pytest.mark.parametrize("answer", [None, 500, 503])
def test_logout_does_not_claim_a_revoke_that_did_not_happen(
    home: Path, revoking: type[_RevokeClient], answer: int | None
) -> None:
    revoking.answer = answer
    store = KeyStore(URL)
    store.save(KEY)
    item = otari_setup._configure_codex(URL, store, ["vendor/model"])  # noqa: SLF001
    otari_setup._write_manifest(URL, [item], "vendor/model", manage_url=f"{URL}/keys")  # noqa: SLF001

    result = CliRunner().invoke(cli, ["logout"])

    assert result.exit_code == 0
    assert "is revoked" not in result.output
    assert "the revoke did not reach Otari" in result.output
    assert f"{URL}/keys" in result.output
    assert KEY not in result.output
    assert store.load() is None
    assert not item.files[0].exists()


def test_logout_uses_the_saved_setup_address_over_the_environment(
    home: Path, revoking: type[_RevokeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = KeyStore(URL)
    store.save(KEY)
    otari_setup._write_manifest(URL, [], "vendor/model")  # noqa: SLF001
    monkeypatch.setenv("OTARI_URL", "https://other.otari.example")

    result = CliRunner().invoke(cli, ["logout"])

    assert result.exit_code == 0, result.output
    assert revoking.revoked == [KEY]
    assert store.load() is None


def test_logout_warns_when_no_key_is_saved_for_the_setup_address(home: Path, revoking: type[_RevokeClient]) -> None:
    otari_setup._write_manifest(URL, [], "vendor/model")  # noqa: SLF001
    KeyStore("https://earlier.otari.example").save(KEY)
    [earlier] = (home / ".config" / "otari" / "keys").glob("*.key")

    result = CliRunner().invoke(cli, ["logout"])

    assert result.exit_code == 0, result.output
    assert revoking.revoked == []
    assert f"No key was saved for {URL}" in result.output
    assert f"A key for another address is still saved in {earlier}." in result.output
    assert "https://earlier.otari.example/keys" not in result.output


def test_logout_from_a_named_address_with_no_key_says_so(home: Path) -> None:
    result = CliRunner().invoke(cli, ["logout", "--url", URL])

    assert result.exit_code == 0, result.output
    assert f"No key was saved for {URL}" in result.output


def test_logout_names_a_key_left_for_another_address_by_its_file(home: Path) -> None:
    """The name under keys/ is not an address: ":" became "_" and the scheme is gone."""
    otari_setup._write_manifest(URL, [], "vendor/model")  # noqa: SLF001
    keys = home / ".config" / "otari" / "keys"
    keys.mkdir(parents=True)
    stray = keys / "localhost_8000.key"
    stray.write_text(KEY, encoding="utf-8")

    result = CliRunner().invoke(cli, ["logout"])

    assert result.exit_code == 0, result.output
    assert f"A key for another address is still saved in {stray}." in result.output
    assert "https://localhost_8000" not in result.output
    assert "localhost_8000/keys" not in result.output
    assert KEY not in result.output


class _BudgetClient:
    def __init__(self, remaining: float, limit: float, *, status: int = 200) -> None:
        self._limits = [{"scope": "api_token", "remaining_usd": remaining, "limit_usd": limit}]
        self._status = status

    def get(self, url: str, headers: dict[str, str]) -> httpx.Response:
        return httpx.Response(self._status, json={"limits": self._limits})


def test_the_amount_left_moves_after_one_small_request() -> None:
    line = otari_setup._limit_line(_BudgetClient(9.999988, 10), URL, KEY)  # type: ignore[arg-type]  # noqa: SLF001

    assert line == "$9.999988 of $10.00 left on this key"


def test_a_stored_key_with_another_limit_is_not_passed_off_as_the_one_asked_for() -> None:
    client = _BudgetClient(10, 10)

    assert "asked for $3.00" in (otari_setup._asks_for_other_key(client, URL, KEY, "3", False) or "")  # type: ignore[arg-type]  # noqa: SLF001
    assert otari_setup._asks_for_other_key(client, URL, KEY, "10", False) is None  # type: ignore[arg-type]  # noqa: SLF001
    assert otari_setup._asks_for_other_key(client, URL, KEY, "", False) is None  # type: ignore[arg-type]  # noqa: SLF001
    assert otari_setup._asks_for_other_key(client, URL, KEY, "", True) is not None  # type: ignore[arg-type]  # noqa: SLF001


@pytest.mark.parametrize("status", [408, 429, 500, 503])
def test_a_limit_that_could_not_be_read_because_of_the_server_asks_for_no_new_key(status: int) -> None:
    """Only a key that may not read its own limit needs replacing; a failing server needs a retry."""

    with pytest.raises(otari_setup.SetupError, match=f"answered HTTP {status}"):
        otari_setup._asks_for_other_key(_BudgetClient(10, 10, status=status), URL, KEY, "10", False)  # type: ignore[arg-type]  # noqa: SLF001


def test_a_limit_that_could_not_be_read_because_of_the_connection_asks_for_no_new_key() -> None:
    class _Dropped:
        def get(self, url: str, headers: dict[str, str]) -> httpx.Response:
            raise httpx.ConnectError("connection dropped")

    with pytest.raises(otari_setup.SetupError, match="Nothing was changed"):
        otari_setup._asks_for_other_key(_Dropped(), URL, KEY, "10", False)  # type: ignore[arg-type]  # noqa: SLF001


def test_a_key_that_may_not_read_its_limit_still_asks_for_a_new_one() -> None:
    assert otari_setup._asks_for_other_key(_BudgetClient(10, 10, status=403), URL, KEY, "10", False)  # type: ignore[arg-type]  # noqa: SLF001


class _Gateway:
    """A stand-in for httpx.Client that answers the routes `otari setup` and `otari status` read."""

    def __init__(
        self,
        *,
        key: str | None = KEY,
        limit: float | None = 10,
        spent: float = 0.5,
        models: tuple[str, ...] = ("z-ai/glm-5.3",),
        reads_limit: bool = True,
        budget_status: int = httpx.codes.OK,
        **_: object,
    ) -> None:
        self.key, self.limit, self.spent, self.models = key, limit, spent, models
        # False is a key without the usage:read scope, which the budget route refuses with a 403.
        self.reads_limit = reads_limit
        self.budget_status = budget_status
        self.calls: list[str] = []

    def __enter__(self) -> "_Gateway":
        return self

    def __exit__(self, *_: object) -> None: ...

    def get(self, url: str, headers: dict[str, str] | None = None, **_: object) -> httpx.Response:
        path = url.removeprefix(URL)
        self.calls.append(path)
        if headers is not None and headers.get("Authorization") != f"Bearer {self.key}":
            return httpx.Response(401, json={"detail": "bad key"})
        if path.endswith("/key/budget") and not self.reads_limit:
            return httpx.Response(403, json={"detail": "This key lacks the usage:read scope"})
        if path.endswith("/key/budget") and self.budget_status != httpx.codes.OK:
            return httpx.Response(self.budget_status, json={"detail": "try later"})
        if path.endswith("/key/budget"):
            limits = []
            if self.limit is not None:
                limits = [
                    {
                        "scope": "api_token",
                        "limit_usd": self.limit,
                        "used_usd": self.spent,
                        "remaining_usd": self.limit - self.spent,
                    }
                ]
            return httpx.Response(200, json={"limits": limits})
        if path.endswith("/key/usage/summary"):
            return httpx.Response(200, json={"totals": {"cost": self.spent}})
        if path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": model} for model in self.models]})
        return httpx.Response(404)

    def post(self, *_: object, **__: object) -> httpx.Response:
        return httpx.Response(200)


def _use_gateway(monkeypatch: pytest.MonkeyPatch, **options: object) -> None:
    monkeypatch.setattr(httpx, "Client", lambda **_: _Gateway(**options))  # type: ignore[arg-type]


class _CatalogGateway(_Gateway):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[Any] = [{"id": "vendor/coder"}, {"id": "vendor/model"}]
        self.status = 200

    def get(self, url: str, headers: dict[str, str] | None = None, **kwargs: object) -> httpx.Response:
        if headers and url.endswith("/models"):
            assert headers == {"Authorization": f"Bearer {self.key}"}
            if not self.status:
                raise httpx.ReadTimeout("offline")
            return httpx.Response(self.status, json={"data": self.rows})
        return super().get(url, headers, **kwargs)


@pytest.fixture
def catalog(monkeypatch: pytest.MonkeyPatch) -> _CatalogGateway:
    gateway = _CatalogGateway()
    monkeypatch.setattr(httpx, "Client", lambda **_: gateway)
    return gateway


def test_opencode_refresh_preserves_an_explicit_default_and_adds_new_coding_models(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway
) -> None:
    runner = CliRunner()
    catalog.rows = [{"id": f"older/{i}"} for i in range(10)] + [{"id": "my/default"}]
    args = ["setup", "--url", URL, "--tool", "opencode", "--model", "my/default", "--no-test", "--wait"]
    result = runner.invoke(cli, args)
    assert result.exit_code == 0, result.output
    config = home / ".config" / "otari" / "opencode.json"
    assert len(json.loads(config.read_text())["provider"]["otari"]["models"]) == 1
    if sys.platform != "win32":
        assert stat.S_IMODE(config.stat().st_mode) == 0o600
    catalog.rows = [
        {
            "id": "deepseek/deepseek-v4.1-flash-1214",
            "type": "chat",
            "pricing_source": "configured",
            "pricing": {
                "unit": "token",
                "input_price_per_million": 0.3,
                "output_price_per_million": 1.2,
                "cache_read_price_per_million": 0.03,
                "cache_write_price_per_million": 0,
            },
            "context_window": 1000000,
            "max_output_tokens": 32000,
            "architecture": {"input_modalities": ["image", "text", "unknown"], "output_modalities": ["text"]},
            "supported_parameters": ["tools", "reasoning"],
            "reasoning": {"supported_efforts": ["high", "{file:secret}"]},
        },
        {"id": "my/default"},
        {"id": "embedding", "type": "embedding"},
        {"id": "private", "private_only": True},
        {"id": "{env:SECRET}"},
        {"id": "foo/{file:secret}"},
        None,
    ]
    result = runner.invoke(cli, ["opencode", "--model", "otari/deepseek/deepseek-v4.1-flash-1214"])
    assert result.exit_code == 0, result.output
    assert launched[0][1][-2:] == ["--model", "otari/deepseek/deepseek-v4.1-flash-1214"]
    assert KEY not in config.read_text()
    document = json.loads(config.read_text())
    assert document["model"] == "otari/my/default"
    models = document["provider"]["otari"]["models"]
    assert list(models) == ["my/default", "deepseek/deepseek-v4.1-flash-1214"]
    assert models["deepseek/deepseek-v4.1-flash-1214"] == {
        "cost": {"input": 0.3, "output": 1.2, "cache_read": 0.03, "cache_write": 0},
        "limit": {"context": 1000000, "output": 32000},
        "modalities": {"input": ["text", "image"], "output": ["text"]},
        "reasoning": True,
        "tool_call": True,
        "attachment": True,
        "variants": {"high": {"reasoningEffort": "high"}},
    }
    catalog.rows = [{"id": "deepseek/deepseek-v4.1-flash-1214"}]
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    assert json.loads(config.read_text())["model"] == "otari/deepseek/deepseek-v4.1-flash-1214"


def test_opencode_omits_unknown_costs_limits_and_unsupported_tiers() -> None:
    pricing = {"unit": "token", "input_price_per_million": 1, "output_price_per_million": 2}
    rows: list[dict[str, Any]] = [
        {"id": "no-price", "pricing": pricing, "pricing_source": "none", "context_window": 12},
        {"id": "bad", "pricing": {**pricing, "input_price_per_million": False}, "architecture": "invalid"},
        {"id": "request", "pricing": {**pricing, "unit": "request"}, "max_output_tokens": 1},
        {"id": "tier", "pricing": {**pricing, "pricing_tiers": [{"min_input_tokens": 10}]}},
        {"id": "other", "pricing": {**pricing, "output_price_per_million": float("inf")}},
    ]
    tier = {"min_input_tokens": 200000, "input_price_per_million": 3}
    rows.append({"id": "long", "pricing": {**pricing, "pricing_tiers": [tier]}})
    models = json.loads(_opencode.configuration(URL, picker_models.chat_models(rows), []))["provider"]["otari"][
        "models"
    ]
    assert models.pop("long")["cost"]["context_over_200k"] == {"input": 3, "output": 2}
    assert all(value == {"variants": {}} for value in models.values())


@pytest.mark.parametrize("status", [401, 403, 200])
def test_opencode_does_not_reuse_a_revoked_or_empty_catalog(
    launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway, status: int
) -> None:
    runner = CliRunner()
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    catalog.status, catalog.rows = status, []
    assert runner.invoke(cli, ["opencode"]).exit_code != 0
    catalog.status = 503
    assert runner.invoke(cli, ["opencode"]).exit_code != 0
    assert len(launched) == 1


def test_opencode_offline_fallback_requires_the_same_gateway_key_and_file(
    launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway
) -> None:
    runner = CliRunner()
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    catalog.status = 0
    result = runner.invoke(cli, ["opencode"])
    assert result.exit_code == 0 and "last saved catalog" in result.output
    config = otari_setup._opencode_config()  # noqa: SLF001
    original = config.read_text()
    config.write_text(original + " ")
    assert runner.invoke(cli, ["opencode"]).exit_code != 0
    config.write_text(original)
    other = "https://another.otari.example"
    KeyStore(other).save(KEY)
    otari_setup.update_manifest(url=other)
    assert runner.invoke(cli, ["opencode"]).exit_code != 0
    otari_setup.update_manifest(url=URL)
    KeyStore(URL).save(NEW_KEY)
    catalog.key = NEW_KEY
    assert runner.invoke(cli, ["opencode"]).exit_code != 0
    assert len(launched) == 2


@pytest.mark.parametrize(
    ("version", "args", "expected"),
    [
        (b"1.17.12", ["run", "hi"], ["run", "hi"]),
        (b"opencode v2.5.1", [], ["--standalone"]),
        (b"2.5.1", ["models"], ["--standalone", "models"]),
        (b"2.5.1", ["run", "hi"], ["--standalone", "run", "hi"]),
        (b"2.5.1", ["--server=http://localhost"], ["--server=http://localhost"]),
        (b"2.5.1", ["--standalone"], ["--standalone"]),
        (b"2.5.1", ["service", "stop"], ["service", "stop"]),
    ],
)
def test_opencode_isolates_only_v2_sessions(
    monkeypatch: pytest.MonkeyPatch, version: bytes, args: list[str], expected: list[str]
) -> None:
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, version))
    assert _opencode.launch_args(_opencode.major_version("opencode"), args) == expected


def test_opencode_v1_disables_invented_efforts_only_for_reasoning_models() -> None:
    rows = {"new": {"reasoning": {"supported_efforts": ["high"]}}, "unknown": {}}
    models = json.loads(_opencode.configuration(URL, rows, [], major=1))["provider"]["otari"]["models"]
    assert models["new"]["variants"]["high"] == {"reasoningEffort": "high"}
    assert models["new"]["variants"]["low"] == {"disabled": True}
    assert models["unknown"]["variants"] == {}


def test_no_limit_is_a_line_of_its_own() -> None:
    line = otari_setup._limit_line(_Gateway(limit=None), URL, KEY)  # type: ignore[arg-type]  # noqa: SLF001

    assert line == "No spending limit on this key"


def test_the_approval_asks_for_no_limit_unless_one_is_given(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(otari_approval, "APPROVAL_TIMEOUT_SEC", 0.2)
    monkeypatch.setattr(otari_approval, "WAIT_TICK_SEC", 0.05)
    said: list[str] = []
    for limit in (None, "5"):
        with pytest.raises(otari_setup.SetupError, match="timed out"):
            otari_setup._approve(  # noqa: SLF001
                _Gateway(),  # type: ignore[arg-type]
                URL,
                limit=limit,
                expiration="30-days",
                open_browser=False,
                say=said.append,
                issuer=None,
            )
        links = [line for line in said if "/oauth/apps/authorize?" in line]
        assert ("limit=5" in links[-1]) is (limit == "5")
        assert "limit=" not in links[-1] or limit
    assert any("left." in line for line in said)


def test_a_denied_approval_is_not_reported_as_a_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(approval: otari_setup.Approval, onward: str, **_: object) -> tuple[object, str]:
        approval.params = {"error": "access_denied", "state": ""}
        approval.done.set()

        class Server:
            def shutdown(self) -> None: ...
            def server_close(self) -> None: ...

        return Server(), "http://127.0.0.1:1/callback"

    monkeypatch.setattr(otari_approval, "serve_callback", deny)
    monkeypatch.setattr(secrets, "token_urlsafe", lambda *_: "")
    with pytest.raises(otari_setup.SetupError, match="denied"):
        otari_setup._approve(  # noqa: SLF001
            _Gateway(),  # type: ignore[arg-type]
            URL,
            limit=None,
            expiration="30-days",
            open_browser=False,
            say=lambda *_: None,
            issuer=None,
        )


def test_status_without_a_stored_key_says_what_to_run(home: Path) -> None:
    result = CliRunner().invoke(cli, ["status", "--url", URL])

    assert result.exit_code == 1
    assert "Run: otari setup" in result.output


def test_status_reads_the_key_without_a_paid_request(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    KeyStore(URL).save(KEY)
    otari_setup._write_manifest(URL, [], None, expires_at="2099-01-01T00:00:00+00:00")  # noqa: SLF001
    _use_gateway(monkeypatch)

    result = CliRunner().invoke(cli, ["status"])

    assert result.exit_code == 0, result.output
    assert "$9.50 of $10.00 left" in result.output
    assert "Expires" in result.output
    assert KEY not in result.output


def test_status_json_is_one_object_and_never_holds_the_key(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    KeyStore(URL).save(KEY)
    otari_setup._write_manifest(URL, [], None)  # noqa: SLF001
    _use_gateway(monkeypatch, limit=None, spent=1.25)

    result = CliRunner().invoke(cli, ["status", "--json"])

    report = json.loads(result.output)
    assert result.exit_code == 0
    assert report["connected"] is True
    assert report["limit_usd"] is None
    assert report["spent_usd"] == 1.25
    assert KEY not in result.output


def test_status_exits_1_when_the_server_rejects_the_key(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    KeyStore(URL).save(KEY)
    otari_setup._write_manifest(URL, [], None, expires_at="2020-01-01T00:00:00+00:00")  # noqa: SLF001
    _use_gateway(monkeypatch, key="other")

    result = CliRunner().invoke(cli, ["status"])

    assert result.exit_code == 1
    assert "expired on 2020-01-01" in result.output
    assert "Run: otari setup" in result.output


def test_status_counts_a_key_that_may_not_read_its_limit_as_connected(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    KeyStore(URL).save(KEY)
    otari_setup._write_manifest(URL, [], None)  # noqa: SLF001
    _use_gateway(monkeypatch, reads_limit=False)

    result = CliRunner().invoke(cli, ["status", "--json"])

    report = json.loads(result.output)
    assert result.exit_code == 0, result.output
    assert report["connected"] is True
    assert report["limit_known"] is False
    assert report["problem"] is None


def _fresh_setup_args() -> list[str]:
    return ["setup", "--url", URL, "--tool", "claude-code", "--no-test", "--no-browser", "--wait"]


def test_setup_with_a_limit_stops_on_a_budget_answer_that_is_not_a_working_server(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 500 says nothing about the key's scopes, so it must not start a second approval."""
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch, budget_status=httpx.codes.INTERNAL_SERVER_ERROR)
    minted: list[object] = []
    monkeypatch.setattr(otari_setup, "_approve", lambda *a, **k: minted.append(1))
    monkeypatch.setattr(otari_setup, "_require_cli_app", lambda *_: None)

    result = CliRunner().invoke(cli, [*_fresh_setup_args(), "--limit", "10"])

    assert minted == []
    assert result.exception is None or isinstance(result.exception, SystemExit), result.output
    assert "answered HTTP 500" in result.output
    assert KeyStore(URL).load() == KEY


def test_setup_with_a_limit_and_a_key_that_cannot_read_it_asks_for_one_that_can(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch, reads_limit=False)
    minted: list[object] = []
    monkeypatch.setattr(otari_setup, "_require_cli_app", lambda *_: None)

    def approve(*_args: object, **_options: object) -> tuple[str, list[str], str]:
        minted.append(1)
        return NEW_KEY, ["inference:run"], ""

    monkeypatch.setattr(otari_setup, "_approve", approve)

    result = CliRunner().invoke(cli, [*_fresh_setup_args(), "--limit", "10"])

    assert minted == [1]
    assert "may not read its own limit" in result.output


def test_setup_again_with_a_working_key_mints_nothing(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch)
    minted: list[object] = []
    monkeypatch.setattr(otari_setup, "_approve", lambda *a, **k: minted.append(1))

    result = CliRunner().invoke(cli, _fresh_setup_args())

    assert result.exit_code == 0, result.output
    assert "Already connected" in result.output
    assert minted == []
    assert _settings_path(home).exists()
    assert str(_settings_path(home)) in result.output
    assert "Files rewritten" in result.output


def test_setup_again_asks_for_the_models_once(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    KeyStore(URL).save(KEY)
    gateway = _Gateway(models=("z-ai/glm-5.3", "moonshotai/kimi-k3"))
    monkeypatch.setattr(httpx, "Client", lambda **_: gateway)

    result = CliRunner().invoke(cli, _fresh_setup_args())

    assert result.exit_code == 0, result.output
    # One probe that Otari answers, one with the key, which also names the models the tools start on.
    assert gateway.calls.count("/api/v1/models") == 2
    assert otari_setup._read_manifest()["model"] == gateway.models[0]  # noqa: SLF001


def test_setup_names_itself_before_the_first_round_trip(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _Down(_Gateway):
        def get(self, url: str, headers: dict[str, str] | None = None, **_: object) -> httpx.Response:
            raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "Client", lambda **_: _Down())

    result = CliRunner().invoke(cli, _fresh_setup_args())

    assert result.exit_code != 0
    assert result.output.index("Otari setup") < result.output.index("Could not reach Otari")


def _settings_path(home: Path) -> Path:
    return home / ".claude" / "otari.json"


def test_setup_with_another_limit_asks_for_a_new_key(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    KeyStore(URL).save(KEY)
    gateway = _Gateway()
    monkeypatch.setattr(httpx, "Client", lambda **_: gateway)
    asked: list[object] = []

    def approve(*_: object, **kwargs: object) -> tuple[str, list[str], str]:
        asked.append(kwargs["limit"])
        gateway.key = NEW_KEY
        return NEW_KEY, [], ""

    monkeypatch.setattr(otari_setup, "_approve", approve)
    monkeypatch.setattr(otari_setup, "_require_cli_app", lambda *_: None)

    result = CliRunner().invoke(cli, [*_fresh_setup_args(), "--limit", "3"])

    assert result.exit_code == 0, result.output
    assert asked == ["3"]


def test_setup_key_adopts_a_piped_key_and_never_echoes_it(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_gateway(monkeypatch)
    monkeypatch.setattr(otari_setup, "_approve", lambda *a, **k: pytest.fail("no approval for an adopted key"))

    result = CliRunner().invoke(cli, [*_fresh_setup_args(), "--key"], input=KEY + "\n")

    assert result.exit_code == 0, result.output
    assert KeyStore(URL).load() == KEY
    assert KEY not in result.output
    assert "Already connected" not in result.output


def test_setup_key_adopts_a_key_that_may_not_read_its_limit(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_gateway(monkeypatch, reads_limit=False)

    result = CliRunner().invoke(cli, [*_fresh_setup_args(), "--key"], input=KEY + "\n")

    assert result.exit_code == 0, result.output
    assert KeyStore(URL).load() == KEY


def test_setup_with_a_limit_asks_for_a_new_key_when_the_stored_one_has_none(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    KeyStore(URL).save(KEY)
    gateway = _Gateway(limit=None)
    monkeypatch.setattr(httpx, "Client", lambda **_: gateway)
    asked: list[object] = []

    def approve(*_: object, **kwargs: object) -> tuple[str, list[str], str]:
        asked.append(kwargs["limit"])
        gateway.key = NEW_KEY
        return NEW_KEY, [], ""

    monkeypatch.setattr(otari_setup, "_approve", approve)
    monkeypatch.setattr(otari_setup, "_require_cli_app", lambda *_: None)

    result = CliRunner().invoke(cli, [*_fresh_setup_args(), "--limit", "20"])

    assert result.exit_code == 0, result.output
    assert "has no limit" in result.output
    assert asked == ["20"]


def test_logout_removes_the_files_of_every_earlier_setup(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = KeyStore(URL)
    store.save(KEY)
    first = otari_setup._configure_claude_code(URL, store, ["vendor/model"])  # noqa: SLF001
    otari_setup._write_manifest(URL, [first], "vendor/model")  # noqa: SLF001
    second = otari_setup._configure_codex(URL, store, ["vendor/model"])  # noqa: SLF001
    otari_setup._write_manifest(URL, [second], "vendor/model")  # noqa: SLF001
    _use_gateway(monkeypatch)

    result = CliRunner().invoke(cli, ["logout"])

    assert result.exit_code == 0, result.output
    assert not first.files[0].exists()
    assert not second.files[0].exists()


@pytest.mark.parametrize(
    "issuer", ["https://api.otari.example", "https://API.otari.example:443", "https://api.otari.example/"]
)
def test_an_approval_from_the_same_origin_spelled_another_way_is_accepted(issuer: str) -> None:
    assert otari_approval._same_origin(issuer, URL)  # noqa: SLF001
    assert otari_approval._same_origin(URL, issuer)  # noqa: SLF001
    assert otari_approval._same_origin(issuer, "https://api.otari.example:443/")  # noqa: SLF001


def test_the_approval_accepts_its_gateway_named_with_the_default_port(monkeypatch: pytest.MonkeyPatch) -> None:
    def approve(approval: otari_setup.Approval, onward: str, **_: object) -> tuple[object, str]:
        approval.params = {"code": "c", "state": "", "iss": "https://api.otari.example"}
        approval.done.set()

        class Server:
            def shutdown(self) -> None: ...
            def server_close(self) -> None: ...

        return Server(), "http://127.0.0.1:1/callback"

    class Client:
        def post(self, *_: object, **__: object) -> httpx.Response:
            return httpx.Response(200, json={"access_token": KEY, "scope": "inference:run"})

    monkeypatch.setattr(otari_approval, "serve_callback", approve)
    monkeypatch.setattr(secrets, "token_urlsafe", lambda *_: "")
    key, _scopes, _manage = otari_setup._approve(  # noqa: SLF001
        Client(),  # type: ignore[arg-type]
        "https://api.otari.example:443",
        limit=None,
        expiration="30-days",
        open_browser=False,
        say=lambda *_: None,
        issuer=None,
    )

    assert key == KEY


def _approve_from(monkeypatch: pytest.MonkeyPatch, sender: str, issuer: str | None) -> str:
    def approve(approval: otari_setup.Approval, onward: str, **_: object) -> tuple[object, str]:
        approval.params = {"code": "c", "state": "", "iss": sender}
        approval.done.set()

        class Server:
            def shutdown(self) -> None: ...
            def server_close(self) -> None: ...

        return Server(), "http://127.0.0.1:1/callback"

    class Client:
        def post(self, *_: object, **__: object) -> httpx.Response:
            return httpx.Response(200, json={"access_token": KEY, "scope": "inference:run"})

    monkeypatch.setattr(otari_approval, "serve_callback", approve)
    monkeypatch.setattr(secrets, "token_urlsafe", lambda *_: "")
    key, _scopes, _manage = otari_setup._approve(  # noqa: SLF001
        Client(),  # type: ignore[arg-type]
        "https://api.otari.example",
        limit=None,
        expiration="30-days",
        open_browser=False,
        say=lambda *_: None,
        issuer=issuer,
    )
    return key


def test_an_approval_from_the_issuer_the_gateway_names_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    # otari.ai serves its US API at api.otari.ai and signs approvals as otari.ai.
    assert _approve_from(monkeypatch, "https://otari.example", "https://otari.example") == KEY


def test_an_approval_from_neither_the_issuer_nor_the_gateway_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(otari_setup.SetupError, match=r"came from https://evil\.example, not https://otari\.example"):
        _approve_from(monkeypatch, "https://evil.example", "https://otari.example")


def test_a_named_issuer_replaces_the_gateway_as_the_expected_sender(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(otari_setup.SetupError, match="Nothing was stored"):
        _approve_from(monkeypatch, "https://api.otari.example", "https://otari.example")


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"issuer": "https://otari.example"}, "https://otari.example"),
        ({"issuer": ""}, URL),
        ({"issuer": "otari.example"}, URL),
        ({"issuer": "http://otari.example"}, URL),
        ({"issuer": 42}, URL),
        ({}, URL),
        (None, URL),
    ],
)
def test_the_app_check_reports_the_issuer_approvals_come_from(body: object, expected: str) -> None:
    class Client:
        def get(self, *_: object, **__: object) -> httpx.Response:
            return httpx.Response(200, json=body) if body is not None else httpx.Response(200, text="not json")

    assert otari_setup._require_cli_app(Client(), URL) == expected  # type: ignore[arg-type]  # noqa: SLF001


def test_a_local_gateway_may_name_an_http_issuer() -> None:
    class Client:
        def get(self, *_: object, **__: object) -> httpx.Response:
            return httpx.Response(200, json={"issuer": "http://localhost:5173"})

    issuer = otari_setup._require_cli_app(Client(), "http://localhost:8110")  # type: ignore[arg-type]  # noqa: SLF001
    assert issuer == "http://localhost:5173"


@pytest.mark.parametrize(
    "issuer", ["", "http://api.otari.example", "https://api.otari.example:8443", "https://evil.example"]
)
def test_an_approval_from_another_origin_is_refused(issuer: str) -> None:
    assert not otari_approval._same_origin(issuer, URL)  # noqa: SLF001


def test_setup_key_refuses_a_key_the_server_rejects(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_gateway(monkeypatch, key="someone-elses")

    result = CliRunner().invoke(cli, [*_fresh_setup_args(), "--key"], input="otk_v1_us_wrong\n")

    assert result.exit_code != 0
    assert "did not accept that key" in result.output
    assert "otk_v1_us_wrong" not in result.output
    assert KeyStore(URL).load() is None


def test_logout_lists_each_file_it_removes(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = KeyStore(URL)
    store.save(KEY)
    item = otari_setup._configure_codex(URL, store, ["vendor/model"])  # noqa: SLF001
    otari_setup._write_manifest(URL, [item], "vendor/model")  # noqa: SLF001
    _use_gateway(monkeypatch)

    result = CliRunner().invoke(cli, ["logout"])

    assert result.exit_code == 0
    listed = [line.strip() for line in result.output.splitlines() if line.startswith("  ") and line.strip()]
    assert str(item.files[0]) in listed
    assert str(otari_setup._manifest_path()) in listed  # noqa: SLF001
    assert any(line.endswith(".key") for line in listed)


class _Pi:
    """Stands in for the `pi` CLI: installs and removes packages in its settings the way pi does."""

    def __init__(self, pi_dir: Path) -> None:
        self.pi_dir = pi_dir
        self.argvs: list[list[str]] = []
        self.inputs: list[object] = []
        self.failing: set[str] = set()
        self.latest = "0.11.0"

    def have(self, source: str, version: str) -> None:
        self._settings_add(source)
        self._package(version)

    def _settings_add(self, source: str) -> None:
        path = self.pi_dir / "settings.json"
        settings = json.loads(path.read_text()) if path.exists() else {}
        settings.setdefault("packages", []).append(source)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings))

    def _package(self, version: str | None) -> None:
        package = self.pi_dir / "npm" / "node_modules" / "@mozilla-ai" / "pi-otari" / "package.json"
        if version is None:
            package.unlink()
            return
        package.parent.mkdir(parents=True, exist_ok=True)
        package.write_text(json.dumps({"version": version}))

    def __call__(self, argv: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        if argv[1:] == ["debug", "models", "--bundled"]:
            raise FileNotFoundError
        self.argvs.append(list(argv))
        self.inputs.append(options.get("input"))
        if argv[1] in self.failing:
            return subprocess.CompletedProcess(argv, 1, "", "npm error network unreachable")
        if argv[:2] == ["pi", "install"]:
            self.have(argv[2], self.latest)
        elif argv[:2] == ["pi", "update"]:
            self._package(self.latest)
        elif argv[:2] == ["pi", "remove"]:
            path = self.pi_dir / "settings.json"
            settings = json.loads(path.read_text())
            settings["packages"].remove(argv[2])
            path.write_text(json.dumps(settings))
            self._package(None)
        return subprocess.CompletedProcess(argv, 0, "", "")


@pytest.fixture
def pi(home: Path, monkeypatch: pytest.MonkeyPatch) -> _Pi:
    fake = _Pi(home / "pi")
    monkeypatch.setattr(otari_routing, "_run", fake)
    monkeypatch.setattr(subprocess, "run", fake)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    _use_gateway(monkeypatch, models=("alibaba/qwen3-coder", "google/gemma4"))
    KeyStore(URL).save(KEY)
    return fake


def _setup(*tools: str) -> list[str]:
    return [
        "setup",
        "--url",
        URL,
        "--no-test",
        "--no-browser",
        "--wait",
        *[arg for tool in tools for arg in ("--tool", tool)],
    ]


def test_setup_gives_pi_the_otari_provider_and_logout_takes_it_back(home: Path, pi: _Pi) -> None:
    result = CliRunner().invoke(cli, _setup("pi"))

    assert result.exit_code == 0, result.output
    assert pi.argvs == [["pi", "install", otari_setup.PI_OTARI]]
    assert all(given == "" for given in pi.inputs), "pi waits forever on an open stdin"
    assert "Pi" in result.output
    assert "otari pi" in result.output
    assert "Pi           not set up yet" not in result.output
    assert KEY not in result.output

    # Neither another tool's setup nor pi's own again forgets what was installed, or installs it twice.
    assert CliRunner().invoke(cli, _setup("claude-code")).exit_code == 0
    assert CliRunner().invoke(cli, _setup("pi")).exit_code == 0
    assert pi.argvs == [["pi", "install", otari_setup.PI_OTARI]]

    result = CliRunner().invoke(cli, ["logout"])

    assert result.exit_code == 0, result.output
    assert pi.argvs[-1] == ["pi", "remove", otari_setup.PI_OTARI]
    assert not otari_setup._pi_otari_present()  # noqa: SLF001


def test_setup_and_logout_leave_a_pi_otari_the_user_already_had(home: Path, pi: _Pi) -> None:
    pi.have(f"{otari_setup.PI_OTARI}@0.9.3", "0.9.3")

    assert CliRunner().invoke(cli, _setup("pi")).exit_code == 0
    assert CliRunner().invoke(cli, _setup("pi")).exit_code == 0
    result = CliRunner().invoke(cli, ["logout"])

    assert result.exit_code == 0, result.output
    assert pi.argvs == []
    assert otari_setup._pi_otari_present()  # noqa: SLF001


@pytest.mark.parametrize("version", ["0.8.0", "0.10.1"])
def test_setup_updates_an_old_pi_otari_but_logout_does_not_remove_it(home: Path, pi: _Pi, version: str) -> None:
    pi.have(otari_setup.PI_OTARI, version)

    assert CliRunner().invoke(cli, _setup("pi")).exit_code == 0
    assert pi.argvs == [["pi", "update", otari_setup.PI_OTARI]]
    assert CliRunner().invoke(cli, ["logout"]).exit_code == 0

    assert ["pi", "remove", otari_setup.PI_OTARI] not in pi.argvs


@pytest.mark.parametrize("manifest", [None, "{}", "{invalid"])
def test_pi_does_not_update_or_warn_about_an_unknown_version(
    pi: _Pi, pi_launched: list[tuple[str, list[str], dict[str, str]]], manifest: str | None
) -> None:
    pi.have(otari_setup.PI_OTARI, "0.11.0")
    path = pi.pi_dir / "npm" / "node_modules" / "@mozilla-ai" / "pi-otari" / "package.json"
    if manifest is None:
        path.unlink()
    else:
        path.write_text(manifest)
    runner = CliRunner()
    for args in (_setup("pi"), _setup("pi"), ["pi"]):
        result = runner.invoke(cli, args)
        assert result.exit_code == 0, result.output
        assert "extra models" not in result.output
    assert pi_launched and not pi.argvs


def test_rejected_setup_leaves_the_existing_pi_extension_alone(pi: _Pi, monkeypatch: pytest.MonkeyPatch) -> None:
    pi.have(otari_setup.PI_OTARI, "0.10.1")

    def reject(*args: Any, **kwargs: Any) -> None:
        raise otari_setup.SetupError("Could not save settings")

    monkeypatch.setattr(otari_setup, "_write_manifest", reject)
    result = CliRunner().invoke(cli, _setup("pi"))
    assert result.exit_code != 0 and "Could not save settings" in result.output
    assert not pi.argvs
    assert pi_otari_version() == (0, 10, 1)


def test_pi_update_cannot_undo_a_successful_setup(pi: _Pi, monkeypatch: pytest.MonkeyPatch) -> None:
    pi.have(otari_setup.PI_OTARI, "0.10.1")

    def unavailable(argv: list[str]) -> None:
        assert argv == ["pi", "update", otari_setup.PI_OTARI]
        assert "pi" in read_manifest()
        raise FileNotFoundError

    monkeypatch.setattr(otari_setup, "run_tool", unavailable)
    result = CliRunner().invoke(cli, _setup("pi"))
    assert result.exit_code == 0, result.output
    assert "pi update" in result.output and "pi" in read_manifest()


def test_setup_warns_when_pi_update_leaves_an_old_version(pi: _Pi) -> None:
    pi.latest = "0.10.1"
    pi.have(otari_setup.PI_OTARI, pi.latest)
    result = CliRunner().invoke(cli, _setup("pi"))
    assert result.exit_code == 0, result.output
    assert "0.11.0" in result.output and "pi update" in result.output
    assert pi.argvs == [["pi", "update", otari_setup.PI_OTARI]]


def test_setup_does_not_update_pi_when_it_cannot_check_the_pin(pi: _Pi) -> None:
    pi.have(otari_setup.PI_OTARI, "0.10.1")
    path = pi.pi_dir / "settings.json"
    path.write_text("{invalid")

    result = CliRunner().invoke(cli, _setup("pi"))

    assert result.exit_code == 0, result.output
    assert "0.11.0" in result.output
    assert path.read_text() == "{invalid" and not pi.argvs


def test_setup_preserves_a_pi_package_pin_with_extension_settings(pi: _Pi) -> None:
    pi.have(otari_setup.PI_OTARI, "0.10.1")
    path = pi.pi_dir / "settings.json"
    original = json.dumps({"packages": [{"source": f"{otari_setup.PI_OTARI}@0.10.1", "extensions": ["*"]}]})
    path.write_text(original)
    result = CliRunner().invoke(cli, _setup("pi"))
    assert result.exit_code == 0, result.output
    assert "version pin" in result.output and "0.11.0" in result.output
    assert path.read_text() == original and not pi.argvs


def test_a_failed_update_still_leaves_pi_ready_and_logout_still_removes_what_setup_installed(
    home: Path, pi: _Pi, monkeypatch: pytest.MonkeyPatch
) -> None:
    # pi can install a stale copy from npm's cache, so a fresh install may need the update too.
    real = pi.have
    monkeypatch.setattr(pi, "have", lambda source, _: real(source, "0.7.3"))
    pi.failing = {"update"}

    result = CliRunner().invoke(cli, _setup("pi"))

    assert result.exit_code == 0, result.output
    assert "pi update" in result.output
    assert "otari pi" in result.output
    assert CliRunner().invoke(cli, ["logout"]).exit_code == 0
    assert pi.argvs[-1] == ["pi", "remove", otari_setup.PI_OTARI]


def test_logout_says_so_when_pi_would_not_remove_pi_otari(home: Path, pi: _Pi) -> None:
    assert CliRunner().invoke(cli, _setup("pi")).exit_code == 0
    pi.failing = {"remove"}

    result = CliRunner().invoke(cli, ["logout"])

    assert result.exit_code == 0, result.output
    assert f"pi remove {otari_setup.PI_OTARI}" in result.output
    assert "Removed pi-otari" not in result.output


def test_setup_without_tool_options_sets_up_pi_when_it_is_installed(home: Path, pi: _Pi) -> None:
    result = CliRunner().invoke(cli, ["setup", "--url", URL, "--no-test", "--no-browser", "--wait"])

    assert result.exit_code == 0, result.output
    assert ["pi", "install", otari_setup.PI_OTARI] in pi.argvs


def test_a_failed_pi_install_is_reported_and_the_other_tools_still_set_up(home: Path, pi: _Pi) -> None:
    pi.failing = {"install"}

    result = CliRunner().invoke(cli, _setup("claude-code", "pi"))

    assert result.exit_code == 0, result.output
    assert "network unreachable" in result.output
    assert _settings_path(home).exists()
    assert "pi" not in json.loads(otari_setup._manifest_path().read_text())  # noqa: SLF001


@pytest.fixture
def pi_launched(pi: _Pi, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[str], dict[str, str]]]:
    otari_setup._write_manifest(URL, [], "alibaba/qwen3-coder")  # noqa: SLF001
    calls: list[tuple[str, list[str], dict[str, str]]] = []
    monkeypatch.setattr(otari_setup, "_exec", lambda binary, argv, env: calls.append((binary, argv, env)))
    return calls


def test_otari_pi_names_only_coding_models_by_default(
    pi: _Pi, pi_launched: list[tuple[str, list[str], dict[str, str]]]
) -> None:
    pi.have(otari_setup.PI_OTARI, "0.9.1")

    result = CliRunner().invoke(cli, ["pi", "-p", "hi"])

    assert result.exit_code == 0, result.output
    assert "otari setup --tool pi" in result.stderr
    assert not pi.argvs
    binary, argv, env = pi_launched[0]
    assert (binary, argv) == ("pi", ["pi", "-p", "hi"])
    assert env["OTARI_MODELS"] == "alibaba/qwen3-coder"
    assert env["OTARI_BASE_URL"] == f"{URL}/api/v1"
    assert env["OTARI_API_KEY"] == KEY


def test_otari_pi_also_names_a_routing_candidate_the_list_left_out(
    pi: _Pi, pi_launched: list[tuple[str, list[str], dict[str, str]]]
) -> None:
    pi.have(otari_setup.PI_OTARI, "0.9.1")
    otari_setup.update_manifest(routing={"pi": {"candidates": {"vendor/extra": "hard", "google/gemma4": "simple"}}})

    assert CliRunner().invoke(cli, ["pi"]).exit_code == 0
    assert pi_launched[0][2]["OTARI_MODELS"] == "alibaba/qwen3-coder,vendor/extra,google/gemma4"


def test_otari_pi_keeps_the_models_the_user_named(
    pi: _Pi, pi_launched: list[tuple[str, list[str], dict[str, str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    pi.have(otari_setup.PI_OTARI, "0.9.1")
    monkeypatch.setenv("OTARI_MODELS", "google/gemma4")

    assert CliRunner().invoke(cli, ["pi"]).exit_code == 0
    assert pi_launched[0][2]["OTARI_MODELS"] == "google/gemma4"


def test_otari_pi_without_pi_otari_says_how_to_fix_it_instead_of_starting_an_empty_pi(
    pi: _Pi, pi_launched: list[tuple[str, list[str], dict[str, str]]]
) -> None:
    result = CliRunner().invoke(cli, ["pi"])

    assert result.exit_code != 0
    assert "pi-otari" in result.output
    assert "otari setup" in result.output
    assert pi_launched == []


class _ChatClient:
    """Answers the test request: refuses `reasoning_effort` with `refusal` when set, then replies."""

    def __init__(self, refusal: tuple[int, str] | None = None) -> None:
        self.refusal = refusal
        self.bodies: list[dict[str, object]] = []

    def post(self, url: str, *, json: dict[str, object], **_: object) -> httpx.Response:
        self.bodies.append(dict(json))
        if self.refusal is not None and "reasoning_effort" in json:
            return httpx.Response(self.refusal[0], json={"detail": self.refusal[1]})
        reply = {"choices": [{"message": {"content": "The setup worked."}}]}
        return httpx.Response(200, json=reply, headers={"otari-request-id": "r1"})

    def get(self, url: str, **_: object) -> httpx.Response:
        return httpx.Response(200, json={"cost_usd": 0.0001})


def test_a_dropped_connection_while_polling_the_cost_leaves_the_cost_out() -> None:
    class _Drops(_ChatClient):
        def get(self, url: str, **_: object) -> httpx.Response:
            raise httpx.ReadError("connection dropped")

    result = otari_setup._test_request(_Drops(), URL, KEY, "some/model")  # type: ignore[arg-type]  # noqa: SLF001

    assert result.ok
    assert result.cost_usd is None


@pytest.mark.parametrize("body", [{}, {"choices": []}, {"choices": [{}]}, {"choices": "none"}, ["not", "an", "object"]])
def test_a_reply_without_the_expected_shape_is_a_failed_test_request(body: object) -> None:
    class _Odd(_ChatClient):
        def post(self, url: str, *, json: dict[str, object], **_: object) -> httpx.Response:
            return httpx.Response(200, json=body)

    result = otari_setup._test_request(_Odd(), URL, KEY, "some/model")  # type: ignore[arg-type]  # noqa: SLF001

    assert not result.ok
    assert "not with a reply this command can read" in (result.error or "")


class _Answers:
    def __init__(self, status: int | None) -> None:
        self.status = status

    def get(self, url: str, **_: object) -> httpx.Response:
        if self.status is None:
            raise httpx.ConnectError("connection dropped")
        return httpx.Response(self.status, json={"data": [{"id": "vendor/model"}]})


def test_only_a_401_means_the_stored_key_is_dead() -> None:
    assert otari_setup._served(_Answers(401), URL, KEY) is None  # type: ignore[arg-type]  # noqa: SLF001
    assert otari_setup._served(_Answers(200), URL, KEY) == [{"id": "vendor/model"}]  # type: ignore[arg-type]  # noqa: SLF001


@pytest.mark.parametrize("status", [429, 500, 502, 503, None])
def test_a_gateway_in_trouble_is_unreachable_not_a_dead_key(status: int | None) -> None:
    with pytest.raises(otari_setup.SetupError) as raised:
        otari_setup._served(_Answers(status), URL, KEY)  # type: ignore[arg-type]  # noqa: SLF001

    assert raised.value.reason == "unreachable"


@pytest.mark.parametrize("status", [429, 503])
def test_a_rerun_on_a_struggling_gateway_mints_no_new_key(
    home: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    store = KeyStore(URL)
    store.save(KEY)

    class _Struggling(_Gateway):
        def get(self, url: str, headers: dict[str, str] | None = None, **_: object) -> httpx.Response:
            if headers is not None and url.endswith("/models"):
                return httpx.Response(status, json={"detail": "try later"})
            return super().get(url, headers=headers)

    monkeypatch.setattr(httpx, "Client", lambda **_: _Struggling())
    approved: list[object] = []
    monkeypatch.setattr(otari_setup, "_approve", lambda *a, **k: approved.append(k))

    result = CliRunner().invoke(cli, _fresh_setup_args())

    assert result.exit_code == 5, result.output
    assert approved == []
    assert store.load() == KEY


def test_the_test_request_asks_for_the_lowest_reasoning_every_model_takes() -> None:
    client = _ChatClient()

    result = otari_setup._test_request(client, URL, KEY, "alibaba/qwen3.6")  # type: ignore[arg-type]  # noqa: SLF001

    assert result.ok
    assert [body.get("reasoning_effort") for body in client.bodies] == ["low"]


@pytest.mark.parametrize(
    "refusal",
    [
        (400, "reasoning_effort 'none' is not supported by this model"),
        (400, "Check the model name and parameters."),
        (422, ""),
    ],
)
def test_a_model_that_refuses_the_reasoning_setting_is_asked_again_without_it(refusal: tuple[int, str]) -> None:
    client = _ChatClient(refusal=refusal)

    result = otari_setup._test_request(client, URL, KEY, "some/model")  # type: ignore[arg-type]  # noqa: SLF001

    assert result.ok
    assert result.reply == "The setup worked."
    assert ["reasoning_effort" in body for body in client.bodies] == [True, False]


def test_when_both_attempts_fail_the_second_error_is_shown() -> None:
    class _Refuses(_ChatClient):
        def post(self, url: str, *, json: dict[str, object], **_: object) -> httpx.Response:
            self.bodies.append(dict(json))
            return httpx.Response(400, json={"detail": f"attempt {len(self.bodies)}"})

    client = _Refuses()

    result = otari_setup._test_request(client, URL, KEY, "some/model")  # type: ignore[arg-type]  # noqa: SLF001

    assert not result.ok
    assert result.error == "attempt 2"


@pytest.mark.parametrize("code", [401, 402, 403, 404, 429, 500, 503])
def test_other_refusals_are_reported_without_a_second_request(code: int) -> None:
    client = _ChatClient(refusal=(code, "Refused"))

    result = otari_setup._test_request(client, URL, KEY, "some/model")  # type: ignore[arg-type]  # noqa: SLF001

    assert not result.ok
    assert result.error == "Refused"
    assert len(client.bodies) == 1


# --------------------------------------------------------------------------- setup without a terminal

LINK = "https://api.otari.example/api/v1/oauth/apps/authorize?client_id=otari-cli&state=abc"


def _later(minutes: float = 4) -> str:
    return (datetime.now(UTC) + timedelta(minutes=minutes)).isoformat(timespec="seconds")


WAITER_PID = 424242


class _Waiter:
    """Stands in for the detached setup process: alive until it is told how it ended."""

    def __init__(self, exit_code: int | None = None, pid: int = WAITER_PID) -> None:
        self.pid = pid
        self._exit_code = exit_code

    def poll(self) -> int | None:
        return self._exit_code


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


def _published(
    link: str, pid: int, op: str = "setup", base: str = URL, amount: str | None = None, expires: str | None = None
) -> None:
    """Write the pending record a live waiter publishes, taking its lock as that waiter does."""
    _hold_waiter_lock()
    record = otari_approval.waiter_record(op, base, amount, pid)  # noqa: SLF001
    record["url"] = link
    record["expires_at"] = expires or _later()
    otari_setup._write_private(otari_setup._pending_path(), json.dumps(record))  # noqa: SLF001


def _detach(monkeypatch: pytest.MonkeyPatch, child: _Waiter, on_start: Any = None) -> list[tuple[list[str], Any]]:
    calls: list[tuple[list[str], Any]] = []

    def popen(argv: list[str], **options: Any) -> _Waiter:
        calls.append((list(argv), options))
        if on_start is not None:
            on_start()
        return child

    monkeypatch.setattr(subprocess, "Popen", popen)
    return calls


def test_setup_without_a_terminal_prints_the_link_and_returns_at_once(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    calls = _detach(monkeypatch, _Waiter(), lambda: _published(LINK, WAITER_PID))
    started = time.monotonic()

    result = CliRunner().invoke(cli, ["setup", "--url", URL])

    assert result.exit_code == 0, result.output
    assert time.monotonic() - started < otari_approval.WAITER_LINK_TIMEOUT_SEC  # noqa: SLF001
    assert LINK in result.output
    assert "Setup finishes in the background" in result.output
    assert "otari status" in result.output
    argv, options = calls[0]
    assert argv[1:5] == ["-m", "otari_agent.cli", "setup", "--wait"]
    assert argv[argv.index("--url") + 1] == URL
    if sys.platform == "win32":
        assert options["creationflags"] & subprocess.DETACHED_PROCESS
        assert options["creationflags"] & subprocess.CREATE_NEW_PROCESS_GROUP
        assert "start_new_session" not in options
    else:
        assert options["start_new_session"] is True
        assert "creationflags" not in options
    assert options["stdin"] is subprocess.DEVNULL
    # The caller did none of the setup work itself: the detached process owns it.
    assert not otari_setup._read_manifest()  # noqa: SLF001


def test_setup_without_a_terminal_prints_one_pending_object_for_json(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    expires = _later()
    _detach(monkeypatch, _Waiter(), lambda: _published(LINK, WAITER_PID, expires=expires))

    result = CliRunner().invoke(cli, ["setup", "--url", URL, "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "ok": True,
        "status": "pending",
        "approval_url": LINK,
        "expires_at": expires,
        "next": "otari status",
    }


def test_a_pending_approval_is_printed_again_and_starts_no_second_waiter(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    _published(LINK, os.getpid())
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("a second waiter was started"))

    result = CliRunner().invoke(cli, ["setup", "--url", URL])

    assert result.exit_code == 0, result.output
    assert LINK in result.output
    assert "Setup finishes in the background" in result.output


def test_a_waiter_that_dies_before_the_link_shows_its_log_and_the_next_command(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    def start() -> None:
        otari_setup.log_path().parent.mkdir(parents=True, exist_ok=True)  # noqa: SLF001
        otari_setup.log_path().write_text(  # noqa: SLF001
            "Otari setup  https://api.otari.example\n✗ Could not reach Otari at https://api.otari.example.\n",
            encoding="utf-8",
        )

    _detach(monkeypatch, _Waiter(exit_code=1), start)

    result = CliRunner().invoke(cli, ["setup", "--url", URL])

    assert result.exit_code == 1
    assert "Could not reach Otari" in result.output
    assert "Run: otari setup" in result.output


def test_a_waiter_that_finishes_without_an_approval_reports_what_it_found(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    def start() -> None:
        otari_setup._finish_waiter(ok=True, reason=None, message=f"Already connected to {URL}.")  # noqa: SLF001

    _detach(monkeypatch, _Waiter(exit_code=0), start)

    result = CliRunner().invoke(cli, ["setup", "--url", URL])

    assert result.exit_code == 0, result.output
    assert f"Already connected to {URL}" in result.output


def test_a_waiter_that_has_not_published_a_link_yet_is_left_running(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    monkeypatch.setattr(otari_approval, "WAITER_LINK_TIMEOUT_SEC", 0.2)
    _detach(monkeypatch, _Waiter())

    result = CliRunner().invoke(cli, ["setup", "--url", URL])

    assert result.exit_code == 0, result.output
    assert "still starting in the background" in result.output
    assert "otari status" in result.output


def test_an_adopted_key_is_read_here_and_never_handed_to_a_waiter(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_gateway(monkeypatch)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("a piped key needs no waiter"))

    result = CliRunner().invoke(
        cli, ["setup", "--url", URL, "--tool", "claude-code", "--no-test", "--no-browser", "--key"], input=KEY + "\n"
    )

    assert result.exit_code == 0, result.output
    assert KeyStore(URL).load() == KEY


def test_a_terminal_waits_unless_no_wait_asks_otherwise(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Terminal:
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(sys, "stdout", _Terminal())
    assert not otari_setup._detaches(wait=False, no_wait=False)  # noqa: SLF001
    assert otari_setup._detaches(wait=False, no_wait=True)  # noqa: SLF001
    assert not otari_setup._detaches(wait=True, no_wait=True)  # noqa: SLF001
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    assert otari_setup._detaches(wait=False, no_wait=False)  # noqa: SLF001
    assert not otari_setup._detaches(wait=True, no_wait=False)  # noqa: SLF001


def test_the_waiter_publishes_the_link_before_it_waits(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    published: dict[str, Any] = {}

    def approve(*_: object, **kwargs: object) -> tuple[str, list[str], str]:
        record = kwargs["record_link"]
        assert callable(record)
        record(LINK, "2099-01-01T00:00:00+00:00")
        published.update(json.loads(otari_setup._pending_path().read_text()))  # noqa: SLF001
        raise otari_setup.SetupError("Approval timed out.", reason="timeout")

    _use_gateway(monkeypatch)
    monkeypatch.setattr(otari_setup, "_require_cli_app", lambda *_: None)
    monkeypatch.setattr(otari_setup, "_approve", approve)

    result = CliRunner().invoke(cli, _fresh_setup_args())

    assert result.exit_code != 0
    assert published["url"] == LINK
    assert published["pid"] == os.getpid()
    assert published["expires_at"] == "2099-01-01T00:00:00+00:00"


def test_the_waiter_records_how_the_setup_ended(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_gateway(monkeypatch, key=NEW_KEY)
    monkeypatch.setattr(otari_setup, "_require_cli_app", lambda *_: None)
    monkeypatch.setattr(otari_setup, "_approve", lambda *a, **k: ("otk_v1_us_new-key", [], ""))

    result = CliRunner().invoke(cli, _fresh_setup_args())

    assert result.exit_code == 0, result.output
    last = json.loads(otari_setup.result_path().read_text())  # noqa: SLF001
    assert last["ok"] is True
    assert last["reason"] is None
    assert last["next"] == "otari status"
    assert last["finished_at"]
    assert not otari_setup._pending_path().exists()  # noqa: SLF001


def test_the_waiter_records_a_failure_with_its_reason_and_next_command(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Down(_Gateway):
        def get(self, url: str, headers: dict[str, str] | None = None, **_: object) -> httpx.Response:
            raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "Client", lambda **_: _Down())

    result = CliRunner().invoke(cli, _fresh_setup_args())

    assert result.exit_code != 0
    last = json.loads(otari_setup.result_path().read_text())  # noqa: SLF001
    assert last["ok"] is False
    assert last["reason"] == "unreachable"
    assert last["next"] == "otari setup"


def test_status_shows_only_the_pending_approval_while_one_is_pending(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    _published(LINK, os.getpid())
    otari_setup._write_private(  # noqa: SLF001
        otari_setup.result_path(),  # noqa: SLF001
        json.dumps(
            {
                "ok": False,
                "reason": "timeout",
                "message": "Approval timed out after 5m 00s.",
                "next": "otari setup",
                "finished_at": "2026-12-08T10:00:00+00:00",
            }
        )
        + "\n",
    )

    report = json.loads(CliRunner().invoke(cli, ["status", "--json"]).stdout)

    assert report == {
        "ok": False,
        "reason": "pending",
        "message": "Not connected yet. After approving, run otari status again.",
        "next": "otari status",
    }

    shown = CliRunner().invoke(cli, ["status"])

    assert shown.exit_code == 1
    assert LINK in shown.output
    assert "left)" in shown.output
    assert "Not connected yet. After approving, run otari status again." in shown.output
    # The pending block is the whole answer: the not-connected lines would contradict it.
    assert "Run otari setup." not in shown.output
    assert "The last setup" not in shown.output


def test_status_reports_the_last_background_failure(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch)
    otari_setup._write_private(  # noqa: SLF001
        otari_setup.result_path(),  # noqa: SLF001
        json.dumps(
            {
                "ok": False,
                "reason": "timeout",
                "message": "Approval timed out after 5m 00s.",
                "next": "otari setup",
                "finished_at": "2026-12-08T10:00:00+00:00",
            }
        )
        + "\n",
    )

    result = CliRunner().invoke(cli, ["status", "--json", "--url", URL])

    # A working key does not make the failed run a success: a poller stops here and relays it.
    assert result.exit_code == 4
    assert json.loads(result.stdout) == {
        "ok": False,
        "reason": "timeout",
        "message": "The last setup failed: Approval timed out after 5m 00s. Run: otari setup",
        "next": "otari setup",
    }

    shown = CliRunner().invoke(cli, ["status", "--url", URL])

    assert "Connected" in shown.output
    assert "The last setup failed: Approval timed out after 5m 00s." in shown.output
    assert "Next: otari setup" in shown.output


def test_status_reports_no_background_setup_on_a_connected_machine(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch)

    report = json.loads(CliRunner().invoke(cli, ["status", "--json", "--url", URL]).stdout)

    assert report["pending_approval"] is None
    assert report["last_setup"] is None
    assert report["ok"] is True


def test_logout_removes_the_background_setup_state(home: Path, waiters: list[int]) -> None:
    _published(LINK, os.getpid())
    otari_setup._write_private(otari_setup.result_path(), "{}\n")  # noqa: SLF001
    otari_setup.log_path().write_text("log\n")  # noqa: SLF001

    result = CliRunner().invoke(cli, ["logout"])

    assert result.exit_code == 0, result.output
    assert not otari_setup._pending_path().exists()  # noqa: SLF001
    assert not otari_setup.result_path().exists()  # noqa: SLF001
    assert not otari_setup.log_path().exists()  # noqa: SLF001


def test_the_approval_hands_its_link_and_expiry_to_the_recorder(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    def approve(approval: otari_setup.Approval, onward: str, **_: object) -> tuple[object, str]:
        approval.params = {"code": "c", "state": "", "iss": URL}
        approval.done.set()

        class Server:
            def shutdown(self) -> None: ...
            def server_close(self) -> None: ...

        return Server(), "http://127.0.0.1:1/callback"

    class Client:
        def post(self, *_: object, **__: object) -> httpx.Response:
            return httpx.Response(200, json={"access_token": KEY, "scope": "inference:run"})

    recorded: list[tuple[str, str]] = []
    _published(LINK, os.getpid())
    monkeypatch.setattr(otari_approval, "serve_callback", approve)
    monkeypatch.setattr(secrets, "token_urlsafe", lambda *_: "")

    otari_setup._approve(  # noqa: SLF001
        Client(),  # type: ignore[arg-type]
        URL,
        limit=None,
        expiration="30-days",
        open_browser=False,
        say=lambda *_: None,
        record_link=lambda link, expires: recorded.append((link, expires)),
        issuer=None,
    )

    link, expires = recorded[0]
    assert link.startswith(f"{URL}/api/v1/oauth/apps/authorize?")
    assert datetime.fromisoformat(expires) > datetime.now(UTC)


# --------------------------------------------------------------------------- exit codes and failure objects


def test_setup_that_cannot_reach_otari_exits_5_with_the_shared_object(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Down(_Gateway):
        def get(self, url: str, headers: dict[str, str] | None = None, **_: object) -> httpx.Response:
            raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "Client", lambda **_: _Down())

    result = CliRunner().invoke(cli, [*_fresh_setup_args(), "--json"])

    assert result.exit_code == 5
    assert json.loads(result.stdout) == {
        "ok": False,
        "reason": "unreachable",
        "message": (f"Could not reach Otari at {URL}. Check the address and your connection. Run: otari status"),
        "next": "otari status",
    }


@pytest.mark.parametrize(("reason", "code"), [("denied", 3), ("timeout", 4), ("refused", 8)])
def test_an_approval_that_ends_without_a_key_exits_with_its_shared_code(
    home: Path, monkeypatch: pytest.MonkeyPatch, reason: str, code: int
) -> None:
    _use_gateway(monkeypatch)
    monkeypatch.setattr(otari_setup, "_require_cli_app", lambda *_: None)

    def approve(*_: object, **__: object) -> tuple[str, list[str], str]:
        raise otari_setup.SetupError("Approval ended without a key.", reason=reason)

    monkeypatch.setattr(otari_setup, "_approve", approve)

    result = CliRunner().invoke(cli, [*_fresh_setup_args(), "--json"])

    assert result.exit_code == code
    assert json.loads(result.stdout) == {
        "ok": False,
        "reason": reason,
        "message": "Approval ended without a key. Run: otari setup",
        "next": "otari setup",
    }


def test_a_failed_test_request_exits_6_with_the_shared_object(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_gateway(monkeypatch, key="otk_v1_us_new-key")
    monkeypatch.setattr(otari_setup, "_require_cli_app", lambda *_: None)
    monkeypatch.setattr(otari_setup, "_approve", lambda *a, **k: ("otk_v1_us_new-key", [], ""))
    monkeypatch.setattr(
        otari_setup,
        "_test_request",
        lambda *a, **k: otari_setup.TestResult(ok=False, model="z-ai/glm-5.3", error="402: limit reached"),
    )

    result = CliRunner().invoke(cli, ["setup", "--url", URL, "--tool", "claude-code", "--wait", "--json"])

    assert result.exit_code == 6
    assert json.loads(result.stdout) == {
        "ok": False,
        "reason": "test_failed",
        "message": "The test request failed: 402: limit reached Run: otari setup",
        "next": "otari setup",
    }


def test_a_successful_setup_marks_its_json_object_ok(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_gateway(monkeypatch, key="otk_v1_us_new-key")
    monkeypatch.setattr(otari_setup, "_require_cli_app", lambda *_: None)
    monkeypatch.setattr(otari_setup, "_approve", lambda *a, **k: ("otk_v1_us_new-key", [], ""))

    result = CliRunner().invoke(cli, [*_fresh_setup_args(), "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["ok"] is True


def test_a_waiter_that_failed_with_a_result_prints_it_and_exits_with_its_code(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    def start() -> None:
        otari_setup._finish_waiter(  # noqa: SLF001
            ok=False, reason="test_failed", message="The test request failed: 402: limit reached"
        )

    _detach(monkeypatch, _Waiter(exit_code=1), start)

    result = CliRunner().invoke(cli, ["setup", "--url", URL])

    assert result.exit_code == 6
    assert "The test request failed: 402: limit reached" in result.output
    assert result.output.strip().endswith("Run: otari setup")
    assert "failed before it could ask for approval" not in result.output

    report = CliRunner().invoke(cli, ["setup", "--url", URL, "--json"])

    assert report.exit_code == 6
    assert json.loads(report.stdout)["reason"] == "test_failed"


def test_a_waiter_that_died_without_a_result_keeps_the_generic_message(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    _detach(monkeypatch, _Waiter(exit_code=9))

    result = CliRunner().invoke(cli, ["setup", "--url", URL])

    assert result.exit_code == 1
    assert "failed before it could ask for approval" in result.output


def test_status_that_cannot_reach_otari_exits_5_with_the_shared_object(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    KeyStore(URL).save(KEY)

    class _Down:
        def __init__(self, **_: object) -> None: ...
        def __enter__(self) -> "_Down":
            return self

        def __exit__(self, *_: object) -> None: ...
        def get(self, *_: object, **__: object) -> httpx.Response:
            raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "Client", lambda **_: _Down())

    result = CliRunner().invoke(cli, ["status", "--json", "--url", URL])

    assert result.exit_code == 5
    report = json.loads(result.stdout)
    assert report["ok"] is False
    assert report["reason"] == "unreachable"
    assert report["next"] == "otari status"


def test_status_without_a_key_prints_the_shared_failure_object(home: Path) -> None:
    result = CliRunner().invoke(cli, ["status", "--json", "--url", URL])

    assert result.exit_code == 1
    assert json.loads(result.stdout) == {
        "ok": False,
        "reason": "not_set_up",
        "message": f"Not connected: no key is stored for {URL}. Run: otari setup",
        "next": "otari setup",
    }


def test_show_pending_prints_a_note_instead_of_the_setup_paragraph() -> None:
    said: list[str] = []

    otari_setup._show_pending(  # noqa: SLF001
        {"url": LINK, "expires_at": _later()}, say=said.append, as_json=False, note="Raise it in the browser."
    )

    assert LINK in "\n".join(said)
    assert "Raise it in the browser." in said
    assert not any("Setup finishes in the background" in line for line in said)


def test_the_pending_paragraph_counts_its_minutes_from_the_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(otari_approval, "APPROVAL_TIMEOUT_SEC", 120)
    said: list[str] = []

    otari_setup._show_pending({"url": LINK, "expires_at": _later()}, say=said.append, as_json=False)  # noqa: SLF001

    assert "(the link works for 2 minutes)" in said[-1]


# --------------------------------------------------------------------------- the skill setup installs


def test_the_packaged_skill_is_a_real_file_with_the_same_bytes_as_the_repository_skill() -> None:
    packaged = otari_setup._SKILL_PATH  # noqa: SLF001
    source = Path(__file__).resolve().parents[2] / "skills" / "otari-setup" / "SKILL.md"

    # A symlink checks out as a text file holding its target on Windows, and dangles in an sdist built from cli/.
    assert not packaged.is_symlink()
    assert packaged.read_bytes() == source.read_bytes()
    text = otari_setup._skill_text()  # noqa: SLF001
    assert text is not None
    assert text.startswith("---\n")


def _claude_skill(home: Path) -> Path:
    return home / ".claude" / "skills" / "otari-setup" / "SKILL.md"


def _install(home: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Run setup for Claude Code alone and return what it said."""
    _use_gateway(monkeypatch, key="otk_v1_us_new-key")
    monkeypatch.setattr(otari_setup, "_require_cli_app", lambda *_: None)
    monkeypatch.setattr(otari_setup, "_approve", lambda *a, **k: ("otk_v1_us_new-key", [], ""))
    result = CliRunner().invoke(cli, ["setup", "--url", URL, "--tool", "claude-code", "--no-test", "--wait"])
    assert result.exit_code == 0, result.output
    return result.output


def test_each_tool_gets_one_row_that_carries_its_skill(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = _install(home, monkeypatch)

    rows = [line for line in output.splitlines() if "✓ Claude Code" in line]
    assert len(rows) == 1
    assert "claude" in rows[0]
    assert rows[0].rstrip().endswith("+ otari-setup skill")


def _records() -> list[Any]:
    document: dict[str, Any] = json.loads(otari_setup._manifest_path().read_text(encoding="utf-8"))  # noqa: SLF001
    return list(document.get("skills", []))


def test_setup_installs_the_skill_and_logout_takes_it_back(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install(home, monkeypatch)
    skill = _claude_skill(home)

    assert skill.read_text(encoding="utf-8") == otari_setup._skill_text()  # noqa: SLF001
    assert _records() == [
        {
            "path": str(skill),
            "sha256": hashlib.sha256(skill.read_bytes()).hexdigest(),
            "created_dir": str(skill.parent),
            "tool": "Claude Code",
        }
    ]

    result = CliRunner().invoke(cli, ["logout"])

    assert result.exit_code == 0, result.output
    assert not skill.exists()
    assert not skill.parent.exists()


def test_a_second_setup_rewrites_the_skill_it_installed(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install(home, monkeypatch)
    skill = _claude_skill(home)
    stale = "---\nname: otari-setup\ndescription: old\n---\n"
    skill.write_bytes(stale.encode())
    manifest = json.loads(otari_setup._manifest_path().read_text(encoding="utf-8"))  # noqa: SLF001
    manifest["skills"][0]["sha256"] = hashlib.sha256(stale.encode()).hexdigest()
    otari_setup._write_private(otari_setup._manifest_path(), json.dumps(manifest) + "\n")  # noqa: SLF001

    _install(home, monkeypatch)

    assert skill.read_text(encoding="utf-8") == otari_setup._skill_text()  # noqa: SLF001
    assert _records()[0]["sha256"] == hashlib.sha256(skill.read_bytes()).hexdigest()


def test_a_symlinked_skill_folder_is_never_written_through(
    home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    owned = tmp_path_factory.mktemp("owned-skill")
    (owned / "SKILL.md").write_text("mine\n", encoding="utf-8")
    folder = home / ".claude" / "skills" / "otari-setup"
    folder.parent.mkdir(parents=True)
    folder.symlink_to(owned, target_is_directory=True)

    output = _install(home, monkeypatch)

    assert "Kept your own otari-setup skill in Claude Code." in output
    assert (owned / "SKILL.md").read_text(encoding="utf-8") == "mine\n"
    assert _records() == []

    assert CliRunner().invoke(cli, ["logout"]).exit_code == 0
    assert (owned / "SKILL.md").read_text(encoding="utf-8") == "mine\n"
    assert folder.is_symlink()


def test_a_dangling_skill_symlink_is_left_alone(home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    folder = home / ".claude" / "skills" / "otari-setup"
    folder.parent.mkdir(parents=True)
    folder.symlink_to(tmp_path / "gone", target_is_directory=True)

    output = _install(home, monkeypatch)

    assert "Kept your own otari-setup skill in Claude Code." in output
    assert folder.is_symlink()
    assert not (tmp_path / "gone").exists()

    assert CliRunner().invoke(cli, ["logout"]).exit_code == 0
    assert folder.is_symlink()


def test_a_skill_folder_setup_did_not_create_is_left_alone(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = home / ".claude" / "skills" / "otari-setup"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text("mine\n", encoding="utf-8")

    output = _install(home, monkeypatch)

    assert "Kept your own otari-setup skill in Claude Code." in output
    assert (folder / "SKILL.md").read_text(encoding="utf-8") == "mine\n"
    assert _records() == []

    assert CliRunner().invoke(cli, ["logout"]).exit_code == 0
    assert (folder / "SKILL.md").read_text(encoding="utf-8") == "mine\n"


def test_an_edited_skill_is_kept_and_logout_leaves_it(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install(home, monkeypatch)
    skill = _claude_skill(home)
    skill.write_text("edited\n", encoding="utf-8")

    output = _install(home, monkeypatch)

    assert "Kept your edited otari-setup skill in Claude Code." in output
    assert skill.read_text(encoding="utf-8") == "edited\n"

    result = CliRunner().invoke(cli, ["logout"])

    assert "Left the otari-setup skill in Claude Code: it was changed." in result.output
    assert skill.read_text(encoding="utf-8") == "edited\n"


def test_a_symlinked_skill_file_in_a_recorded_folder_is_left_alone(
    home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install(home, monkeypatch)
    skill = _claude_skill(home)
    elsewhere = tmp_path / "elsewhere.md"
    elsewhere.write_text("elsewhere\n", encoding="utf-8")
    skill.unlink()
    skill.symlink_to(elsewhere)

    output = _install(home, monkeypatch)

    assert "Kept your own otari-setup skill in Claude Code." in output
    assert elsewhere.read_text(encoding="utf-8") == "elsewhere\n"
    assert skill.is_symlink()


def test_each_configured_tool_gets_the_skill_in_its_own_folder(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_gateway(monkeypatch, key="otk_v1_us_new-key")
    monkeypatch.setattr(otari_setup, "_require_cli_app", lambda *_: None)
    monkeypatch.setattr(otari_setup, "_approve", lambda *a, **k: ("otk_v1_us_new-key", [], ""))

    result = CliRunner().invoke(cli, ["setup", "--url", URL, "--tool", "codex", "--no-test", "--wait"])

    assert result.exit_code == 0, result.output
    installed = home / ".codex" / "skills" / "otari-setup" / "SKILL.md"
    assert installed.read_text(encoding="utf-8") == otari_setup._skill_text()  # noqa: SLF001
    assert [record["tool"] for record in _records()] == ["Codex"]


def test_a_narrower_rerun_keeps_the_skill_record_of_the_tool_it_skipped(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(home, monkeypatch)
    _use_gateway(monkeypatch, key="otk_v1_us_new-key")
    monkeypatch.setattr(otari_setup, "_require_cli_app", lambda *_: None)

    assert CliRunner().invoke(cli, ["setup", "--url", URL, "--tool", "codex", "--no-test", "--wait"]).exit_code == 0

    assert {record["tool"] for record in _records()} == {"Claude Code", "Codex"}


# --------------------------------------------------------------------------- removing the install itself


@pytest.mark.parametrize(
    ("executable", "command"),
    [
        ("/home/u/.local/share/uv/tools/otari-cli/bin/python", "uv tool uninstall otari-cli"),
        ("/opt/homebrew/Cellar/otari/1.2.3/libexec/bin/python", "brew uninstall otari"),
        ("/home/u/.local/pipx/venvs/otari-cli/bin/python", "pipx uninstall otari-cli"),
        ("/snap/otari/12/bin/python3", "sudo snap remove otari"),
        # Installed from git before the distribution was called otari-cli: the tool is filed under the old name.
        ("/home/u/.local/share/uv/tools/otari-agent/bin/python", "uv tool uninstall otari-agent"),
        ("/home/u/.local/pipx/venvs/otari-agent/bin/python", "pipx uninstall otari-agent"),
        ("/usr/bin/python3", "remove it the way you installed it"),
    ],
)
def test_logout_names_how_to_remove_this_install(
    monkeypatch: pytest.MonkeyPatch, executable: str, command: str
) -> None:
    monkeypatch.setattr(sys, "executable", executable)

    assert otari_setup._uninstall_hint() == command  # noqa: SLF001


def test_the_install_folder_is_the_last_one_named_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "executable", "/srv/tools/home/.local/share/uv/tools/otari-agent/bin/python")

    assert otari_setup._uninstall_hint() == "uv tool uninstall otari-agent"  # noqa: SLF001


@pytest.mark.parametrize(
    ("platform", "brew", "command"),
    [
        ("darwin", "/opt/homebrew/bin/brew", "brew install mozilla-ai/tap/otari"),
        ("linux", None, "uv tool install otari-cli"),
        ("win32", "C:/brew.exe", "uv tool install otari-cli"),
    ],
)
def test_the_install_command_is_homebrew_only_where_there_is_one(
    monkeypatch: pytest.MonkeyPatch, platform: str, brew: str | None, command: str
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(shutil, "which", lambda name: brew if name == "brew" else None)

    assert otari_setup._install_command() == command  # noqa: SLF001


def test_logout_prints_the_uninstall_command_without_running_it(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "executable", "/home/u/.local/share/uv/tools/otari-cli/bin/python")
    ran: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **_: ran.append(list(argv)))

    result = CliRunner().invoke(cli, ["logout"])

    assert result.exit_code == 0, result.output
    assert "uv tool uninstall otari-cli" in result.output
    assert not any("uninstall" in argument for argv in ran for argument in argv)


def test_the_install_is_judged_before_the_interpreters_own_link_is_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A uv tool's bin/python is a link into uv's runtime directory, which names no tool.
    venv = tmp_path / "uv" / "tools" / "otari-cli" / "bin"
    venv.mkdir(parents=True)
    python = venv / "python"
    python.symlink_to(sys.executable)
    monkeypatch.setattr(sys, "executable", str(python))

    assert otari_setup._uninstall_hint() == "uv tool uninstall otari-cli"  # noqa: SLF001


# --------------------------------------------------------------------------- starting a tool on a key that can pay


@pytest.mark.parametrize("tool", ["claude", "opencode"])
def test_a_launcher_does_not_start_a_tool_on_a_key_that_cannot_pay(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    _use_gateway(monkeypatch, limit=10, spent=9.995)

    result = CliRunner().invoke(cli, [tool, "-p", "hi"])

    assert result.exit_code == 7
    assert (
        "This key has $0.005000 of its $10.00 limit left, not enough for a request. Raise it: otari limit <usd>"
        in result.output
    )
    assert launched == []


def test_a_launcher_starts_the_tool_when_a_request_can_still_be_paid(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_gateway(monkeypatch, limit=10, spent=9.98)

    assert CliRunner().invoke(cli, ["claude", "-p", "hi"]).exit_code == 0
    assert launched[0][0] == "claude"


def test_a_launcher_starts_the_tool_when_the_budget_cannot_be_read(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Down:
        def __init__(self, **_: object) -> None: ...
        def __enter__(self) -> "_Down":
            return self

        def __exit__(self, *_: object) -> None: ...
        def get(self, *_: object, **__: object) -> httpx.Response:
            raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "Client", lambda **_: _Down())

    assert CliRunner().invoke(cli, ["claude"]).exit_code == 0
    assert launched[0][0] == "claude"


def test_a_key_with_no_limit_starts_the_tool(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_gateway(monkeypatch, limit=None)

    assert CliRunner().invoke(cli, ["claude"]).exit_code == 0
    assert launched[0][0] == "claude"


def test_otari_pi_does_not_start_on_a_key_that_cannot_pay(
    pi: _Pi, pi_launched: list[tuple[str, list[str], dict[str, str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    pi.have(otari_setup.PI_OTARI, "0.9.1")
    _use_gateway(monkeypatch, models=("alibaba/qwen3.6",), limit=10, spent=9.999)

    result = CliRunner().invoke(cli, ["pi", "-p", "hi"])

    assert result.exit_code == 7
    assert "not enough for a request. Raise it: otari limit <usd>" in result.output
    assert pi_launched == []


# --------------------------------------------------------------------------- what status says when it cannot help


@pytest.mark.parametrize(
    ("error", "cause"),
    [
        (httpx.ConnectError("Connection refused"), "the connection was refused"),
        (httpx.ConnectError("[Errno 8] nodename nor servname provided"), "the name did not resolve (DNS)"),
        (
            httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed"),
            "the TLS certificate was refused",
        ),
        (httpx.ProxyError("proxy refused"), "the proxy refused the connection"),
        (httpx.ConnectTimeout("timed out"), "the connection timed out"),
    ],
)
def test_status_names_what_stopped_the_connection(
    home: Path, monkeypatch: pytest.MonkeyPatch, error: httpx.HTTPError, cause: str
) -> None:
    KeyStore(URL).save(KEY)

    class _Broken:
        def __init__(self, **_: object) -> None: ...
        def __enter__(self) -> "_Broken":
            return self

        def __exit__(self, *_: object) -> None: ...
        def get(self, *_: object, **__: object) -> httpx.Response:
            raise error

    monkeypatch.setattr(httpx, "Client", lambda **_: _Broken())

    result = CliRunner().invoke(cli, ["status", "--url", URL])

    assert result.exit_code == 5
    assert f"Could not reach Otari at {URL}: {cause}." in result.output
    assert f"Check that Otari is running at {URL}, then run otari status again." in result.output
    assert "otari setup --url" not in result.output
    assert "(from --url)" in result.output


@pytest.mark.parametrize(
    ("argument", "variable", "source"),
    [("--url", False, "--url"), (None, True, "OTARI_URL"), (None, False, "saved setup")],
)
def test_status_says_where_the_address_came_from(
    home: Path, monkeypatch: pytest.MonkeyPatch, argument: str | None, variable: bool, source: str
) -> None:
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch)
    if variable:
        monkeypatch.setenv("OTARI_URL", URL)
    if not variable and argument is None:
        otari_setup._write_manifest(URL, [], "vendor/model")  # noqa: SLF001

    result = CliRunner().invoke(cli, ["status", *([argument, URL] if argument else [])])

    assert result.exit_code == 0, result.output
    assert f"{URL} (from {source})" in result.output


def test_status_reports_a_limit_too_small_for_a_request(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch, limit=10, spent=9.995)

    result = CliRunner().invoke(cli, ["status", "--url", URL])

    assert result.exit_code == 7
    assert "Limit used up: $0.005000 of $10.00 left" in result.output
    assert "Run: otari limit <usd>" in result.output

    report = json.loads(CliRunner().invoke(cli, ["status", "--json", "--url", URL]).stdout)

    assert report == {
        "ok": False,
        "reason": "limit_reached",
        "message": "Limit used up: $0.005000 of $10.00 left. Run: otari limit <usd>",
        "next": "otari limit <usd>",
    }


# --------------------------------------------------------------------------- every failure names what to run


def test_a_setup_failure_ends_with_the_command_that_resolves_it(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _Down(_Gateway):
        def get(self, url: str, headers: dict[str, str] | None = None, **_: object) -> httpx.Response:
            raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "Client", lambda **_: _Down())

    result = CliRunner().invoke(cli, _fresh_setup_args())

    assert result.output.strip().endswith("Run: otari status")


def test_a_launcher_that_is_not_set_up_ends_with_the_command_that_fixes_it(home: Path) -> None:
    result = CliRunner().invoke(cli, ["claude"])

    assert result.output.strip().endswith("Run: otari setup")


def test_a_launcher_for_a_missing_tool_ends_with_the_command_that_fixes_it(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)

    result = CliRunner().invoke(cli, ["claude"])

    assert result.output.strip().endswith("then run: otari setup")


def test_setup_again_says_what_it_verified(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch)
    monkeypatch.setattr(
        otari_setup,
        "_test_request",
        lambda *a, **k: otari_setup.TestResult(ok=True, model="z-ai/glm-5.3", reply="The setup worked."),
    )

    result = CliRunner().invoke(cli, ["setup", "--url", URL, "--tool", "claude-code", "--wait"])

    assert result.exit_code == 0, result.output
    assert "Already connected" in result.output
    assert "checked just now" in result.output
    assert "Files rewritten" in result.output
    assert "Test request" in result.output
    assert "It worked." in result.output


# --------------------------------------------------------------------------- one pending approval, one waiter


def test_a_pending_for_another_command_is_left_alone_and_named(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    _published(LINK, os.getpid(), op="limit", amount="25")
    calls = _detach(monkeypatch, _Waiter(), lambda: _published(LINK + "&new", WAITER_PID))

    result = CliRunner().invoke(cli, ["setup", "--url", URL, "--json"])

    assert result.exit_code == 1
    assert json.loads(result.stdout) == {
        "ok": False,
        "reason": "other_approval_pending",
        "message": f"An approval for otari limit 25 is already pending. "
        f"Approve it in the browser, then run this again: {LINK}",
        "next": LINK,
    }
    assert waiters == []
    assert calls == []
    assert otari_setup._pending(op="limit") is not None  # noqa: SLF001


def test_a_pending_for_another_address_is_not_reused(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    _published(LINK, os.getpid(), base="https://other.example")
    _detach(monkeypatch, _Waiter(), lambda: _published(LINK + "&new", WAITER_PID))

    result = CliRunner().invoke(cli, ["setup", "--url", URL])

    assert result.exit_code == 0, result.output
    assert LINK + "&new" in result.output
    assert waiters == [signal.SIGTERM]


def test_a_held_lock_is_a_live_waiter(home: Path) -> None:
    _published(LINK, os.getpid())

    assert otari_setup._pending() is not None  # noqa: SLF001
    assert otari_approval.waiter_locked() is True  # noqa: SLF001


def test_a_stale_record_with_a_free_lock_is_dead(home: Path) -> None:
    record = otari_approval.waiter_record("setup", URL, None, 999999)  # noqa: SLF001
    record["url"] = LINK
    otari_setup._write_private(otari_setup._pending_path(), json.dumps(record))  # noqa: SLF001

    assert otari_setup._pending() is None  # noqa: SLF001


def test_a_stale_record_is_cleared_without_a_signal(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    record = otari_approval.waiter_record("setup", URL, None, 999999)  # noqa: SLF001
    record["url"] = LINK
    otari_setup._write_private(otari_setup._pending_path(), json.dumps(record))  # noqa: SLF001
    signals: list[int] = []
    monkeypatch.setattr(os, "kill", lambda pid, number: signals.append(number))

    assert otari_setup._stop_waiter() is False  # noqa: SLF001
    assert signals == []
    assert not otari_setup._pending_path().exists()  # noqa: SLF001


def test_a_live_waiter_is_signalled_only_while_its_lock_is_held(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _published(LINK, os.getpid())
    signals: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "kill", lambda pid, number: signals.append((pid, number)))
    monkeypatch.setattr(otari_setup, "_release_waiter_locks_for_tests", lambda: None, raising=False)

    assert otari_setup._stop_waiter() is True  # noqa: SLF001
    assert signals and signals[0][0] == os.getpid()
    assert signals[0][1] in (signal.SIGTERM, getattr(signal, "SIGKILL", signal.SIGTERM))


def test_the_waiter_lock_is_not_inherited(home: Path) -> None:
    assert os.get_inheritable(_hold_waiter_lock()) is False


def test_no_command_reads_a_process_list(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **_: calls.append(list(argv)))
    monkeypatch.setattr(subprocess, "check_output", lambda argv, **_: calls.append(list(argv)))
    monkeypatch.setattr(os, "kill", lambda pid, number: None)
    _published(LINK, os.getpid())

    otari_setup._pending()  # noqa: SLF001
    otari_setup._stop_waiter()  # noqa: SLF001

    assert not any("ps" in argument for argv in calls for argument in argv)


def test_logout_stops_the_waiter_before_removing_state(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    _published(LINK, os.getpid())

    result = CliRunner().invoke(cli, ["logout"])

    assert result.exit_code == 0, result.output
    assert waiters == [signal.SIGTERM]
    assert "Stopped the approval waiting in the background." in result.output
    assert not otari_setup._pending_path().exists()  # noqa: SLF001


def test_a_waiter_that_was_replaced_never_exchanges_its_code(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def approve(approval: otari_setup.Approval, onward: str, **_: object) -> tuple[object, str]:
        approval.params = {"code": "c", "state": "", "iss": URL}
        approval.done.set()

        class Server:
            def shutdown(self) -> None: ...
            def server_close(self) -> None: ...

        return Server(), "http://127.0.0.1:1/callback"

    class Client:
        def post(self, *_: object, **__: object) -> httpx.Response:
            pytest.fail("a replaced waiter must not exchange its code")

    monkeypatch.setattr(otari_approval, "serve_callback", approve)
    monkeypatch.setattr(secrets, "token_urlsafe", lambda *_: "")
    _hold_waiter_lock()
    publish = otari_setup._record_pending("setup", URL)  # noqa: SLF001

    def record(link: str, expires_at: str) -> None:
        publish(link, expires_at)
        # A later command takes the pending over right after this waiter publishes its link.
        foreign = otari_approval.waiter_record("setup", URL, None, 999999)  # noqa: SLF001
        foreign["url"] = LINK
        otari_setup._write_private(otari_setup._pending_path(), json.dumps(foreign))  # noqa: SLF001

    with pytest.raises(otari_setup.SetupError, match="replaced"):
        otari_setup._approve(  # noqa: SLF001
            Client(),  # type: ignore[arg-type]
            URL,
            limit=None,
            expiration="30-days",
            open_browser=False,
            say=lambda *_: None,
            record_link=record,
            issuer=None,
        )


def test_the_state_lock_is_exclusive(home: Path) -> None:
    first = otari_approval.state_lock()  # noqa: SLF001
    taken = threading.Event()

    def take() -> None:
        with otari_approval.state_lock():  # noqa: SLF001
            taken.set()

    thread = threading.Thread(target=take)
    thread.start()
    assert not taken.wait(0.3)

    first.close()
    assert taken.wait(3)
    thread.join()


def test_a_starting_waiter_is_waited_for_rather_than_duplicated(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    monkeypatch.setattr(otari_approval, "WAITER_LINK_TIMEOUT_SEC", 0.2)
    # The marker a command leaves under the lock before its child has published a link.
    _hold_waiter_lock()
    otari_setup._write_private(  # noqa: SLF001
        otari_setup._pending_path(),  # noqa: SLF001
        json.dumps(otari_approval.waiter_record("setup", URL, None, WAITER_PID)),  # noqa: SLF001
    )
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("a second waiter was started"))

    result = CliRunner().invoke(cli, ["setup", "--url", URL])

    assert result.exit_code == 0, result.output
    assert "still starting in the background" in result.output


def test_the_manifest_is_replaced_whole(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    replaced: list[tuple[str, str]] = []
    real = os.replace

    def replace(temporary: str, target: str) -> None:
        replaced.append((str(temporary), str(target)))
        real(temporary, target)

    monkeypatch.setattr(os, "replace", replace)

    otari_setup._write_private(otari_setup._manifest_path(), "{}\n")  # noqa: SLF001

    assert replaced and Path(replaced[0][1]) == otari_setup._manifest_path()  # noqa: SLF001
    assert Path(replaced[0][0]).parent == otari_setup._manifest_path().parent  # noqa: SLF001
    assert not list(otari_setup._state_dir().glob(".*.tmp"))  # noqa: SLF001


# --------------------------------------------------------------------------- a cent, and the billing page


class _Remaining:
    """Answers the budget route with an exact amount left, which float arithmetic makes hard to produce."""

    def __init__(self, remaining: float) -> None:
        self.remaining = remaining

    def __enter__(self) -> "_Remaining":
        return self

    def __exit__(self, *_: object) -> None: ...
    def get(self, url: str, headers: dict[str, str] | None = None, **_: object) -> httpx.Response:
        if url.endswith("/key/budget"):
            cap = {
                "scope": "api_token",
                "limit_usd": 10.0,
                "used_usd": 10.0 - self.remaining,
                "remaining_usd": self.remaining,
            }
            return httpx.Response(200, json={"limits": [cap]})
        if url.endswith("/key/usage/summary"):
            return httpx.Response(200, json={"totals": {"cost": 10.0 - self.remaining}})
        return httpx.Response(404)

    def post(self, *_: object, **__: object) -> httpx.Response:
        return httpx.Response(200)


def _at(monkeypatch: pytest.MonkeyPatch, remaining: float) -> None:
    monkeypatch.setattr(httpx, "Client", lambda **_: _Remaining(remaining))


def test_a_key_showing_one_cent_still_starts_a_tool(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    # 10 - 9.990000000000000213 = 0.009999999999999995, a cent once rounded.
    _at(monkeypatch, 0.009999999999999995)

    assert CliRunner().invoke(cli, ["claude"]).exit_code == 0
    assert launched[0][0] == "claude"


def test_a_key_below_a_cent_does_not_start_a_tool(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _at(monkeypatch, 0.0099)

    result = CliRunner().invoke(cli, ["claude"])

    assert result.exit_code == 7
    assert launched == []


def test_status_calls_a_cent_left_connected_and_usable(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    KeyStore(URL).save(KEY)
    _at(monkeypatch, 0.009999999999999995)

    result = CliRunner().invoke(cli, ["status", "--json", "--url", URL])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["ok"] is True


def test_status_reports_a_limit_below_a_cent_as_used_up(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    KeyStore(URL).save(KEY)
    _at(monkeypatch, 0.0099)

    result = CliRunner().invoke(cli, ["status", "--url", URL])

    assert result.exit_code == 7
    assert "Limit used up: $0.009900 of $10.00 left" in result.output


def test_setup_help_describes_what_a_rerun_does() -> None:
    result = CliRunner().invoke(cli, ["setup", "--help"])

    assert result.exit_code == 0, result.output
    assert "checks the stored key, rewrites each tool's files" in result.output
    assert "Already connected" not in result.output


def test_setup_help_does_not_promise_that_yes_skips_the_questions() -> None:
    """On a terminal --yes still opens the tool checklist, so --tool is what to name."""
    result = CliRunner().invoke(cli, ["setup", "--help"])

    assert result.exit_code == 0, result.output
    assert "never asks a question" not in result.output
    assert "--tool to skip the checklist" in " ".join(result.output.split())


BILLING = "http://localhost:8990/organization/billing?organization=abc"
UNFUNDED = f"Insufficient funds ($0.00) to serve this request. Add funds at {BILLING}."


def _refused(headers: dict[str, str], detail: str = UNFUNDED) -> httpx.Response:
    return httpx.Response(402, json={"detail": detail}, headers=headers)


def test_a_402_with_the_error_code_is_a_funding_refusal() -> None:
    class _Client:
        def post(self, *_: object, **__: object) -> httpx.Response:
            return _refused({"Otari-Error-Code": "insufficient_funds", "Otari-Billing-Url": BILLING})

    result = otari_setup._test_request(_Client(), URL, KEY, "some/model")  # type: ignore[arg-type]  # noqa: SLF001

    assert result.no_funds is True
    assert result.funding_url == BILLING


def test_a_402_without_the_headers_is_read_from_the_wording() -> None:
    class _Client:
        def post(self, *_: object, **__: object) -> httpx.Response:
            return _refused({})

    result = otari_setup._test_request(_Client(), URL, KEY, "some/model")  # type: ignore[arg-type]  # noqa: SLF001

    assert result.no_funds is True
    assert result.funding_url == BILLING


@pytest.mark.parametrize("payload", [[{"detail": "x"}], "overloaded", 503, None])
def test_an_error_body_that_is_not_an_object_is_a_plain_http_answer(payload: Any) -> None:
    """A proxy can answer with any JSON, and setup has already written the key by this point."""

    class _Client:
        def post(self, *_: object, **__: object) -> httpx.Response:
            return httpx.Response(502, json=payload)

    result = otari_setup._test_request(_Client(), URL, KEY, "some/model")  # type: ignore[arg-type]  # noqa: SLF001

    assert result.ok is False
    assert result.no_funds is False
    assert result.error


def test_another_402_is_not_a_funding_refusal() -> None:
    class _Client:
        def post(self, *_: object, **__: object) -> httpx.Response:
            return _refused({}, detail="Payment required")

    result = otari_setup._test_request(_Client(), URL, KEY, "some/model")  # type: ignore[arg-type]  # noqa: SLF001

    assert result.no_funds is False
    assert result.funding_url is None


def _unfunded_setup(monkeypatch: pytest.MonkeyPatch, url: str | None = BILLING) -> None:
    _use_gateway(monkeypatch, key="otk_v1_us_new-key")
    monkeypatch.setattr(otari_setup, "_require_cli_app", lambda *_: None)
    monkeypatch.setattr(otari_setup, "_approve", lambda *a, **k: ("otk_v1_us_new-key", [], ""))
    monkeypatch.setattr(
        otari_setup,
        "_test_request",
        lambda *a, **k: otari_setup.TestResult(
            ok=False, model="z-ai/glm-5.3", error=UNFUNDED, no_funds=True, funding_url=url
        ),
    )


def test_an_unfunded_test_request_exits_7_and_records_the_billing_page(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _unfunded_setup(monkeypatch)

    result = CliRunner().invoke(cli, ["setup", "--url", URL, "--tool", "claude-code", "--wait", "--json"])

    assert result.exit_code == 7
    assert json.loads(result.stdout) == {
        "ok": False,
        "reason": "no_funds",
        "message": UNFUNDED,
        "next": BILLING,
    }
    last = json.loads(otari_setup.result_path().read_text())  # noqa: SLF001
    assert (last["ok"], last["reason"], last["next"]) == (False, "no_funds", BILLING)


def test_a_funding_refusal_without_a_url_falls_back_to_the_billing_page(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _unfunded_setup(monkeypatch, url=None)

    result = CliRunner().invoke(cli, ["setup", "--url", URL, "--tool", "claude-code", "--wait", "--json"])

    assert result.exit_code == 7
    body = json.loads(result.stdout)
    assert body["reason"] == "no_funds"
    assert body["next"] == otari_setup.NO_FUNDS_NEXT  # noqa: SLF001
    assert body["message"].endswith(otari_setup.NO_FUNDS_NEXT)  # noqa: SLF001


def test_a_foreground_setup_records_its_failure_for_status(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _unfunded_setup(monkeypatch)

    class _Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(sys, "stdout", _Terminal())

    command = otari_setup.setup.callback
    assert command is not None

    with pytest.raises(click.exceptions.Exit) as stop:
        command(
            url=URL,
            tools=("claude-code",),
            limit=None,
            expiration="30-days",
            model=None,
            new_key=False,
            adopt=False,
            no_browser=True,
            no_test=False,
            yes=True,
            wait=False,
            no_wait=False,
            as_json=True,
        )

    assert stop.value.exit_code == 7
    last = json.loads(otari_setup.result_path().read_text())  # noqa: SLF001
    assert (last["ok"], last["reason"], last["next"]) == (False, "no_funds", BILLING)


def _unfunded_result(url: str | None = BILLING) -> None:
    otari_setup._record_result(  # noqa: SLF001
        ok=False,
        reason="no_funds",
        message=UNFUNDED,
        next=url or otari_setup.NO_FUNDS_NEXT,  # noqa: SLF001
    )


def test_status_shows_an_unfunded_last_setup_after_the_connected_line(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch)
    _unfunded_result()

    result = CliRunner().invoke(cli, ["status", "--url", URL])

    assert result.exit_code == 7
    assert "Connected" in result.output
    assert result.output.index("Connected") < result.output.index(
        "No funds: the last test request failed for insufficient funds."
    )
    assert f"Add funds at {BILLING}, then run: otari setup" in result.output


def test_status_reports_an_unfunded_last_setup_as_a_failure_object(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch)
    _unfunded_result()

    report = json.loads(CliRunner().invoke(cli, ["status", "--json", "--url", URL]).stdout)

    assert report == {
        "ok": False,
        "reason": "no_funds",
        "message": (
            "No funds: the last test request failed for insufficient funds. "
            f"Add funds at {BILLING}, then run: otari setup"
        ),
        "next": BILLING,
    }


def test_status_falls_back_when_the_unfunded_result_names_no_url(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch)
    _unfunded_result(url=None)

    result = CliRunner().invoke(cli, ["status", "--url", URL])

    assert result.exit_code == 7
    assert otari_setup.NO_FUNDS_NEXT in result.output  # noqa: SLF001


def test_a_successful_setup_clears_an_unfunded_last_setup(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch)
    _unfunded_result()
    monkeypatch.setattr(
        otari_setup,
        "_test_request",
        lambda *a, **k: otari_setup.TestResult(ok=True, model="z-ai/glm-5.3", reply="The setup worked."),
    )

    assert CliRunner().invoke(cli, ["setup", "--url", URL, "--tool", "claude-code", "--wait"]).exit_code == 0

    shown = CliRunner().invoke(cli, ["status", "--json", "--url", URL])

    assert shown.exit_code == 0, shown.output
    assert json.loads(shown.stdout)["ok"] is True
    assert "No funds" not in CliRunner().invoke(cli, ["status", "--url", URL]).output


def test_logout_clears_an_unfunded_last_setup(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch)
    _unfunded_result()

    assert CliRunner().invoke(cli, ["logout"]).exit_code == 0

    assert not otari_setup.result_path().exists()  # noqa: SLF001


# --------------------------------------------------------------------------- nothing otari wrote is left behind


def test_logout_removes_every_state_file_otari_writes(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    _published(LINK, os.getpid())
    otari_setup._record_result(ok=True, reason=None, message="Setup finished.")  # noqa: SLF001
    otari_setup._write_private(otari_setup.log_path(), "log\n")  # noqa: SLF001
    otari_setup._write_private(otari_setup._manifest_path(), "{}\n")  # noqa: SLF001
    otari_approval.state_lock().close()  # noqa: SLF001

    result = CliRunner().invoke(cli, ["logout"])

    assert result.exit_code == 0, result.output
    state = otari_setup._state_dir()  # noqa: SLF001
    for name in ("waiter.lock", "setup.lock", "pending-approval.json", "last-setup.json", "setup.log"):
        assert not (state / name).exists(), name
    assert not state.exists()


def test_a_finished_wait_leaves_no_pending_file(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_gateway(monkeypatch, key="otk_v1_us_new-key")
    monkeypatch.setattr(otari_setup, "_require_cli_app", lambda *_: None)
    monkeypatch.setattr(otari_setup, "_approve", lambda *a, **k: ("otk_v1_us_new-key", [], ""))

    result = CliRunner().invoke(cli, _fresh_setup_args())

    assert result.exit_code == 0, result.output
    assert not otari_setup._pending_path().exists()  # noqa: SLF001


def test_a_finished_wait_that_failed_leaves_no_pending_file(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _unfunded_setup(monkeypatch)

    result = CliRunner().invoke(cli, ["setup", "--url", URL, "--tool", "claude-code", "--wait", "--json"])

    assert result.exit_code == 7
    assert not otari_setup._pending_path().exists()  # noqa: SLF001


class _DyingWaiter(_Waiter):
    """A child that takes the lock, publishes nothing, and dies while the parent waits."""

    def __init__(self) -> None:
        super().__init__()
        self.polls = 0

    def poll(self) -> int | None:
        self.polls += 1
        if self.polls < 3:
            return None
        _release_waiter_locks()
        return 9


def test_a_waiter_that_died_before_publishing_leaves_no_record(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    _detach(monkeypatch, _DyingWaiter(), _hold_waiter_lock)

    result = CliRunner().invoke(cli, ["setup", "--url", URL])

    assert result.exit_code == 1
    assert not otari_setup._pending_path().exists()  # noqa: SLF001


def test_logout_leaves_a_file_otari_did_not_write(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    otari_setup._write_private(otari_setup._manifest_path(), "{}\n")  # noqa: SLF001
    foreign = otari_setup._state_dir() / "notes.txt"  # noqa: SLF001
    foreign.write_text("mine\n", encoding="utf-8")

    assert CliRunner().invoke(cli, ["logout"]).exit_code == 0

    assert foreign.read_text(encoding="utf-8") == "mine\n"
    assert otari_setup._state_dir().exists()  # noqa: SLF001


# --------------------------------------------------------------------------- review fixes


def test_status_on_a_connected_machine_reports_a_pending_raise_as_pending(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch)
    _published(LINK, os.getpid(), op="limit", amount="100")

    result = CliRunner().invoke(cli, ["status", "--json", "--url", URL])

    report = json.loads(result.stdout)
    assert (report["ok"], report["reason"], report["next"]) == (False, "pending", "otari status")
    assert "raise of the limit to $100.00" in report["message"]
    assert "Not connected" not in report["message"]
    shown = CliRunner().invoke(cli, ["status", "--url", URL])
    assert LINK in shown.output
    assert "The current key keeps working" in shown.output


def test_status_ignores_a_pending_approval_for_another_address(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch)
    _published(LINK, os.getpid(), base="https://other.example")

    report = json.loads(CliRunner().invoke(cli, ["status", "--json", "--url", URL]).stdout)

    assert report["ok"] is True
    assert report["pending_approval"] is None


def test_status_reports_a_background_setup_still_at_work_as_pending(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch)
    # The record the parent writes for a waiter that has not published a link, as on a connected machine.
    _hold_waiter_lock()
    record = otari_approval.waiter_record("setup", URL, None, WAITER_PID)  # noqa: SLF001
    otari_setup._write_private(otari_setup._pending_path(), json.dumps(record))  # noqa: SLF001

    result = CliRunner().invoke(cli, ["status", "--json", "--url", URL])

    report = json.loads(result.stdout)
    assert (report["ok"], report["reason"]) == (False, "pending")
    assert report["message"].startswith("Still running in the background.")


def test_the_parent_never_overwrites_a_link_the_waiter_already_published(
    home: Path, monkeypatch: pytest.MonkeyPatch, waiters: list[int]
) -> None:
    _detach(monkeypatch, _Waiter())

    def publish_while_starting(seconds: float) -> bool:
        _published(LINK, WAITER_PID)
        return True

    monkeypatch.setattr(otari_approval, "lock_held_within", publish_while_starting)

    result = CliRunner().invoke(cli, ["setup", "--url", URL])

    assert result.exit_code == 0, result.output
    assert LINK in result.output
    pending = otari_setup._pending(op="setup")  # noqa: SLF001
    assert pending is not None
    assert pending["url"] == LINK


def test_a_waiting_setup_that_finds_another_waiter_alive_says_so(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def busy() -> int:
        raise BlockingIOError

    monkeypatch.setattr(otari_setup, "_waiter_lock", busy)

    result = CliRunner().invoke(cli, ["setup", "--url", URL, "--wait", "--json"])

    assert result.exit_code == 1
    body = json.loads(result.stdout)
    assert (body["ok"], body["next"]) == (False, "otari status")
    assert "Another otari approval is already waiting" in body["message"]


def _at_a_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(otari_setup, "_interactive", lambda **_: True)


def _written(home: Path) -> set[str]:
    return {
        name
        for name, path in (
            ("claude-code", _settings_path(home)),
            ("codex", otari_setup._codex_profile()),  # noqa: SLF001
            ("opencode", otari_setup._opencode_config()),  # noqa: SLF001
        )
        if path.exists()
    }


def _keys(monkeypatch: pytest.MonkeyPatch, *keys: str) -> None:
    sequence = iter(keys)
    monkeypatch.setattr(click, "getchar", lambda echo=False: next(sequence))  # noqa: ARG005
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)


def _setup_run() -> Any:
    return CliRunner().invoke(cli, ["setup", "--url", URL, "--no-test", "--no-browser", "--wait"], color=True)


def test_every_tool_starts_on_and_enter_keeps_them(home: Path, pi: _Pi, monkeypatch: pytest.MonkeyPatch) -> None:
    _at_a_terminal(monkeypatch)
    _keys(monkeypatch, "\r")

    result = _setup_run()

    assert result.exit_code == 0, click.unstyle(result.output)
    assert "Which coding tools should use Otari?" in click.unstyle(result.output)
    assert "Tools  " not in click.unstyle(result.output)
    assert _written(home) == {"claude-code", "codex", "opencode"}
    assert ["pi", "install", otari_setup.PI_OTARI] in pi.argvs


def test_space_turns_the_row_under_the_cursor_off(home: Path, pi: _Pi, monkeypatch: pytest.MonkeyPatch) -> None:
    _at_a_terminal(monkeypatch)
    _keys(monkeypatch, "\x1b[B", " ", "\r")

    result = _setup_run()

    assert result.exit_code == 0, click.unstyle(result.output)
    assert "Codex" not in click.unstyle(result.output).split("Coding tools")[1]
    assert _written(home) == {"claude-code", "opencode"}


def test_vim_keys_and_wrapping_move_the_cursor(home: Path, pi: _Pi, monkeypatch: pytest.MonkeyPatch) -> None:
    _at_a_terminal(monkeypatch)
    _keys(monkeypatch, "k", "k", " ", "j", "j", "j", " ", "\r")  # wraps to Pi, then down to Codex

    result = _setup_run()

    assert result.exit_code == 0, click.unstyle(result.output)
    assert _written(home) == {"claude-code", "opencode"}
    assert ["pi", "install", otari_setup.PI_OTARI] not in pi.argvs


@pytest.mark.parametrize(("down", "up"), [("\xe0P", "\xe0H"), ("\x00P", "\x00H")])
def test_windows_arrow_codes_move_the_cursor(
    home: Path, pi: _Pi, monkeypatch: pytest.MonkeyPatch, down: str, up: str
) -> None:
    _at_a_terminal(monkeypatch)
    _keys(monkeypatch, down, down, up, " ", "\r")

    result = _setup_run()

    assert result.exit_code == 0, click.unstyle(result.output)
    assert _written(home) == {"claude-code", "opencode"}


def test_a_toggles_all_off_then_on(home: Path, pi: _Pi, monkeypatch: pytest.MonkeyPatch) -> None:
    _at_a_terminal(monkeypatch)
    _keys(monkeypatch, "a", "\r", "a", "\r")

    result = _setup_run()

    assert result.exit_code == 0, click.unstyle(result.output)
    assert click.unstyle(result.output).count("Pick at least one tool, or press esc to cancel.") == 1
    assert _written(home) == {"claude-code", "codex", "opencode"}


def test_enter_with_nothing_on_warns_in_place_and_does_not_continue(
    home: Path, pi: _Pi, monkeypatch: pytest.MonkeyPatch
) -> None:
    _at_a_terminal(monkeypatch)
    _keys(monkeypatch, "a", "\r", "x", " ", "\r")

    result = _setup_run()

    assert result.exit_code == 0, click.unstyle(result.output)
    assert click.unstyle(result.output).count("Pick at least one tool, or press esc to cancel.") == 1
    assert _written(home) == {"claude-code"}


def test_a_checklist_choice_has_no_tools_header_and_is_listed_as_configured(
    home: Path, pi: _Pi, monkeypatch: pytest.MonkeyPatch
) -> None:
    _at_a_terminal(monkeypatch)
    _keys(monkeypatch, "\x1b[B", " ", "\r")

    output = click.unstyle(_setup_run().output)

    assert "Tools  " not in output
    configured = output.split("Coding tools")[1]
    assert "Claude Code" in configured
    assert "OpenCode" in configured
    assert "Codex" not in configured


def _new_key_run(monkeypatch: pytest.MonkeyPatch, events: list[str]) -> Any:
    def approve(*_: object, **kwargs: object) -> tuple[str, list[str], str]:
        events.append(f"approve choosing={kwargs['choosing']}")
        return NEW_KEY, [], ""

    # The stored key is no longer accepted, so setup asks for a new one.
    _use_gateway(monkeypatch, key=NEW_KEY, models=("alibaba/qwen3-coder", "google/gemma4"))
    monkeypatch.setattr(otari_setup, "_approve", approve)
    monkeypatch.setattr(otari_setup, "_require_cli_app", lambda *_: None)
    return CliRunner().invoke(cli, _setup(), color=True)


def test_the_checklist_runs_after_the_key_is_obtained(home: Path, pi: _Pi, monkeypatch: pytest.MonkeyPatch) -> None:
    _at_a_terminal(monkeypatch)
    events: list[str] = []
    sequence = iter(["\r"])

    def getchar(echo: bool = False) -> str:  # noqa: ARG001
        events.append("checklist")
        return next(sequence)

    _keys(monkeypatch)
    monkeypatch.setattr(click, "getchar", getchar)

    result = _new_key_run(monkeypatch, events)

    output = click.unstyle(result.output)
    assert result.exit_code == 0, output
    assert events == ["approve choosing=True", "checklist"]
    assert output.index("Otari setup") < output.index("Which coding tools") < output.index("Coding tools\n")
    assert KeyStore(URL).load() == NEW_KEY
    assert _written(home) == {"claude-code", "codex", "opencode"}


def test_a_reused_key_still_gets_the_checklist(home: Path, pi: _Pi, monkeypatch: pytest.MonkeyPatch) -> None:
    _at_a_terminal(monkeypatch)
    _keys(monkeypatch, "\r")
    monkeypatch.setattr(otari_setup, "_approve", lambda *a, **k: pytest.fail("a working key needs no approval"))

    output = click.unstyle(_setup_run().output)

    assert output.index("Already connected") < output.index("Which coding tools")
    assert _written(home) == {"claude-code", "codex", "opencode"}


@pytest.mark.parametrize("key", ["\x1b", "q", "\x03"])
def test_cancelling_after_the_approval_keeps_the_key_and_configures_nothing(
    home: Path, pi: _Pi, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    _at_a_terminal(monkeypatch)
    _keys(monkeypatch, key)
    events: list[str] = []

    result = _new_key_run(monkeypatch, events)

    output = click.unstyle(result.output)
    assert result.exit_code == 130
    assert KeyStore(URL).load() == NEW_KEY
    assert "Nothing was configured. Run otari setup again to choose tools." in output
    assert _written(home) == set()
    assert not otari_setup._manifest_path().exists()  # noqa: SLF001
    assert "Coding tools" not in output


def test_the_callback_page_points_back_to_the_checklist_only_when_one_follows() -> None:
    seen: dict[bool, str] = {}
    for choosing in (False, True):
        approval = otari_setup.Approval()
        server, redirect = otari_setup._serve_callback(approval, "https://x.example/", choosing=choosing)  # noqa: SLF001
        try:
            with urllib.request.urlopen(f"{redirect}?code=c&state=s") as response:  # noqa: S310
                seen[choosing] = response.read().decode()
        finally:
            server.shutdown()
            server.server_close()

    assert "choose which tools use Otari" in seen[True]
    assert "choose which tools" not in seen[False]
    assert "Go back to your terminal. This tab returns to Otari in a moment." in seen[False]


def test_the_warning_keeps_the_hint_indent(home: Path, pi: _Pi, monkeypatch: pytest.MonkeyPatch) -> None:
    _at_a_terminal(monkeypatch)
    _keys(monkeypatch, "a", "\r", " ", "\r")

    output = click.unstyle(_setup_run().output)

    assert "\n  Pick at least one tool, or press esc to cancel." in output


def test_a_narrow_terminal_counts_wrapped_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "get_terminal_size", lambda fallback=(80, 24): os.terminal_size((20, 24)))  # noqa: ARG005

    frame = "short\n" + "x" * 45 + "\n" + click.style("y" * 20, fg="red") + "\n\n"

    assert otari_setup._rows(frame) == 1 + 3 + 1 + 1  # noqa: SLF001


@pytest.mark.parametrize("key", ["\x1b", "q", "\x03"])
def test_esc_q_and_ctrl_c_change_nothing(home: Path, pi: _Pi, monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    _at_a_terminal(monkeypatch)
    _keys(monkeypatch, key)

    result = _setup_run()

    assert result.exit_code == 130
    assert "Nothing was configured. Run otari setup again to choose tools." in click.unstyle(result.output)
    assert _written(home) == set()
    assert "\x1b[?25h" in result.output


def test_the_cursor_is_shown_again_when_the_checklist_is_interrupted(
    home: Path, pi: _Pi, monkeypatch: pytest.MonkeyPatch
) -> None:
    _at_a_terminal(monkeypatch)
    monkeypatch.setenv("TERM", "xterm")

    def boom(echo: bool = False) -> str:  # noqa: ARG001
        raise RuntimeError("terminal went away")

    monkeypatch.setattr(click, "getchar", boom)

    result = _setup_run()

    assert isinstance(result.exception, RuntimeError)
    assert result.output.index("\x1b[?25l") < result.output.index("\x1b[?25h")


def test_the_checklist_redraws_in_place(home: Path, pi: _Pi, monkeypatch: pytest.MonkeyPatch) -> None:
    _at_a_terminal(monkeypatch)
    _keys(monkeypatch, "\x1b[B", "\r")

    result = _setup_run()

    assert "\x1b[7A\r\x1b[J" in result.output  # heading, five rows, hint


def test_an_ascii_terminal_gets_plain_marks(home: Path, pi: _Pi, monkeypatch: pytest.MonkeyPatch) -> None:
    _at_a_terminal(monkeypatch)
    _keys(monkeypatch, "\r")
    monkeypatch.setattr(otari_setup, "_fits", lambda text: False)

    result = _setup_run()

    assert result.exit_code == 0, click.unstyle(result.output)
    assert "> [x] Claude Code" in click.unstyle(result.output)
    assert "up/down move" in click.unstyle(result.output)
    assert "✓" not in click.unstyle(result.output).split("Otari setup")[0]


def test_a_dumb_terminal_gets_the_numbered_question(home: Path, pi: _Pi, monkeypatch: pytest.MonkeyPatch) -> None:
    _at_a_terminal(monkeypatch)
    monkeypatch.setenv("TERM", "dumb")
    monkeypatch.setattr(click, "getchar", lambda echo=False: pytest.fail("a dumb terminal cannot redraw"))  # noqa: ARG005

    result = CliRunner().invoke(cli, ["setup", "--url", URL, "--no-test", "--no-browser", "--wait"], input="1,3\n")

    assert result.exit_code == 0, click.unstyle(result.output)
    assert "Found 5 coding tools. Which should use Otari?" in click.unstyle(result.output)
    assert _written(home) == {"claude-code", "opencode"}


def test_a_run_without_a_terminal_sets_up_every_tool_without_asking(home: Path, pi: _Pi) -> None:
    result = CliRunner().invoke(cli, ["setup", "--url", URL, "--no-test", "--no-browser", "--wait"])

    assert result.exit_code == 0, result.output
    assert "Which should use Otari?" not in result.output
    assert _written(home) == {"claude-code", "codex", "opencode"}


def test_naming_a_tool_skips_the_question(home: Path, pi: _Pi, monkeypatch: pytest.MonkeyPatch) -> None:
    _at_a_terminal(monkeypatch)
    monkeypatch.setattr(otari_setup, "_ask_tools", lambda: pytest.fail("a named tool needs no question"))
    monkeypatch.setattr(otari_setup, "_interactive", lambda **k: not k["tools"])

    result = CliRunner().invoke(cli, _setup("codex"))

    assert result.exit_code == 0, result.output
    assert "Tools        Codex" in click.unstyle(result.output)
    assert _written(home) == {"codex"}


def test_json_and_no_wait_runs_are_not_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Tty(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(sys, "stdin", _Tty())
    monkeypatch.setattr(sys, "stdout", _Tty())
    assert not otari_setup._interactive(tools=("codex",), as_json=False, no_wait=False)  # noqa: SLF001
    assert not otari_setup._interactive(tools=(), as_json=True, no_wait=False)  # noqa: SLF001
    assert not otari_setup._interactive(tools=(), as_json=False, no_wait=True)  # noqa: SLF001


def test_only_a_terminal_on_both_ends_is_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Stream(io.StringIO):
        def __init__(self, tty: bool) -> None:
            super().__init__()
            self.tty = tty

        def isatty(self) -> bool:
            return self.tty

    for stdin, stdout, asked in ((True, True, True), (False, True, False), (True, False, False)):
        monkeypatch.setattr(sys, "stdin", _Stream(stdin))
        monkeypatch.setattr(sys, "stdout", _Stream(stdout))
        assert otari_setup._interactive(tools=(), as_json=False, no_wait=False) is asked  # noqa: SLF001


def test_the_skill_is_written_with_lf_bytes_whose_hash_is_the_recorded_one(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(home, monkeypatch)
    skill = _claude_skill(home)

    assert b"\r\n" not in skill.read_bytes()
    assert hashlib.sha256(skill.read_bytes()).hexdigest() == _records()[0]["sha256"]
    assert otari_setup._sha256_file(skill) == _records()[0]["sha256"]  # noqa: SLF001


def test_write_skill_does_not_translate_newlines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "SKILL.md"
    real_fdopen = os.fdopen
    seen: dict[str, Any] = {}

    def fdopen(descriptor: int, mode: str = "r", **options: Any) -> Any:
        seen.update(options)
        return real_fdopen(descriptor, mode, **options)

    monkeypatch.setattr(os, "fdopen", fdopen)
    otari_setup._write_skill(target, "a\nb\n")  # noqa: SLF001

    assert seen["newline"] == "\n"
    assert target.read_bytes() == b"a\nb\n"


def test_the_key_helper_on_windows_is_the_python_reader(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    store = KeyStore(URL)

    argv = store.helper_argv()

    assert argv[:3] == [sys.executable, "-I", "-c"]
    assert argv[3] == otari_setup._READ_KEY  # noqa: SLF001
    assert argv[4] == str(store._file)  # noqa: SLF001
    assert shlex.split(store.helper()) == argv


def test_the_windows_key_reader_prints_the_key(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = KeyStore(URL)
    store.save(KEY)
    with monkeypatch.context() as patched:
        patched.setattr(sys, "platform", "win32")
        argv = store.helper_argv()

    done = subprocess.run(argv, capture_output=True, text=True, check=False)  # noqa: S603

    assert done.returncode == 0, done.stderr
    assert done.stdout == KEY


# --------------------------------------------------------------------------- what a terminal sees


def _terminal(monkeypatch: pytest.MonkeyPatch, columns: int = 80) -> None:
    monkeypatch.setattr(otari_approval, "tty", lambda: True)
    monkeypatch.setattr(shutil, "get_terminal_size", lambda fallback=(80, 24): os.terminal_size((columns, 24)))  # noqa: ARG005
    monkeypatch.setenv("TERM", "xterm-256color")


def _reused_setup(home: Path, monkeypatch: pytest.MonkeyPatch, *args: str, reply: str = "The setup worked.") -> str:
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(
        otari_setup, "_test_request", lambda *a, **k: otari_setup.TestResult(ok=True, model="m", reply=reply)
    )
    result = CliRunner().invoke(cli, ["setup", "--url", URL, "--tool", "claude-code", "--wait", *args])
    assert result.exit_code == 0, result.output
    return click.unstyle(result.output)


def test_the_approve_path_answers_with_a_redirect_to_the_full_link() -> None:
    import http.client  # noqa: PLC0415

    approval = otari_setup.Approval()
    approval.authorize_url = f"{URL}/api/v1/oauth/apps/authorize?client_id=otari-cli&state=abc"
    server, redirect = otari_setup._serve_callback(approval, "https://x.example/")  # noqa: SLF001
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1])
        connection.request("GET", "/approve")
        response = connection.getresponse()
        assert response.status == 302
        assert response.getheader("Location") == approval.authorize_url
        assert not approval.done.is_set()
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
    assert redirect.endswith("/callback")


def test_an_idle_connection_does_not_hold_up_the_callback() -> None:
    import http.client  # noqa: PLC0415
    import socket  # noqa: PLC0415

    approval = otari_setup.Approval()
    server, redirect = otari_setup._serve_callback(approval, "https://x.example/")  # noqa: SLF001
    idle = socket.create_connection(("127.0.0.1", server.server_address[1]))
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        connection.request("GET", "/callback?code=c&state=s")
        assert connection.getresponse().status == 200
        connection.close()
        assert approval.done.wait(timeout=5)
    finally:
        idle.close()
        server.shutdown()
        server.server_close()


def _wait_out(monkeypatch: pytest.MonkeyPatch, said: list[str], **options: Any) -> None:
    monkeypatch.setattr(otari_approval, "APPROVAL_TIMEOUT_SEC", 0.3)
    with pytest.raises(otari_setup.SetupError, match="timed out"):
        otari_setup._approve(  # noqa: SLF001
            _Gateway(),  # type: ignore[arg-type]
            URL,
            limit=None,
            expiration="30-days",
            say=said.append,
            polished=True,
            **options,
            issuer=None,
        )


def test_a_terminal_sees_the_short_link_while_the_browser_opens(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("TERM", "dumb")
    monkeypatch.setattr("webbrowser.open", lambda *_: True)
    said: list[str] = []

    _wait_out(monkeypatch, said, open_browser=True)

    shown = [click.unstyle(line) for line in said]
    assert shown[0] == "Approve the key in your browser"
    assert shown[1].startswith("  Opened your browser. If it didn't open: http://127.0.0.1:")
    assert shown[1].endswith("/approve")
    assert not any("oauth/apps/authorize" in line for line in shown)


def test_a_terminal_without_a_browser_is_told_to_open_the_short_link(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TERM", "dumb")
    said: list[str] = []

    _wait_out(monkeypatch, said, open_browser=False)

    assert click.unstyle(said[1]).startswith("  Open this link to approve: http://127.0.0.1:")


def test_the_waiting_line_is_one_line_that_is_gone_afterwards(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    said: list[str] = []

    _wait_out(monkeypatch, said, open_browser=False)

    out = capsys.readouterr().out
    plain = click.unstyle(out)
    assert "Waiting for your approval · 0:0" in plain
    assert any(frame in plain for frame in otari_setup._SPINNER)  # noqa: SLF001
    assert "Still waiting" not in plain
    assert out.startswith("\x1b[?25l")
    assert out.endswith("\r\x1b[2K\x1b[?25h")
    assert not any("Waiting" in line for line in said)


def test_a_dumb_terminal_keeps_the_waiting_lines_and_no_cursor_movement(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("TERM", "dumb")
    said: list[str] = []

    _wait_out(monkeypatch, said, open_browser=False)

    assert capsys.readouterr().out == ""
    assert any("Waiting for your approval. " in click.unstyle(line) for line in said)


def test_the_waiting_line_is_erased_when_the_approval_arrives(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    approval = otari_setup.Approval()
    approval.done.set()

    otari_setup._wait_in_place(approval, time.monotonic() + 60)  # noqa: SLF001

    assert capsys.readouterr().out.endswith("\r\x1b[2K\x1b[?25h")


def test_a_terminal_setup_prints_files_only_when_asked(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _terminal(monkeypatch)
    quiet = _reused_setup(home, monkeypatch)
    assert "Files rewritten" not in quiet
    assert "Files written" not in quiet
    assert "otari.json" not in quiet

    _terminal(monkeypatch)
    verbose = _reused_setup(home, monkeypatch, "--verbose")
    assert "Files rewritten" in verbose
    assert "  " + os.path.join("~", ".claude", "otari.json") in verbose
    assert str(home) not in verbose


def test_a_piped_setup_still_lists_its_files_with_absolute_paths(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = _reused_setup(home, monkeypatch)

    assert "Files rewritten" in output
    assert str(home) in output


def test_a_terminal_setup_ends_on_the_next_step_and_says_the_limit_once(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _terminal(monkeypatch)

    output = _reused_setup(home, monkeypatch)

    last = output.strip().splitlines()[-1]
    assert last.startswith("Next: ")
    assert last.endswith(" claude")
    assert "See and revoke" not in output
    assert output.count("left on this key") == 2  # the approved block and the test block, each once


def test_no_limit_is_not_repeated_in_the_test_request(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _terminal(monkeypatch)
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch, limit=None)
    monkeypatch.setattr(
        otari_setup, "_test_request", lambda *a, **k: otari_setup.TestResult(ok=True, model="m", reply="Fine.")
    )

    result = CliRunner().invoke(cli, ["setup", "--url", URL, "--tool", "claude-code", "--wait"])

    assert click.unstyle(result.output).count("No spending limit on this key") == 1


def test_a_terminal_setup_with_no_tool_ends_on_status(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _terminal(monkeypatch)
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch, models=())

    result = CliRunner().invoke(cli, ["setup", "--url", URL, "--tool", "claude-code", "--wait"])

    last = click.unstyle(result.output).strip().splitlines()[-1]
    assert last.startswith("Next: ")
    assert last.endswith(" status")


def test_status_shows_where_to_manage_the_key(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch)
    otari_setup.update_manifest(url=URL, manage_url=f"{URL}/keys")

    result = CliRunner().invoke(cli, ["status", "--url", URL])

    assert f"\n  Manage   {URL}/keys" in click.unstyle(result.output)
    assert f"\n  Address  {URL}" in click.unstyle(result.output)


def test_the_test_reply_wraps_at_word_boundaries_under_its_own_line(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _terminal(monkeypatch, columns=40)
    reply = "A seal's whiskers can detect the tiny wake left by a fish swimming past, up to a minute later."

    output = _reused_setup(home, monkeypatch, reply=reply)

    lines = output.splitlines()
    start = lines.index("  ✓ It worked. m replied:")
    block = []
    for line in lines[start + 1 :]:
        if not line.startswith("    "):
            break
        block.append(line)
    assert len(block) > 1
    assert all(len(line) <= 40 for line in block)
    assert " ".join(line.strip() for line in block) == f'"{reply}"'


def test_the_approved_line_keeps_the_stored_path_on_a_line_of_its_own(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _terminal(monkeypatch, columns=60)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    _use_gateway(monkeypatch, key=NEW_KEY)
    monkeypatch.setattr(otari_setup, "_require_cli_app", lambda *_: None)
    monkeypatch.setattr(otari_setup, "_approve", lambda *a, **k: (NEW_KEY, [], f"{URL}/keys"))

    result = CliRunner().invoke(cli, ["setup", "--url", URL, "--tool", "claude-code", "--no-test", "--wait"])

    lines = click.unstyle(result.output).splitlines()
    approved = lines.index("✓ Approved. The key ending in -key")
    stored = os.path.join("~", ".config", "otari", "keys", "api.otari.example.key")
    assert lines[approved + 1] == f"  Stored in {stored}"
    assert otari_setup._read_manifest()["manage_url"] == f"{URL}/keys"  # noqa: SLF001


def test_the_checklist_collapses_to_its_answer(home: Path, pi: _Pi, monkeypatch: pytest.MonkeyPatch) -> None:
    _at_a_terminal(monkeypatch)
    _keys(monkeypatch, "\x1b[B", " ", "\r")

    output = click.unstyle(_setup_run().output)

    assert "✓ Which coding tools should use Otari?  Claude Code, OpenCode, Pi, Hermes\n\nCoding tools" in output


def test_windows_runs_the_tool_and_exits_with_its_code(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[list[str]] = []

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        ran.append(argv)
        assert kwargs["env"]["X"] == "1"
        return subprocess.CompletedProcess(argv, 3)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(shutil, "which", lambda binary, path=None: f"C:/bin/{binary}.cmd")  # noqa: ARG005
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(signal, "signal", lambda *a: None)
    monkeypatch.setattr(os, "execvpe", lambda *a: pytest.fail("exec on Windows"))

    with pytest.raises(SystemExit) as exited:
        otari_setup._exec("claude", ["claude", "-p", "hi"], {"X": "1", "PATH": ""})  # noqa: SLF001

    assert exited.value.code == 3
    assert ran == [["C:/bin/claude.cmd", "-p", "hi"]]


def test_claude_settings_respects_claude_config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom_dir = tmp_path / "custom-claude"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(custom_dir))

    assert otari_setup._claude_settings() == custom_dir / "otari.json"  # noqa: SLF001

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", ".claude-alt")

    assert otari_setup._claude_settings() == (tmp_path / ".claude-alt" / "otari.json").absolute()  # noqa: SLF001


# --------------------------------------------------------------------------- the free first request


class _FreeTerms(_ChatClient):
    """A gateway that puts a request on free terms: it forces gpt-oss whatever model was asked for.

    The forced model takes low, medium and high only; any other `reasoning_effort` reaches the providers, which
    refuse it, and the gateway turns their mixed refusals into one 502. `dead` is every provider down.
    """

    def __init__(self, forced: str = "openai/gpt-oss-120b", *, dead: bool = False, sponsored: bool = True) -> None:
        super().__init__()
        self.forced, self.dead, self.sponsored = forced, dead, sponsored

    def post(self, url: str, *, json: dict[str, object], **_: object) -> httpx.Response:
        self.bodies.append(dict(json))
        if self.dead or json.get("reasoning_effort", "low") not in ("low", "medium", "high"):
            return httpx.Response(502, json={"detail": "All upstream providers failed"})
        reply = {"model": self.forced, "choices": [{"message": {"content": "Seals sleep in their sleep."}}]}
        headers = {"otari-request-id": "r1"}
        if self.sponsored:
            headers["Otari-Sponsored"] = "true"
        return httpx.Response(200, json=reply, headers=headers)


def test_a_free_first_request_is_answered_in_one_request_and_names_the_model_that_answered() -> None:
    client = _FreeTerms()

    result = otari_setup._test_request(client, URL, KEY, "z-ai/glm-5.3")  # type: ignore[arg-type]  # noqa: SLF001

    assert result.ok
    assert len(client.bodies) == 1
    assert result.model == "z-ai/glm-5.3"
    assert result.answered == "openai/gpt-oss-120b"
    assert result.sponsored


@pytest.mark.parametrize(
    ("asked", "answered"),
    [
        ("z-ai/glm-5.3", "gpt-oss-120b"),
        ("openai/gpt-oss-120b", "gpt-oss-120b"),
        ("my-alias", "openai/gpt-oss-120b"),
        ("z-ai/glm-5.3", "zai-org/GLM-5.3"),
    ],
)
def test_the_model_names_never_decide_whether_a_request_was_sponsored(asked: str, answered: str) -> None:
    client = _FreeTerms(forced=answered, sponsored=False)

    result = otari_setup._test_request(client, URL, KEY, asked)  # type: ignore[arg-type]  # noqa: SLF001

    assert result.ok
    assert not result.sponsored


@pytest.mark.parametrize("value", ["true", "True"])
def test_the_sponsored_header_marks_the_answer_whatever_model_answered(value: str) -> None:
    class _Marked(_ChatClient):
        def post(self, *_: object, **__: object) -> httpx.Response:
            reply = {"model": "zai-org/GLM-5.3", "choices": [{"message": {"content": "Hi."}}]}
            return httpx.Response(200, json=reply, headers={"Otari-Sponsored": value})

    result = otari_setup._test_request(_Marked(), URL, KEY, "z-ai/glm-5.3")  # type: ignore[arg-type]  # noqa: SLF001

    assert result.sponsored


def test_a_reply_that_names_no_model_leaves_the_answering_model_unknown() -> None:
    result = otari_setup._test_request(_ChatClient(), URL, KEY, "some/model")  # type: ignore[arg-type]  # noqa: SLF001

    assert result.ok
    assert result.answered is None
    assert not result.sponsored


def test_the_model_header_names_the_answer_when_the_body_does_not() -> None:
    class _Header(_ChatClient):
        def post(self, url: str, *, json: dict[str, object], **_: object) -> httpx.Response:
            reply = {"choices": [{"message": {"content": "Hi."}}]}
            return httpx.Response(200, json=reply, headers={"Otari-Model": "gpt-oss-120b"})

    result = otari_setup._test_request(_Header(), URL, KEY, "z-ai/glm-5.3")  # type: ignore[arg-type]  # noqa: SLF001

    assert result.answered == "gpt-oss-120b"


def test_a_502_is_never_retried_and_does_not_show_the_raw_upstream_string() -> None:
    client = _FreeTerms(dead=True)

    result = otari_setup._test_request(client, URL, KEY, "z-ai/glm-5.3")  # type: ignore[arg-type]  # noqa: SLF001

    assert not result.ok
    assert result.unavailable
    assert len(client.bodies) == 1
    assert "All upstream providers failed" not in result.error


@pytest.mark.parametrize(
    ("response", "unavailable"),
    [
        (httpx.Response(502, json={"detail": "All upstream providers failed"}), True),
        (httpx.Response(502, text="<html><body>Bad Gateway</body></html>"), True),
        (httpx.Response(502, text=""), True),
        (httpx.Response(502, json={"detail": "Provider quota exceeded"}), False),
        (httpx.Response(503, json={"detail": "Overloaded"}), False),
    ],
)
def test_only_a_502_that_says_nothing_answered_loses_its_own_reason(
    response: httpx.Response, unavailable: bool
) -> None:
    class _Fails(_ChatClient):
        def post(self, *_: object, **__: object) -> httpx.Response:
            return response

    result = otari_setup._test_request(_Fails(), URL, KEY, "z-ai/glm-5.3")  # type: ignore[arg-type]  # noqa: SLF001

    assert result.unavailable is unavailable
    assert ("Provider quota exceeded" in result.error or "Overloaded" in result.error) is not unavailable


def test_the_unavailable_message_claims_no_tool_files_when_no_tool_was_set_up() -> None:
    said = otari_setup._unavailable_message("Nothing answered.", tools_in_place=False)  # noqa: SLF001

    assert "tools" not in said
    assert "Try it again in a minute" in said


def test_a_proxys_502_is_asked_once_so_nothing_is_charged_twice() -> None:
    class _Proxy(_ChatClient):
        def post(self, url: str, *, json: dict[str, object], **_: object) -> httpx.Response:
            self.bodies.append(dict(json))
            return httpx.Response(502, text="<html>Bad Gateway</html>")

    client = _Proxy()

    result = otari_setup._test_request(client, URL, KEY, "z-ai/glm-5.3")  # type: ignore[arg-type]  # noqa: SLF001

    assert not result.ok
    assert len(client.bodies) == 1


def _free_terms_cli(monkeypatch: pytest.MonkeyPatch, gateway: _ChatClient, models: tuple[str, ...]) -> None:
    class _Served(_Gateway):
        def post(self, *_: object, **kwargs: Any) -> httpx.Response:
            return gateway.post(URL, **kwargs)

    monkeypatch.setattr(httpx, "Client", lambda **_: _Served(models=models))


def _free_setup(
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    *args: str,
    gateway: _ChatClient | None = None,
    hosted: bool = True,
) -> Any:
    monkeypatch.setattr(otari_setup, "HOSTED_URLS", (URL,) if hosted else ())
    KeyStore(URL).save(KEY)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    _free_terms_cli(monkeypatch, gateway or _FreeTerms(), ("z-ai/glm-5.3",))
    return CliRunner().invoke(cli, ["setup", "--url", URL, "--tool", "claude-code", "--wait", *args])


def test_setup_on_free_terms_says_who_answered_and_that_the_tools_model_needs_funds(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _free_setup(home, monkeypatch)

    output = click.unstyle(result.output)
    assert result.exit_code == 0, output
    assert "openai/gpt-oss-120b replied:" in output
    assert "Test request to z-ai/glm-5.3" in output
    assert "This was your free first request, answered by openai/gpt-oss-120b." in output
    assert "Your account needs funds or a plan before z-ai/glm-5.3 works." in output
    assert "Add funds in the dashboard's Billing page, then run: " in output
    assert "Seals sleep in their sleep." in output


def test_the_billing_link_comes_from_the_dashboard_the_gateway_named_for_the_key(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    otari_setup.update_manifest(url=URL, manage_url="https://otari.example/dashboard/keys?region=eu")

    result = _free_setup(home, monkeypatch)

    output = click.unstyle(result.output)
    assert result.exit_code == 0, output
    assert "Add funds at https://otari.example/dashboard/organization/billing?region=eu, then run: " in output


def test_a_gateway_that_is_not_the_hosted_service_gets_no_free_request_or_billing_advice(
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    otari_setup.update_manifest(url=URL, manage_url="https://otari.example/dashboard/keys")
    _terminal(monkeypatch)

    result = _free_setup(home, monkeypatch, hosted=False)

    output = click.unstyle(result.output)
    assert result.exit_code == 0, output
    assert "openai/gpt-oss-120b replied:" in output
    assert "your free first request" not in output
    assert "Billing" not in output
    assert "funds" not in output
    assert "Next: " in output
    assert "add funds" not in output


def test_a_reasoning_model_that_spends_its_reply_on_thinking_still_passes_the_test(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Thinks(_ChatClient):
        def post(self, url: str, *, json: dict[str, object], **_: object) -> httpx.Response:
            self.bodies.append(dict(json))
            reply = {"model": "z-ai/glm-5.3", "choices": [{"message": {"content": None, "reasoning": "hmm"}}]}
            return httpx.Response(200, json=reply)

    client = _Thinks()
    KeyStore(URL).save(KEY)
    monkeypatch.setenv("HOME", str(home))
    _free_terms_cli(monkeypatch, client, ("z-ai/glm-5.3",))

    result = CliRunner().invoke(cli, ["setup", "--url", URL, "--tool", "claude-code", "--wait"])

    output = click.unstyle(result.output)
    assert result.exit_code == 0, output
    assert "z-ai/glm-5.3 answered, but sent no text." in output
    assert 'replied: ""' not in output
    assert otari_setup.TEST_MAX_TOKENS >= 1024
    assert client.bodies[0]["max_tokens"] == otari_setup.TEST_MAX_TOKENS
    assert client.bodies[0]["reasoning_effort"] == "low"


@pytest.mark.parametrize(
    "manage", [None, "", "ftp://otari.example/keys", "https://otari.example/elsewhere", "https://[bad/keys"]
)
def test_no_trusted_key_page_means_no_invented_billing_link(manage: str | None) -> None:
    assert otari_setup._billing_page(manage) is None  # noqa: SLF001


def test_a_key_page_recorded_for_another_gateway_is_not_used_for_the_billing_link(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    otari_setup.update_manifest(url="https://other.example", manage_url="https://other.example/keys")

    result = _free_setup(home, monkeypatch)

    output = click.unstyle(result.output)
    assert result.exit_code == 0, output
    assert "other.example" not in output
    assert "Add funds in the dashboard's Billing page, then run: " in output


def test_polished_output_on_free_terms_makes_funding_the_next_step(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _terminal(monkeypatch)

    result = _free_setup(home, monkeypatch)

    output = click.unstyle(result.output)
    assert result.exit_code == 0, output
    assert "Next: add funds or a plan, then " in output
    assert "Next: otari claude" not in output


def test_polished_output_without_free_terms_still_points_at_the_tool(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _terminal(monkeypatch)

    result = _free_setup(home, monkeypatch, gateway=_FreeTerms(sponsored=False))

    output = click.unstyle(result.output)
    assert result.exit_code == 0, output
    assert "Next: " in output
    assert "add funds" not in output


def test_free_terms_notice_never_claims_tools_when_none_were_set_up() -> None:
    result = otari_setup.TestResult(ok=True, model="z-ai/glm-5.3", answered="openai/gpt-oss-120b", sponsored=True)

    text = click.unstyle(otari_setup._free_terms_notice(result, billing=None, start=None))  # noqa: SLF001

    assert "set up on" not in text
    assert "then run: otari setup" in text


def test_setup_on_free_terms_reports_the_answering_model_in_json_without_a_billing_verdict(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _free_setup(home, monkeypatch, "--json")

    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["ok"] is True
    assert report["model"] == "z-ai/glm-5.3"
    assert report["test"]["answered_model"] == "openai/gpt-oss-120b"
    assert "free_terms" not in report["test"]


def test_an_alias_that_resolves_to_gpt_oss_without_the_header_gets_no_free_request_notice(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _free_setup(home, monkeypatch, gateway=_FreeTerms(sponsored=False))

    output = click.unstyle(result.output)
    assert result.exit_code == 0, output
    assert "openai/gpt-oss-120b replied:" in output
    assert "your free first request" not in output
    assert "funds" not in output


def test_setup_whose_test_request_gets_a_502_exits_6_in_plain_words(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _free_setup(home, monkeypatch, "--json", gateway=_FreeTerms(dead=True))

    assert result.exit_code == 6
    report = json.loads(result.stdout)
    assert report["reason"] == "test_failed"
    assert "All upstream providers failed" not in report["message"]
    assert "Try it again in a minute" in report["message"]
    assert report["next"] == "otari setup"


class _LoopbackGateway:
    """A real HTTP server on 127.0.0.1 that answers the chat route as `_FreeTerms` does, to test over a socket."""

    def __init__(self, *, dead: bool = False) -> None:
        import http.server  # noqa: PLC0415

        seen: list[dict[str, object]] = []
        self.bodies = seen

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append(body)
                failed = dead or body.get("reasoning_effort") not in ("low", "medium", "high")
                payload = (
                    {"detail": "All upstream providers failed"}
                    if failed
                    else {"model": "openai/gpt-oss-120b", "choices": [{"message": {"content": "Hello."}}]}
                )
                data = json.dumps(payload).encode()
                self.send_response(502 if failed else 200)
                if not failed:
                    self.send_header("Otari-Sponsored", "true")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_: object) -> None: ...

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.mark.parametrize("dead", [False, True])
def test_the_test_request_over_a_real_socket_asks_once_and_answers_or_fails_in_plain_words(dead: bool) -> None:
    gateway = _LoopbackGateway(dead=dead)
    try:
        with httpx.Client(trust_env=False) as client:
            result = otari_setup._test_request(client, gateway.url, KEY, "z-ai/glm-5.3")  # noqa: SLF001
    finally:
        gateway.close()

    assert [body.get("reasoning_effort") for body in gateway.bodies] == ["low"]
    assert result.ok is not dead
    if dead:
        assert "All upstream providers failed" not in result.error
    else:
        assert result.answered == "openai/gpt-oss-120b"
        assert result.sponsored


def _mixed_catalog() -> list[dict[str, Any]]:
    return [{"id": f"v/coder-{i:02d}"} for i in range(58)] + [{"id": "v/m58"}, {"id": "v/m59"}]


def test_personal_models_survive_setup_and_refresh_but_cannot_expand_key_access(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway
) -> None:
    catalog.rows = _mixed_catalog()
    runner = CliRunner()

    def run(*args: str) -> str:
        result = runner.invoke(cli, list(args))
        assert result.exit_code == 0, result.output
        assert KEY not in result.output
        return result.output

    def picker() -> list[str]:
        run("opencode")
        return list(json.loads(Path(launched[-1][2]["OPENCODE_CONFIG"]).read_text())["provider"]["otari"]["models"])

    assert len(picker()) == 58
    assert "v/m59" in run("models", "search", "m59")
    assert "v/m58" not in run("models", "search", "m59")
    assert runner.invoke(cli, ["models", "add", "missing"]).exit_code != 0
    run("models", "add", "v/m59")
    run("models", "add", "v/m59")
    run(*_setup("opencode", "claude-code"))
    assert len(picker()) == 59 and "v/m59" in picker()
    run("claude")
    options = json.loads(_settings_path(home).read_text())["modelPicker"]["options"]
    assert [option["model"] for option in options] == picker()
    run("models", "--all")
    assert len(picker()) == 60
    run("models", "--coding")
    assert len(picker()) == 59
    catalog.rows.pop()
    assert "v/m59" not in picker()
    run("models", "remove", "v/m59")
    catalog.rows.append({"id": "v/m59"})
    assert len(picker()) == 58
    run("opencode", "--model", "otari/v/m59")
    assert "v/m59" in json.loads(Path(launched[-1][2]["OPENCODE_CONFIG"]).read_text())["provider"]["otari"]["models"]
    assert "v/m59" not in picker()


def test_pi_refresh_limits_choices_and_includes_added_models(
    pi: _Pi, pi_launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway
) -> None:
    pi.have(otari_setup.PI_OTARI, "0.9.1")
    catalog.rows = [{"id": f"vendor/coder-{i:02d}"} for i in range(58)] + [{"id": "vendor/m49"}]
    runner = CliRunner()
    assert runner.invoke(cli, ["models", "add", "vendor/m49"]).exit_code == 0
    assert runner.invoke(cli, ["pi"]).exit_code == 0
    selected = pi_launched[0][2]["OTARI_MODELS"].split(",")
    assert len(selected) == 59
    assert "vendor/m49" in selected


def test_codex_chat_only_changes_only_the_launch_profile(
    home: Path,
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog.rows = [{"id": "vendor/coder"}]
    visible = {
        "visibility": "list",
        "apply_patch_tool_type": "freeform",
        "default_reasoning_level": "low",
        "supported_reasoning_levels": [{"effort": "low"}],
    }
    hidden = {
        **visible,
        "visibility": "hide",
        "use_responses_lite": True,
        "tool_mode": "code_mode_only",
        "supports_search_tool": True,
    }
    models = json.dumps({"models": [visible, hidden]})
    monkeypatch.setattr("otari_agent._codex_catalog.catalog", lambda _, chosen: models)
    monkeypatch.setenv("OTARI_CODEX_CHAT_ONLY", "1")
    assert CliRunner().invoke(cli, ["codex"]).exit_code == 0
    pinned = home / ".codex" / f"{launched[-1][1][2]}.config.toml"
    settings = tomllib.loads(pinned.read_text())
    assert settings["web_search"] == "disabled"
    assert settings["model_providers"]["otari"]["http_headers"] == {"Otari-Omit-Reasoning-Effort": "true"}
    chat = json.loads(Path(settings["model_catalog_json"]).read_text())["models"]
    assert chat == [{"visibility": mode, "supported_reasoning_levels": []} for mode in ("list", "hide")]
    profile = tomllib.loads((home / ".codex/otari.config.toml").read_text())
    assert "web_search" not in profile
    assert "http_headers" not in profile["model_providers"]["otari"]
    assert Path(profile["model_catalog_json"]).read_text() == models


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('model = "vendor/coder"', "requires a Codex version with a readable model catalog"),
        ('model_catalog_json = "unterminated', "Could not read the Codex profile"),
    ],
)
def test_chat_only_rejects_an_unusable_profile(
    home: Path, monkeypatch: pytest.MonkeyPatch, text: str, message: str
) -> None:
    monkeypatch.setenv("OTARI_CODEX_CHAT_ONLY", "1")
    profile = home / "otari.config.toml"
    profile.write_text(text)
    with pytest.raises(_common.SetupError, match=message):
        _codex_catalog.launch_profile(profile)
    assert profile.read_text() == text


@pytest.mark.parametrize("search", ["disabled", "live"])
def test_chat_only_profile_with_existing_search_setting(
    home: Path, monkeypatch: pytest.MonkeyPatch, search: str
) -> None:
    monkeypatch.setenv("OTARI_CODEX_CHAT_ONLY", "1")
    path = _common.state_dir() / "codex-models.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"models": [{"slug": "test"}]}))
    profile = home / "otari.config.toml"
    profile.write_text(f'web_search = "{search}"\nmodel_catalog_json = {json.dumps(str(path))}\n')
    if search == "live":
        with pytest.raises(_common.SetupError, match="web_search"):
            _codex_catalog.launch_profile(profile)
    else:
        pinned = _codex_catalog.launch_profile(profile)
        assert tomllib.loads((home / f"{pinned}.config.toml").read_text())["web_search"] == "disabled"


@pytest.mark.parametrize("models", ["{", "{}", '{"models": null}', '{"models": [42]}'])
def test_chat_only_reports_unreadable_catalog(
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
    models: str,
) -> None:
    catalog.rows = [{"id": "vendor/coder"}]
    monkeypatch.setattr(_codex_catalog, "catalog", lambda _, chosen: models)
    monkeypatch.setenv("OTARI_CODEX_CHAT_ONLY", "1")
    result = CliRunner().invoke(cli, ["codex"])
    assert result.exit_code != 0
    assert "Could not read the Codex model catalog" in result.output
    assert not launched


def test_codex_refresh_writes_only_selected_visible_models_and_keeps_native_instructions(
    home: Path,
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundled = [
        {"slug": "native", "visibility": "list", "base_instructions": "native instructions"},
        {"slug": "internal", "visibility": "hide"},
    ]

    def probe(argv: list[str], **_: Any) -> subprocess.CompletedProcess[bytes]:
        assert argv[1:] == ["debug", "models", "--bundled"]
        return subprocess.CompletedProcess(argv, 0, json.dumps({"models": bundled}).encode())

    monkeypatch.setattr(subprocess, "run", probe)
    catalog.rows = _mixed_catalog()
    catalog.rows[0].update(
        context_window=256000,
        reasoning={"supported_efforts": ["high", "low", "max", "unknown"]},
        architecture={"input_modalities": ["text", "image", "audio", "bad"]},
        description="Do not copy this",
    )
    for row, efforts in zip(catalog.rows[1:5], [["none", "high"], ["high", "medium"], ["high"], ["bad"]], strict=True):
        row.update(reasoning={"supported_efforts": efforts, "default_enabled": False})
    catalog.rows[1]["architecture"] = {"input_modalities": "image"}
    runner = CliRunner()
    assert runner.invoke(cli, ["codex"]).exit_code == 0
    profile = tomllib.loads((home / ".codex/otari.config.toml").read_text())
    path = Path(profile["model_catalog_json"])
    assert KEY not in path.read_text() and "Do not copy this" not in path.read_text()
    entries = json.loads(path.read_text())["models"]
    assert len(entries) == 59 and entries[-1] == bundled[-1]
    assert entries[0]["base_instructions"] == "native instructions"
    assert entries[0]["supports_reasoning_summaries"] is False
    assert entries[0]["supports_parallel_tool_calls"] is False
    assert entries[0]["context_window"] == 256000
    assert entries[0]["input_modalities"] == ["text", "image"]
    assert "input_modalities" not in entries[1]
    assert [row.get("default_reasoning_level") for row in entries[:5]] == ["low", "none", "medium", "high", None]
    assert [level["effort"] for level in entries[0]["supported_reasoning_levels"]] == ["high", "low"]
    assert runner.invoke(cli, ["models", "add", "v/m59"]).exit_code == 0
    assert runner.invoke(cli, ["codex", "-m", "v/m59"]).exit_code == 0
    assert launched[-1][1][-2:] == ["-m", "v/m59"]
    assert json.loads(path.read_text())["models"][-2]["slug"] == "v/m59"
    catalog.status = 403
    assert runner.invoke(cli, ["codex"]).exit_code != 0
    assert len(launched) == 2


def test_new_gateway_and_logout_forget_personal_additions(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway
) -> None:
    runner = CliRunner()
    assert runner.invoke(cli, ["models", "add", "vendor/model"]).exit_code == 0
    assert runner.invoke(cli, ["models", "--all"]).exit_code == 0
    assert read_manifest()["model_preferences"] == {"all": True, "added": ["vendor/model"]}
    otari_setup._write_manifest("https://another.example", [], None)  # noqa: SLF001
    assert "model_preferences" not in read_manifest()
    otari_setup.update_manifest(url=URL)
    assert runner.invoke(cli, ["models", "--all"]).exit_code == 0
    assert runner.invoke(cli, ["logout"]).exit_code == 0
    assert "model_preferences" not in read_manifest()


def test_hermes_uses_only_child_environment_for_key_and_preserves_a_session_override(
    home: Path,
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_hermes, "configure", lambda binary: None)
    catalog.rows = _mixed_catalog()
    runner = CliRunner()
    setup = runner.invoke(cli, _setup("hermes"))
    assert setup.exit_code == 0, setup.output
    assert "hermes" in read_manifest()
    assert runner.invoke(cli, ["models", "add", "v/m59"]).exit_code == 0
    listing = runner.invoke(cli, ["hermes", "--list-models"])
    assert len(listing.output.splitlines()) == 59 and not launched
    assert runner.invoke(cli, ["hermes"]).exit_code == 0
    binary, argv, env = launched[0]
    assert binary == "hermes"
    assert argv == ["hermes", "chat", "--provider", "otari", "-m", "v/coder-00"]
    assert env["OTARI_MODELS"].split(",") == listing.output.splitlines()
    assert env["OTARI_API_KEY"] == KEY and env["OTARI_BASE_URL"] == URL + "/api/v1"
    assert KEY not in str(read_manifest()) and KEY not in listing.output
    assert runner.invoke(cli, ["hermes", "--model=v/m59"]).exit_code == 0
    assert launched[-1][1] == ["hermes", "chat", "--provider", "otari", "--model=v/m59"]
    assert runner.invoke(cli, ["hermes", "-mv/m59"]).exit_code == 0
    assert launched[-1][1][-2:] == ["otari", "-mv/m59"]
    assert runner.invoke(cli, ["hermes", "--base-url=https://another.example"]).exit_code != 0
    assert len(launched) == 3


@pytest.mark.parametrize("tool", ["claude", "codex"])
def test_offline_picker_requires_a_matching_key_and_no_recent_denial(
    launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway, tool: str
) -> None:
    runner = CliRunner()
    catalog.status = 503
    assert runner.invoke(cli, [tool]).exit_code == 0
    KeyStore(URL).save("another-key")
    catalog.key = "another-key"
    assert runner.invoke(cli, [tool]).exit_code != 0
    KeyStore(URL).save(KEY)
    catalog.key = KEY
    catalog.status = 403
    assert runner.invoke(cli, ["models"]).exit_code != 0
    catalog.status = 503
    assert runner.invoke(cli, [tool]).exit_code != 0
    assert len(launched) == 1


@pytest.mark.parametrize("folder", ["otari", "model-providers/otari"])
def test_hermes_warns_about_an_old_provider_without_changing_it(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], monkeypatch: pytest.MonkeyPatch, folder: str
) -> None:
    manifest = home / ".hermes" / "plugins" / folder / "plugin.yaml"
    manifest.parent.mkdir(parents=True)
    original = "name: otari\nversion: 0.1.0\n"
    manifest.write_text(original)

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert argv[1:] == ["--version"]
        return subprocess.CompletedProcess(argv, 0, "Hermes Agent v0.22.5", "")

    monkeypatch.setattr(subprocess, "run", run)
    runner = CliRunner()
    setup = runner.invoke(cli, _setup("hermes"))
    assert setup.exit_code == 0, setup.output
    assert "hermes plugins update otari" in setup.output
    launch = runner.invoke(cli, ["hermes"])
    assert launch.exit_code == 0 and launched
    assert "0.2.0" in launch.stderr and "hermes plugins update otari" in launch.stderr
    listing = runner.invoke(cli, ["hermes", "--list-models"])
    assert listing.exit_code == 0 and "plugins update" not in listing.output
    assert manifest.read_text() == original


@pytest.mark.parametrize("version", ["0.2.0", "0.10.0"])
def test_hermes_current_plugin_needs_no_warning(home: Path, version: str) -> None:
    directory = home / ".hermes" / "plugins" / "otari"
    directory.mkdir(parents=True)
    (directory / "plugin.yml").write_text(f'version: "{version}"')
    assert _hermes.picker_warning() is None


@pytest.mark.parametrize("contents", [None, "version: [", "version: unknown", "[]"])
def test_hermes_unreadable_version_is_advisory(home: Path, contents: str | None) -> None:
    directory = home / ".hermes" / "plugins" / "otari"
    directory.mkdir(parents=True)
    if contents:
        (directory / "plugin.yaml").write_text(contents)
    assert "Could not verify" in (_hermes.picker_warning() or "")


def test_hermes_install_checks_version_preserves_existing_provider_and_never_gives_installer_a_key(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("OTARI_API_KEY", KEY)
    calls = []
    version = "0.18.0"

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if argv[1:] == ["--version"]:
            return subprocess.CompletedProcess(argv, 0, f"Hermes Agent v{version}", "")
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert "OTARI_API_KEY" not in kwargs["env"]
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(otari_setup.SetupError, match="0.22.5"):
        _hermes.configure("hermes")
    assert not calls
    version = "0.22.5"
    _hermes.configure("hermes")
    (home / "plugins" / "otari").mkdir(parents=True)
    _hermes.configure("hermes")
    assert calls == [["hermes", "plugins", "install", "otari"]]


def test_no_coding_models_require_an_explicit_choice(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway
) -> None:
    catalog.rows = [{"id": "vendor/chat", "supported_parameters": ["tools"]}]
    runner = CliRunner()
    setup = runner.invoke(cli, _setup("opencode"))
    assert "otari setup --model ID" in setup.output
    assert "vendor/chat" in runner.invoke(cli, ["models", "--browse"]).output
    for tool in ("opencode", "claude", "codex", "hermes"):
        result = runner.invoke(cli, [tool])
        assert result.exit_code != 0 and "otari models add ID" in result.output
    assert not launched
    assert runner.invoke(cli, ["models", "add", "vendor/chat"]).exit_code == 0
    assert runner.invoke(cli, _setup("opencode")).exit_code == 0
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    assert runner.invoke(cli, ["models", "remove", "vendor/chat"]).exit_code == 0
    assert runner.invoke(cli, ["opencode"]).exit_code != 0
    assert len(launched) == 1


def test_switching_back_to_coding_does_not_restore_all_models_during_an_outage(
    launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway
) -> None:
    runner = CliRunner()
    assert runner.invoke(cli, ["models", "--all"]).exit_code == 0
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    assert runner.invoke(cli, ["models", "--coding"]).exit_code == 0
    catalog.status = 503
    assert runner.invoke(cli, ["opencode"]).exit_code != 0
    assert len(launched) == 1


def test_upgrade_keeps_a_legacy_default_until_removed(
    launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway
) -> None:
    runner = CliRunner()
    otari_setup.update_manifest(model_preferences=None, picker_snapshots=None)
    catalog.status = 503
    assert runner.invoke(cli, ["claude"]).exit_code != 0
    catalog.status = 200
    catalog.rows = [{"id": "vendor/model"}]
    assert "vendor/model (default)" in runner.invoke(cli, ["models"]).output
    assert runner.invoke(cli, ["claude"]).exit_code == 0
    assert runner.invoke(cli, _setup("opencode")).exit_code == 0
    assert runner.invoke(cli, ["models", "remove", "vendor/model"]).exit_code == 0
    assert runner.invoke(cli, ["claude"]).exit_code != 0
    assert len(launched) == 1


@pytest.mark.parametrize("tool", ["hermes", "pi"])
def test_environment_picker_keeps_only_verified_ids_on_an_outage(
    pi: _Pi, pi_launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway, tool: str
) -> None:
    pi.have(otari_setup.PI_OTARI, "0.9.1")
    runner = CliRunner()
    assert runner.invoke(cli, [tool]).exit_code == 0
    catalog.status = 503
    assert runner.invoke(cli, [tool]).exit_code == 0
    assert [env["OTARI_MODELS"] for _, _, env in pi_launched] == ["vendor/coder"] * 2
    KeyStore(URL).save("another-key")
    catalog.key = "another-key"
    assert runner.invoke(cli, [tool]).exit_code != 0
    KeyStore(URL).save(KEY)
    catalog.key = KEY
    catalog.status = 403
    denied = runner.invoke(cli, [tool])
    assert denied.exit_code != 0 and "permissions" in denied.output
    assert "settings changed" not in denied.output
    catalog.status = 503
    assert runner.invoke(cli, [tool]).exit_code != 0
    assert len(pi_launched) == 2


@pytest.mark.parametrize("status", [200, 403])
def test_repeating_setup_invalidates_other_saved_pickers_on_empty_or_refused_catalog(
    launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway, status: int
) -> None:
    runner = CliRunner()
    assert runner.invoke(cli, ["claude"]).exit_code == 0
    catalog.status, catalog.rows = status, []
    runner.invoke(cli, _setup("opencode"))
    catalog.status = 503
    assert runner.invoke(cli, ["claude"]).exit_code != 0
    assert len(launched) == 1


def test_concurrent_refresh_keeps_the_other_tools_new_snapshot(
    launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner()
    original = otari_setup._launch_catalog  # noqa: SLF001

    def refresh(manifest: dict[str, Any], key: str) -> picker_models.Catalog:
        result = original(manifest, key)
        otari_setup.update_manifest(picker_snapshots={"codex": "another-launch"})
        return result

    monkeypatch.setattr(otari_setup, "_launch_catalog", refresh)
    assert runner.invoke(cli, ["claude"]).exit_code == 0
    snapshots = read_manifest()["picker_snapshots"]
    assert snapshots["codex"] == "another-launch"
    assert snapshots["claude-code"]
    assert len(launched) == 1


def test_opencode_omits_partial_modalities_and_unknown_capabilities() -> None:
    model = {"architecture": {"input_modalities": ["image"], "output_modalities": []}, "supported_parameters": []}
    models = json.loads(_opencode.configuration(URL, {"coder": model}, []))["provider"]["otari"]["models"]
    assert models["coder"] == {"attachment": True, "reasoning": False, "variants": {}}


def test_opencode_override_is_isolated_from_later_offline_launches(
    launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway
) -> None:
    runner = CliRunner()
    assert runner.invoke(cli, ["opencode", "-m", "otari/vendor/model"]).exit_code == 0
    session = Path(launched[-1][2]["OPENCODE_CONFIG"])
    assert "vendor/model" in session.read_text()
    catalog.status = 503
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    normal = Path(launched[-1][2]["OPENCODE_CONFIG"])
    assert normal != session and "vendor/model" not in normal.read_text()
    otari_setup._opencode_config().write_text("another gateway")  # noqa: SLF001
    assert URL in normal.read_text() and URL in session.read_text()
    assert runner.invoke(cli, ["logout"]).exit_code == 0
    assert not session.exists() and not normal.exists()


@pytest.mark.parametrize("tool", ["opencode", "codex", "claude", "hermes"])
def test_offline_launch_rechecks_snapshot_after_concurrent_preference_change(
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
) -> None:
    runner = CliRunner()
    assert runner.invoke(cli, [tool]).exit_code == 0

    def change(*_: Any) -> None:
        otari_setup.update_manifest(
            model_preferences={"all": True}, opencode_snapshot=None, picker_snapshots=None, environment_picker=None
        )
        raise otari_setup.SetupError("offline", reason="unreachable")

    monkeypatch.setattr(otari_setup, "_launch_catalog", change)
    assert runner.invoke(cli, [tool]).exit_code != 0
    assert len(launched) == 1


def test_receipts_edits_preserve_only_trusted_claude_snapshots(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway
) -> None:
    runner = CliRunner()
    assert runner.invoke(cli, ["claude"]).exit_code == 0
    catalog.status = 503
    assert runner.invoke(cli, ["receipts", "on"]).exit_code == 0
    assert runner.invoke(cli, ["claude"]).exit_code == 0
    settings = _settings_path(home)
    settings.write_text(settings.read_text() + " ")
    assert runner.invoke(cli, ["receipts", "off"]).exit_code == 0
    assert runner.invoke(cli, ["claude"]).exit_code != 0
    assert len(launched) == 2


def test_pi_uses_its_own_login_even_if_the_machine_key_was_revoked(
    pi: _Pi, pi_launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway
) -> None:
    pi.have(otari_setup.PI_OTARI, "0.9.1")
    (pi.pi_dir / "auth.json").write_text(json.dumps({"otari": {"type": "api_key", "key": "dummy"}}))
    catalog.status = 401
    result = CliRunner().invoke(cli, ["pi"])
    assert result.exit_code == 0 and "own saved Otari login" in result.output
    assert "OTARI_MODELS_ONLY" not in pi_launched[-1][2]


def test_hermes_respects_disabled_provider(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("plugins:\n  disabled: [otari]\n")
    with pytest.raises(otari_setup.SetupError, match="hermes plugins enable otari"):
        _hermes.check_enabled()


def test_codex_probe_timeout_does_not_remove_a_working_profile(
    home: Path,
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def timeout(argv: list[str], **_: Any) -> None:
        raise subprocess.TimeoutExpired(argv, 3)

    profile = home / ".codex/otari.config.toml"
    original = profile.read_bytes()
    monkeypatch.setattr(subprocess, "run", timeout)
    result = CliRunner().invoke(cli, ["codex"])
    assert result.exit_code != 0 and "Retry" in result.output
    assert not launched and profile.read_bytes() == original


def test_receipts_retry_after_failed_manifest_write_keeps_trusted_settings(
    home: Path,
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()
    assert runner.invoke(cli, ["claude"]).exit_code == 0
    original = _settings_path(home).read_bytes()
    catalog.status = 503

    def fail(**_: Any) -> None:
        raise PermissionError

    with monkeypatch.context() as patch:
        patch.setattr("otari_agent.receipts.update_manifest", fail)
        assert isinstance(runner.invoke(cli, ["receipts", "on"]).exception, PermissionError)
    assert _settings_path(home).read_bytes() == original
    assert runner.invoke(cli, ["receipts", "on"]).exit_code == 0
    assert runner.invoke(cli, ["claude"]).exit_code == 0
    assert len(launched) == 2


@pytest.mark.parametrize(
    "configured, skipped", [("claude-code", "opencode"), ("opencode", "claude"), ("opencode", "codex")]
)
def test_narrow_setup_keeps_skipped_pickers_only_for_the_same_selection(
    launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway, configured: str, skipped: str
) -> None:
    runner = CliRunner()
    assert runner.invoke(cli, _setup("opencode", "claude-code", "codex")).exit_code == 0
    assert runner.invoke(cli, _setup(configured)).exit_code == 0
    catalog.status = 503
    assert runner.invoke(cli, [skipped]).exit_code == 0
    catalog.status = 200
    assert runner.invoke(cli, [*_setup(configured), "--model", "vendor/model"]).exit_code == 0
    catalog.status = 503
    assert runner.invoke(cli, [skipped]).exit_code != 0
    assert runner.invoke(cli, [configured.removesuffix("-code")]).exit_code == 0
    assert len(launched) == 2


def test_a_late_refusal_cannot_invalidate_the_replacement_keys_pickers(
    launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner()
    original = catalog.get

    def replace_key(url: str, headers: dict[str, str] | None = None, **kwargs: object) -> httpx.Response:
        if headers and url.endswith("/models"):
            monkeypatch.setattr(catalog, "get", original)
            KeyStore(URL).save(NEW_KEY)
            catalog.key = NEW_KEY
            assert runner.invoke(cli, _setup("opencode", "claude-code")).exit_code == 0
            return httpx.Response(403)
        return original(url, headers, **kwargs)

    monkeypatch.setattr(catalog, "get", replace_key)
    assert runner.invoke(cli, ["opencode"]).exit_code != 0
    catalog.status = 503
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    assert launched[-1][2]["OTARI_API_KEY"] == NEW_KEY
    assert runner.invoke(cli, ["claude"]).exit_code == 0


def test_codex_probe_failure_rebuilds_the_live_selection_only_from_verified_settings(
    home: Path,
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()
    native = {
        "visibility": "list",
        "base_instructions": "native instructions",
        "supported_reasoning_levels": [{"effort": "max"}],
        "input_modalities": ["audio"],
    }

    def probe(argv: list[str], **_: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(argv, 0, json.dumps({"models": [native]}).encode())

    monkeypatch.setattr(subprocess, "run", probe)
    catalog.rows.append({"id": "second/coder"})
    assert runner.invoke(cli, ["codex"]).exit_code == 0
    profile = home / ".codex/otari.config.toml"
    original = profile.read_bytes()

    def timeout(argv: list[str], **_: Any) -> None:
        raise subprocess.TimeoutExpired(argv, 3)

    monkeypatch.setattr(subprocess, "run", timeout)
    result = runner.invoke(cli, ["codex"])
    assert result.exit_code == 0 and "Using saved settings" in result.output
    assert profile.read_bytes() == original
    catalog.rows.pop()
    catalog.rows.append(
        {
            "id": "new/coder",
            "context_window": 180000,
            "reasoning": {"supported_efforts": ["max"]},
            "architecture": {"input_modalities": ["audio"]},
        }
    )
    assert runner.invoke(cli, ["codex"]).exit_code == 0
    path = Path(tomllib.loads(profile.read_text())["model_catalog_json"])
    rows = json.loads(path.read_text())["models"]
    assert [row["slug"] for row in rows] == ["vendor/coder", "new/coder"]
    assert rows[-1]["context_window"] == 180000
    assert rows[-1]["default_reasoning_level"] == "max"
    assert rows[-1]["input_modalities"] == ["audio"]
    catalog.status = 503
    assert runner.invoke(cli, ["codex"]).exit_code == 0
    catalog.status = 200
    profile.write_bytes(original + b"\n")
    assert runner.invoke(cli, ["codex"]).exit_code != 0
    assert len(launched) == 4


def _interrupt_after_replace(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    real = os.replace

    def replace(source: str, target: Path) -> None:
        real(source, target)
        if target == path:
            monkeypatch.setattr(os, "replace", real)
            raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", replace)


@pytest.mark.parametrize("committed", [False, True])
def test_interrupted_receipts_keeps_the_matching_claude_settings(
    home: Path,
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
    committed: bool,
) -> None:
    runner = CliRunner()
    settings = _settings_path(home)
    original = settings.read_bytes()
    target = home / ".config/otari/setup.json" if committed else settings
    _interrupt_after_replace(monkeypatch, target)
    assert runner.invoke(cli, ["receipts", "on"]).exit_code != 0
    assert (settings.read_bytes() != original) is committed
    assert bool(read_manifest().get("receipts")) is committed
    catalog.status = 503
    assert runner.invoke(cli, ["claude"]).exit_code == 0
    assert runner.invoke(cli, ["receipts", "on"]).exit_code == 0
    assert runner.invoke(cli, ["claude"]).exit_code == 0
    assert len(launched) == 2


@pytest.mark.parametrize("target", ["codex-models.json", "otari.config.toml", "setup.json"])
def test_interrupted_codex_refresh_keeps_the_last_committed_pair(
    home: Path,
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
) -> None:
    runner = CliRunner()
    monkeypatch.setattr("otari_agent._codex_catalog.catalog", lambda _, chosen: json.dumps(list(chosen)))
    assert runner.invoke(cli, ["codex"]).exit_code == 0
    profile = home / ".codex/otari.config.toml"
    models = home / ".config/otari/codex-models.json"
    catalog.rows = [{"id": "vendor/coder-2"}]
    _interrupt_after_replace(monkeypatch, profile if target == profile.name else models.with_name(target))
    assert runner.invoke(cli, ["codex"]).exit_code != 0
    expected = "vendor/coder-2" if target == "setup.json" else "vendor/coder"
    assert tomllib.loads(profile.read_text())["model"] == expected
    assert json.loads(models.read_text()) == [expected]
    catalog.status = 503
    assert runner.invoke(cli, ["codex"]).exit_code == 0
    assert len(launched) == 2


def test_setup_cannot_certify_a_concurrent_launch_for_another_gateway(
    home: Path,
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("otari_agent._codex_catalog.catalog", lambda _, chosen: json.dumps(list(chosen)))
    runner = CliRunner()
    other = "https://other.example"
    KeyStore(other).save(KEY)
    profile = home / ".codex/otari.config.toml"
    settings = _settings_path(home)
    original = otari_setup._configure_codex  # noqa: SLF001

    def launch(*args: Any, **kwargs: Any) -> otari_setup.Configured:
        item = original(*args, **kwargs)
        monkeypatch.setattr(otari_setup, "_configure_codex", original)
        assert URL in settings.read_text() and URL in profile.read_text()
        assert runner.invoke(cli, ["claude"]).exit_code == 0
        assert runner.invoke(cli, ["codex"]).exit_code == 0
        return item

    monkeypatch.setattr(otari_setup, "_configure_codex", launch)
    result = runner.invoke(cli, [other if arg == URL else arg for arg in _setup("claude-code", "codex")])
    assert result.exit_code == 0, result.output
    catalog.status = 503
    assert runner.invoke(cli, ["claude"]).exit_code == 0
    assert runner.invoke(cli, ["codex"]).exit_code == 0
    assert len(launched) == 4
    assert other in settings.read_text() and other in profile.read_text()


def test_setup_cannot_overwrite_a_replacement_keys_profiles(
    home: Path,
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()
    original = otari_setup._limit_line  # noqa: SLF001

    def replace_key(*_: Any) -> None:
        monkeypatch.setattr(otari_setup, "_limit_line", original)
        catalog.key = NEW_KEY
        catalog.rows = [{"id": "vendor/coder-2"}]
        args = _setup("claude-code", "opencode")
        args.remove("--wait")
        replacement = runner.invoke(cli, [*args, "--key"], input=NEW_KEY)
        assert replacement.exit_code == 0, replacement.output

    monkeypatch.setattr(otari_setup, "_limit_line", replace_key)
    result = runner.invoke(cli, _setup("claude-code", "opencode"))
    assert result.exit_code != 0 and "settings changed" in result.output
    assert "vendor/coder-2" in _settings_path(home).read_text()
    catalog.status = 503
    assert runner.invoke(cli, ["claude"]).exit_code == 0
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    assert len(launched) == 2


@pytest.mark.parametrize("tool", ["opencode", "claude", "codex", "hermes"])
def test_pre_denial_response_cannot_repopulate_an_empty_cache(
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
) -> None:
    monkeypatch.setattr("otari_agent._codex_catalog.catalog", lambda _, chosen: json.dumps(list(chosen)))
    runner = CliRunner()
    assert runner.invoke(cli, ["models", "--all"]).exit_code == 0
    original = otari_setup._launch_catalog  # noqa: SLF001

    def deny(manifest: dict[str, Any], key: str) -> picker_models.Catalog:
        result = original(manifest, key)
        monkeypatch.setattr(otari_setup, "_launch_catalog", original)
        catalog.status = 403
        assert "permissions" in runner.invoke(cli, ["models", "--browse"]).output
        return result

    monkeypatch.setattr(otari_setup, "_launch_catalog", deny)
    assert "settings changed" in runner.invoke(cli, [tool]).output
    catalog.status = 503
    assert runner.invoke(cli, [tool]).exit_code != 0
    assert not launched
    catalog.status = 200
    assert runner.invoke(cli, [tool]).exit_code == 0
    assert len(launched) == 1


def test_receipts_rejects_a_symlink_without_modifying_the_link_or_target(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]]
) -> None:
    settings = _settings_path(home)
    target = home / "my-settings.json"
    settings.rename(target)
    settings.symlink_to(target)
    before = target.read_bytes()
    manifest = read_manifest()
    result = CliRunner().invoke(cli, ["receipts", "on"])
    assert result.exit_code != 0 and "regular file" in result.output
    assert settings.is_symlink() and target.read_bytes() == before
    assert read_manifest() == manifest
    assert not launched


def test_blocked_profile_does_not_install_a_skill(home: Path, catalog: _CatalogGateway) -> None:
    store = KeyStore(URL)
    store.save(KEY)
    settings = _settings_path(home)
    settings.mkdir(parents=True)
    runner = CliRunner()
    result = runner.invoke(cli, _setup("claude-code"))
    assert result.exit_code != 0 and "regular file" in result.output
    assert settings.is_dir() and not _claude_skill(home).parent.exists()
    settings.rmdir()
    assert runner.invoke(cli, _setup("claude-code")).exit_code == 0
    assert _claude_skill(home).is_file()
    assert runner.invoke(cli, ["logout"]).exit_code == 0
    assert not _claude_skill(home).parent.exists()


@pytest.mark.parametrize("adopt", [True, False])
def test_concurrent_receipts_keeps_the_old_key_and_picker_during_replacement(
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
    adopt: bool,
) -> None:
    runner = CliRunner()
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    store = KeyStore(URL)

    def approve(*_: Any, **kwargs: Any) -> tuple[str, list[str], str]:
        catalog.key = NEW_KEY
        return NEW_KEY, [], ""

    def change_receipts(*_: Any) -> None:
        assert store.load() == KEY
        assert runner.invoke(cli, ["receipts", "on"]).exit_code == 0

    if adopt:
        catalog.key = NEW_KEY
    monkeypatch.setattr(otari_setup, "_limit_line", change_receipts)
    monkeypatch.setattr(otari_setup, "_require_cli_app", lambda *_: None)
    monkeypatch.setattr(otari_setup, "_approve", approve)
    args = [*_setup("opencode"), "--key" if adopt else "--new-key"]
    result = runner.invoke(cli, args, input=NEW_KEY if adopt else None)
    assert result.exit_code != 0 and "settings changed" in result.output
    assert store.load() == KEY and read_manifest()["receipts"]["on"]
    catalog.key, catalog.status = KEY, 503
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    assert launched[-1][2]["OTARI_API_KEY"] == KEY


@pytest.mark.parametrize("committed", [True, False])
def test_interrupted_setup_keeps_key_profiles_and_skills_together(
    home: Path,
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
    committed: bool,
) -> None:
    runner = CliRunner()
    store = KeyStore(URL)
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    catalog.key = NEW_KEY
    catalog.rows = [{"id": "vendor/coder-2"}]
    state = home / ".config/otari"
    _interrupt_after_replace(monkeypatch, state / "setup.json" if committed else state / "keys/api.otari.example.key")
    result = runner.invoke(cli, [*_setup("claude-code", "opencode"), "--key"], input=NEW_KEY)
    assert result.exit_code != 0
    expected = NEW_KEY if committed else KEY
    assert store.load() == expected
    assert _claude_skill(home).parent.exists() is committed
    assert bool(read_manifest().get("skills")) is committed
    catalog.key, catalog.status = expected, 503
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    assert launched[-1][2]["OTARI_API_KEY"] == expected
    contents = Path(launched[-1][2]["OPENCODE_CONFIG"]).read_text()
    assert ("vendor/coder-2" in contents) is committed


def test_setup_rollback_respects_a_newer_key_and_an_edited_skill(
    home: Path, catalog: _CatalogGateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = KeyStore(URL)
    store.save(KEY)
    catalog.key = NEW_KEY
    skill = _claude_skill(home)

    def fail(*_: Any, **kwargs: Any) -> None:
        assert store.load() == NEW_KEY
        store.save("replacement")
        skill.write_text("my edits")
        raise PermissionError

    monkeypatch.setattr(otari_setup, "_write_manifest", fail)
    result = CliRunner().invoke(cli, [*_setup("claude-code"), "--key"], input=NEW_KEY)
    assert isinstance(result.exception, PermissionError)
    assert store.load() == "replacement" and skill.read_text() == "my edits"
    assert not _settings_path(home).exists()


def test_codex_launch_keeps_its_own_profile_and_catalog_until_logout(
    home: Path,
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()
    monkeypatch.setattr("otari_agent._codex_catalog.catalog", lambda _, chosen: json.dumps(list(chosen)))
    profiles = []
    for model in ["vendor/coder", "vendor/coder-2"]:
        catalog.rows = [{"id": model}]
        assert runner.invoke(cli, ["codex", "exec", "hi"]).exit_code == 0
        argv = launched[-1][1]
        assert argv[:2] == ["codex", "--profile"] and argv[3:] == ["exec", "hi"]
        profiles.append(home / ".codex" / f"{argv[2]}.config.toml")
    catalog.status = 503
    assert runner.invoke(cli, ["codex"]).exit_code == 0
    assert launched[-1][1][2] == launched[-2][1][2]
    paths = []
    for profile, model in zip(profiles, ["vendor/coder", "vendor/coder-2"], strict=True):
        settings = tomllib.loads(profile.read_text())
        path = Path(settings["model_catalog_json"])
        assert settings["model"] == model and json.loads(path.read_text()) == [model]
        assert KEY not in profile.read_text() and KEY not in path.read_text()
        paths.append(path)
    personal = home / ".codex" / f"otari-{'a' * 64}.config.toml"
    personal.write_text("my profile")
    assert runner.invoke(cli, ["logout"]).exit_code == 0
    assert personal.read_text() == "my profile"
    assert all(not path.exists() for path in profiles + paths)


def test_status_drops_hermes_after_a_failed_recheck_but_keeps_it_on_narrow_setup(
    launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner()
    monkeypatch.setattr(_hermes, "configure", lambda binary: None)
    assert runner.invoke(cli, _setup("hermes")).exit_code == 0
    assert runner.invoke(cli, _setup("opencode")).exit_code == 0
    assert "Hermes" in json.loads(runner.invoke(cli, ["status", "--json"]).output)["tools"]

    def fail(_: str | None) -> None:
        raise otari_setup.SetupError("Unsupported Hermes version")

    monkeypatch.setattr(_hermes, "configure", fail)
    assert "Unsupported Hermes version" in runner.invoke(cli, _setup("hermes")).output
    assert "Hermes" not in json.loads(runner.invoke(cli, ["status", "--json"]).output)["tools"]
    assert not launched


@pytest.mark.parametrize("tool", ["claude", "codex", "opencode"])
def test_a_killed_writer_leaves_the_last_committed_picker_available_offline(
    home: Path,
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
) -> None:
    runner = CliRunner()
    monkeypatch.setattr("otari_agent._codex_catalog.catalog", lambda _, chosen: json.dumps(list(chosen)))
    assert runner.invoke(cli, [tool]).exit_code == 0
    state = home / ".config/otari"
    path = {"claude": _settings_path(home), "codex": state / "codex-models.json", "opencode": state / "opencode.json"}[
        tool
    ]
    before = path.read_bytes()
    code = """
import os
import sys
from pathlib import Path
from otari_agent._approval import state_lock
from otari_agent._common import codex_profile_path, publish_profiles
pending = {Path(sys.argv[1]): "uncommitted"}
if sys.argv[2] == "codex":
    pending[codex_profile_path()] = "changed profile"
with state_lock(), publish_profiles(pending):
    os._exit(79)
"""
    result = subprocess.run([sys.executable, "-c", code, str(path), tool], check=False, timeout=30)  # noqa: S603
    assert result.returncode == 79
    journal = state / "profile-recovery.json"
    assert KEY not in journal.read_text()
    assert path.read_text() == "uncommitted"
    catalog.status = 503
    result_cli = runner.invoke(cli, [tool])
    assert result_cli.exit_code == 0, result_cli.output
    assert not journal.exists()
    assert path.read_bytes() == before and len(launched) == 2


@pytest.mark.parametrize("change", ["file", "journal", "key", "manifest"])
def test_recovery_rejects_later_edits_and_untrusted_state(
    home: Path,
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    runner = CliRunner()
    assert runner.invoke(cli, ["claude"]).exit_code == 0
    settings = _settings_path(home)
    journal = home / ".config/otari/profile-recovery.json"
    saved = []
    real = os.replace

    def capture(source: str, target: Path) -> None:
        real(source, target)
        if target == settings:
            saved.append((journal.read_bytes(), settings.read_bytes()))

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", capture)
        _interrupt_after_replace(patch, settings)
        assert runner.invoke(cli, ["receipts", "on"]).exit_code != 0
    data, updated = saved[0]
    journal.write_bytes(data)
    settings.write_bytes(updated)
    if change == "file":
        settings.write_text("manual edit")
    elif change == "key":
        KeyStore(URL).save(NEW_KEY)
        catalog.key = NEW_KEY
    elif change == "journal":
        record = json.loads(data)
        record["files"][str(settings)][0] = "tampered"
        journal.write_text(json.dumps(record))
    else:
        otari_setup.update_manifest(receipts={"on": True})
    before = settings.read_bytes()
    catalog.status = 503
    assert runner.invoke(cli, ["claude"]).exit_code != 0
    assert settings.read_bytes() == before and not journal.exists()
    assert len(launched) == 1


@pytest.mark.parametrize(
    ("code", "stdout", "stderr"),
    [
        (1, b"", b"error: unknown field in configuration"),
        (1, b"", b"read failed"),
        (0, b"", b""),
        (0, b'{"models": []}', b""),
        (0, b'{"models":[{"visibility":"list","base_instructions":"ok"},{"visibility":"hide","slug":[]}]}', b""),
        (0, b"not-json", b""),
    ],
)
def test_codex_probe_errors_do_not_downgrade_a_working_picker(
    home: Path,
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
    code: int,
    stdout: bytes,
    stderr: bytes,
) -> None:
    native = {"visibility": "list", "base_instructions": "native instructions"}
    responses = iter([(0, json.dumps({"models": [native]}).encode(), b""), (code, stdout, stderr)])

    def probe(argv: list[str], **_: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(argv, *next(responses))

    monkeypatch.setattr(subprocess, "run", probe)
    runner = CliRunner()
    assert runner.invoke(cli, ["codex"]).exit_code == 0
    profile = home / ".codex/otari.config.toml"
    original = profile.read_bytes()
    assert b"model_catalog_json" in original
    result = runner.invoke(cli, ["codex"])
    assert result.exit_code == 0 and "Using saved settings" in result.output
    assert profile.read_bytes() == original
    assert launched[-1][1] == launched[0][1]


@pytest.mark.parametrize("message", [b"unrecognized subcommand 'models'", b"unexpected argument '--bundled' found"])
def test_older_codex_keeps_its_native_picker(
    home: Path,
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
    message: bytes,
) -> None:
    monkeypatch.setattr(subprocess, "run", lambda argv, **_: subprocess.CompletedProcess(argv, 2, b"", message))
    assert CliRunner().invoke(cli, ["codex"]).exit_code == 0
    profile = home / ".codex" / f"{launched[0][1][2]}.config.toml"
    assert profile.name.startswith("otari-")
    assert "model_catalog_json" not in profile.read_text()
    catalog.rows = [{"id": "another/coder"}]
    assert CliRunner().invoke(cli, ["codex"]).exit_code == 0
    assert tomllib.loads(profile.read_text())["model"] == "vendor/coder"
    assert launched[1][1][2] != launched[0][1][2]
    catalog.status = 503
    assert CliRunner().invoke(cli, ["codex"]).exit_code == 0
    assert launched[-1][1] == launched[1][1]


@pytest.mark.parametrize("rows", [{"invalid": "shape"}, [{"id": None}, "bad row"]])
def test_unreadable_catalog_does_not_clear_a_verified_selection(
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
    rows: object,
) -> None:
    runner = CliRunner()
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    original = catalog.get

    def malformed(url: str, **kwargs: Any) -> httpx.Response:
        if url.endswith("/models"):
            return httpx.Response(200, json={"data": rows})
        return original(url, **kwargs)

    monkeypatch.setattr(catalog, "get", malformed)
    result = runner.invoke(cli, ["opencode"])
    assert result.exit_code == 0 and "last saved catalog" in result.output
    assert launched[0][2]["OPENCODE_CONFIG"] == launched[1][2]["OPENCODE_CONFIG"]


@pytest.mark.parametrize("status", [401, 403])
def test_denial_during_key_adoption_only_invalidates_the_denied_key(
    launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway, status: int
) -> None:
    runner = CliRunner()
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    catalog.key, catalog.status = NEW_KEY, status
    assert runner.invoke(cli, [*_setup("opencode"), "--key"], input=NEW_KEY).exit_code != 0
    assert KeyStore(URL).load() == KEY
    catalog.key, catalog.status = KEY, 503
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    catalog.status = status
    assert runner.invoke(cli, [*_setup("opencode"), "--key"], input=KEY).exit_code != 0
    catalog.status = 503
    assert runner.invoke(cli, ["opencode"]).exit_code != 0
    assert len(launched) == 2


@pytest.mark.parametrize("failure", ["missing", "version-timeout", "install-timeout", "install-error"])
def test_hermes_setup_failures_leave_other_tools_available(
    home: Path, catalog: _CatalogGateway, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    KeyStore(URL).save(KEY)
    monkeypatch.setattr(shutil, "which", lambda name: None if failure == "missing" else f"/usr/bin/{name}")

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if argv[1:] == ["--version"]:
            if failure == "version-timeout":
                raise subprocess.TimeoutExpired(argv, 5)
            return subprocess.CompletedProcess(argv, 0, "Hermes Agent v0.22.5", "")
        assert argv[1:] == ["plugins", "install", "otari"]
        assert "OTARI_API_KEY" not in kwargs["env"]
        if failure == "install-timeout":
            raise subprocess.TimeoutExpired(argv, 90)
        return subprocess.CompletedProcess(argv, 1, "", KEY)

    monkeypatch.setattr(subprocess, "run", run)
    result = CliRunner().invoke(cli, _setup("claude-code", "hermes"))
    assert result.exit_code == 0 and "Hermes:" in result.output
    assert KEY not in result.output and "hermes" not in read_manifest()
    assert _settings_path(home).is_file()


def test_opencode_guards_configuration_inputs_and_only_enables_advertised_temperature() -> None:
    models = {"vendor/coder": {"supported_parameters": ["temperature"]}, "vendor/chat": {}}
    with pytest.raises(otari_setup.SetupError, match="substitutions"):
        _opencode.configuration(f"{URL}/{{env:TEST}}", models, [])
    with pytest.raises(otari_setup.SetupError, match="No chat models"):
        _opencode.configuration(URL, {}, [])
    configured = json.loads(_opencode.configuration(URL, models, []))["provider"]["otari"]["models"]
    assert configured["vendor/coder"]["temperature"] is True
    assert "temperature" not in configured["vendor/chat"]


def test_opencode_session_override_cannot_keep_a_removed_default_available_offline(
    launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway
) -> None:
    runner = CliRunner()
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    catalog.rows = [{"id": "vendor/chat"}]
    assert runner.invoke(cli, ["opencode", "--model", "otari/vendor/chat"]).exit_code == 0
    assert "opencode_snapshot" not in read_manifest()
    catalog.status = 503
    assert runner.invoke(cli, ["opencode"]).exit_code != 0
    assert len(launched) == 2


def test_codex_probe_failure_skips_only_codex_in_multi_tool_setup(
    home: Path,
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()
    profile = home / ".codex/otari.config.toml"
    before = profile.read_bytes()
    monkeypatch.setattr(subprocess, "run", lambda argv, **_: subprocess.CompletedProcess(argv, 1, b"", KEY.encode()))
    single = runner.invoke(cli, _setup("codex"))
    assert single.exit_code != 0 and "Retry" in single.output
    multi = runner.invoke(cli, _setup("claude-code", "codex"))
    assert multi.exit_code == 0 and "Codex: Could not read" in multi.output
    assert KEY not in single.output + multi.output
    assert "vendor/coder" in _settings_path(home).read_text()
    assert not launched and profile.read_bytes() == before


def test_first_setup_rolls_back_a_new_key_if_it_cannot_save_the_manifest(
    home: Path, catalog: _CatalogGateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: Any, **kwargs: Any) -> None:
        assert KeyStore(URL).load() == KEY
        raise PermissionError

    with monkeypatch.context() as patch:
        patch.setattr(otari_setup, "_write_manifest", fail)
        result = CliRunner().invoke(cli, [*_setup("claude-code"), "--key"], input=KEY)
        assert isinstance(result.exception, PermissionError)
    assert KeyStore(URL).load() is None
    assert not _settings_path(home).exists() and not _claude_skill(home).exists()
    assert CliRunner().invoke(cli, [*_setup("claude-code"), "--key"], input=KEY).exit_code == 0


def test_offline_opencode_adapts_saved_variants_to_the_installed_version(
    launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner()
    catalog.rows = [{"id": "vendor/coder", "reasoning": {"supported_efforts": ["high"]}}]
    assert runner.invoke(cli, _setup("opencode")).exit_code == 0
    for status, major in [(503, 1), (200, 1), (503, 2)]:
        catalog.status = status
        monkeypatch.setattr(_opencode, "major_version", lambda _, version=major: version)
        assert runner.invoke(cli, ["opencode"]).exit_code == 0
        text = Path(launched[-1][2]["OPENCODE_CONFIG"]).read_text()
        variants = json.loads(text)["provider"]["otari"]["models"]["vendor/coder"]["variants"]
        assert variants["high"] == {"reasoningEffort": "high"}
        if major == 1:
            assert variants["low"] == variants["medium"] == {"disabled": True}
        else:
            assert set(variants) == {"high"}


@pytest.mark.parametrize("newer", [["opencode"], _setup("opencode")])
def test_late_denial_does_not_clear_a_newer_success_for_the_same_key(
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
    newer: list[str],
) -> None:
    runner = CliRunner()
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    original = catalog.get

    def late(url: str, headers: dict[str, str] | None = None, **kwargs: Any) -> httpx.Response:
        if headers and url.endswith("/models"):
            monkeypatch.setattr(catalog, "get", original)
            assert runner.invoke(cli, newer).exit_code == 0
            return httpx.Response(403)
        return original(url, headers, **kwargs)

    monkeypatch.setattr(catalog, "get", late)
    assert "permissions" in runner.invoke(cli, ["models", "--browse"]).output
    catalog.status = 503
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    assert launched[-1][2]["OTARI_API_KEY"] == KEY


def test_empty_setup_catalog_invalidates_even_if_receipts_changed(
    launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner()
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    original = catalog.get

    def change(url: str, headers: dict[str, str] | None = None, **kwargs: Any) -> httpx.Response:
        if headers and url.endswith("/models"):
            monkeypatch.setattr(catalog, "get", original)
            assert runner.invoke(cli, ["receipts", "on"]).exit_code == 0
            return httpx.Response(200, json={"data": []})
        return original(url, headers, **kwargs)

    monkeypatch.setattr(catalog, "get", change)
    assert "settings changed" in runner.invoke(cli, _setup("opencode")).output
    assert read_manifest()["receipts"]["on"]
    catalog.status = 503
    assert runner.invoke(cli, ["opencode"]).exit_code != 0
    assert len(launched) == 1


@pytest.mark.parametrize("existing", [False, True])
def test_failed_skill_write_never_publishes_partial_text(
    home: Path, catalog: _CatalogGateway, monkeypatch: pytest.MonkeyPatch, existing: bool
) -> None:
    runner = CliRunner()
    KeyStore(URL).save(KEY)
    target = _claude_skill(home)
    if existing:
        assert runner.invoke(cli, _setup("claude-code")).exit_code == 0
    original = target.read_bytes() if existing else None
    monkeypatch.setattr(otari_setup, "_skill_text", lambda: "updated skill")
    replace = os.replace

    def fail(source: str, path: Path) -> None:
        if path == target:
            raise OSError("out of space")
        replace(source, path)

    monkeypatch.setattr(os, "replace", fail)
    assert runner.invoke(cli, _setup("claude-code")).exit_code != 0
    if existing:
        assert target.read_bytes() == original
    else:
        assert not target.parent.exists()


@pytest.mark.parametrize("committed", [False, True])
def test_killed_key_switch_recovers_only_before_the_manifest_commit(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], catalog: _CatalogGateway, committed: bool
) -> None:
    runner = CliRunner()
    assert runner.invoke(cli, ["opencode"]).exit_code == 0
    code = """
import os
import sys
from otari_agent._approval import state_lock
from otari_agent._common import KeyStore, opencode_config_path, publish_profiles, read_manifest
from otari_agent._common import snapshot_id, update_manifest
url = read_manifest()["url"]
store = KeyStore(url)
new = "otk_v1_us_new-key"
path = opencode_config_path()
text = path.read_text().replace("vendor/coder", "new/coder")
with state_lock(), publish_profiles({path: text}) as rollback:
    store.replace(store.load(), new, rollback)
    if sys.argv[1] == "True":
        update_manifest(opencode_snapshot=snapshot_id(url, new, text), picker_generation="committed")
    os._exit(79)
"""
    result = subprocess.run([sys.executable, "-c", code, str(committed)], check=False, timeout=30)  # noqa: S603
    assert result.returncode == 79
    journal = home / ".config/otari/profile-recovery.json"
    assert KEY not in journal.read_text() and NEW_KEY not in journal.read_text()
    assert KeyStore(URL).load() == NEW_KEY
    expected = NEW_KEY if committed else KEY
    catalog.key, catalog.status = expected, 503
    result_cli = runner.invoke(cli, ["opencode"])
    assert result_cli.exit_code == 0, result_cli.output
    assert not journal.exists() and KeyStore(URL, recovery=True).load() is None
    assert launched[-1][2]["OTARI_API_KEY"] == KeyStore(URL).load() == expected
    assert ("new/coder" in Path(launched[-1][2]["OPENCODE_CONFIG"]).read_text()) is committed


def test_recovery_retries_after_failed_rollback_and_locked_keychain(
    home: Path,
    launched: list[tuple[str, list[str], dict[str, str]]],
    catalog: _CatalogGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()
    assert runner.invoke(cli, ["claude"]).exit_code == 0
    settings = _settings_path(home)
    original = settings.read_bytes()
    journal = home / ".config/otari/profile-recovery.json"

    def fail(*_: Any, **kwargs: Any) -> None:
        raise OSError("temporarily unavailable")

    with monkeypatch.context() as patch:
        patch.setattr("otari_agent.receipts.update_manifest", fail)
        patch.setattr(_common, "_restore_profile", fail)
        assert isinstance(runner.invoke(cli, ["receipts", "on"]).exception, OSError)
    assert journal.is_file() and settings.read_bytes() != original
    with monkeypatch.context() as patch:
        patch.setattr(KeyStore, "uses_keychain", property(lambda _: True))
        patch.setattr(subprocess, "run", lambda argv, **_: subprocess.CompletedProcess(argv, 36, "", ""))
        assert "Keychain" in runner.invoke(cli, ["claude"]).output
        assert journal.is_file()
        patch.setattr(subprocess, "run", lambda argv, **_: subprocess.CompletedProcess(argv, 44, "", ""))
        assert KeyStore(URL).load() is None
    catalog.status = 503
    assert runner.invoke(cli, ["claude"]).exit_code == 0
    assert settings.read_bytes() == original and not journal.exists() and len(launched) == 2


class _OwnKeyGateway(_Gateway):
    """Serves a hosted coding model first and one on the organization's own key; the balance is empty."""

    def __init__(self, own: str = "vendor/own-coder") -> None:
        super().__init__(key=KEY)
        self.own = own
        self.rows: list[dict[str, Any]] = [{"id": "aaa/coder"}, {"id": own, "own_key": True}]
        self.tested: list[str] = []

    def get(self, url: str, headers: dict[str, str] | None = None, **kwargs: object) -> httpx.Response:
        if headers and url.endswith("/models"):
            return httpx.Response(200, json={"data": self.rows})
        return super().get(url, headers, **kwargs)

    def post(self, *_: object, **kwargs: Any) -> httpx.Response:
        model = kwargs["json"]["model"]
        self.tested.append(model)
        if model != self.own:
            refused = {"Otari-Error-Code": "insufficient_funds", "Otari-Billing-Url": BILLING}
            return httpx.Response(402, json={"detail": UNFUNDED}, headers=refused)
        return httpx.Response(200, json={"model": model, "choices": [{"message": {"content": "hi"}}]})


def _own_key_setup(monkeypatch: pytest.MonkeyPatch, gateway: _OwnKeyGateway, *arguments: str) -> Any:
    monkeypatch.setattr(httpx, "Client", lambda **_: gateway)
    monkeypatch.setattr(otari_setup, "_require_cli_app", lambda *_: None)
    approvals: list[object] = []

    def approve(*_: object, **__: object) -> tuple[str, list[str], str]:
        approvals.append(None)
        return KEY, [], ""

    monkeypatch.setattr(otari_setup, "_approve", approve)
    result = CliRunner().invoke(
        cli, ["setup", "--url", URL, "--tool", "claude-code", "--wait", "--json", *arguments], catch_exceptions=False
    )
    assert len(approvals) <= 1
    return result


def _starts_on(home: Path) -> str:
    environment = json.loads(_settings_path(home).read_text())["env"]
    return str(environment["ANTHROPIC_MODEL"])


@pytest.mark.parametrize("own", ["vendor/own-coder", "vendor/own-chat"])
def test_a_first_setup_starts_and_tests_on_the_own_key_model(
    home: Path, monkeypatch: pytest.MonkeyPatch, own: str
) -> None:
    gateway = _OwnKeyGateway(own)

    result = _own_key_setup(monkeypatch, gateway)

    assert result.exit_code == 0, result.output
    assert gateway.tested == [own]
    assert json.loads(result.stdout)["model"] == own
    assert _starts_on(home) == own


def test_a_saved_hosted_model_the_balance_cannot_pay_for_gives_way_to_the_own_key_model(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = _OwnKeyGateway()
    own_row = gateway.rows.pop()
    assert _own_key_setup(monkeypatch, gateway).exit_code == 7
    gateway.rows.append(own_row)
    gateway.tested.clear()

    result = _own_key_setup(monkeypatch, gateway, "--expiration", "30-days")

    assert result.exit_code == 0, result.output
    assert gateway.tested == ["aaa/coder", gateway.own]
    assert _starts_on(home) == gateway.own
    assert json.loads(otari_setup.result_path().read_text())["ok"] is True  # noqa: SLF001


def test_an_explicit_model_the_balance_cannot_pay_for_is_still_refused(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = _OwnKeyGateway()

    result = _own_key_setup(monkeypatch, gateway, "--model", "aaa/coder")

    assert result.exit_code == 7
    assert gateway.tested == ["aaa/coder"]


def test_a_saved_model_that_still_works_is_kept(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _OwnKeyGateway()
    assert _own_key_setup(monkeypatch, gateway).exit_code == 0
    gateway.rows.insert(0, {"id": "vendor/newer-coder", "own_key": True, "release_date": "2030-01-01"})

    assert _own_key_setup(monkeypatch, gateway).exit_code == 0
    assert gateway.tested == [gateway.own, gateway.own]


def _connect_unfunded(home: Path, monkeypatch: pytest.MonkeyPatch, gateway: _OwnKeyGateway) -> None:
    """Leaves a saved hosted model behind, then has the own key serve a model too."""
    own_row = gateway.rows.pop()
    assert _own_key_setup(monkeypatch, gateway).exit_code == 7
    gateway.rows.append(own_row)


def test_the_switch_configures_no_tool_that_was_not_asked_for(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _OwnKeyGateway()
    _connect_unfunded(home, monkeypatch, gateway)
    _settings_path(home).unlink()
    monkeypatch.setattr(shutil, "which", lambda name, **_: None if name == "pi" else f"/bin/{name}")

    result = CliRunner().invoke(cli, ["setup", "--url", URL, "--tool", "pi", "--wait", "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["configured"] == []
    assert not _settings_path(home).exists()


def test_a_key_approved_before_the_switch_is_reported_as_new(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _OwnKeyGateway()
    _connect_unfunded(home, monkeypatch, gateway)
    monkeypatch.setattr(httpx, "Client", lambda **_: gateway)
    monkeypatch.setattr(otari_setup, "_approve", lambda *a, **k: (KEY, [], f"{URL}/keys"))

    result = CliRunner().invoke(
        cli, ["setup", "--url", URL, "--tool", "claude-code", "--wait", "--json", "--new-key"], catch_exceptions=False
    )

    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    assert (body["key_reused"], body["already_connected"], body["manage_url"]) == (False, False, f"{URL}/keys")


def test_an_own_key_that_fails_after_the_switch_still_names_the_billing_page(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = _OwnKeyGateway()
    _connect_unfunded(home, monkeypatch, gateway)
    refuse = gateway.post

    def post(*arguments: object, **kwargs: Any) -> httpx.Response:
        if kwargs["json"]["model"] == gateway.own:
            return httpx.Response(401, json={"detail": "The provider refused the key"})
        return refuse(*arguments, **kwargs)

    monkeypatch.setattr(gateway, "post", post)

    result = _own_key_setup(monkeypatch, gateway)

    body = json.loads(result.stdout)
    assert body["reason"] == "test_failed"
    assert "The provider refused the key" in body["message"]
    assert BILLING in body["message"]


@pytest.mark.parametrize("change", ["model gone", "tools gone", "key refused", "other setup", "other setup later"])
def test_a_switch_whose_ground_moved_during_the_test_changes_nothing(
    home: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    gateway = _OwnKeyGateway()
    _connect_unfunded(home, monkeypatch, gateway)
    refuse = gateway.post
    manifest = otari_setup._read_manifest  # noqa: SLF001

    def other_setup(*_: object) -> str:
        monkeypatch.setattr(otari_setup, "_read_manifest", lambda: {**manifest(), "model": "someone/else"})
        return gateway.own

    def post(*arguments: object, **kwargs: Any) -> httpx.Response:
        if change == "model gone":
            gateway.rows.pop()
        elif change == "tools gone":
            gateway.rows[-1] = {**gateway.rows[-1], "supported_parameters": ["temperature"]}
        elif change == "key refused":
            gateway.get = lambda *_, **__: httpx.Response(401, json={"detail": "bad key"})  # type: ignore[method-assign]
        elif change == "other setup":
            other_setup()
        else:
            monkeypatch.setattr("otari_agent._coding_models.own_key_start", other_setup)
        return refuse(*arguments, **kwargs)

    monkeypatch.setattr(gateway, "post", post)

    result = _own_key_setup(monkeypatch, gateway)

    assert result.exit_code != 0
    assert json.loads(result.stdout)["reason"] == "no_funds"
    assert json.loads(result.stdout)["next"] == BILLING
    assert gateway.tested[-1] == "aaa/coder"
    assert _starts_on(home) == "aaa/coder"


def test_a_switch_that_cannot_read_the_stored_key_says_so(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _OwnKeyGateway()
    _connect_unfunded(home, monkeypatch, gateway)
    refuse = gateway.post
    check = otari_setup._current_settings  # noqa: SLF001

    def unreadable(*arguments: Any, **kwargs: Any) -> dict[str, Any]:
        monkeypatch.setattr(otari_setup.KeyStore, "load", _keychain_refuses)
        return check(*arguments, **kwargs)

    def post(*arguments: object, **kwargs: Any) -> httpx.Response:
        monkeypatch.setattr(otari_setup, "_current_settings", unreadable)
        return refuse(*arguments, **kwargs)

    monkeypatch.setattr(gateway, "post", post)

    result = _own_key_setup(monkeypatch, gateway)

    assert "The Keychain refused" in json.loads(result.stdout)["message"]


def _keychain_refuses(_: object) -> None:
    raise otari_setup.SetupError("The Keychain refused")


_QWEN = "alibaba/qwen3-coder-30b-a3b-instruct"
_START = "deepseek/deepseek-v4.1-flash-1214"


def _set_up_on(home: Path, monkeypatch: pytest.MonkeyPatch, *served: str, arguments: tuple[str, ...] = ()) -> Any:
    KeyStore(URL).save(KEY)
    _use_gateway(monkeypatch, models=served)
    result = CliRunner().invoke(cli, [*_fresh_setup_args(), *arguments])
    assert result.exit_code == 0, result.output
    return result


def test_a_first_setup_starts_on_the_default_model(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = _set_up_on(home, monkeypatch, _QWEN, _START)

    assert _starts_on(home) == _START
    assert set(_aliases(home).values()) == {_START}
    assert "instead of" not in result.output
    assert "model_picked" not in otari_setup._read_manifest()  # noqa: SLF001


def test_setup_moves_off_the_model_it_chose_itself(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_on(home, monkeypatch, _QWEN)
    assert set(_aliases(home).values()) == {_QWEN}

    result = _set_up_on(home, monkeypatch, _QWEN, _START)

    assert _starts_on(home) == _START
    assert set(_aliases(home).values()) == {_START}
    assert f"otari setup --model {_QWEN}" in " ".join(result.output.split())


def test_a_picked_model_survives_setup_and_launch(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_up_on(home, monkeypatch, _QWEN, _START, arguments=("--model", _QWEN))
    result = _set_up_on(home, monkeypatch, _QWEN, _START)
    launch = CliRunner().invoke(cli, ["claude"])

    assert launch.exit_code == 0, launch.output
    assert _starts_on(home) == _QWEN
    assert "instead of" not in result.output + launch.output


def test_a_pick_the_workspace_does_not_serve_is_not_recorded(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_on(home, monkeypatch, _QWEN, arguments=("--model", "vendor/gone-coder"))

    assert _starts_on(home) == _QWEN
    assert "model_picked" not in otari_setup._read_manifest()  # noqa: SLF001


def test_every_launcher_moves_off_the_model_setup_chose_and_says_so_once(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    written = _tool_files(KeyStore(URL))
    otari_setup._write_manifest(URL, written, _QWEN, key=KEY)  # noqa: SLF001
    _use_gateway(monkeypatch, models=(_QWEN, _START))
    runner = CliRunner()

    first = runner.invoke(cli, ["claude"])
    assert first.exit_code == 0, first.output
    assert f"start on {_START} instead of {_QWEN}" in " ".join(first.stderr.split())
    assert set(_aliases(home).values()) == {_START}
    assert _starts_on(home) == _START

    hermes = runner.invoke(cli, ["hermes", "--list-models"])
    assert hermes.stdout.splitlines() == [_START, _QWEN]
    for tool in ("codex", "opencode"):
        result = runner.invoke(cli, [tool])
        assert result.exit_code == 0, result.output
        assert "instead of" not in result.output
    assert f'model = "{_START}"' in (home / ".codex" / "otari.config.toml").read_text()
    opencode = json.loads((home / ".config" / "otari" / "opencode.json").read_text())
    assert opencode["model"] == f"otari/{_START}"
    # Launching never rewrites the saved choice, so two tools can start at once.
    assert otari_setup._read_manifest()["model"] == _QWEN  # noqa: SLF001


def test_a_workspace_that_only_serves_the_old_model_keeps_it(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_up_on(home, monkeypatch, _QWEN)
    result = CliRunner().invoke(cli, ["claude"])

    assert result.exit_code == 0, result.output
    assert _starts_on(home) == _QWEN
    assert "instead of" not in result.output


def test_otari_pi_moves_off_the_model_setup_chose(
    pi: _Pi, pi_launched: list[tuple[str, list[str], dict[str, str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    pi.have(otari_setup.PI_OTARI, "0.9.1")
    otari_setup._write_manifest(URL, [], _QWEN)  # noqa: SLF001
    _use_gateway(monkeypatch, models=(_QWEN, _START))

    assert CliRunner().invoke(cli, ["pi"]).exit_code == 0
    assert pi_launched[0][2]["OTARI_MODELS"] == f"{_START},{_QWEN}"


def test_an_own_key_model_comes_before_the_default(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _OwnKeyGateway()
    gateway.rows = [{"id": _QWEN}, {"id": _START}, {"id": gateway.own, "own_key": True}]
    otari_setup._write_manifest(URL, [], _QWEN)  # noqa: SLF001

    result = _own_key_setup(monkeypatch, gateway)

    assert result.exit_code == 0, result.output
    assert gateway.tested == [gateway.own]
    assert _starts_on(home) == gateway.own


def test_an_unfunded_setup_tests_the_default_and_reports_no_funds(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _OwnKeyGateway()
    gateway.rows = [{"id": _QWEN}, {"id": _START}]

    result = _own_key_setup(monkeypatch, gateway)

    assert result.exit_code != 0
    assert gateway.tested == [_START]
    assert json.loads(result.stdout)["reason"] == "no_funds"
    assert _starts_on(home) == _START


@pytest.mark.parametrize("own", ["vendor/own-coder", "vendor/own-chat"])
def test_a_launch_moves_to_the_own_key_model_before_the_default(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], monkeypatch: pytest.MonkeyPatch, own: str
) -> None:
    otari_setup._write_manifest(URL, _tool_files(KeyStore(URL)), _QWEN, key=KEY)  # noqa: SLF001
    gateway = _OwnKeyGateway(own)
    gateway.rows = [{"id": _START}, {"id": own, "own_key": True}]
    monkeypatch.setattr(httpx, "Client", lambda **_: gateway)

    result = CliRunner().invoke(cli, ["claude"])

    assert result.exit_code == 0, result.output
    assert _starts_on(home) == own
    assert f"start on {own}" in " ".join(result.stderr.split())
    # The retired model is gone here, so there is no way back to offer.
    assert "To go back" not in result.stderr
    listed = CliRunner().invoke(cli, ["models"])
    assert f"{own} (default)" in listed.output
    again = CliRunner().invoke(cli, _fresh_setup_args())
    assert again.exit_code == 0, again.output
    assert "instead of" not in again.output


def test_adding_the_old_model_counts_what_the_next_launch_selects(
    home: Path, launched: list[tuple[str, list[str], dict[str, str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    otari_setup._write_manifest(URL, _tool_files(KeyStore(URL)), _QWEN, key=KEY)  # noqa: SLF001
    gateway = _OwnKeyGateway("vendor/own-chat")
    gateway.rows = [{"id": _QWEN}, {"id": _START}, {"id": gateway.own, "own_key": True}]
    monkeypatch.setattr(httpx, "Client", lambda **_: gateway)

    for action, start, count in (("add", _QWEN, 2), ("remove", gateway.own, 3)):
        changed = CliRunner().invoke(cli, ["models", action, _QWEN])
        assert f"{count} models selected" in changed.output
        listed = CliRunner().invoke(cli, ["hermes", "--list-models"]).stdout.splitlines()
        assert (listed[0], len(listed)) == (start, count)
