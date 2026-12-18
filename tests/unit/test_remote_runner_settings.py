"""`otari runner configure`, `status`, `agents`, `projects add/remove` and `service`: what a client such
as the macOS app drives instead of editing the runner's files itself.
"""

import json
import plistlib
import stat
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from otari_agent.cli import cli as otari
from otari_agent.remote import service

KEY = "otari-sk-runner-0123456789abcdef"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OTARI_SETUP_HOME", str(tmp_path))
    monkeypatch.setenv("OTARI_SETUP_NO_KEYCHAIN", "1")
    monkeypatch.delenv("OTARI_RUNNER_KEY", raising=False)
    monkeypatch.delenv("OTARI_URL", raising=False)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir))
    return tmp_path


def _executable(path: Path, body: str = "exit 0") -> None:
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)


def _status() -> dict:
    result = CliRunner().invoke(otari, ["runner", "status", "--json"])
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def test_configure_stores_the_key_apart_from_the_settings(home: Path) -> None:
    result = CliRunner().invoke(
        otari,
        ["runner", "configure", "--url", "https://otari.example.com/", "--label", "laptop", "--agent", "codex"],
        input="",
    )
    assert result.exit_code == 0, result.output
    result = CliRunner().invoke(otari, ["runner", "configure", "--key-stdin"], input=f"{KEY}\n")
    assert result.exit_code == 0, result.output

    settings = (home / ".config" / "otari" / "runner.json").read_text()
    key_file = home / ".config" / "otari" / "keys" / "runner-otari.example.com.key"
    assert KEY not in settings
    assert json.loads(settings) == {
        "url": "https://otari.example.com",
        "label": "laptop",
        "agents": ["codex"],
        "allow_http": False,
    }
    assert key_file.read_text() == KEY
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600
    status = _status()
    assert (status["url"], status["label"], status["agents_offered"], status["key_stored"]) == (
        "https://otari.example.com",
        "laptop",
        ["codex"],
        True,
    )


def test_plain_http_to_another_machine_needs_allow_http(home: Path) -> None:
    refused = CliRunner().invoke(otari, ["runner", "configure", "--url", "http://192.168.1.20:8000"])
    allowed = CliRunner().invoke(otari, ["runner", "configure", "--url", "http://192.168.1.20:8000", "--allow-http"])

    assert refused.exit_code != 0
    assert "plain HTTP" in refused.output
    assert allowed.exit_code == 0, allowed.output
    assert _status()["allow_http"] is True


def test_start_without_a_key_says_how_to_store_one(home: Path) -> None:
    result = CliRunner().invoke(otari, ["runner", "start"])

    assert result.exit_code != 0
    assert "otari runner configure --key-stdin" in result.output


def test_projects_are_added_and_removed_keeping_the_others(home: Path) -> None:
    (home / "app").mkdir()
    (home / "docs").mkdir()
    config = home / ".config" / "otari" / "remote.yml"
    config.parent.mkdir(parents=True)
    config.write_text(f"projects:\n  docs: {home / 'docs'}\n")

    added = CliRunner().invoke(otari, ["runner", "projects", "add", "app", str(home / "app")])
    listed = CliRunner().invoke(otari, ["runner", "projects"])
    removed = CliRunner().invoke(otari, ["runner", "projects", "remove", "docs"])
    missing = CliRunner().invoke(otari, ["runner", "projects", "remove", "docs"])

    assert added.exit_code == 0, added.output
    assert listed.output.splitlines() == [f"docs\t{home / 'docs'}", f"app\t{home / 'app'}"]
    assert removed.exit_code == 0, removed.output
    assert [project["id"] for project in _status()["projects"]] == ["app"]
    assert missing.exit_code != 0


@pytest.mark.parametrize("project_id", ["has space", "../up", ""])
def test_a_project_id_outside_the_contract_is_refused(home: Path, project_id: str) -> None:
    (home / "app").mkdir()

    result = CliRunner().invoke(otari, ["runner", "projects", "add", project_id, str(home / "app")])

    assert result.exit_code != 0
    assert not (home / ".config" / "otari" / "remote.yml").exists()


def test_status_says_which_agents_are_missing_and_how_to_install_them(home: Path) -> None:
    _executable(home / "bin" / "pi")

    agents = {agent["name"]: agent for agent in _status()["agents"]}

    assert (agents["pi"]["installed"], agents["pi"]["on_otari"], agents["pi"]["offered"]) == (True, False, True)
    assert "otari setup" in agents["pi"]["problem"]
    assert (agents["codex"]["installed"], agents["codex"]["offered"]) == (False, False)
    assert agents["codex"]["problem"] == "codex is not installed"
    assert agents["codex"]["install"] == ["npm", "install", "-g", "@openai/codex"]
    assert agents["codex"]["can_install"] is False


def test_installing_an_agent_runs_its_upstream_installer_without_a_shell(home: Path) -> None:
    calls = home / "npm-calls"
    _executable(home / "bin" / "npm", f'printf "%s\\n" "$@" > {calls}')

    result = CliRunner().invoke(otari, ["runner", "agents", "install", "codex"])

    assert result.exit_code == 0, result.output
    assert calls.read_text().splitlines() == ["install", "-g", "@openai/codex"]
    assert "otari setup --tool codex" in result.output


def test_installing_an_agent_without_its_installer_says_what_is_missing(home: Path) -> None:
    result = CliRunner().invoke(otari, ["runner", "agents", "install", "pi"])

    assert result.exit_code != 0
    assert "npm is not installed" in result.output


class _Launchctl:
    """Stands in for launchctl: records each call, answers ``print`` as a running job would, and like
    the real one, leaves a booted-out job loaded for a few more calls, refusing to load it meanwhile.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []
        self.loaded = False
        self.unloading = 0

    def __call__(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        self.calls.append(arguments)
        verb = arguments[0]
        if verb == "bootstrap":
            if self.loaded or self.unloading:
                return subprocess.CompletedProcess(arguments, 5, "", "Bootstrap failed: 5: Input/output error")
            self.loaded = True
        elif verb == "bootout":
            if not self.loaded:
                return subprocess.CompletedProcess(arguments, 3, "", "")
            self.loaded, self.unloading = False, 2
        elif verb == "print":
            if self.unloading:
                self.unloading -= 1
                return subprocess.CompletedProcess(arguments, 0, "\tstate = exiting\n", "")
            out = "\tstate = running\n\tpid = 4242\n" if self.loaded else ""
            return subprocess.CompletedProcess(arguments, 0 if self.loaded else 113, out, "")
        return subprocess.CompletedProcess(arguments, 0, "", "")


@pytest.fixture
def launchctl(monkeypatch: pytest.MonkeyPatch) -> _Launchctl:
    fake = _Launchctl()
    monkeypatch.setattr(service, "_launchctl", fake)
    monkeypatch.setattr(service.sys, "platform", "darwin")
    return fake


def _ready_to_serve(home: Path) -> None:
    (home / "app").mkdir()
    assert CliRunner().invoke(otari, ["runner", "projects", "add", "app", str(home / "app")]).exit_code == 0
    configured = CliRunner().invoke(
        otari,
        ["runner", "configure", "--url", "https://otari.example.com", "--agent", "fake", "--key-stdin"],
        input=KEY,
    )
    assert configured.exit_code == 0, configured.output


def test_the_service_runs_the_saved_runner_without_its_key(home: Path, launchctl: _Launchctl) -> None:
    _ready_to_serve(home)

    result = CliRunner().invoke(otari, ["runner", "service", "start", "--path", "/opt/agents/bin:/usr/bin"])

    assert result.exit_code == 0, result.output
    plist = (home / "Library" / "LaunchAgents" / "ai.otari.runner.plist").read_bytes()
    job = plistlib.loads(plist)
    assert KEY.encode() not in plist
    assert job["ProgramArguments"][1:] == ["runner", "start"]
    assert job["EnvironmentVariables"]["PATH"] == "/opt/agents/bin:/usr/bin"
    assert job["EnvironmentVariables"]["OTARI_SETUP_HOME"] == str(home)
    assert job["KeepAlive"] == {"SuccessfulExit": False}
    assert launchctl.calls[-1][0] == "bootstrap"
    assert _status()["service"] | {"log_path": None} == {
        "supported": True,
        "installed": True,
        "running": True,
        "pid": 4242,
        "last_exit_code": None,
        "log_path": None,
    }


def test_starting_a_running_service_waits_for_the_old_runner_to_go(home: Path, launchctl: _Launchctl) -> None:
    _ready_to_serve(home)
    assert CliRunner().invoke(otari, ["runner", "service", "start"]).exit_code == 0

    result = CliRunner().invoke(otari, ["runner", "service", "start"])

    assert result.exit_code == 0, result.output
    assert launchctl.loaded is True


def test_the_service_will_not_start_a_runner_that_would_fail(home: Path, launchctl: _Launchctl) -> None:
    result = CliRunner().invoke(otari, ["runner", "service", "start"])

    assert result.exit_code != 0
    assert "no key is stored" in result.output
    assert "no projects" in result.output
    assert launchctl.calls == []


def test_stopping_the_service_keeps_it_from_starting_at_login(home: Path, launchctl: _Launchctl) -> None:
    _ready_to_serve(home)
    CliRunner().invoke(otari, ["runner", "service", "start"])

    result = CliRunner().invoke(otari, ["runner", "service", "stop"])

    assert result.exit_code == 0, result.output
    assert not (home / "Library" / "LaunchAgents" / "ai.otari.runner.plist").exists()
    assert _status()["service"]["running"] is False


def test_the_service_is_offered_on_macos_only(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service.sys, "platform", "linux")
    _ready_to_serve(home)

    result = CliRunner().invoke(otari, ["runner", "service", "start"])

    assert result.exit_code != 0
    assert "macOS only" in result.output
    assert _status()["service"]["supported"] is False
