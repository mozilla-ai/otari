"""What each `otari` command loads before it runs: a command pays only for its own module."""

import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner

from otari_agent.cli import _LAZY_COMMANDS, cli
from otari_agent.setup import KeyStore

URL = "https://api.otari.example"


def _loaded_after(command: str) -> set[str]:
    """Modules loaded once the group resolves `command`, as it does just before running it."""
    code = (
        "import sys\n"
        "import click\n"
        "from otari_agent.cli import cli\n"
        f"assert cli.get_command(click.Context(cli), {command!r}) is not None\n"
        "print(' '.join(sorted(sys.modules)))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True)
    return set(done.stdout.split())


@pytest.mark.parametrize(
    "command", ["status", "limit", "logout", "claude", "codex", "opencode", "pi", "hermes", "models", "routing"]
)
def test_setup_commands_do_not_load_the_hook(command: str) -> None:
    assert "otari_agent.hook" not in _loaded_after(command)


def test_the_hook_does_not_load_the_setup_commands_or_httpx() -> None:
    loaded = _loaded_after("hook")
    assert not loaded & {"httpx", "otari_agent.setup", "otari_agent.limit", "otari_agent.routing"}


def test_help_still_lists_every_command() -> None:
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0, result.output
    for name in _LAZY_COMMANDS:
        assert f"  {name}" in result.output


def test_help_says_where_to_start_check_use_and_remove() -> None:
    result = CliRunner().invoke(cli, ["--help"])

    assert result.exit_code == 0, result.output
    assert (
        "  Connect your coding tools to Otari.\n"
        "\n"
        "    Start here:  otari setup     connect this machine (approve once in the browser)\n"
        "    Check:       otari status    connection, key limit and spend\n"
        "    Use:         otari claude | codex | opencode | pi | hermes\n"
        "    Models:      otari models    browse coding models and add others\n"
        "    Remove:      otari logout    revoke the key and undo setup\n"
    ) in result.output


@pytest.fixture
def bare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A machine of its own, with a client that fails the test if anything asks the gateway."""
    monkeypatch.setenv("OTARI_SETUP_HOME", str(tmp_path))
    monkeypatch.setenv("OTARI_SETUP_NO_KEYCHAIN", "1")
    monkeypatch.setenv("OTARI_URL", URL)
    monkeypatch.setattr(httpx, "Client", _no_network)
    return tmp_path


def _no_network(*_: object, **__: object) -> None:
    raise AssertionError("a bare `otari` must not call the gateway")


def test_a_bare_otari_says_to_set_up(bare: Path) -> None:
    result = CliRunner().invoke(cli, [])

    assert result.exit_code == 0, result.output
    assert result.output == "Not connected. Run: otari setup\nAll commands: otari --help\n"


def test_a_bare_otari_with_a_key_names_the_url_and_a_tool(bare: Path) -> None:
    KeyStore(URL).save("otk_v1_us_bare-secret-value")

    result = CliRunner().invoke(cli, [])

    assert result.exit_code == 0, result.output
    assert result.output == (
        f"Connected to {URL}. Start a tool: otari claude (or codex, opencode, pi, hermes).\n"
        "All commands: otari --help\n"
    )
    assert "otk_v1_us_bare-secret-value" not in result.output


def test_a_bare_otari_loads_no_server_stack_or_hook(tmp_path: Path) -> None:
    code = (
        "import sys\n"
        "from click.testing import CliRunner\n"
        "from otari_agent.cli import cli\n"
        "assert CliRunner().invoke(cli, []).exit_code == 0\n"
        "assert 'gateway' not in sys.modules\n"
        "assert 'otari_agent.hook' not in sys.modules\n"
    )
    env = {**os.environ, "OTARI_SETUP_HOME": str(tmp_path), "OTARI_SETUP_NO_KEYCHAIN": "1", "OTARI_URL": URL}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=env)
    assert done.returncode == 0, done.stderr
