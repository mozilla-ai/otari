"""What each `otari` command loads before it runs: a command pays only for its own module."""

import subprocess
import sys

import pytest
from click.testing import CliRunner

from otari_agent.cli import _LAZY_COMMANDS, cli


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


@pytest.mark.parametrize("command", ["status", "limit", "logout", "claude", "codex", "opencode", "pi", "routing"])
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
        "    Use:         otari claude | codex | opencode | pi\n"
        "    Remove:      otari logout    revoke the key and undo setup\n"
    ) in result.output
