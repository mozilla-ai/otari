from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from typing import Any

import click

from otari_agent import LOADED_NS, __version__

SERVER_COMMANDS = frozenset({"serve", "init-db", "migrate", "gen-secret-key", "gen-provider-account-pepper"})
SHARED_GROUPS = frozenset({"routing"})
SERVER_SUBCOMMANDS = {"routing": frozenset({"explain"})}

# Each command's module loads only when it runs: `otari hook` runs on every tool call and has no use
# for httpx.
_LAZY_COMMANDS = {
    "hook": ("otari_agent.hook", "hook"),
    "guardrails": ("otari_agent.guardrails_cli", "guardrails"),
    "import": ("otari_agent.usage_import", "import_group"),
    "operator": ("otari_agent.operator", "operator_group"),
    "setup": ("otari_agent.setup", "setup"),
    "models": ("otari_agent.setup", "models"),
    "hermes": ("otari_agent.setup", "hermes"),
    "claude": ("otari_agent.setup", "claude"),
    "pi": ("otari_agent.setup", "pi"),
    "routing": ("otari_agent.routing", "routing"),
    "receipts": ("otari_agent.receipts", "receipts"),
    "runner": ("otari_agent.remote.commands", "runner"),
    "remote": ("otari_agent.remote.terminal", "remote"),
    "codex": ("otari_agent.setup", "codex"),
    "opencode": ("otari_agent.setup", "opencode"),
    "logout": ("otari_agent.setup", "logout"),
    "status": ("otari_agent.setup", "status"),
    "limit": ("otari_agent.limit", "limit"),
}

# Hook checks are timed from process start only under the console script, not under a test runner.
_console_loaded_ns: int | None = None


class OtariGroup(click.Group):
    """`otari hook` runs on every tool call, so gateway.cli is imported only on --help or an unknown
    subcommand, via `find_spec`.
    """

    def __init__(self, *args: Any, lazy_commands: dict[str, tuple[str, str]] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._gateway_attached = False
        self._lazy_commands = lazy_commands or {}
        self._loaded: set[str] = set()

    def add_command(self, cmd: click.Command, name: str | None = None) -> None:
        """Both CLIs define a `routing` group (`on`/`off` here, `explain` in the gateway) and either
        can arrive first.
        """
        name = name or cmd.name
        existing = self.commands.get(name or "")
        if isinstance(existing, click.Group) and isinstance(cmd, click.Group) and existing is not cmd:
            ours, theirs = (
                (cmd, existing) if name in self._lazy_commands and name not in self._loaded else (existing, cmd)
            )
            for sub_name, sub in theirs.commands.items():
                ours.commands.setdefault(sub_name, sub)
            cmd = ours
        super().add_command(cmd, name)

    def _attach_gateway_commands(self) -> None:
        if self._gateway_attached:
            return
        self._gateway_attached = True
        if importlib.util.find_spec("gateway") is None:
            return
        from gateway.cli import register

        register(self)

    def list_commands(self, ctx: click.Context) -> list[str]:
        self._attach_gateway_commands()
        return sorted(set(super().list_commands(ctx)) | set(self._lazy_commands))

    def _load(self, cmd_name: str) -> None:
        module_name, attribute = self._lazy_commands[cmd_name]
        module = importlib.import_module(module_name)
        if module_name == "otari_agent.hook" and _console_loaded_ns is not None:
            module.time_checks_from(_console_loaded_ns)
        self.add_command(getattr(module, attribute), cmd_name)
        self._loaded.add(cmd_name)

    def resolve_command(
        self, ctx: click.Context, args: list[str]
    ) -> tuple[str | None, click.Command | None, list[str]]:
        name, command, rest = super().resolve_command(ctx, args)
        if name in SHARED_GROUPS and isinstance(command, click.Group) and rest and rest[0] not in command.commands:
            self._attach_gateway_commands()
            command = self.commands.get(name, command)
            if rest[0] in SERVER_SUBCOMMANDS.get(name or "", ()) and rest[0] not in getattr(command, "commands", {}):
                ctx.fail(
                    f"'{name} {rest[0]}' is a server command, and this install does not include the otari gateway. "
                    "Run it from the gateway's Docker image or a source checkout."
                )
        return name, command, rest

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        if cmd_name in self._lazy_commands and cmd_name not in self._loaded:
            self._load(cmd_name)
        command = super().get_command(ctx, cmd_name)
        if command is None:
            self._attach_gateway_commands()
            command = super().get_command(ctx, cmd_name)
        if command is None and cmd_name in SERVER_COMMANDS:
            ctx.fail(
                f"'{cmd_name}' is a server command, and this install does not include the otari gateway. "
                "Run it from the gateway's Docker image or a source checkout."
            )
        return command


# The Docker image has no Git metadata, so __version__ falls back to 0.0.0 and the image names its
# version in OTARI_VERSION.
_REPORTED_VERSION = os.environ.get("OTARI_VERSION") or __version__


@click.group(cls=OtariGroup, lazy_commands=_LAZY_COMMANDS, invoke_without_command=True)
@click.version_option(_REPORTED_VERSION, "--version", prog_name="otari")
@click.pass_context
def cli(ctx: click.Context) -> None:
    """Connect your coding tools to Otari.

    \b
      Start here:  otari setup     connect this machine (approve once in the browser)
      Check:       otari status    connection, key limit and spend
      Use:         otari claude | codex | opencode | pi | hermes
      Models:      otari models    browse coding models and add others
      Remove:      otari logout    revoke the key and undo setup
    """
    if ctx.invoked_subcommand is None:
        _where_to_start()


def _where_to_start() -> None:
    from otari_agent._common import KeyStore, resolve_url  # noqa: PLC0415 - only a bare `otari` needs setup

    base = resolve_url(None)
    if KeyStore(base).load() is None:
        click.echo("Not connected. Run: otari setup")
    else:
        click.echo(f"Connected to {base}. Start a tool: otari claude (or codex, opencode, pi, hermes).")
    click.echo("All commands: otari --help")


def main() -> None:
    global _console_loaded_ns  # noqa: PLW0603 - set once, before any command loads
    _console_loaded_ns = LOADED_NS
    # A pipe on Windows is cp1252, which cannot print the checkmark.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    cli()


if __name__ == "__main__":
    main()
