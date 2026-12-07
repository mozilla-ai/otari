"""The `otari` console script: the light commands, plus the gateway's when it is installed."""

from __future__ import annotations

import importlib.util
import os
from typing import Any

import click

from otari_agent import LOADED_NS, __version__
from otari_agent.hook import guardrails, hook, time_checks_from
from otari_agent.limit import limit
from otari_agent.operator import operator_group
from otari_agent.routing import routing
from otari_agent.setup import claude, codex, logout, opencode, pi, setup, status
from otari_agent.usage_import import import_group

# What gateway.cli.register attaches, named here so a light install can say why
# the command is missing rather than that it does not exist.
SERVER_COMMANDS = frozenset({"serve", "init-db", "migrate", "gen-secret-key", "gen-provider-account-pepper", "routing"})


class OtariGroup(click.Group):
    """A group that attaches the gateway's server commands only when something asks for them.

    `otari hook` runs on every tool call of a coding agent, so it must not pay
    for importing gateway.cli (any-llm, SQLModel, uvicorn) in a checkout where
    the gateway is installed too. The attach happens on a listing (--help) or
    on a subcommand this group does not know. `find_spec`, not try/except
    ImportError: a broken gateway install should fail loudly, not vanish from
    the help.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._gateway_attached = False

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
        return super().list_commands(ctx)

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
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


# The Docker image builds from a tree with no Git metadata, so setuptools-scm
# has no tag to read and __version__ falls back to 0.0.0; the image names its
# version in OTARI_VERSION instead, the variable src/gateway/version.py reads.
# Every other install path takes its version from the tag and sets no such
# variable.
_REPORTED_VERSION = os.environ.get("OTARI_VERSION") or __version__


@click.group(cls=OtariGroup)
@click.version_option(_REPORTED_VERSION, "--version", prog_name="otari")
def cli() -> None:
    """Otari CLI."""


cli.add_command(hook)
cli.add_command(guardrails)
cli.add_command(import_group)
cli.add_command(operator_group)
cli.add_command(setup)
cli.add_command(claude)
cli.add_command(pi)
cli.add_command(routing)
cli.add_command(codex)
cli.add_command(opencode)
cli.add_command(logout)
cli.add_command(status)
cli.add_command(limit)


def main() -> None:
    """Entry point for the `otari` console script."""
    time_checks_from(LOADED_NS)
    cli()


if __name__ == "__main__":
    main()
