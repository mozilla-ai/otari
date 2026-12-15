"""`otari receipts`: let Otari price each Git branch, by reporting which one a session works in.

Off until `otari receipts on`, because the report carries a repository and a
branch name. Turning it on changes only what `otari setup` wrote: the settings
`otari claude` starts Claude Code with, and the environment `otari pi` starts
pi with. See :mod:`otari_agent.task_context` for what is sent and how.
"""

from __future__ import annotations

import json

import click

from otari_agent import ui
from otari_agent._common import (
    SetupError,
    claude_settings_path,
    read_manifest,
    read_state,
    receipts_on,
    update_manifest,
    with_receipts,
    write_private,
)


def _apply(*, on: bool) -> bool:
    """Rewrite Claude Code's Otari settings to match the choice, then record it; True when that file was there.

    The settings first: a write that fails there leaves the choice as it was, so the same command repairs it.
    """
    settings = claude_settings_path()
    document = read_state(settings)
    if document is not None:
        write_private(settings, json.dumps(with_receipts(document, on=on), indent=2) + "\n")
    update_manifest(receipts={"on": True} if on else None)
    return document is not None


@click.group("receipts")
def receipts() -> None:
    """See what each Git branch cost, on the dashboard's Receipts page."""


@receipts.command("on")
def receipts_turn_on() -> None:
    """Report each session's repository and branch name to your Otari.

    Nothing else about the repository is sent: no path, no file name, no commit.
    Applies to sessions started with `otari claude`. `otari pi` reports once the
    pi-otari extension sends pi's session id to the hook.
    """
    if not read_manifest().get("url"):
        raise SetupError("This machine is not connected to Otari yet. Run: otari setup")
    _apply(on=True)
    click.echo(ui.done("Receipts are on."))
    click.echo(ui.dim("Sessions you start with `otari claude` report their repository and branch name."))
    click.echo(ui.dim("`otari pi` does not report yet: it needs a pi-otari release that sends pi's session id."))
    click.echo(ui.dim("Open Receipts in the dashboard to see what each branch cost. Turn it off: otari receipts off"))


@receipts.command("off")
def receipts_turn_off() -> None:
    """Stop reporting, and remove what `otari receipts on` added."""
    was_on = receipts_on()
    # Also when the choice already says off: a settings file an earlier run could not rewrite still reports.
    _apply(on=False)
    if not was_on:
        click.echo("Receipts are not on.")
        return
    click.echo("Receipts are off. What was already reported stays until its sessions expire.")


@receipts.command("status")
def receipts_status() -> None:
    """Say whether receipts are on."""
    click.echo("Receipts are on." if receipts_on() else "Receipts are off. Turn them on: otari receipts on")
