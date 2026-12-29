"""Off until `otari receipts on`, because the report carries a repository and a branch name."""

from __future__ import annotations

import json

import click

from otari_agent import _opencode, ui
from otari_agent._approval import state_lock
from otari_agent._common import (
    KeyStore,
    SetupError,
    claude_settings_path,
    publish_profiles,
    read_manifest,
    receipts_on,
    update_manifest,
    with_receipts,
)


def _apply(*, on: bool) -> bool:
    """Keep the saved picker valid across a receipts change."""
    settings = claude_settings_path()
    with state_lock():
        if settings.is_symlink() or (settings.exists() and not settings.is_file()):
            raise SetupError("Claude settings must be a regular file. Move the link or directory aside and retry.")
        try:
            original = settings.read_text(encoding="utf-8")
            document = json.loads(original)
        except (FileNotFoundError, ValueError):
            document = None
        manifest = read_manifest()
        base = manifest.get("url")
        snapshots = dict(manifest.get("picker_snapshots", {}))
        changes = {}
        if isinstance(document, dict):
            text = json.dumps(with_receipts(document, on=on), indent=2) + "\n"
            if base and (saved := snapshots.pop("claude-code", None)):
                key = KeyStore(base).load()
                if key and saved == _opencode.snapshot_id(base, key, original):
                    snapshots["claude-code"] = _opencode.snapshot_id(base, key, text)
            changes[settings] = text
        with publish_profiles(changes):
            update_manifest(receipts={"on": True} if on else None, picker_snapshots=snapshots or None)
        return isinstance(document, dict)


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
