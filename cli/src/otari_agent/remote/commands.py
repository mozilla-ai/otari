from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

import click

from otari_agent.remote import contract
from otari_agent.remote.fake import FakeAdapter
from otari_agent.remote.projects import ProjectError, config_path, load_projects
from otari_agent.remote.runner import Runner, RunnerError

TRY_TIMEOUT_S = 120.0


def _projects_or_exit() -> dict[str, Any]:
    try:
        return dict(load_projects())
    except ProjectError as exc:
        raise click.ClickException(str(exc)) from exc


@click.group()
def runner() -> None:
    """Run coding agents on this machine for Otari Remote."""


@runner.command("projects")
def projects_command() -> None:
    """List the projects agents may work in, from ~/.config/otari/remote.yml."""
    projects = _projects_or_exit()
    if not projects:
        click.echo(f"No projects configured. Add them to {config_path()}:\n\nprojects:\n  my-app: ~/src/my-app")
        return
    for project in projects.values():
        click.echo(f"{project.id}\t{project.path}")


@runner.command("try")
@click.argument("project_id")
@click.argument("message")
@click.option("--agent", default="fake", type=click.Choice(["fake"]), show_default=True)
@click.option("--interrupt-after", type=float, help="Interrupt the turn after this many seconds.")
@click.option("--json", "as_json", is_flag=True, help="Print each event as a JSON line.")
def try_command(project_id: str, message: str, agent: str, interrupt_after: float | None, as_json: bool) -> None:
    """Run one turn on this machine, with no gateway, and print the session's events."""
    projects = _projects_or_exit()
    failed = asyncio.run(_try(projects, project_id, message, interrupt_after, as_json))
    sys.exit(1 if failed else 0)


async def _try(
    projects: dict[str, Any], project_id: str, message: str, interrupt_after: float | None, as_json: bool
) -> bool:
    failed = False
    streaming = False

    async def show(session_id: str, event: dict[str, Any]) -> None:
        nonlocal failed, streaming
        failed = failed or event["type"] in (contract.SESSION_FAILED, contract.TURN_FAILED)
        if as_json:
            click.echo(json.dumps({"session_id": session_id, **event}))
            return
        if event["type"] == contract.AGENT_MESSAGE_DELTA:
            click.echo(event["payload"]["text"], nl=False)
            streaming = True
            return
        if streaming:
            click.echo()
            streaming = False
        if event["type"] != contract.AGENT_MESSAGE:
            details = " ".join(f"{key}={value}" for key, value in event["payload"].items() if key != "text")
            click.echo(f"[{event['type']}] {details}".rstrip())

    local = Runner(projects, [FakeAdapter()], show)
    session_id = contract.new_id("rs_local")
    try:
        await local.create_session(session_id, project_id=project_id, agent="fake", model=None)
        if failed:
            return True
        await local.send_message(session_id, command_id=contract.new_id("cmd"), text=message)
        if interrupt_after is not None:
            await asyncio.sleep(interrupt_after)
            await local.interrupt(session_id)
        await local.wait_idle(session_id, TRY_TIMEOUT_S)
    except RunnerError as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        await local.shutdown()
    return failed
