from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import signal
import socket
import sys
from collections.abc import Callable, Sequence
from typing import Any

import click
import httpx

from otari_agent._common import SetupError, state_dir
from otari_agent.remote import contract
from otari_agent.remote.adapters import AgentAdapter
from otari_agent.remote.client import encrypted_or_local
from otari_agent.remote.codex import CodexAdapter
from otari_agent.remote.fake import FakeAdapter
from otari_agent.remote.link import GatewayError, GatewayLink
from otari_agent.remote.pi import PiAdapter
from otari_agent.remote.projects import ProjectError, config_path, load_projects
from otari_agent.remote.runner import Runner, RunnerError

TRY_TIMEOUT_S = 300.0
KEY_ENV = "OTARI_RUNNER_KEY"
AGENTS = ("pi", "codex", "fake")
# Reach pi from the runner's own environment, besides what Otari's setup gives it.
PI_INHERITED_ENV = ("PI_CODING_AGENT_DIR",)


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


def _adapters(names: Sequence[str]) -> list[AgentAdapter]:
    built: dict[str, Callable[[], AgentAdapter]] = {"pi": _pi_adapter, "codex": _codex_adapter, "fake": FakeAdapter}
    return [built[name]() for name in dict.fromkeys(names)]


def _codex_adapter() -> CodexAdapter:
    """Codex on Otari with this machine's key. It is offered only once `otari setup` connected Codex."""
    from otari_agent.setup import codex_remote_home

    command = shutil.which("codex")
    if command is None:
        raise click.ClickException(
            "codex is not installed: no `codex` command was found. Install it, then run: otari setup"
        )
    try:
        home = codex_remote_home()
    except SetupError as exc:
        raise click.ClickException(exc.format_message()) from exc
    click.echo("codex will use Otari, as `otari setup` configured it.", err=True)
    return CodexAdapter(command=[command], home=home)


def _pi_adapter() -> PiAdapter:
    """Pi on Otari with this machine's key when `otari setup` connected pi, else on its own providers."""
    from otari_agent.setup import pi_environment

    command = shutil.which("pi")
    if command is None:
        raise click.ClickException("pi is not installed: no `pi` command was found. Install it, or pass --agent fake.")
    env = {name: os.environ[name] for name in PI_INHERITED_ENV if name in os.environ}
    try:
        env.update(pi_environment())
    except SetupError as exc:
        if exc.reason != "not_set_up":
            raise click.ClickException(exc.format_message()) from exc
        click.echo(f"pi will use its own providers, not Otari: {exc.format_message()}", err=True)
        return PiAdapter(command=[command], env=env, label="Pi (its own providers)")
    click.echo(f"pi will use Otari at {env['OTARI_BASE_URL']}.", err=True)
    return PiAdapter(command=[command], env=env, label="Pi on Otari")


@runner.command("start")
@click.option(
    "--url",
    envvar="OTARI_URL",
    default="http://localhost:8000",
    show_default=True,
    help="Base URL of the Otari gateway.",
)
@click.option("--label", help="How clients name this runner. Default: this machine's name.")
@click.option(
    "--allow-http", is_flag=True, help="Send the runner's key over plain HTTP to a gateway on another machine."
)
@click.option(
    "--agent",
    "agents",
    multiple=True,
    default=("pi",),
    show_default=True,
    type=click.Choice(AGENTS),
    help="An agent to offer; repeat for several.",
)
def start_command(url: str, label: str | None, allow_http: bool, agents: tuple[str, ...]) -> None:
    """Run the sessions an Otari gateway's clients start on this machine, until Ctrl-C.

    The runner's key is read from OTARI_RUNNER_KEY: a member's API key with the remote:run scope.
    Agents work only in the projects listed by `otari runner projects`.
    """
    key = os.environ.get(KEY_ENV)
    if not key:
        raise click.ClickException(f"Set {KEY_ENV} to a member's API key with the remote:run scope.")
    if not allow_http and not encrypted_or_local(url):
        raise click.ClickException(f"{url} is plain HTTP on another machine. Use https, or pass --allow-http.")
    projects = _projects_or_exit()
    if not projects:
        raise click.ClickException(f"No projects configured. Add them to {config_path()}.")
    adapters = _adapters(agents)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    remote_logger = logging.getLogger("otari_agent.remote")
    remote_logger.addHandler(handler)
    remote_logger.setLevel(logging.INFO)
    try:
        asyncio.run(_serve(url, key, label or socket.gethostname()[:64] or "runner", projects, adapters))
    except GatewayError as exc:
        raise click.ClickException(str(exc)) from exc
    except (KeyboardInterrupt, asyncio.CancelledError):
        click.echo("Runner stopped.", err=True)


async def _serve(url: str, key: str, label: str, projects: dict[str, Any], adapters: Sequence[AgentAdapter]) -> None:
    current = asyncio.current_task()
    if current is not None:
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, current.cancel)
    headers = {"Authorization": f"Bearer {key}"}
    async with httpx.AsyncClient(base_url=url.rstrip("/"), headers=headers, timeout=30.0) as client:
        link = GatewayLink(
            client,
            label=label,
            projects=projects,
            adapters=adapters,
            state_path=state_dir() / "remote-runner.json",
        )
        await link.run()


@runner.command("try")
@click.argument("project_id")
@click.argument("message")
@click.option("--agent", default="fake", type=click.Choice(AGENTS), show_default=True)
@click.option("--model", help="The model the agent uses, as the agent names it.")
@click.option("--interrupt-after", type=float, help="Interrupt the turn after this many seconds.")
@click.option(
    "--mode",
    type=click.Choice([contract.MODE_AUTO, contract.MODE_PLAN]),
    default=contract.MODE_AUTO,
    show_default=True,
    help="Run the agent's changing tool calls, or refuse them. Nobody is here to approve one.",
)
@click.option("--json", "as_json", is_flag=True, help="Print each event as a JSON line.")
def try_command(
    project_id: str,
    message: str,
    agent: str,
    model: str | None,
    interrupt_after: float | None,
    mode: str,
    as_json: bool,
) -> None:
    """Run one turn on this machine, with no gateway, and print the session's events."""
    projects = _projects_or_exit()
    adapter = _adapters([agent])[0]
    failed = asyncio.run(_try(projects, adapter, project_id, message, model, mode, interrupt_after, as_json))
    sys.exit(1 if failed else 0)


async def _try(
    projects: dict[str, Any],
    adapter: AgentAdapter,
    project_id: str,
    message: str,
    model: str | None,
    mode: str,
    interrupt_after: float | None,
    as_json: bool,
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

    local = Runner(projects, [adapter], show)
    session_id = contract.new_id("rs_local")
    try:
        await local.create_session(session_id, project_id=project_id, agent=adapter.name, model=model, mode=mode)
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
