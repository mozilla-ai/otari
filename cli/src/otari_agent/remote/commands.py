from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import click
import httpx

from otari_agent._common import SetupError, otari_binary_path, state_dir
from otari_agent.remote import contract, service
from otari_agent.remote.adapters import AgentAdapter
from otari_agent.remote.agents import CATALOG, agent_status
from otari_agent.remote.client import encrypted_or_local
from otari_agent.remote.codex import CodexAdapter
from otari_agent.remote.fake import FakeAdapter
from otari_agent.remote.link import GatewayError, GatewayLink
from otari_agent.remote.pi import PiAdapter
from otari_agent.remote.projects import ProjectError, add_project, config_path, load_projects, remove_project
from otari_agent.remote.runner import Runner, RunnerError
from otari_agent.remote.settings import (
    RunnerKeyStore,
    RunnerSettings,
    SettingsError,
    load_settings,
    save_settings,
    settings_path,
)

TRY_TIMEOUT_S = 300.0
KEY_ENV = "OTARI_RUNNER_KEY"
DEFAULT_URL = "http://localhost:8000"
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


@runner.group("projects", invoke_without_command=True)
@click.pass_context
def projects_command(context: click.Context) -> None:
    """List the projects agents may work in, from ~/.config/otari/remote.yml."""
    if context.invoked_subcommand is not None:
        return
    projects = _projects_or_exit()
    if not projects:
        click.echo(f"No projects configured. Add them to {config_path()}:\n\nprojects:\n  my-app: ~/src/my-app")
        return
    for project in projects.values():
        click.echo(f"{project.id}\t{project.path}")


@projects_command.command("add")
@click.argument("project_id")
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
def add_project_command(project_id: str, directory: Path) -> None:
    """Let agents work in DIRECTORY, which clients name PROJECT_ID. A running runner offers it once it restarts."""
    try:
        project = add_project(project_id, directory)
    except ProjectError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"{project.id}\t{project.path}")


@projects_command.command("remove")
@click.argument("project_id")
def remove_project_command(project_id: str) -> None:
    """Stop offering PROJECT_ID. A running runner stops offering it once it restarts."""
    try:
        removed = remove_project(project_id)
    except ProjectError as exc:
        raise click.ClickException(str(exc)) from exc
    if not removed:
        raise click.ClickException(f"No project {project_id} is configured.")


def _settings_or_exit() -> RunnerSettings:
    try:
        return load_settings()
    except SettingsError as exc:
        raise click.ClickException(str(exc)) from exc


@runner.command("configure")
@click.option("--url", help="Base URL of the Otari gateway.")
@click.option("--label", help="How clients name this runner.")
@click.option(
    "--agent", "agents", multiple=True, type=click.Choice(AGENTS), help="An agent to offer; repeat for several."
)
@click.option("--allow-http/--no-allow-http", default=None, help="Send the key over plain HTTP to another machine.")
@click.option(
    "--key-stdin", is_flag=True, help="Read the runner's remote:run key from stdin, or ask for it unseen, and store it."
)
def configure_command(
    url: str | None, label: str | None, agents: tuple[str, ...], allow_http: bool | None, key_stdin: bool
) -> None:
    """Save what `otari runner start` uses when its options are left out. Options not given keep their saved value."""
    saved = _settings_or_exit()
    settings = RunnerSettings(
        url=(url.rstrip("/") if url else saved.url),
        label=label or saved.label,
        agents=agents or saved.agents,
        allow_http=saved.allow_http if allow_http is None else allow_http,
    )
    target = settings.url or DEFAULT_URL
    if not settings.allow_http and not encrypted_or_local(target):
        raise click.ClickException(f"{target} is plain HTTP on another machine. Use https, or pass --allow-http.")
    if key_stdin:
        key = (click.prompt("Runner key", hide_input=True) if sys.stdin.isatty() else sys.stdin.readline()).strip()
        if not key:
            raise click.ClickException("No key on stdin.")
        store = RunnerKeyStore(target)
        store.save(key)
        click.echo(f"Stored the runner's key in {store.where}.", err=True)
    save_settings(settings)
    click.echo(f"Saved {settings_path()}.", err=True)


@runner.command("status")
@click.option("--json", "as_json", is_flag=True, help="Print one JSON object.")
def status_command(as_json: bool) -> None:
    """What this runner would offer: its gateway, whether its key is stored, its projects and its agents."""
    report = _status()
    if as_json:
        click.echo(json.dumps(report))
        return
    click.echo(f"Gateway: {report['url']}{'' if report['key_stored'] else ' (no key stored)'}")
    if report["projects_error"]:
        click.echo(f"Projects: {report['projects_error']}")
    for project in report["projects"]:
        click.echo(f"Project: {project['id']}\t{project['path']}")
    for agent in report["agents"]:
        click.echo(f"Agent: {agent['name']}\t{'ready' if agent['offered'] else agent['problem']}")
    if report["service"]["supported"]:
        click.echo(f"Service: {'running' if report['service']['running'] else 'not running'}")


def _status() -> dict[str, Any]:
    settings = _settings_or_exit()
    url = settings.url or DEFAULT_URL
    try:
        projects = [{"id": project.id, "path": str(project.path)} for project in load_projects().values()]
        projects_error = None
    except ProjectError as exc:
        projects, projects_error = [], str(exc)
    try:
        key_stored = RunnerKeyStore(url).load() is not None
    except click.ClickException:
        key_stored = False
    return {
        "url": url,
        "label": settings.label or _default_label(),
        "agents_offered": list(settings.agents or ("pi",)),
        "allow_http": settings.allow_http,
        "key_stored": key_stored,
        "settings_path": str(settings_path()),
        "projects_path": str(config_path()),
        "projects": projects,
        "projects_error": projects_error,
        "agents": [agent_status(kind) for kind in CATALOG.values()],
        "service": service.status(),
    }


@runner.group("agents", invoke_without_command=True)
@click.pass_context
def agents_command(context: click.Context) -> None:
    """The coding agents this machine has, and whether each uses Otari."""
    if context.invoked_subcommand is not None:
        return
    for kind in CATALOG.values():
        agent = agent_status(kind)
        click.echo(f"{agent['name']}\t{'ready' if agent['offered'] else agent['problem']}")


@agents_command.command("install")
@click.argument("name", type=click.Choice(sorted(CATALOG)))
def install_agent_command(name: str) -> None:
    """Install an agent with its upstream installer, then connect it with `otari setup --tool NAME`."""
    kind = CATALOG[name]
    if shutil.which(kind.install[0]) is None:
        raise click.ClickException(f"{kind.install[0]} is not installed. {kind.label} needs it: see {kind.homepage}")
    click.echo(f"Running: {' '.join(kind.install)}", err=True)
    done = subprocess.run(kind.install, check=False)  # noqa: S603
    if done.returncode:
        raise click.ClickException(f"{' '.join(kind.install)} exited with {done.returncode}.")
    click.echo(f"{kind.label} is installed. Connect it to Otari with: otari setup --tool {name}", err=True)


@runner.group("service")
def service_command() -> None:
    """Run the runner in the background on macOS, starting again at login and after a crash."""


@service_command.command("start")
@click.option(
    "--path",
    "search_path",
    help="The PATH the runner finds agents and git on. Default: this shell's PATH.",
)
def service_start_command(search_path: str | None) -> None:
    """Start the runner with its saved settings, now and at every login. The log is ~/Library/Logs/Otari/runner.log."""
    report = _status()
    problems = []
    if not report["key_stored"]:
        problems.append("no key is stored: run `otari runner configure --key-stdin`")
    if report["projects_error"] or not report["projects"]:
        problems.append(report["projects_error"] or "no projects: run `otari runner projects add`")
    agents = {agent["name"]: agent for agent in report["agents"]}
    problems.extend(
        f"{name}: {agents[name]['problem']}"
        for name in report["agents_offered"]
        if name in agents and not agents[name]["offered"]
    )
    if problems:
        raise click.ClickException("The runner would not start: " + "; ".join(problems))
    try:
        service.start(otari_binary_path(), search_path or os.environ.get("PATH", ""))
    except service.ServiceError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"The runner is running. Its log is {service.log_path()}.", err=True)


@service_command.command("stop")
def service_stop_command() -> None:
    """Stop the runner and keep it from starting at login. Its sessions fail with runner_stopped."""
    try:
        stopped = service.stop()
    except service.ServiceError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo("The runner is stopped." if stopped else "The runner was not running as a service.", err=True)


def _default_label() -> str:
    return socket.gethostname()[:64] or "runner"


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
    "--url", envvar="OTARI_URL", help="Base URL of the Otari gateway. Default: the saved one, else localhost:8000."
)
@click.option("--label", help="How clients name this runner. Default: the saved one, else this machine's name.")
@click.option(
    "--allow-http", is_flag=True, help="Send the runner's key over plain HTTP to a gateway on another machine."
)
@click.option(
    "--agent",
    "agents",
    multiple=True,
    type=click.Choice(AGENTS),
    help="An agent to offer; repeat for several. Default: the saved ones, else pi.",
)
def start_command(url: str | None, label: str | None, allow_http: bool, agents: tuple[str, ...]) -> None:
    """Run the sessions an Otari gateway's clients start on this machine, until Ctrl-C.

    The runner's key is read from OTARI_RUNNER_KEY, else from where `otari runner configure` stored it:
    a member's API key with the remote:run scope. Agents work only in the projects listed by
    `otari runner projects`.
    """
    saved = _settings_or_exit()
    url = url or saved.url or DEFAULT_URL
    key = os.environ.get(KEY_ENV) or RunnerKeyStore(url).load()
    if not key:
        raise click.ClickException(
            f"Set {KEY_ENV}, or store a key with `otari runner configure --key-stdin`: "
            "a member's API key with the remote:run scope."
        )
    if not (allow_http or saved.allow_http) and not encrypted_or_local(url):
        raise click.ClickException(f"{url} is plain HTTP on another machine. Use https, or pass --allow-http.")
    projects = _projects_or_exit()
    if not projects:
        raise click.ClickException(f"No projects configured. Add them to {config_path()}.")
    adapters = _adapters(agents or saved.agents or ("pi",))
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    remote_logger = logging.getLogger("otari_agent.remote")
    remote_logger.addHandler(handler)
    remote_logger.setLevel(logging.INFO)
    try:
        asyncio.run(_serve(url, key, label or saved.label or _default_label(), projects, adapters))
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
