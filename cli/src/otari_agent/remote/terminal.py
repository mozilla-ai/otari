from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, TypeVar

import click
import httpx

from otari_agent import ui
from otari_agent.remote import contract
from otari_agent.remote.client import (
    HELP,
    ClientError,
    RemoteClient,
    Transcript,
    attach,
    encrypted_or_local,
    pick_agent,
    pick_runner,
    plain,
)

KEY_ENV = "OTARI_REMOTE_KEY"
_T = TypeVar("_T")


def _gateway(command: Callable[..., Any]) -> Callable[..., Any]:
    command = click.option(
        "--allow-http", is_flag=True, help="Send the key over plain HTTP to a gateway on another machine."
    )(command)
    return click.option(
        "--url",
        envvar="OTARI_URL",
        default="http://localhost:8000",
        show_default=True,
        help="Base URL of the Otari gateway.",
    )(command)


def _run(url: str, allow_http: bool, work: Callable[[RemoteClient], Awaitable[_T]]) -> _T:
    key = os.environ.get(KEY_ENV)
    if not key:
        raise click.ClickException(f"Set {KEY_ENV} to a member's API key with the remote:control scope.")
    if not allow_http and not encrypted_or_local(url):
        raise click.ClickException(f"{url} is plain HTTP on another machine. Use https, or pass --allow-http.")

    async def main() -> _T:
        headers = {"Authorization": f"Bearer {key}"}
        async with httpx.AsyncClient(base_url=url.rstrip("/"), headers=headers, timeout=30.0) as http:
            return await work(RemoteClient(http))

    try:
        return asyncio.run(main())
    except ClientError as exc:
        raise click.ClickException(str(exc)) from exc


@click.group()
def remote() -> None:
    """Follow and drive your Otari Remote sessions from this terminal.

    The key is read from OTARI_REMOTE_KEY: a member's API key with the remote:control scope.
    """


@remote.command("runners")
@_gateway
def runners_command(url: str, allow_http: bool) -> None:
    """List your runners, whether each is online, and what each offers."""
    for runner in _run(url, allow_http, RemoteClient.runners):
        agents = ", ".join(f"{agent['agent']} ({plain(agent['label'])})" for agent in runner["agents"])
        click.echo(f"{runner['id']}\t{plain(runner['label'])}\t{runner['reachability']}")
        click.echo(ui.dim(f"  projects: {', '.join(runner['projects']) or '-'}; agents: {agents or '-'}"))


@remote.command("sessions")
@_gateway
def sessions_command(url: str, allow_http: bool) -> None:
    """List your sessions, most recent first."""
    for session in _run(url, allow_http, RemoteClient.sessions):
        click.echo(
            f"{session['id']}\t{session['state']}\t{session['project_id']}\t{session['agent']}"
            f"\t{session['mode']}\trunner {session['runner_reachability']}\t{session['updated_at']}"
        )


@remote.command("start")
@click.argument("project_id")
@click.option("--runner", "runner_id", help="The runner to start on. Default: the one online runner offering it.")
@click.option("--agent", help="The agent to run. Default: pi when the runner offers it.")
@click.option("--model", help="The model the agent uses, as the agent names it.")
@click.option(
    "--mode",
    type=click.Choice(sorted(contract.MODES)),
    help=(
        "approval asks you before each tool call that changes something, plan refuses those calls, auto runs them."
        " Default: approval when the agent can hold a call, else auto."
    ),
)
@_gateway
def start_command(
    project_id: str,
    runner_id: str | None,
    agent: str | None,
    model: str | None,
    mode: str | None,
    url: str,
    allow_http: bool,
) -> None:
    """Start a session in one of your runners' projects, and attach to it."""

    async def work(client: RemoteClient) -> None:
        runners = await client.runners()
        if runner_id is None:
            runner = pick_runner(runners, project_id, agent)
        else:
            named = [each for each in runners if each["id"] == runner_id]
            if not named:
                raise ClientError(f"No runner {runner_id}. List them: otari remote runners")
            runner = named[0]
        session = await client.create(runner["id"], project_id, pick_agent(runner, agent), model, mode)
        await _attach(client, session["id"])

    _run(url, allow_http, work)


@remote.command("attach")
@click.argument("session_id")
@_gateway
def attach_command(session_id: str, url: str, allow_http: bool) -> None:
    """Show a session from its start, then follow it and send what you type."""

    async def work(client: RemoteClient) -> None:
        await client.session(session_id)
        await _attach(client, session_id)

    _run(url, allow_http, work)


@remote.command("close")
@click.argument("session_id")
@_gateway
def close_command(session_id: str, url: str, allow_http: bool) -> None:
    """End a session: its runner stops the agent."""

    async def work(client: RemoteClient) -> None:
        await client.command(session_id, "close")

    _run(url, allow_http, work)
    click.echo(ui.done(f"Asked {session_id}'s runner to close it."))


async def _attach(client: RemoteClient, session_id: str) -> None:
    """Ctrl-C interrupts a running turn, or detaches when none is running."""
    transcript = Transcript(click.echo, ui.dim)
    interactive = sys.stdin.isatty()
    if interactive:
        transcript.note(HELP)
    interrupts: asyncio.Queue[None] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGINT, interrupts.put_nowait, None)
    try:
        await attach(client, session_id, _stdin_lines(), transcript, interrupts=interrupts)
    finally:
        loop.remove_signal_handler(signal.SIGINT)
    if not transcript.ended:
        click.echo(ui.dim(f"Detached; the session keeps running. Attach again: otari remote attach {session_id}"))


async def _stdin_lines() -> AsyncIterator[str]:
    """Standard input read on a thread of its own, which a detach leaves behind."""
    loop = asyncio.get_running_loop()
    lines: asyncio.Queue[str | None] = asyncio.Queue()

    def pump() -> None:
        with contextlib.suppress(RuntimeError):
            for line in sys.stdin:
                loop.call_soon_threadsafe(lines.put_nowait, line)
            loop.call_soon_threadsafe(lines.put_nowait, None)

    threading.Thread(target=pump, daemon=True).start()
    while (line := await lines.get()) is not None:
        yield line
