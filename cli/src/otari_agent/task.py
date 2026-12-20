"""`otari task`: read or set the budget of the branch checked out here.

A task is one Git branch of one repository, as it is for `otari receipts`. Its
budget is what you mean to spend on it. An agent started with `otari claude`
is told the budget and what is spent, so it can plan its work and ask before it
goes past. See :mod:`otari_agent.task_budget` for how the agent is told.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import click
import httpx

from otari_agent import task_budget, task_context, ui
from otari_agent._common import (
    NEXT_SETUP,
    SetupError,
    auth_headers,
    format_usd,
    read_manifest,
    receipts_on,
    unreachable_error,
    update_manifest,
)
from otari_agent.task_context import TaskContext

_MANIFEST_FIELD = "task_budget"
_TIMEOUT_S = 10
_MIN_HISTORY = 5
_MAX_USD = 1_000_000
# Otari keeps a budget to the micro-dollar, and a smaller one would be kept as zero: already spent.
_MIN_USD = Decimal("0.01")


def _checkout() -> TaskContext:
    """The repository and branch checked out in the working directory."""
    here = Path.cwd().resolve()
    for directory in (here, *here.parents):
        if (directory / ".git").exists():
            context = task_context.read_context(directory)
            if context is None:
                raise SetupError("No branch is checked out here, so there is no task to budget.")
            return context
    raise SetupError("This directory is not in a Git repository. A task is one Git branch.")


def _connection() -> tuple[str, str]:
    target = task_context.destination(os.environ)
    if target is None:
        raise SetupError(f"This machine is not connected to Otari yet. Run: {NEXT_SETUP}")
    return target


def _auto_on() -> bool:
    return (read_manifest().get(_MANIFEST_FIELD) or {}).get("auto") is not False


def _call(method: str, server: str, key: str, **request: Any) -> dict[str, Any]:
    try:
        response = httpx.request(
            method, f"{server}{task_budget.BUDGET_PATH}", headers=auth_headers(key), timeout=_TIMEOUT_S, **request
        )
    except httpx.HTTPError:
        raise unreachable_error(server) from None
    if response.status_code == httpx.codes.NOT_FOUND:
        raise SetupError(f"Otari at {server} has no task budgets yet. It needs a newer version.")
    if response.status_code in (httpx.codes.UNAUTHORIZED, httpx.codes.FORBIDDEN):
        raise SetupError(f"Otari refused this machine's key for task budgets. Run: {NEXT_SETUP}", reason="refused")
    if response.status_code != httpx.codes.OK:
        raise unreachable_error(server, f"Otari at {server} answered HTTP {response.status_code}. Try again later.")
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict) or not _readable(body):
        raise unreachable_error(server, f"Otari at {server} sent an answer this version cannot read.")
    return body


def _readable(body: dict[str, Any]) -> bool:
    """Whether every number in the answer is one, so that showing it cannot fail."""
    number = task_budget._number  # noqa: SLF001
    optional = (body.get(name) for name in ("limit_usd", "suggested_usd", "history_tasks"))
    return number(body.get("spent_usd")) is not None and all(
        value is None or number(value) is not None for value in optional
    )


def _remember(server: str, context: TaskContext, body: dict[str, Any], *, read_at: float | None = None) -> None:
    """Hand the answer to the hook, so a running agent sees it at its next prompt."""
    try:
        task_budget.write_state(server, context, task_budget.shown(body, auto_off=not _auto_on()), read_at=read_at)
    except OSError:
        click.echo(
            ui.warn("Otari has the budget, but it could not be saved on this machine. The agent may show an old one."),
            err=True,
        )


def _budget_line(body: dict[str, Any]) -> str:
    limit, source = format_usd(float(body.get("limit_usd") or 0)), body.get("source")
    tasks = int(body.get("history_tasks") or 0)
    if source == "set":
        return f"Budget: {limit} (set by you)"
    if source == "history" and _auto_on():
        return f"Budget: {limit} (three of four of your {tasks} other branches here cost less)"
    if source == "history":
        return f"Budget: none (the budget from past branches is off; they suggest {limit})"
    return f"Budget: none yet ({tasks} of the {_MIN_HISTORY} other branches with a cost that a budget is read from)"


def _show(context: TaskContext, body: dict[str, Any]) -> None:
    click.echo(f"Task: {ui.accent(context.branch)} in {context.repo}")
    click.echo(f"Spent: {format_usd(float(body.get('spent_usd') or 0))}")
    click.echo(_budget_line(body))
    suggested = body.get("suggested_usd")
    if body.get("source") == "set" and suggested is not None:
        click.echo(ui.dim(f"Your other branches here suggest {format_usd(float(suggested))}."))
    if not receipts_on():
        click.echo(
            ui.warn("Receipts are off, so no spend is counted and the agent is not told the budget.")
            + f" Turn them on: {ui.command('otari receipts on')}"
        )


def _amount(text: str) -> Decimal:
    try:
        amount = Decimal(text.strip().removeprefix("$"))
    except InvalidOperation:
        raise click.BadParameter(f"{text!r} is not an amount in USD, such as 3 or 2.50.") from None
    if not amount.is_finite() or amount < _MIN_USD:
        raise click.BadParameter(f"The budget must be at least ${_MIN_USD}.")
    # The wire type is a float: a value that overflows in it is not an amount Otari accepts.
    if not float(amount) <= _MAX_USD:
        raise click.BadParameter(f"The budget must be at most ${_MAX_USD:,}.")
    return amount


@click.group("task", invoke_without_command=True)
@click.option("--json", "as_json", is_flag=True, help="Print Otari's answer as one JSON object.")
@click.pass_context
def task(ctx: click.Context, as_json: bool) -> None:
    """Show what the branch checked out here has cost, and its budget.

    A task is one Git branch of one repository. The budget is advice for your
    coding agent, which is told it on every prompt: Otari refuses no request
    for it. Your key's spending limit (`otari limit`) is the only wall.
    """
    if ctx.invoked_subcommand is not None:
        return
    context = _checkout()
    server, key = _connection()
    asked_at = time.time()
    body = _call("GET", server, key, params={"repo": context.repo, "branch": context.branch})
    # A budget saved while this read was on its way is newer than the read.
    _remember(server, context, body, read_at=asked_at)
    if as_json:
        click.echo(json.dumps(body))
        return
    _show(context, body)
    click.echo(ui.dim("Set a budget: otari task budget <usd>"))


@task.command("budget")
@click.argument("usd", required=False)
@click.option("--clear", is_flag=True, help="Remove the budget you set, so your past branches decide it again.")
def budget(usd: str | None, clear: bool) -> None:
    """Set what you mean to spend on the branch checked out here, in USD.

    With no budget set, the budget is read from your past branches in the same
    repository: three of four of them cost less. That needs five past branches
    with a cost.
    """
    if clear == (usd is not None):
        raise click.UsageError("Give an amount in USD, or --clear to remove the budget you set.")
    limit = None if usd is None else float(_amount(usd))
    context = _checkout()
    server, key = _connection()
    body = _call("PUT", server, key, json={"repo": context.repo, "branch": context.branch, "limit_usd": limit})
    _remember(server, context, body)
    click.echo(ui.done("The budget you set is removed." if clear else "The budget is set."))
    _show(context, body)


@task.command("auto")
@click.argument("choice", type=click.Choice(["on", "off"]))
def auto(choice: str) -> None:
    """Turn the budget read from your past branches on or off, on this machine.

    Off, an agent is told a budget only where you set one with `otari task budget`.
    """
    update_manifest(**{_MANIFEST_FIELD: None if choice == "on" else {"auto": False}})
    if choice == "off":
        # The hook reads budgets from files, so one read from history before the switch must go from them too.
        with contextlib.suppress(OSError):
            task_budget.forget_history_budgets()
    if choice == "on":
        click.echo(ui.done("A branch with no budget set takes one from your past branches."))
    else:
        click.echo("A branch with no budget set has none. Set one: otari task budget <usd>")
    click.echo(ui.dim("A running agent sees the change within a minute."))
