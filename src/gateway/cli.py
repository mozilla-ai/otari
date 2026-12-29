import asyncio
import logging
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

import click
import uvicorn
from pydantic import ValidationError
from sqlalchemy.exc import SAWarning
from uvicorn.config import logger

from gateway.core.config import API_ROOT, GatewayConfig, load_config
from gateway.core.database import redact_database_url, schema_problem
from gateway.log_config import setup_logger, uvicorn_log_config

if TYPE_CHECKING:
    from fastapi import FastAPI

# How long a worker may take to exit once it has cleaned up.
_EXIT_SECONDS = 5.0

_LOG_LEVEL_NAMES: dict[str, int] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


def _parse_log_level(ctx: click.Context, param: click.Parameter, value: str | None) -> int:
    """Map a symbolic (DEBUG/INFO/...) or numeric log level to its numeric value."""
    if value is None:
        return logging.INFO
    normalized = value.strip().upper()
    if normalized in _LOG_LEVEL_NAMES:
        return _LOG_LEVEL_NAMES[normalized]
    if normalized.isdigit():
        return int(normalized)
    choices = ", ".join(_LOG_LEVEL_NAMES)
    raise click.BadParameter(
        f"{value!r} is not a valid log level. Choose one of {choices} (case-insensitive) or a numeric level such as 20."
    )


# What a container health check, a load balancer or an orchestrator polls.
HEALTH_PROBE_PATHS = tuple(f"{API_ROOT}/health{suffix}" for suffix in ("", "/liveness", "/readiness"))


def _load_config_or_fail(config_path: str | None) -> GatewayConfig:
    """``load_config``, with a refused value reported by its field and message and never by its value.

    Pydantic's own rendering repeats the input of every failed field, and a
    config value can be a credential, such as a URL with a password in it.
    """
    try:
        return load_config(config_path)
    except ValidationError as exc:
        lines = [
            f"{'.'.join(str(part) for part in error['loc']) or 'config'}: {error['msg']}"
            for error in exc.errors(include_url=False, include_input=False)
        ]
        raise click.ClickException("Invalid configuration:\n  " + "\n  ".join(lines)) from exc
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


def _database_problem(
    config: GatewayConfig,
    *,
    revision: str = "head",
    allow_ahead: bool = False,
    caller: Literal["worker", "serve", "check"] = "worker",
    timeout_s: float | None = None,
) -> str | None:
    """Silent whatever the log level: a driver's logs, warnings and threads can quote the URL, password included."""
    disabled, report_thread_error = logging.root.manager.disable, threading.excepthook
    running = set(threading.enumerate())
    logging.disable(sys.maxsize)
    threading.excepthook = lambda _args: None
    kwargs: dict[str, Any] = {}
    if revision != "head":
        kwargs["revision"] = revision
    if allow_ahead:
        kwargs["allow_ahead"] = True
    if caller != "worker":
        kwargs["caller"] = caller

    async def _run_check() -> str | None:
        coro = schema_problem(config, **kwargs)
        if timeout_s is None:
            return await coro
        try:
            return await asyncio.wait_for(coro, timeout=timeout_s)
        except TimeoutError:
            return "The database did not answer in time (TimeoutError)."

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                problem = asyncio.run(_run_check())
                # aiosqlite's thread can outlive the event loop and then fail on it.
                for thread in set(threading.enumerate()) - running:
                    thread.join(1)
            except KeyboardInterrupt:
                # Python would report what an interrupt left half closed, naming the database's address.
                os._exit(130)
            return problem
    finally:
        threading.excepthook = report_thread_error
        logging.disable(disabled)


def _wait_for_schema(
    config: GatewayConfig,
    *,
    revision: str = "head",
    timeout_s: float = 0.0,
    interval_s: float = 5.0,
    check: Callable[[float | None], str | None] | None = None,
    sleep: Callable[[float], None] | None = None,
    monotonic: Callable[[], float] | None = None,
    on_wait: Callable[[str], None] | None = None,
) -> str | None:
    probe = check or (
        lambda attempt_timeout: _database_problem(
            config,
            revision=revision,
            allow_ahead=True,
            caller="check",
            timeout_s=attempt_timeout,
        )
    )
    sleep_fn = time.sleep if sleep is None else sleep
    monotonic_fn = time.monotonic if monotonic is None else monotonic
    start = monotonic_fn()
    while True:
        remaining = None if timeout_s <= 0 else max(0.0, timeout_s - (monotonic_fn() - start))
        problem = probe(remaining)
        if problem is None:
            return None
        elapsed = monotonic_fn() - start
        if elapsed >= timeout_s:
            return problem
        if on_wait is not None:
            on_wait(problem)
        sleep_fn(min(interval_s, timeout_s - elapsed))
        if monotonic_fn() - start >= timeout_s:
            return problem


def _exit_within(seconds: float, code: int) -> None:
    """An extraction cannot be stopped, and Python waits for its thread before it exits. Its file is back in the
    queue by now.
    """

    def leave() -> None:
        logger.error("A file is still being read after shutdown; exiting without waiting for it")
        logging.shutdown()
        os._exit(code)

    timer = threading.Timer(seconds, leave)
    timer.daemon = True
    timer.start()


class _WorkerServer(uvicorn.Server):
    ingestion_ended = False

    @property
    def exit_code(self) -> int:
        # A supervisor restarts a process that exits, and not every one acts on a failing health check.
        # A stop that could not hand its files back counts as ingestion ending too.
        return 1 if self.ingestion_ended or not self.started else 0

    def end(self) -> None:
        self.ingestion_ended = True
        self.should_exit = True

    async def serve(self, sockets: list[socket.socket] | None = None) -> None:
        try:
            await super().serve(sockets)
        finally:
            # Here, not after ``run``, which itself waits for the event loop's own threads.
            _exit_within(_EXIT_SECONDS, self.exit_code)


def _run_worker(app: "FastAPI", config: GatewayConfig, log_level: int) -> None:
    server = _WorkerServer(
        uvicorn.Config(
            app,
            host=config.host,
            port=config.port,
            forwarded_allow_ips=config.forwarded_allow_ips,
            log_config=uvicorn_log_config(log_level, probe_paths=HEALTH_PROBE_PATHS),
            # A probe or a scrape still open must not eat into the time the platform gives to hand files back.
            timeout_graceful_shutdown=2,
        )
    )
    app.state.on_ingestion_ended = server.end
    # uvicorn raises the signal again once it has stopped, which would end the process before its exit code.
    on_sigterm = signal.signal(signal.SIGTERM, lambda *_: None)
    try:
        server.run()
    except KeyboardInterrupt:
        logger.info("\nShutting down Otari...")
        sys.exit(1 if server.ingestion_ended else 0)
    finally:
        signal.signal(signal.SIGTERM, on_sigterm)
    if server.exit_code:
        sys.exit(server.exit_code)


@click.group()
def cli() -> None:
    """Otari CLI."""


@cli.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True, dir_okay=False),
    envvar="OTARI_CONFIG_PATH",
    show_envvar=True,
    help="Path to config YAML file",
    default=None,
)
@click.option("--host", default=None, help="Host to bind the server to")
@click.option("--port", default=None, type=int, help="Port to bind the server to")
@click.option("--database-url", envvar="DATABASE_URL", help="Database connection URL")
@click.option(
    "--master-key",
    envvar="OTARI_MASTER_KEY",
    help="Master key for management endpoints",
)
@click.option(
    "--auto-migrate/--no-auto-migrate",
    default=None,
    help="Automatically run database migrations on startup",
)
@click.option(
    "--workers",
    default=1,
    type=int,
    help="Number of worker processes. Only 1 is supported today; values greater than 1 are rejected.",
)
@click.option(
    "--log-level",
    default="INFO",
    callback=_parse_log_level,
    help="Logging level (case-insensitive): DEBUG, INFO, WARNING, ERROR, CRITICAL. Numeric levels are also accepted.",
)
def serve(
    config: str | None,
    host: str | None,
    port: int | None,
    database_url: str | None,
    master_key: str | None,
    auto_migrate: bool | None,
    workers: int,
    log_level: int,
) -> None:
    """Start the Otari server."""
    from gateway.main import create_app

    if workers > 1:
        raise click.ClickException(
            "Otari does not support running more than one worker process yet. "
            "uvicorn only honors workers greater than 1 when it is given an import string, "
            "but Otari builds the app in-process from your resolved config, and its startup "
            "hooks (schema init and bootstrap key creation) are not safe to run once per worker. "
            "To scale out, run several otari processes behind a load balancer or process manager. "
            "Re-run with --workers 1 (the default)."
        )
    gateway_config = _load_config_or_fail(config)
    setup_logger(level=log_level)
    if log_level > logging.DEBUG:
        # SQLAlchemy's advice to developers, printed raw to stderr among the startup lines.
        warnings.filterwarnings("ignore", category=SAWarning)

    if host:
        gateway_config.host = host
    if port:
        gateway_config.port = port
    if database_url:
        gateway_config.database_url = database_url
    if master_key:
        gateway_config.master_key = master_key
    if auto_migrate is not None:
        gateway_config.auto_migrate = auto_migrate

    if not gateway_config.master_key:
        logger.info(
            "No master key configured; one will be generated and printed at startup. "
            "Set OTARI_MASTER_KEY (or --master-key) to choose your own instead.",
        )

    logger.info("Starting Otari on %s:%s", gateway_config.host, gateway_config.port)
    logger.info("Database: %s", redact_database_url(gateway_config.database_url))

    if not gateway_config.auto_migrate:
        if (problem := _database_problem(gateway_config, allow_ahead=True, caller="serve")) is not None:
            raise click.ClickException(problem)

    if gateway_config.providers:
        logger.info("Configured providers: %s", ", ".join(gateway_config.providers.keys()))

    app = create_app(gateway_config)

    try:
        uvicorn.run(
            app,
            host=gateway_config.host,
            port=gateway_config.port,
            forwarded_allow_ips=gateway_config.forwarded_allow_ips,
            log_config=uvicorn_log_config(log_level, probe_paths=HEALTH_PROBE_PATHS),
        )
    except KeyboardInterrupt:
        logger.info("\nShutting down Otari...")
        sys.exit(0)


@cli.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True, dir_okay=False),
    envvar="OTARI_CONFIG_PATH",
    show_envvar=True,
    help="Path to config YAML file",
)
@click.option("--host", default=None, help="Host to bind the health and metrics endpoints to")
@click.option("--port", default=None, type=int, help="Port to bind the health and metrics endpoints to")
@click.option("--database-url", envvar="DATABASE_URL", help="Database connection URL")
@click.option(
    "--log-level",
    default="INFO",
    callback=_parse_log_level,
    help="Logging level (case-insensitive): DEBUG, INFO, WARNING, ERROR, CRITICAL. Numeric levels are also accepted.",
)
def worker(config: str | None, host: str | None, port: int | None, database_url: str | None, log_level: int) -> None:
    """Start a process that only ingests vector store files and carries out removals.

    It takes the same configuration as `otari serve` and answers only health
    checks and, with enable_metrics, /metrics. It never migrates the database.
    """
    from gateway.main import create_app

    gateway_config = _load_config_or_fail(config)
    setup_logger(level=log_level)
    if log_level > logging.DEBUG:
        warnings.filterwarnings("ignore", category=SAWarning)

    if host:
        gateway_config.host = host
    if port is not None:
        gateway_config.port = port
    if database_url:
        gateway_config.database_url = database_url
    gateway_config.auto_migrate = False
    try:
        gateway_config.prepare_worker()
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    if (problem := _database_problem(gateway_config)) is not None:
        raise click.ClickException(problem)

    logger.info("Starting an Otari worker, with health checks on %s:%s", gateway_config.host, gateway_config.port)
    _run_worker(create_app(gateway_config, worker_only=True), gateway_config, log_level)


@cli.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True, dir_okay=False),
    envvar="OTARI_CONFIG_PATH",
    show_envvar=True,
    help="Path to config YAML file",
)
@click.option("--database-url", envvar="DATABASE_URL", help="Database connection URL")
def init_db(config: str | None, database_url: str | None) -> None:
    """Initialize the database schema."""
    from gateway.db import init_db as db_init

    gateway_config = _load_config_or_fail(config)

    if database_url:
        gateway_config.database_url = database_url

    click.echo(f"Initializing database: {redact_database_url(gateway_config.database_url)}")

    db_init(gateway_config)

    click.echo("Database initialized successfully!")


@cli.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True, dir_okay=False),
    envvar="OTARI_CONFIG_PATH",
    show_envvar=True,
    help="Path to config YAML file",
)
@click.option("--database-url", envvar="DATABASE_URL", help="Database connection URL")
@click.option("--revision", default="head", help="Target revision (default: head)")
@click.option(
    "--check",
    is_flag=True,
    default=False,
    help="Check that migrations are applied without running them (for init containers or readiness gates).",
)
@click.option(
    "--timeout",
    type=float,
    default=0.0,
    envvar="OTARI_MIGRATION_CHECK_TIMEOUT_S",
    show_envvar=True,
    help="Seconds to wait for migrations when --check is set (default: 0, check once).",
)
@click.option(
    "--interval",
    type=float,
    default=5.0,
    envvar="OTARI_MIGRATION_CHECK_INTERVAL_S",
    show_envvar=True,
    help="Seconds between retries while waiting with --check (default: 5).",
)
def migrate(
    config: str | None,
    database_url: str | None,
    revision: str,
    check: bool,
    timeout: float,
    interval: float,
) -> None:
    """Run or verify database migrations using Alembic."""
    gateway_config = _load_config_or_fail(config)

    if database_url:
        gateway_config.database_url = database_url

    if not re.match(r"^[a-zA-Z0-9_+\-]+$", revision):
        click.echo(f"Invalid revision format: {revision}", err=True)
        sys.exit(1)

    if not check:
        ctx = click.get_current_context()
        for name in ("timeout", "interval"):
            if ctx.get_parameter_source(name) is click.core.ParameterSource.COMMANDLINE:
                raise click.UsageError(f"--{name} only applies with --check")

    if check:
        # Click parses "nan" and "inf" as floats; neither survives the bounds below.
        if not math.isfinite(timeout) or timeout < 0:
            raise click.BadParameter("must be a finite number >= 0", param_hint="'--timeout'")
        if not math.isfinite(interval) or interval <= 0:
            raise click.BadParameter("must be a finite number > 0", param_hint="'--interval'")

        from alembic.util import CommandError

        click.echo(f"Checking migrations on: {redact_database_url(gateway_config.database_url)}")
        try:
            problem = _wait_for_schema(
                gateway_config,
                revision=revision,
                timeout_s=timeout,
                interval_s=interval,
                on_wait=lambda msg: click.echo(f"{msg} Waiting..."),
            )
        except CommandError as exc:
            click.echo(f"Migration check failed: {exc}", err=True)
            sys.exit(1)

        if problem is None:
            click.echo("Migration check passed.")
            return

        suffix = f" after {timeout:g}s" if timeout > 0 else ""
        click.echo(f"Migration check failed{suffix}: {problem}", err=True)
        sys.exit(1)

    alembic_path = shutil.which("alembic")
    if not alembic_path:
        click.echo("alembic command not found in PATH", err=True)
        sys.exit(1)

    click.echo(f"Running migrations on: {redact_database_url(gateway_config.database_url)}")
    click.echo(f"Target revision: {revision}")

    env = os.environ.copy()
    env["OTARI_DATABASE_URL"] = gateway_config.database_url

    try:
        result = subprocess.run(  # noqa: S603 validated up a few lines
            [alembic_path, "upgrade", revision],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        click.echo(result.stdout)
        click.echo("Migrations completed successfully!")
    except subprocess.CalledProcessError as e:
        click.echo(f"Migration failed: {e.stderr}", err=True)
        sys.exit(1)


@cli.command(name="gen-secret-key")
def gen_secret_key() -> None:
    """Print a fresh OTARI_SECRET_KEY for encrypting stored provider credentials.

    Set the printed value as OTARI_SECRET_KEY before adding provider keys in the
    dashboard. Keep it safe: losing it makes every stored provider key
    undecryptable.
    """
    from gateway.services.secret_box import generate_secret_key

    click.echo(generate_secret_key())


@cli.command(name="gen-provider-account-pepper")
def gen_provider_account_pepper() -> None:
    """Print a fresh OTARI_PROVIDER_ACCOUNT_PEPPER for naming the provider accounts that hold file copies.

    A deployment that makes provider copies will not start without one. Losing
    it costs nothing but a fresh copy of each file the next time it is used.
    """
    import secrets

    click.echo(secrets.token_urlsafe(32))


@cli.group()
def routing() -> None:
    """Inspect routing policies."""


@routing.command(name="explain")
@click.argument("policy_name", required=False)
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True, dir_okay=False),
    envvar="OTARI_CONFIG_PATH",
    show_envvar=True,
    help="Path to config YAML file",
    default=None,
)
@click.option("--user", "user_id", default=None, help="Evaluate conditions as this user id.")
@click.option("--key-id", default=None, help="Evaluate conditions as this API key id.")
@click.option(
    "--budget-used-pct",
    type=float,
    default=None,
    help="Pretend this much of the caller's budget is committed, to exercise a tier-down rule.",
)
@click.option(
    "--budget-remaining-usd",
    type=float,
    default=None,
    help="Pretend this much budget is left.",
)
@click.option(
    "--allowed-model",
    "allowed_models",
    multiple=True,
    help="Restrict to these instance:model entries (repeatable), as an API key's allow-list would.",
)
def routing_explain(
    policy_name: str | None,
    config: str | None,
    user_id: str | None,
    key_id: str | None,
    budget_used_pct: float | None,
    budget_remaining_usd: float | None,
    allowed_models: tuple[str, ...],
) -> None:
    """Show what a policy compiles to, without sending a request anywhere.

    A routing policy's whole job is to make a choice the caller cannot see, so
    there has to be a way to see it. This prints the ordered plan, why the first
    candidate was selected, and every candidate that was dropped with the reason,
    which is the failure mode worth catching early: a "failover" policy whose
    fallbacks were all filtered out is a single attempt wearing a chain's name.

    Reads config only. No database, no provider call, nothing billed. The budget
    options let a tier-down rule be exercised without waiting for real spend to
    cross the threshold.
    """
    from gateway.models.routing import PolicySpec
    from gateway.services.routing import (
        BudgetState,
        NoEligibleCandidatesError,
        backend_is_cheapest,
        backend_is_priority,
        backend_is_weighted,
        compile_policy,
        explain_router_ordering,
    )

    cfg = _load_config_or_fail(config)
    if not cfg.routing.policies:
        click.echo(
            "No routing policies are configured in config.yml. Add a `routing.policies` block there, or, if "
            "your policies were created through the dashboard or the API, note that this command reads config "
            f"only: it has no database. Use `POST {API_ROOT}/routing/policies/explain` against a running gateway to "
            "compile a stored policy."
        )
        raise SystemExit(1)
    if not cfg.routing.enabled:
        click.echo("Note: routing.enabled is false, so these policies are not in effect for requests.\n")

    if policy_name is None:
        click.echo("Configured policies:")
        for name, listed in cfg.routing.policies.items():
            shape = (
                f"router:{listed.router_backend}"
                if listed.router_backend
                else ("dynamic" if listed.is_dynamic else "static")
            )
            candidates = len(listed.router_candidates) or 1
            click.echo(f"  {name}  ({shape}, {candidates + len(listed.on_failure)} candidate(s))")
        click.echo("\nPass a policy name to see its compiled plan.")
        return

    spec: PolicySpec | None = cfg.routing.policies.get(policy_name)
    if spec is None:
        known = ", ".join(cfg.routing.policies) or "none"
        raise click.BadParameter(f"unknown policy {policy_name!r}. Configured policies: {known}")

    budget = BudgetState(used_pct=budget_used_pct, remaining_usd=budget_remaining_usd)
    # A weighted policy's split is written in the policy, so it is knowable without
    # a request and this command shows it. Every other router needs request state
    # and gets None, which compiles to the decline path explained below.
    weighted_ordering, weighted_shares = explain_router_ordering(
        cfg, spec, user_id=user_id, allowlist=list(allowed_models) or None
    )
    try:
        plan = compile_policy(
            cfg,
            policy_name,
            spec,
            user_id=user_id,
            key_id=key_id,
            allowlist=list(allowed_models) or None,
            budget=budget,
            router_ordering=weighted_ordering,
        )
    except NoEligibleCandidatesError as exc:
        click.echo(f"{policy_name}: NO USABLE CANDIDATE")
        click.echo(f"  {exc.operator_detail}")
        raise SystemExit(1) from exc

    shares = {item.canonical: item.share_pct for item in weighted_shares}
    click.echo(f"{policy_name}: {len(plan.attempts)} candidate(s), selected by {plan.selection_reason}")
    for attempt in plan.attempts:
        canonical = f"{attempt.instance}:{attempt.model}"
        label = f"weighted {shares[canonical]:.0f}%" if canonical in shares else attempt.selection_reason
        click.echo(f"  {attempt.position}. {canonical}    [{label}]  dispatches as {attempt.dispatch_model}")
    for dropped in plan.dropped:
        click.echo(f"  x  {dropped.selector}    dropped: {dropped.detail}")
    # Keyed on the backend rather than on the shares: a weighted policy whose whole
    # split is filtered out for this caller has no shares to print, and the decline
    # text below would misdescribe it.
    if backend_is_weighted(spec.router_backend):
        click.echo(
            "  weighted: one candidate is drawn per request in proportion to its share, and a candidate "
            "that fails before responding falls to the next draw before on_failure. Shares are normalized "
            "over the candidates this caller may use, so they reflect the filtering above."
            if weighted_shares
            else "  weighted: no candidate in the split is usable by this caller, so the plan above is "
            "whatever the failure chain leaves. Every candidate in the split is listed as dropped, with "
            "the reason it went."
        )
    elif backend_is_cheapest(spec.router_backend):
        click.echo("  cheapest: shown in policy order. Each request tries the lowest estimated cost first.")
    elif backend_is_priority(spec.router_backend):
        click.echo(
            "  priority: each request goes to the first candidate above that has room under its per: model "
            "rate limits, then on_failure. A candidate that fails before responding falls to the next one."
        )
    elif spec.router_backend is not None:
        # The plan above is the *decline* path: this command sends no request, so
        # no other router is asked. Saying so beats printing a one-candidate plan
        # that looks like the router was ignored.
        click.echo(
            f"  router: '{spec.router_backend}' ranks {', '.join(spec.router_candidates)} at request time. "
            f"The plan above is what serves when it declines, when this build has no such router, "
            f"or on Otari-Router: off."
        )
    if plan.guardrails:
        click.echo("  guardrails (always enforced):")
        for guardrail in plan.guardrails:
            click.echo(f"    {guardrail.profile}  mode={guardrail.mode}  on_unavailable={guardrail.on_unavailable}")
    if spec.is_dynamic:
        click.echo(
            "  note: this policy selects per request, so it has no single target or price. It works on "
            f"{API_ROOT}/chat/completions, {API_ROOT}/messages and {API_ROOT}/responses; on the other "
            "model-taking endpoints (embeddings, images, moderations, rerank, batches) it is not a "
            "resolvable model name."
        )


def register(group: click.Group) -> None:
    """Attach the server commands to the `otari` CLI.

    The console script belongs to the otari-cli distribution (cli/), which
    calls this when the gateway is installed alongside it (Docker, a dev venv).
    A Homebrew install of the light CLI never has this module. The group above
    stays for `python -m gateway.cli` and the tests that invoke it directly.
    """
    for command in cli.commands.values():
        group.add_command(command)


def main() -> None:
    """Entry point for `python -m gateway.cli`."""
    cli()


if __name__ == "__main__":
    main()
