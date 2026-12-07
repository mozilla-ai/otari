"""Settle the batches nobody comes back for.

A batch is charged when someone reads its results, but the provider bills its
lines whether or not anyone does. This sweep asks the provider about every
deployment-paid batch that is neither accounted nor ended, least recently
tried first: a completed one is accounted as a results read would, and a
failed one ends with its hold. One the provider stopped part way (cancelled or
expired) is accounted from the lines it finished where the provider returns
them, and otherwise charged the share of its estimate its finished lines come
to, nothing when none did, and asked about again when the provider does not
say or no estimate prices them; once ended, results read later are served but
never charged. A batch the sweep still cannot settle once it is older than
``GIVE_UP_AFTER`` ends uncharged and is logged for an operator to reconcile.
Its hold is not released there: ``GIVE_UP_AFTER`` outlasts the hold, which the
billing port releases once it lapses (``hold_for_call``).
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from any_llm import AnyLLM, LLMProvider
from any_llm.api import aretrieve_batch, aretrieve_batch_results
from any_llm.exceptions import BatchNotCompleteError
from any_llm.providers.openai.base import BaseOpenAIProvider
from any_llm.types.batch import Batch, BatchResult, BatchResultError, BatchResultItem
from any_llm.types.completion import ChatCompletion

from gateway.api.deps import build_batch_results_service
from gateway.api.routes._passthrough import resolve_provider_by_name
from gateway.api.routes.batches import (
    USAGE_ENDPOINT_RESULTS,
    account_batch_results,
    created_exempt,
    funded_by_deployment,
    log_batch_usage,
)
from gateway.core.database import DATABASE_ERRORS, describe_database_error, release_session
from gateway.core.metered_pricing import quantize_cost
from gateway.core.unit_of_work import create_unit_of_work_with_session
from gateway.log_config import logger
from gateway.ports.billing_port import BillingPort
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.ports.usage_signal_port import UsageSignalPort
from gateway.services.inference import StoppedBatchCharge, deferred_charge
from gateway.services.log_writer import create_log_writer
from gateway.services.workspace_scope import organization_for_workspace_id

if TYPE_CHECKING:
    from any_llm.types.batch import BatchRequestCounts

    from gateway.container import Container
    from gateway.core.config import GatewayConfig
    from gateway.models.inference import BatchRecord

# A batch younger than this is left to its creator, who rarely finishes one sooner.
SETTLE_AFTER = timedelta(minutes=5)
# Past any outage the sweep could catch up from, and past the batch's hold (``BATCH_HOLD``).
GIVE_UP_AFTER = timedelta(days=7)
SWEEP_BATCH = 20
_STOPPED = frozenset({"cancelled", "expired"})


async def sweep_unsettled_batches(
    config: GatewayConfig, container: Container, *, now: datetime, limit: int = SWEEP_BATCH
) -> int:
    """Ask the provider about up to ``limit`` unsettled batches and settle each that is finished.

    Returns how many it looked at that are now accounted or ended. Each is
    settled on its own transaction, so one that fails is retried on a later
    sweep, after the batches tried less recently.
    """
    async with create_unit_of_work_with_session() as (session, uow):
        results = build_batch_results_service(uow, session)
        records = await results.due_for_settlement(created_before=now - SETTLE_AFTER, limit=limit, now=now)
    finished = 0
    for record in records:
        settled = False
        try:
            settled = await _settle_one(config, container, record)
        except asyncio.CancelledError:
            raise
        except DATABASE_ERRORS as exc:
            logger.warning("Could not settle batch %s: %s", record.id, describe_database_error(exc))
        except Exception as exc:
            logger.warning("Could not settle batch %s on %s (%s)", record.id, record.provider, type(exc).__name__)
        if not settled and record.created_at < now - GIVE_UP_AFTER:
            settled = await _give_up(record)
        finished += settled
    return finished


async def _give_up(record: BatchRecord) -> bool:
    """End a batch the sweep could not settle in ``GIVE_UP_AFTER``, uncharged; True once it is ended."""
    try:
        async with create_unit_of_work_with_session() as (session, uow):
            ended = await build_batch_results_service(uow, session).end(record.id, release_hold=None)
    except DATABASE_ERRORS as exc:
        logger.warning("Could not end batch %s: %s", record.id, describe_database_error(exc))
        return False
    if ended:
        logger.error(
            "Batch %s on %s could not be settled within %s; it ends uncharged. Reconcile it upstream.",
            record.id,
            record.provider,
            GIVE_UP_AFTER,
        )
    return ended


async def _settle_one(config: GatewayConfig, container: Container, record: BatchRecord) -> bool:
    """Ask about one batch and settle it as a results read would; True once it is accounted or ended."""
    async with create_unit_of_work_with_session() as (session, uow):
        results = build_batch_results_service(uow, session)
        if record.workspace_id is None:
            # Its workspace was deleted: nothing names an organization to charge.
            ended = await results.end(record.id, release_hold=None)
            if ended:
                logger.error("Batch %s ends uncharged: its workspace was deleted. Reconcile it upstream.", record.id)
            return ended
        organization_id = await organization_for_workspace_id(session, record.workspace_id)
        provider, kwargs, deployment_paid = await resolve_provider_by_name(
            config,
            record.provider,
            port=container.resolve(ModelProviderPort, session, uow=uow),
            organization_id=organization_id,
            country_gate=None,
            workspace_id=record.workspace_id,
        )
        deployment_paid = funded_by_deployment(record, current=deployment_paid)
        exempt = await created_exempt(session, record)
        await release_session(session)
        batch = await aretrieve_batch(provider, record.id, **kwargs)
        billing = container.resolve(BillingPort, session)

        async def release_hold(held: Decimal, hold_id: str) -> None:
            if organization_id is not None:
                await billing.release_hold(organization_id=organization_id, amount=held, hold_id=hold_id)

        result: BatchResult | None
        if batch.status in _STOPPED:
            try:
                result = await aretrieve_batch_results(provider=provider, batch_id=record.id, **kwargs)
            except BatchNotCompleteError:
                result = await _finished_lines(provider, batch, kwargs)
            if result is None:
                # No results to account, so the estimate stands in for the lines the provider finished.
                stopped = None
                if deployment_paid and organization_id is not None:
                    amount = _finished_share(record.estimate, batch.request_counts)
                    if amount is None:
                        # Unpriced finished lines, or no word on whether any finished: asked again until the give-up.
                        return False
                    stopped = StoppedBatchCharge(
                        charge=deferred_charge(
                            billing,
                            organization_id=organization_id,
                            api_key_id=record.api_key_id,
                            creator_user_id=record.user_id,
                            provider=provider,
                            model=record.model,
                        ),
                        amount=amount,
                        description=f"{record.provider}:{record.model}",
                        log=await log_batch_usage(
                            db=session,
                            api_key_id=record.api_key_id,
                            model=record.model,
                            provider=record.provider,
                            endpoint=USAGE_ENDPOINT_RESULTS,
                            user_id=record.user_id,
                            cost=amount,
                            counts_toward_budget=not exempt,
                            workspace_id=record.workspace_id,
                            deployment_paid=True,
                            data_location=record.data_location,
                        ),
                        writer=create_log_writer("single", container.resolve(UsageSignalPort, None)),
                        user_id=record.user_id,
                        batch_exempt=exempt,
                    )
                return await results.end(record.id, release_hold=release_hold, stopped=stopped)
        elif batch.status == "completed":
            result = await aretrieve_batch_results(provider=provider, batch_id=record.id, **kwargs)
        elif batch.status == "failed":
            return await results.end(record.id, release_hold=release_hold)
        else:
            return False
        _, accounted = await account_batch_results(
            result,
            db=session,
            record=record,
            batch=batch,
            batch_id=record.id,
            provider=record.provider,
            provider_enum=provider,
            deployment_paid=deployment_paid,
            origin_workspace_id=record.workspace_id,
            origin_organization_id=organization_id,
            user_id=record.user_id,
            api_key_id=record.api_key_id,
            batch_exempt=exempt,
            # Only told of rows after their commit: a recorded batch's rows are written with its claim.
            log_writer=create_log_writer("single", container.resolve(UsageSignalPort, None)),
            batch_results=results,
            billing=billing,
        )
        return accounted


def _finished_share(estimate: Decimal | None, counts: BatchRequestCounts | None) -> Decimal | None:
    """The part of ``estimate`` the batch's finished lines come to; None when that cannot be told.

    Which lines finished is unknown without their results, so each is charged
    the batch's average line estimate rather than its own. Counts that say no
    line finished come to nothing. None when the provider gives no counts, or
    lines finished on a batch recorded with no estimate.
    """
    if counts is None:
        return None
    if not counts.total or not counts.completed:
        return Decimal("0")
    if estimate is None:
        return None
    return quantize_cost(estimate * Decimal(counts.completed) / Decimal(counts.total))


async def _finished_lines(provider: LLMProvider, batch: Batch, kwargs: dict[str, Any]) -> BatchResult | None:
    """The lines a stopped batch finished, read from its output file; None where the provider keeps none to read.

    any-llm reads results only once a batch completes, while an OpenAI-shaped
    provider keeps the lines a cancelled or expired batch finished in its
    output file, which any-llm's file API downloads.
    """
    implementation = AnyLLM.get_provider_class(provider)
    if (
        not batch.output_file_id
        or not issubclass(implementation, BaseOpenAIProvider)
        or "download" not in implementation.SUPPORTED_FILE_OPERATIONS
    ):
        return None
    llm = AnyLLM.create(
        AnyLLM.resolve_provider_key(provider),
        api_key=kwargs.get("api_key"),
        api_base=kwargs.get("api_base"),
        **kwargs.get("client_args") or {},
    )
    async with llm.adownload_file(batch.output_file_id) as download:
        content = b"".join([chunk async for chunk in download])
    return BatchResult(results=[_result_line(json.loads(line)) for line in content.splitlines() if line.strip()])


def _result_line(entry: dict[str, Any]) -> BatchResultItem:
    """One line of an OpenAI batch output file, read as any-llm reads a completed batch's."""
    item = BatchResultItem(custom_id=entry["custom_id"])
    response = entry.get("response")
    if response and response.get("status_code") == 200:
        item.result = ChatCompletion(**response["body"])
    elif error := entry.get("error"):
        item.error = BatchResultError(code=error.get("code", "unknown"), message=error.get("message", "Unknown error"))
    else:
        item.error = BatchResultError(code="unknown", message="Unexpected response format")
    return item
