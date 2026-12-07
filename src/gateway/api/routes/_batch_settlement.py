"""Settle the batches nobody comes back for.

A batch is charged when someone reads its results, but the provider bills its
lines whether or not anyone does. This sweep asks the provider about every
batch that is neither accounted nor ended, least recently tried first: a
completed one is accounted as a results read would, and a failed one ends with
its hold. One the provider stopped part way (cancelled or expired) is accounted
from its results where the provider returns them, and otherwise charged the
share of its estimate its finished lines come to. A batch the sweep still
cannot settle once it is older than ``GIVE_UP_AFTER`` ends uncharged and is
logged for an operator to reconcile; its hold has lapsed on the billing port's
own timer by then, so there is nothing left to release.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING

from any_llm.api import aretrieve_batch, aretrieve_batch_results
from any_llm.exceptions import BatchNotCompleteError

from gateway.api.deps import build_batch_results_service
from gateway.api.routes._passthrough import resolve_provider_by_name
from gateway.api.routes.batches import account_batch_results, created_exempt
from gateway.core.database import DATABASE_ERRORS, describe_database_error, release_session
from gateway.core.unit_of_work import create_unit_of_work_with_session
from gateway.log_config import logger
from gateway.ports.billing_port import BillingPort
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.ports.usage_signal_port import UsageSignalPort
from gateway.services.inference import deferred_charge
from gateway.services.log_writer import create_log_writer
from gateway.services.workspace_scope import organization_for_workspace_id

if TYPE_CHECKING:
    from any_llm.types.batch import BatchRequestCounts

    from gateway.container import Container
    from gateway.core.config import GatewayConfig
    from gateway.models.inference import BatchRecord

# A batch younger than this is left to its creator, who rarely finishes one sooner.
SETTLE_AFTER = timedelta(minutes=5)
# Past any outage the sweep could catch up from, and past the batch's hold.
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
        exempt = await created_exempt(session, record)
        await release_session(session)
        batch = await aretrieve_batch(provider, record.id, **kwargs)
        billing = container.resolve(BillingPort, session)

        async def release_hold(held: Decimal) -> None:
            if organization_id is not None:
                await billing.release_hold(organization_id=organization_id, amount=held)

        if batch.status in _STOPPED:
            try:
                result = await aretrieve_batch_results(provider=provider, batch_id=record.id, **kwargs)
            except BatchNotCompleteError:
                # The provider returns no results for a batch it stopped, so its estimate stands in for them.
                result = None
            if result is None:
                charge = None
                amount = None
                if deployment_paid and organization_id is not None:
                    charge = deferred_charge(
                        billing,
                        organization_id=organization_id,
                        api_key_id=record.api_key_id,
                        creator_user_id=record.user_id,
                        provider=provider,
                        model=record.model,
                    )
                    amount = _finished_share(record, batch.request_counts)
                return await results.end(
                    record.id,
                    release_hold=release_hold,
                    charge=charge,
                    amount=amount,
                    description=f"{record.provider}:{record.model}",
                )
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


def _finished_share(record: BatchRecord, counts: BatchRequestCounts | None) -> Decimal | None:
    """The part of the batch's estimate its finished lines come to; the whole of it when the provider says nothing.

    Which lines finished is unknown without their results, so each is charged
    the batch's average line estimate rather than its own.
    """
    if record.estimate is None:
        return None
    share = Decimal(counts.completed) / Decimal(counts.total) if counts is not None and counts.total else Decimal("1")
    return (record.estimate * share).quantize(Decimal("0.000001"))
