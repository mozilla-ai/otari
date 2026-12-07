"""Settle the batches nobody comes back for.

A batch is charged when someone reads its results, but the provider bills its
lines whether or not anyone does. This sweep asks the provider about every
recent batch that is neither accounted nor ended: a completed one is accounted
as a results read would, a failed one ends with its hold, and one the provider
stopped part way (cancelled or expired) is charged the share of its hold its
finished lines come to, since no results report them.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING

from any_llm.api import aretrieve_batch, aretrieve_batch_results

from gateway.api.deps import build_batch_results_service
from gateway.api.routes._passthrough import resolve_provider_by_name
from gateway.api.routes.batches import account_batch_results, created_exempt
from gateway.core.database import DATABASE_ERRORS, describe_database_error, release_session
from gateway.core.unit_of_work import create_unit_of_work_with_session
from gateway.log_config import logger
from gateway.ports.billing_port import BillingPort
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.ports.usage_signal_port import UsageSignalPort
from gateway.services.batch_service import unsettled_batches
from gateway.services.inference import deferred_charge
from gateway.services.log_writer import create_log_writer
from gateway.services.workspace_scope import organization_for_workspace_id

if TYPE_CHECKING:
    from gateway.container import Container
    from gateway.core.config import GatewayConfig
    from gateway.models.inference import BatchRecord

# A batch younger than this is left to its creator, who rarely finishes one sooner.
SETTLE_AFTER = timedelta(minutes=5)
# How far back the sweep looks: past the 24 hour completion window. The hold lasts past this.
SETTLE_WITHIN = timedelta(hours=48)
SWEEP_BATCH = 20
_STOPPED = frozenset({"cancelled", "expired"})


async def sweep_unsettled_batches(
    config: GatewayConfig, container: Container, *, now: datetime, limit: int = SWEEP_BATCH
) -> int:
    """Ask the provider about up to ``limit`` unsettled batches and settle each that is finished.

    Returns how many it looked at that are now accounted or ended. Each is
    settled on its own transaction, so one that fails is retried next time.
    """
    async with create_unit_of_work_with_session() as (session, _uow):
        records = await unsettled_batches(
            session, created_before=now - SETTLE_AFTER, created_after=now - SETTLE_WITHIN, limit=limit
        )
    finished = 0
    for record in records:
        try:
            finished += await _settle_one(config, container, record)
        except asyncio.CancelledError:
            raise
        except DATABASE_ERRORS as exc:
            logger.warning("Could not settle batch %s: %s", record.id, describe_database_error(exc))
        except Exception as exc:
            logger.warning("Could not settle batch %s on %s (%s)", record.id, record.provider, type(exc).__name__)
    return finished


async def _settle_one(config: GatewayConfig, container: Container, record: BatchRecord) -> bool:
    """Ask about one batch and settle it as a results read would; True once it is accounted or ended."""
    async with create_unit_of_work_with_session() as (session, uow):
        results = build_batch_results_service(uow, session)
        if record.workspace_id is None:
            # Its workspace was deleted: nothing names an organization to charge.
            return await results.end(record.id, release_hold=None)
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

        if batch.status == "completed":
            result = await aretrieve_batch_results(provider=provider, batch_id=record.id, **kwargs)
            await account_batch_results(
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
            return True
        if batch.status == "failed":
            return await results.end(record.id, release_hold=release_hold)
        if batch.status in _STOPPED:
            counts = batch.request_counts
            share = Decimal(counts.completed) / Decimal(counts.total) if counts is not None and counts.total else None
            charge = None
            if deployment_paid and organization_id is not None:
                charge = deferred_charge(
                    billing,
                    organization_id=organization_id,
                    api_key_id=record.api_key_id,
                    creator_user_id=record.user_id,
                    provider=provider,
                    model=record.model,
                )
            if share is None:
                # The provider says nothing of how far it got, so the whole estimate is charged.
                share = Decimal("1")
            return await results.end(
                record.id,
                release_hold=release_hold,
                charge=charge,
                share=share,
                description=f"{record.provider}:{record.model}",
                model=record.model,
            )
        return False
