"""Batch job persistence: ownership records, the rule over them, and idempotent accounting.

The gateway stores one row per created batch (:class:`BatchRecord`). That record
is the durable anchor strict ownership is enforced from (:func:`record_visible_to`)
and a completed batch's usage is billed and logged exactly once. Batches created
before this table existed carry no record, so the provider-side metadata marker
stamped at creation is the fallback anchor (:func:`owns_batch`).
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

from sqlalchemy import select

from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.log_config import logger
from gateway.models.api_keys import APIKey
from gateway.models.inference import BatchRecord

if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Mapping
    from decimal import Decimal
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession

# Metadata key stamped on provider batches at creation time so ownership can be
# checked on retrieve/cancel/results of a batch with no stored record.
OWNER_METADATA_KEY = "otari_user_id"


async def record_batch(
    db: AsyncSession,
    *,
    batch_id: str,
    provider: str,
    user_id: str,
    api_key_id: str | None,
    model: str,
    workspace_id: uuid.UUID | None = None,
    data_location: str | None = None,
    held: Decimal | None = None,
    hold_id: str | None = None,
    estimate: Decimal | None = None,
    deployment_paid: bool,
) -> bool:
    """Persist an ownership record for a newly created batch, returning whether it landed.

    ``data_location`` is where the hosted credential that took the batch
    declared it keeps data, kept for the usage rows its results write.
    ``held`` is the hold its creation claimed on its organization's funds
    under ``hold_id``, ``estimate`` what a deployment-paid batch's lines were estimated to cost,
    and ``deployment_paid`` whether the deployment paid for its credential,
    which its settlement charges by.

    Best-effort: the provider has already accepted the batch, so a failure to
    persist the record must not fail the request. A write that fails is tried
    once more, unless the first write's commit landed before it raised.
    Ownership then degrades to the metadata-anchored fallback (the
    ``otari_user_id`` marker) for that batch.

    ``workspace_id`` anchors which workspace's organization-scoped provider key
    (otari#643) later lifecycle calls (retrieve/cancel/results) should resolve
    credentials from, rather than the retriever's own current workspace.
    """
    for attempt in (1, 2):
        if attempt == 2:
            with contextlib.suppress(*DATABASE_ERRORS):
                if await get_batch_record(db, batch_id) is not None:
                    return True
        db.add(
            BatchRecord(
                id=batch_id,
                provider=provider,
                user_id=user_id,
                api_key_id=api_key_id,
                model=model,
                workspace_id=workspace_id,
                data_location=data_location,
                held=held if held else None,
                hold_id=hold_id if held else None,
                estimate=estimate,
                deployment_paid=deployment_paid,
            )
        )
        try:
            await db.commit()
        except DATABASE_ERRORS as exc:
            with contextlib.suppress(*DATABASE_ERRORS):
                await db.rollback()
            logger.warning("Failed to persist batch record for '%s': %s", batch_id, describe_database_error(exc))
        else:
            return True
    return False


async def get_batch_record(db: AsyncSession, batch_id: str) -> BatchRecord | None:
    """Return the stored record for ``batch_id`` (or None for legacy batches)."""
    return (await db.execute(select(BatchRecord).where(BatchRecord.id == batch_id))).scalar_one_or_none()


async def get_batch_records(db: AsyncSession, batch_ids: Iterable[str]) -> dict[str, BatchRecord]:
    """Return stored records for ``batch_ids`` keyed by id, for list filtering."""
    ids = list(batch_ids)
    if not ids:
        return {}
    rows = (await db.execute(select(BatchRecord).where(BatchRecord.id.in_(ids)))).scalars().all()
    return {row.id: row for row in rows}


def owns_batch(metadata: Mapping[str, Any] | None, user_id: str | None) -> bool:
    """Whether a non-master key acting as ``user_id`` owns the batch described by ``metadata``.

    Ownership is anchored on the :data:`OWNER_METADATA_KEY` entry stamped at
    creation time. A batch without it (created before stamping existed, created
    outside Otari, or served by a provider that does not round-trip metadata)
    names no owner, so it admits no non-master key.
    """
    owner = (metadata or {}).get(OWNER_METADATA_KEY)
    requester = str(user_id) if user_id else None
    return owner is not None and owner == requester


def record_visible_to(record: BatchRecord, api_key: APIKey | None) -> bool:
    """Whether a non-master key owns ``record``: same user and same, recorded, workspace.

    A NULL ``workspace_id`` names no workspace to match, so it admits no key.
    It is the one rule lifecycle authorization and list filtering both apply.
    """
    if api_key is None or not api_key.user_id:
        return False
    return (
        record.user_id == str(api_key.user_id)
        and record.workspace_id is not None
        and record.workspace_id == api_key.workspace_id
    )
