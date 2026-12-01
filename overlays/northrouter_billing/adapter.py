"""Session-scoped implementation of Otari's deployment-paid billing port."""

import json
import logging
import re
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from fnmatch import fnmatchcase
from typing import Any

from sqlalchemy import case, func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import ColumnElement

from gateway.exceptions.organizations_exceptions import OrganizationNotFoundError
from gateway.ports.billing_port import BilledModel, BillingPort, InsufficientFundsError, ToolUse
from gateway.services.tenancy import OrganizationService
from northrouter_billing.models import (
    MODEL_CATEGORIES,
    PAID_IN_TYPES,
    NrCreditLot,
    NrHold,
    NrLedgerEntry,
    NrModelRule,
    NrOrg,
    _money,
)
from northrouter_billing.settings import BillingSettings, current_settings

# Passthrough commits the hold before provider dispatch, so a crash before
# release must not strand funds forever.
HOLD_TTL = timedelta(hours=1)
_SUSPENDED_MESSAGE = "This organization is suspended; sign in at northrouter.ca to review your account details."
_ZERO = Decimal("0.000000")
_SCOPE_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
logger = logging.getLogger(__name__)


def expired_condition(now: datetime) -> ColumnElement[bool]:
    """Predicate matching holds whose expiration time has passed."""
    return NrHold.expires_at <= now


def _utc(value: datetime) -> datetime:
    """Normalize SQLite's naive datetime values to UTC."""
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def unexpired_lot_condition(now: datetime) -> ColumnElement[bool]:
    """Predicate matching lots that have not expired."""
    return (NrCreditLot.expires_at.is_(None)) | (NrCreditLot.expires_at > now)


async def lot_balance(session: AsyncSession, org_id: uuid.UUID, now: datetime, *, scope: str | None = None) -> Decimal:
    """Sum positive remaining credit in unexpired lots, optionally within one scope."""
    query = select(func.coalesce(func.sum(NrCreditLot.remaining), 0)).where(
        NrCreditLot.org_id == org_id,
        NrCreditLot.remaining > 0,
        unexpired_lot_condition(now),
    )
    if scope is not None:
        query = query.where(NrCreditLot.scope == scope)
    return _money(await session.scalar(query) or 0)


async def _model_rule(session: AsyncSession, billed: BilledModel | None) -> NrModelRule | None:
    """Resolve a well-formed exact-provider rule against the raw billed model id."""
    if billed is None:
        return None
    rules = await session.scalars(select(NrModelRule).where(NrModelRule.provider == billed.provider))
    for rule in rules:
        if rule.category not in MODEL_CATEGORIES:
            continue
        if rule.free_tier_scope is not None and not _SCOPE_PATTERN.fullmatch(rule.free_tier_scope):
            continue
        if fnmatchcase(billed.model, rule.model_glob):
            return rule
    return None


def _has_minimum_available(available: Decimal, settings: BillingSettings) -> bool:
    return available > 0 and available >= settings.min_available_usd


async def insert_if_absent(
    session: AsyncSession,
    model: Any,
    values: dict[str, Any],
    conflict_columns: list[str],
    *,
    conflict_where: ColumnElement[bool] | None = None,
) -> bool:
    """Insert a row unless a concurrent writer already claimed the conflict key.

    ``on_conflict_do_nothing`` is dialect-specific, so the SQLite and PostgreSQL
    insert constructs are chosen from the bound dialect; other dialects check
    before inserting. Returns True only when this call inserted the row.
    """
    dialect = session.get_bind().dialect.name
    if dialect == "sqlite":
        sqlite_stmt = (
            sqlite_insert(model)
            .values(**values)
            .on_conflict_do_nothing(index_elements=conflict_columns, index_where=conflict_where)
        )
        result = await session.execute(sqlite_stmt)
        return bool(getattr(result, "rowcount", 0) == 1)
    if dialect == "postgresql":
        pg_stmt = (
            pg_insert(model)
            .values(**values)
            .on_conflict_do_nothing(index_elements=conflict_columns, index_where=conflict_where)
        )
        result = await session.execute(pg_stmt)
        return bool(getattr(result, "rowcount", 0) == 1)
    existing = await session.scalar(
        select(model).where(*(getattr(model, name) == values[name] for name in conflict_columns))
    )
    if existing is not None:
        return False
    session.add(model(**values))
    await session.flush()
    return True


async def lock_org(session: AsyncSession, org_id: uuid.UUID) -> None:
    """Take the organization's row lock (PostgreSQL) or the write lock (SQLite) until the transaction ends."""
    await session.execute(update(NrOrg).where(NrOrg.id == org_id).values(updated_at=datetime.now(UTC)))


async def post_ledger(
    session: AsyncSession,
    *,
    org_id: uuid.UUID,
    entry_type: str,
    amount: Decimal,
    ref: str,
    description: str | None = None,
    actor_user_id: uuid.UUID | None = None,
    api_key_id: str | None = None,
    metadata_json: str | None = None,
    scope: str = "general",
) -> bool:
    """Insert a ledger entry and update ``nr_orgs.balance`` atomically under the org row lock.

    The balance is updated only when the ledger insert actually lands
    (``rowcount == 1``), so idempotent replays never double-apply a credit or
    debit.
    """
    await session.flush()
    await lock_org(session, org_id)
    now = datetime.now(UTC)
    normalized_amount = _money(amount)
    values: dict[str, Any] = {
        "id": uuid.uuid4(),
        "org_id": org_id,
        "type": entry_type,
        "amount": normalized_amount,
        "ref": ref,
        "created_at": now,
        "actor_user_id": actor_user_id,
        "api_key_id": api_key_id,
        "description": description,
        "metadata_json": metadata_json,
        "scope": scope,
    }
    if not await insert_if_absent(session, NrLedgerEntry, values, ["type", "ref"]):
        return False

    if scope != "general":
        delta = _ZERO
    elif entry_type in PAID_IN_TYPES:
        delta = normalized_amount
    elif entry_type == "consume":
        delta = -normalized_amount
    else:
        delta = _ZERO

    if delta != _ZERO:
        await session.execute(
            update(NrOrg).where(NrOrg.id == org_id).values(balance=NrOrg.balance + delta, updated_at=now)
        )
        org_in_session = await session.get(NrOrg, org_id)
        if org_in_session is not None:
            await session.refresh(org_in_session)
    return True


async def held_amount(session: AsyncSession, org_id: uuid.UUID, now: datetime) -> Decimal:
    """What the organization's unexpired open holds claim."""
    held = await session.scalar(
        select(func.coalesce(func.sum(NrHold.amount), 0)).where(
            NrHold.org_id == org_id,
            NrHold.state == "open",
            ~expired_condition(now),
        )
    )
    return _money(held or 0)


class NorthRouterInsufficientFundsError(InsufficientFundsError):
    """Refusal that keeps the judged amount readable, as the overlay's gates promise.

    Upstream's port error dropped its ``available`` attribute as unread by core;
    the overlay's gates and their tests read it, so the adapter raises this
    subclass, which the port explicitly allows an adapter to do.
    """

    def __init__(self, available: Decimal, message: str | None = None, *, action_url: str | None = None) -> None:
        super().__init__(available, message, action_url=action_url)
        self.available = available


class NorthRouterBillingAdapter(BillingPort):
    """Billing adapter whose writes remain part of Otari's request transaction."""

    def __init__(self, session: AsyncSession | None, settings: BillingSettings | None = None) -> None:
        self.session = session
        self._settings = settings

    @property
    def settings(self) -> BillingSettings:
        return self._settings if self._settings is not None else current_settings()

    def _session(self) -> AsyncSession:
        if self.session is None:
            raise RuntimeError("NorthRouterBillingAdapter requires a request database session")
        return self.session

    async def _find(self, organization_id: uuid.UUID) -> NrOrg | None:
        # Re-read the row even when the session holds it, so a gate never decides on a stale balance or status.
        return await self._session().scalar(
            select(NrOrg).where(NrOrg.otari_org_id == organization_id).execution_options(populate_existing=True)
        )

    async def ensure_org(self, organization_id: uuid.UUID) -> NrOrg:
        """The organization's billing row, created on first use for an Otari organization that exists."""
        session = self._session()
        org = await self._find(organization_id)
        if org is not None:
            return org

        if not await OrganizationService(session, membership_listener=None).has_organization(organization_id):
            raise OrganizationNotFoundError(organization_id)

        await insert_if_absent(
            session,
            NrOrg,
            {
                "id": uuid.uuid4(),
                "otari_org_id": organization_id,
                "status": "active",
                "balance": _ZERO,
                "created_at": datetime.now(UTC),
                "updated_at": datetime.now(UTC),
            },
            ["otari_org_id"],
        )
        org = await self._find(organization_id)
        if org is None:
            raise RuntimeError("Organization insert did not produce a billing row")
        return org

    async def apply_due_credit(self, *, organization_id: uuid.UUID) -> None:
        """Grant up to two oldest missing monthly lots for an enrolled organization."""
        amount = self.settings.monthly_free_credit_usd
        if amount <= 0:
            return
        session = self._session()
        org = await self._find(organization_id)
        if org is None or org.program != "free_tier":
            return

        await lock_org(session, org.id)
        await session.refresh(org)
        now = datetime.now(UTC)
        if _money(org.balance) > 0 or await lot_balance(session, org.id, now) > 0:
            return

        month_start = datetime(now.year, now.month, 1, tzinfo=UTC)
        next_month = datetime(now.year + (now.month == 12), 1 if now.month == 12 else now.month + 1, 1, tzinfo=UTC)
        # A backfill may already be expired, so it cannot itself stop same-month retries.
        granted_this_month = await session.scalar(
            select(NrCreditLot.id)
            .where(
                NrCreditLot.org_id == org.id,
                NrCreditLot.scope == org.program,
                NrCreditLot.source_ref.like(f"free:{org.id}:%"),
                NrCreditLot.created_at >= month_start,
                NrCreditLot.created_at < next_month,
            )
            .limit(1)
        )
        if granted_this_month is not None:
            return

        enrolled = _utc(org.program_enrolled_at or org.created_at)
        period = (enrolled.year, enrolled.month)
        current = (now.year, now.month)
        existing_refs = set(
            await session.scalars(
                select(NrCreditLot.source_ref).where(
                    NrCreditLot.org_id == org.id,
                    NrCreditLot.source_ref.like(f"free:{org.id}:%"),
                )
            )
        )
        due: list[tuple[int, int]] = []
        while period <= current and len(due) < 2:
            year, month = period
            source_ref = f"free:{org.id}:{year:04d}-{month:02d}"
            if source_ref not in existing_refs:
                due.append(period)
            period = (year + (month == 12), 1 if month == 12 else month + 1)

        for year, month in due:
            following = (year + (month == 12), 1 if month == 12 else month + 1)
            expires_at = datetime(following[0], following[1], 1, tzinfo=UTC)
            source_ref = f"free:{org.id}:{year:04d}-{month:02d}"
            lot_id = uuid.uuid4()
            inserted = await insert_if_absent(
                session,
                NrCreditLot,
                {
                    "id": lot_id,
                    "org_id": org.id,
                    "scope": org.program,
                    "amount": amount,
                    "remaining": amount,
                    "expires_at": expires_at,
                    "source_ref": source_ref,
                    "created_at": now,
                },
                ["org_id", "source_ref"],
                conflict_where=NrCreditLot.source_ref.is_not(None),
            )
            if inserted:
                await post_ledger(
                    session,
                    org_id=org.id,
                    entry_type="grant",
                    amount=amount,
                    ref=f"freegrant:{org.id}:{year:04d}-{month:02d}",
                    description="Monthly free-tier credit",
                    scope=org.program,
                )

    async def require_funds_on_deposit(
        self,
        *,
        organization_id: uuid.UUID,
        billed: BilledModel | None,
        tools: frozenset[str],
        actor_user_id: uuid.UUID | None,
    ) -> None:
        del tools, actor_user_id
        org = await self._find(organization_id)
        if org is None:
            raise NorthRouterInsufficientFundsError(_ZERO)
        available = _money(org.balance)
        if org.status != "active":
            raise NorthRouterInsufficientFundsError(available, _SUSPENDED_MESSAGE)
        rule = await _model_rule(self._session(), billed)
        if rule is not None and rule.free_tier_scope is not None:
            scoped = await lot_balance(self._session(), org.id, datetime.now(UTC), scope=rule.free_tier_scope)
            if scoped > 0 or _has_minimum_available(available, self.settings):
                return
            raise NorthRouterInsufficientFundsError(_money(available + scoped))
        if not _has_minimum_available(available, self.settings):
            raise NorthRouterInsufficientFundsError(available)

    async def has_funds_on_deposit(
        self,
        *,
        organization_id: uuid.UUID,
        billed: BilledModel | None,
        tools: frozenset[str],
        actor_user_id: uuid.UUID | None,
    ) -> bool:
        del tools, actor_user_id
        org = await self._find(organization_id)
        if org is None or org.status != "active":
            return False
        available = _money(org.balance)
        rule = await _model_rule(self._session(), billed)
        if rule is not None and rule.free_tier_scope is not None:
            scoped = await lot_balance(self._session(), org.id, datetime.now(UTC), scope=rule.free_tier_scope)
            return scoped > 0 or _has_minimum_available(available, self.settings)
        return _has_minimum_available(available, self.settings)

    async def concurrency_limit(
        self, *, organization_id: uuid.UUID, billed: BilledModel, actor_user_id: uuid.UUID | None
    ) -> int | None:
        del organization_id, billed, actor_user_id
        return self.settings.concurrency_limit

    async def require_unheld_funds(self, *, organization_id: uuid.UUID) -> None:
        session = self._session()
        org = await self._find(organization_id)
        if org is None:
            raise NorthRouterInsufficientFundsError(_ZERO)
        now = datetime.now(UTC)
        available = _money(
            org.balance + await lot_balance(session, org.id, now) - await held_amount(session, org.id, now)
        )
        if org.status != "active":
            raise NorthRouterInsufficientFundsError(available, _SUSPENDED_MESSAGE)
        if not _has_minimum_available(available, self.settings):
            raise NorthRouterInsufficientFundsError(available)

    async def hold(self, *, organization_id: uuid.UUID, amount: Decimal) -> None:
        amount = _money(amount)
        if amount <= 0:
            return
        session = self._session()
        org = await self._find(organization_id)
        if org is None:
            raise NorthRouterInsufficientFundsError(_ZERO)
        # Lock before reading the balance, so overlapping holds decide one at a time.
        await lock_org(session, org.id)
        await session.refresh(org)
        now = datetime.now(UTC)
        available = _money(
            org.balance + await lot_balance(session, org.id, now) - await held_amount(session, org.id, now)
        )
        if org.status != "active":
            raise NorthRouterInsufficientFundsError(available, _SUSPENDED_MESSAGE)
        if available < amount:
            raise NorthRouterInsufficientFundsError(available)
        hold = NrHold(org_id=org.id, amount=amount, state="open", created_at=now, expires_at=now + HOLD_TTL)
        session.add(hold)
        await session.flush()
        hold.ref = f"hold:{hold.id}"
        await post_ledger(session, org_id=org.id, entry_type="hold", amount=amount, ref=hold.ref)

    async def release_hold(self, *, organization_id: uuid.UUID, amount: Decimal) -> None:
        """Release one open hold of ``amount``, preferring one that has not expired.

        The port names a hold by its amount alone. If the sweep already released
        this caller's expired hold, the release lands on another open hold of the
        same amount, which ends that hold early; totals stay right, and the TTL is
        far longer than any call that takes a hold.
        """
        amount = _money(amount)
        if amount <= 0:
            return
        session = self._session()
        org = await self._find(organization_id)
        if org is None:
            logger.warning("No billing organization found for %s when releasing hold of %s", organization_id, amount)
            return
        now = datetime.now(UTC)
        hold = await session.scalar(
            select(NrHold)
            .where(NrHold.org_id == org.id, NrHold.amount == amount, NrHold.state == "open")
            .order_by(case((expired_condition(now), 1), else_=0), NrHold.created_at, NrHold.id)
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        if hold is None:
            logger.warning("No open hold matches amount %s for organization %s", amount, organization_id)
            return
        hold.state = "released"
        hold.released_at = now
        await post_ledger(session, org_id=org.id, entry_type="release", amount=amount, ref=f"release:{hold.id}")
        await session.flush()

    async def charge(
        self,
        *,
        organization_id: uuid.UUID,
        amount: Decimal,
        billed: BilledModel | None,
        tools: Mapping[str, ToolUse],
        description: str | None = None,
        actor_user_id: uuid.UUID | None = None,
        api_key_id: str | None = None,
    ) -> None:
        amount = _money(amount)
        if amount < 0:
            raise ValueError("A charge amount cannot be negative")
        org = await self.ensure_org(organization_id)
        session = self._session()
        await lock_org(session, org.id)
        await session.refresh(org)
        now = datetime.now(UTC)
        rule = await _model_rule(session, billed)
        scope = rule.free_tier_scope if rule is not None else None
        category = rule.category if rule is not None else "other"
        audit = {
            "billed": (
                {"provider": billed.provider, "model": billed.model, "open_weights": billed.open_weights}
                if billed is not None
                else None
            ),
            "tools": {
                name: {"calls": usage.calls, "amount": str(_money(usage.amount))} for name, usage in tools.items()
            },
        }
        charge_id = uuid.uuid4()
        left = amount
        if scope is not None and amount > 0:
            lots = list(
                await session.scalars(
                    select(NrCreditLot)
                    .where(
                        NrCreditLot.org_id == org.id,
                        NrCreditLot.scope == scope,
                        NrCreditLot.remaining > 0,
                        unexpired_lot_condition(now),
                    )
                    .order_by(
                        case((NrCreditLot.expires_at.is_(None), 1), else_=0),
                        NrCreditLot.expires_at,
                        NrCreditLot.created_at,
                        NrCreditLot.id,
                    )
                    .with_for_update()
                )
            )
            for lot in lots:
                if left <= 0:
                    break
                draw = _money(min(_money(lot.remaining), left))
                if draw <= 0:
                    continue
                lot.remaining = _money(lot.remaining - draw)
                left = _money(left - draw)
                lot_audit = {**audit, "lot_id": str(lot.id)}
                await post_ledger(
                    session,
                    org_id=org.id,
                    entry_type="consume",
                    amount=draw,
                    ref=f"charge:{charge_id}:lot:{lot.id}",
                    description=description,
                    actor_user_id=actor_user_id,
                    api_key_id=api_key_id,
                    metadata_json=json.dumps(lot_audit, sort_keys=True, separators=(",", ":")),
                    scope=scope,
                )

        if left > 0 or amount == 0:
            await post_ledger(
                session,
                org_id=org.id,
                entry_type="consume",
                amount=left,
                ref=f"charge:{charge_id}",
                description=description,
                actor_user_id=actor_user_id,
                api_key_id=api_key_id,
                metadata_json=json.dumps(audit, sort_keys=True, separators=(",", ":")),
            )

        if billed is not None and scope is None and org.ever_paid_model_at is None:
            org.ever_paid_model_at = now
        try:
            categories = json.loads(org.categories_used)
        except (TypeError, json.JSONDecodeError):
            categories = []
        if not isinstance(categories, list) or not all(isinstance(item, str) for item in categories):
            categories = []
        if billed is not None and category not in categories:
            categories.append(category)
            org.categories_used = json.dumps(categories, separators=(",", ":"))
        await session.flush()
