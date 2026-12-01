"""Scoped credit lots, eligibility, monthly grants, and evidence behavior."""

import hashlib
import json
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from conftest import SERVICE_TOKEN, seed_tenancy_org
from gateway.api.deps import get_config, get_db
from gateway.container import build_container
from gateway.core.config import GatewayConfig
from gateway.exceptions import TenancyError
from gateway.models.tenancy import Organization
from gateway.ports.billing_port import NO_TOOLS, BilledModel, InsufficientFundsError
from northrouter_billing import routes as billing_routes
from northrouter_billing.adapter import NorthRouterBillingAdapter, post_ledger
from northrouter_billing.models import (
    NrCreditLot,
    NrGrantEvent,
    NrLedgerEntry,
    NrModelRule,
    NrOrg,
    _money,
)
from northrouter_billing.routes import (
    BillingReader,
    ExpireLotRequest,
    GrantRequest,
    ProgramRequest,
    _aware,
    billing_router,
    expire_lot,
    get_account,
    get_my_account,
    grant_funds,
    set_organization_program,
)
from northrouter_billing.settings import BillingSettings, load_settings

MASTER_KEY = "master-secret-token"
SERVICE = {"Authorization": f"Bearer {SERVICE_TOKEN}"}
MASTER = {"Authorization": f"Bearer {MASTER_KEY}"}


async def _org(db: AsyncSession) -> tuple[uuid.UUID, NrOrg]:
    """Create one core organization and its billing row."""
    org_id = uuid.uuid4()
    db.add(Organization(id=org_id, name="Free tier", slug=f"free-{org_id.hex[:10]}"))
    await db.flush()
    row = await NorthRouterBillingAdapter(db).ensure_org(org_id)
    return org_id, row


async def _lot(
    db: AsyncSession,
    org: NrOrg,
    amount: str,
    *,
    scope: str = "free_tier",
    expires_at: datetime | None = None,
    source_ref: str | None = None,
) -> NrCreditLot:
    """Add a scoped lot for a focused adapter test."""
    lot = NrCreditLot(
        org_id=org.id,
        scope=scope,
        amount=_money(Decimal(amount)),
        remaining=_money(Decimal(amount)),
        expires_at=expires_at,
        source_ref=source_ref or f"test:{uuid.uuid4()}",
        created_at=datetime.now(UTC),
    )
    db.add(lot)
    await db.flush()
    return lot


async def _rule(
    db: AsyncSession,
    *,
    provider: str = "google",
    model_glob: str = "google/gemma-*",
    category: str = "text",
    scope: str | None = "free_tier",
) -> NrModelRule:
    """Add a model registry row."""
    rule = NrModelRule(
        provider=provider,
        model_glob=model_glob,
        category=category,
        free_tier_scope=scope,
    )
    db.add(rule)
    await db.flush()
    return rule


def _settings(**values: str) -> BillingSettings:
    """Build settings with the overlay's required service token."""
    return load_settings({"NORTHROUTER_BILLING_SERVICE_TOKEN": SERVICE_TOKEN, **values})


def _client(db: AsyncSession) -> httpx.AsyncClient:
    """Build the billing routes with a test session and master key."""
    app = FastAPI()
    app.state.container = build_container("northrouter_billing.overlay:register")
    app.include_router(billing_router, prefix="/api/v1")

    @app.exception_handler(TenancyError)
    async def _handle_tenancy_error(_request: Any, exc: TenancyError) -> Any:
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    async def _override_db() -> Any:
        yield db

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_config] = lambda: GatewayConfig(master_key=MASTER_KEY)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.mark.asyncio
async def test_scoped_grant_creates_lot_and_does_not_change_general_balance(db: AsyncSession) -> None:
    org_id, org = await _org(db)
    response = await grant_funds(
        org_id,
        GrantRequest(
            amount="5",
            idempotency_key="scoped-one",
            reason="Milestone",
            scope="free_tier",
        ),
        db,
        "service",
        _settings(),
    )
    lot = await db.scalar(select(NrCreditLot).where(NrCreditLot.org_id == org.id))
    entry = await db.scalar(select(NrLedgerEntry).where(NrLedgerEntry.id == uuid.UUID(response["ledger_entry_id"])))
    assert lot is not None and lot.amount == lot.remaining == Decimal("5.000000")
    assert lot.scope == "free_tier" and lot.source_ref == "scoped-one"
    assert entry is not None and entry.scope == "free_tier" and entry.type == "grant"
    assert response["scope"] == "free_tier" and response["lot_id"] == str(lot.id)
    assert (await db.get(NrOrg, org.id)).balance == Decimal("0.000000")


@pytest.mark.asyncio
async def test_scoped_grant_replay_returns_same_lot_and_conflicting_reuse_is_rejected(db: AsyncSession) -> None:
    org_id, org = await _org(db)
    body = GrantRequest(amount="5", idempotency_key="replay", reason="Milestone", scope="free_tier")
    first = await grant_funds(org_id, body, db, "service", _settings())
    replay = await grant_funds(org_id, body, db, "service", _settings())
    assert replay["replayed"] is True
    assert replay["lot_id"] == first["lot_id"] and replay["expires_at"] == first["expires_at"]
    assert await db.scalar(select(func.count()).select_from(NrCreditLot).where(NrCreditLot.org_id == org.id)) == 1
    assert await db.scalar(select(func.count()).select_from(NrLedgerEntry)) == 1
    lot = await db.scalar(select(NrCreditLot).where(NrCreditLot.org_id == org.id))
    assert lot is not None
    await db.delete(lot)
    await db.flush()
    with pytest.raises(HTTPException) as missing_lot:
        await grant_funds(org_id, body, db, "service", _settings())
    assert missing_lot.value.status_code == 409

    for changed in (
        GrantRequest(amount="5", idempotency_key="replay", reason="Milestone", scope="other"),
        GrantRequest(
            amount="5",
            idempotency_key="replay",
            reason="Milestone",
            scope="free_tier",
            expires_at=datetime.now(UTC) + timedelta(days=2),
        ),
    ):
        with pytest.raises(HTTPException) as raised:
            await grant_funds(org_id, changed, db, "service", _settings())
        assert getattr(raised.value, "status_code", None) == 409


@pytest.mark.asyncio
async def test_general_grant_replay_accepts_pre_free_tier_fingerprint(db: AsyncSession) -> None:
    org_id, org = await _org(db)
    body = GrantRequest(amount="5", idempotency_key="legacy-grant", reason="Legacy")
    legacy_payload = json.dumps(
        {
            "amount": "5.000000",
            "organization_id": str(org_id),
            "reason": "Legacy",
            "source_ref": None,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    db.add(
        NrGrantEvent(
            idempotency_key=body.idempotency_key,
            payload_fingerprint=hashlib.sha256(legacy_payload.encode()).hexdigest(),
            source_ref=None,
            org_id=org.id,
            amount=Decimal("5"),
            reason="Legacy",
            principal="service",
            ledger_entry_id=None,
            balance_after=Decimal("5"),
            created_at=datetime.now(UTC),
        )
    )
    await db.flush()

    replay = await grant_funds(org_id, body, db, "service", _settings())

    assert replay["replayed"] is True
    assert _money(replay["balance_after"]) == Decimal("5.000000")


@pytest.mark.asyncio
async def test_scoped_grant_validation_and_default_expiry(db: AsyncSession) -> None:
    org_id, _org_row = await _org(db)
    with pytest.raises(HTTPException) as raised:
        await grant_funds(
            org_id,
            GrantRequest(
                amount="1",
                idempotency_key="general-expiry",
                reason="No",
                expires_at=datetime.now(UTC) + timedelta(days=1),
            ),
            db,
            "service",
            _settings(),
        )
    assert getattr(raised.value, "status_code", None) == 422
    with pytest.raises(HTTPException) as raised:
        await grant_funds(
            org_id,
            GrantRequest(amount="-1", idempotency_key="negative", reason="No", scope="free_tier"),
            db,
            "service",
            _settings(),
        )
    assert getattr(raised.value, "status_code", None) == 422

    before = datetime.now(UTC)
    result = await grant_funds(
        org_id,
        GrantRequest(amount="1", idempotency_key="default-expiry", reason="Yes", scope="free_tier"),
        db,
        "service",
        _settings(),
    )
    expiry = datetime.fromisoformat(result["expires_at"])
    assert before + timedelta(days=364) < expiry < datetime.now(UTC) + timedelta(days=366)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lifetime",
    [timedelta(days=-1), timedelta(minutes=59), timedelta(days=367)],
    ids=["past", "under-an-hour", "over-a-year"],
)
async def test_scoped_grant_refuses_expiry_outside_an_hour_to_a_year(db: AsyncSession, lifetime: timedelta) -> None:
    org_id, org = await _org(db)
    with pytest.raises(HTTPException) as raised:
        await grant_funds(
            org_id,
            GrantRequest(
                amount="1",
                idempotency_key="out-of-range",
                reason="No",
                scope="free_tier",
                expires_at=datetime.now(UTC) + lifetime,
            ),
            db,
            "service",
            _settings(),
        )
    assert raised.value.status_code == 422
    assert await db.scalar(select(func.count()).select_from(NrCreditLot).where(NrCreditLot.org_id == org.id)) == 0
    assert await db.scalar(select(func.count()).select_from(NrLedgerEntry).where(NrLedgerEntry.org_id == org.id)) == 0
    assert await db.get(NrGrantEvent, "out-of-range") is None


@pytest.mark.asyncio
async def test_scoped_grant_accepts_expiry_within_bounds_and_replays_after_it_passes(
    db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    org_id, _org_row = await _org(db)
    body = GrantRequest(
        amount="1",
        idempotency_key="short-lived",
        reason="Promo",
        scope="free_tier",
        expires_at=datetime.now(UTC) + timedelta(hours=2),
    )
    first = await grant_funds(org_id, body, db, "service", _settings())
    assert first["granted"] is True

    later = datetime.now(UTC) + timedelta(hours=3)

    class _Later(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> "_Later":
            return cls.fromtimestamp(later.timestamp(), tz)

    # Three hours on, the expiry has passed; the retry replays rather than failing validation.
    with monkeypatch.context() as patched:
        patched.setattr(billing_routes, "datetime", _Later)
        replay = await grant_funds(org_id, body, db, "service", _settings())
    assert replay["replayed"] is True and replay["lot_id"] == first["lot_id"]

    year_out = await grant_funds(
        org_id,
        GrantRequest(
            amount="1",
            idempotency_key="year-out",
            reason="Promo",
            scope="free_tier",
            expires_at=datetime.now(UTC) + timedelta(days=365),
        ),
        db,
        "service",
        _settings(),
    )
    assert year_out["granted"] is True


@pytest.mark.asyncio
async def test_scoped_grant_still_obeys_configured_cap(db: AsyncSession) -> None:
    org_id, _org_row = await _org(db)
    with pytest.raises(HTTPException) as raised:
        await grant_funds(
            org_id,
            GrantRequest(amount="2", idempotency_key="capped", reason="Too much", scope="free_tier"),
            db,
            "service",
            _settings(NORTHROUTER_MAX_GRANT_USD="1"),
        )
    assert getattr(raised.value, "status_code", None) == 422


@pytest.mark.asyncio
async def test_registry_routes_auth_upsert_delete_and_missing_row(db: AsyncSession) -> None:
    org_id, _owner, _workspace, api_key = await seed_tenancy_org(db)
    api_key.key_hash = "not-a-valid-key-hash"
    await db.commit()
    async with _client(db) as client:
        path = "/api/v1/nr/billing/free-tier/models"
        payload = {
            "provider": "google",
            "model_glob": "google/gemma-*",
            "category": "text",
            "free_tier_scope": "free_tier",
        }
        assert (await client.put(path, json=payload)).status_code == 401
        assert (await client.put(path, json=payload, headers={"Authorization": "Bearer org-key"})).status_code == 401
        assert (await client.put(path, json=payload, headers=MASTER)).status_code == 200
        payload["category"] = "vision"
        updated = await client.put(path, json=payload, headers=SERVICE)
        assert updated.status_code == 200 and updated.json()["category"] == "vision"
        assert await db.scalar(select(func.count()).select_from(NrModelRule)) == 1
        assert (
            await client.delete(
                path,
                params={"provider": "google", "model_glob": "google/gemma-*"},
                headers=SERVICE,
            )
        ).status_code == 200
        missing = await client.delete(
            path,
            params={"provider": "google", "model_glob": "google/gemma-*"},
            headers=SERVICE,
        )
        assert missing.status_code == 404


@pytest.mark.asyncio
async def test_free_model_glob_matches_provider_raw_model_id(db: AsyncSession) -> None:
    org_id, org = await _org(db)
    await _lot(db, org, "0.25")
    await _rule(db)
    adapter = NorthRouterBillingAdapter(db)
    await adapter.require_funds_on_deposit(
        organization_id=org_id,
        billed=BilledModel(provider="google", model="google/gemma-4-12b", open_weights=True),
        tools=frozenset(),
        actor_user_id=None,
    )
    with pytest.raises(InsufficientFundsError):
        await adapter.require_funds_on_deposit(
            organization_id=org_id,
            billed=BilledModel(provider="other", model="google/gemma-4-12b", open_weights=True),
            tools=frozenset(),
            actor_user_id=None,
        )


@pytest.mark.asyncio
async def test_conflicting_overlapping_model_rules_fail_closed(db: AsyncSession) -> None:
    org_id, org = await _org(db)
    await _lot(db, org, "5")
    await _rule(db, model_glob="google/*", scope=None)
    await _rule(db, model_glob="google/gemma-*", category="text", scope="free_tier")

    with pytest.raises(InsufficientFundsError):
        await NorthRouterBillingAdapter(db).require_funds_on_deposit(
            organization_id=org_id,
            billed=BilledModel(provider="google", model="google/gemma-4-12b", open_weights=True),
            tools=frozenset(),
            actor_user_id=None,
        )


@pytest.mark.asyncio
async def test_free_tier_gate_matrix(db: AsyncSession) -> None:
    free = BilledModel(provider="google", model="google/gemma-4-12b", open_weights=True)
    paid = BilledModel(provider="openai", model="gpt-4o", open_weights=False)
    adapter = NorthRouterBillingAdapter(db)

    free_only_id, free_only = await _org(db)
    await _rule(db)
    await _lot(db, free_only, "0.25")
    await adapter.require_funds_on_deposit(
        organization_id=free_only_id, billed=free, tools=frozenset(), actor_user_id=None
    )
    with pytest.raises(InsufficientFundsError):
        await adapter.require_funds_on_deposit(
            organization_id=free_only_id, billed=paid, tools=frozenset(), actor_user_id=None
        )

    funded_id, funded = await _org(db)
    await post_ledger(db, org_id=funded.id, entry_type="grant", amount=Decimal("5"), ref="funded-general")
    await adapter.require_funds_on_deposit(
        organization_id=funded_id, billed=paid, tools=frozenset(), actor_user_id=None
    )

    suspended_id, suspended = await _org(db)
    suspended.status = "suspended"
    await _lot(db, suspended, "5")
    with pytest.raises(InsufficientFundsError):
        await adapter.require_funds_on_deposit(
            organization_id=suspended_id, billed=free, tools=frozenset(), actor_user_id=None
        )

    exhausted_id, exhausted = await _org(db)
    await _lot(db, exhausted, "0.25")
    await post_ledger(db, org_id=exhausted.id, entry_type="grant", amount=Decimal("5"), ref="exhausted-general")
    exhausted_lot = await db.scalar(select(NrCreditLot).where(NrCreditLot.org_id == exhausted.id))
    assert exhausted_lot is not None
    exhausted_lot.remaining = Decimal("0")
    assert await adapter.has_funds_on_deposit(
        organization_id=exhausted_id, billed=free, tools=frozenset(), actor_user_id=None
    )
    await adapter.require_funds_on_deposit(
        organization_id=exhausted_id, billed=free, tools=frozenset(), actor_user_id=None
    )

    expired_id, expired = await _org(db)
    await _lot(db, expired, "5", expires_at=datetime.now(UTC) - timedelta(seconds=1))
    assert not await adapter.has_funds_on_deposit(
        organization_id=expired_id, billed=free, tools=frozenset(), actor_user_id=None
    )


@pytest.mark.asyncio
async def test_charge_drains_earliest_expiry_then_general_and_never_overspends_lots(db: AsyncSession) -> None:
    org_id, org = await _org(db)
    now = datetime.now(UTC)
    later = await _lot(db, org, "4", expires_at=now + timedelta(days=10), source_ref="later")
    sooner = await _lot(db, org, "2", expires_at=now + timedelta(days=1), source_ref="sooner")
    expired = await _lot(db, org, "10", expires_at=now - timedelta(seconds=1), source_ref="expired")
    await _rule(db)
    await post_ledger(db, org_id=org.id, entry_type="grant", amount=Decimal("10"), ref="general-charge")
    await NorthRouterBillingAdapter(db).charge(
        organization_id=org_id,
        amount=Decimal("7"),
        billed=BilledModel(provider="google", model="google/gemma-4-12b", open_weights=True),
        tools=NO_TOOLS,
    )
    await db.refresh(sooner)
    await db.refresh(later)
    await db.refresh(expired)
    entries = list(await db.scalars(select(NrLedgerEntry).where(NrLedgerEntry.type == "consume")))
    scoped = [entry for entry in entries if entry.scope == "free_tier"]
    general = [entry for entry in entries if entry.scope == "general"]
    assert sooner.remaining == Decimal("0.000000")
    assert later.remaining == Decimal("0.000000")
    assert expired.remaining == Decimal("10.000000")
    assert sorted(entry.amount for entry in scoped) == [Decimal("2.000000"), Decimal("4.000000")]
    assert all(":lot:" in entry.ref for entry in scoped)
    assert all("lot_id" in json.loads(entry.metadata_json or "{}") for entry in scoped)
    assert len(general) == 1 and general[0].amount == Decimal("1.000000")
    assert (await db.get(NrOrg, org.id)).balance == Decimal("9.000000")


@pytest.mark.asyncio
async def test_free_tier_overshoot_is_absorbed_and_leaves_no_debt(db: AsyncSession) -> None:
    """A free-only org's last request costs more than its lot holds; the rest is absorbed."""
    org_id, org = await _org(db)
    await _rule(db)
    lot = await _lot(db, org, "0.004")
    await NorthRouterBillingAdapter(db).charge(
        organization_id=org_id,
        amount=Decimal("0.01"),
        billed=BilledModel(provider="google", model="google/gemma-4-12b", open_weights=True),
        tools=NO_TOOLS,
    )
    await db.refresh(lot)
    assert lot.remaining == Decimal("0.000000")
    assert (await db.get(NrOrg, org.id)).balance == Decimal("0.000000")
    entries = list(await db.scalars(select(NrLedgerEntry).where(NrLedgerEntry.type == "consume")))
    assert {entry.scope for entry in entries} == {"free_tier"}
    absorbed = [entry for entry in entries if entry.ref.endswith(":absorbed")]
    assert len(absorbed) == 1 and absorbed[0].amount == Decimal("0.006000")
    assert json.loads(absorbed[0].metadata_json or "{}")["absorbed"] is True

    # With no debt, next month's allotment still lands.
    org.program = "free_tier"
    org.program_enrolled_at = datetime.now(UTC)
    await NorthRouterBillingAdapter(db, _settings(NORTHROUTER_MONTHLY_FREE_CREDIT_USD="5")).apply_due_credit(
        organization_id=org_id
    )
    credit = await db.scalar(select(func.sum(NrCreditLot.remaining)).where(NrCreditLot.org_id == org.id))
    assert _money(credit) == Decimal("5.000000")


@pytest.mark.asyncio
async def test_free_tier_overshoot_draws_paid_balance_before_absorbing(db: AsyncSession) -> None:
    org_id, org = await _org(db)
    await _rule(db)
    await _lot(db, org, "1")
    await post_ledger(db, org_id=org.id, entry_type="grant", amount=Decimal("0.5"), ref="small-paid")
    await NorthRouterBillingAdapter(db).charge(
        organization_id=org_id,
        amount=Decimal("2"),
        billed=BilledModel(provider="google", model="google/gemma-4-12b", open_weights=True),
        tools=NO_TOOLS,
    )
    assert (await db.get(NrOrg, org.id)).balance == Decimal("0.000000")
    entries = list(await db.scalars(select(NrLedgerEntry).where(NrLedgerEntry.type == "consume")))
    general = [entry for entry in entries if entry.scope == "general"]
    absorbed = [entry for entry in entries if entry.ref.endswith(":absorbed")]
    assert len(general) == 1 and general[0].amount == Decimal("0.500000")
    assert len(absorbed) == 1 and absorbed[0].amount == Decimal("0.500000")


@pytest.mark.asyncio
async def test_paid_model_overshoot_still_becomes_debt(db: AsyncSession) -> None:
    org_id, org = await _org(db)
    await _rule(db)
    await _lot(db, org, "5")
    await NorthRouterBillingAdapter(db).charge(
        organization_id=org_id,
        amount=Decimal("1"),
        billed=BilledModel(provider="openai", model="gpt-4o", open_weights=False),
        tools=NO_TOOLS,
    )
    assert (await db.get(NrOrg, org.id)).balance == Decimal("-1.000000")
    assert await db.scalar(select(NrLedgerEntry).where(NrLedgerEntry.ref.like("%:absorbed"))) is None


@pytest.mark.asyncio
async def test_free_lots_do_not_count_toward_holds(db: AsyncSession) -> None:
    """A hold's charge (billed=None) can never draw a lot, so lots never fund a hold."""
    org_id, org = await _org(db)
    await _lot(db, org, "1.25")
    with pytest.raises(InsufficientFundsError):
        await NorthRouterBillingAdapter(db).require_unheld_funds(organization_id=org_id)
    with pytest.raises(InsufficientFundsError):
        await NorthRouterBillingAdapter(db).hold(organization_id=org_id, amount=Decimal("1"))


@pytest.mark.asyncio
async def test_apply_due_credit_grants_current_month_only(db: AsyncSession) -> None:
    """Backfilling expired months would mint dead lots and refuse the org's requests."""
    org_id, org = await _org(db)
    current_period = datetime.now(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    enrolled_year, enrolled_month = current_period.year, current_period.month
    for _ in range(3):
        enrolled_month -= 1
        if enrolled_month == 0:
            enrolled_year -= 1
            enrolled_month = 12
    org.program = "free_tier"
    org.program_enrolled_at = current_period.replace(year=enrolled_year, month=enrolled_month)
    adapter = NorthRouterBillingAdapter(db, _settings(NORTHROUTER_MONTHLY_FREE_CREDIT_USD="5"))
    await adapter.apply_due_credit(organization_id=org_id)
    lots = list(await db.scalars(select(NrCreditLot).where(NrCreditLot.org_id == org.id)))
    assert len(lots) == 1
    # Keyed on the Otari organization id, which the web service can build the same ref from.
    assert lots[0].source_ref == f"free:{org_id}:{current_period:%Y-%m}"
    assert lots[0].expires_at is not None
    await adapter.apply_due_credit(organization_id=org_id)
    assert await db.scalar(select(func.count()).select_from(NrCreditLot).where(NrCreditLot.org_id == org.id)) == 1

    # Debt from paid usage blocks the next allotment until it is settled.
    debt_id, debt = await _org(db)
    debt.program = "free_tier"
    debt.program_enrolled_at = current_period
    await post_ledger(db, org_id=debt.id, entry_type="consume", amount=Decimal("1"), ref="overshoot")
    await NorthRouterBillingAdapter(db, _settings(NORTHROUTER_MONTHLY_FREE_CREDIT_USD="5")).apply_due_credit(
        organization_id=debt_id
    )
    assert await db.scalar(select(func.count()).select_from(NrCreditLot).where(NrCreditLot.org_id == debt.id)) == 0

    # Disabled by default.
    disabled_id, disabled = await _org(db)
    disabled.program = "free_tier"
    disabled.program_enrolled_at = current_period
    await NorthRouterBillingAdapter(db, _settings()).apply_due_credit(organization_id=disabled_id)
    assert await db.scalar(select(func.count()).select_from(NrCreditLot).where(NrCreditLot.org_id == disabled.id)) == 0


@pytest.mark.asyncio
async def test_apply_due_credit_noops_when_organization_already_has_general_funds(db: AsyncSession) -> None:
    org_id, org = await _org(db)
    org.program = "free_tier"
    org.program_enrolled_at = datetime.now(UTC) - timedelta(days=60)
    await post_ledger(db, org_id=org.id, entry_type="grant", amount=Decimal("1"), ref="has-funds")
    await NorthRouterBillingAdapter(db, _settings(NORTHROUTER_MONTHLY_FREE_CREDIT_USD="5")).apply_due_credit(
        organization_id=org_id
    )
    assert await db.scalar(select(func.count()).select_from(NrCreditLot).where(NrCreditLot.org_id == org.id)) == 0


@pytest.mark.asyncio
async def test_program_enrollment_route_sets_and_clears_program(db: AsyncSession) -> None:
    org_id, _org_row = await _org(db)
    result = await set_organization_program(org_id, ProgramRequest(program="free_tier"), db, "service", _settings())
    assert result["program"] == "free_tier" and result["enrolled_at"] is not None
    again = await set_organization_program(org_id, ProgramRequest(program="free_tier"), db, "service", _settings())
    assert again["enrolled_at"] == result["enrolled_at"]
    result = await set_organization_program(org_id, ProgramRequest(program=None), db, "service", _settings())
    assert result == {"program": None, "enrolled_at": None}
    with pytest.raises(ValidationError):
        ProgramRequest.model_validate({"program": "free_tier", "enrolled_at": datetime.now(UTC).isoformat()})


@pytest.mark.asyncio
async def test_charge_evidence_categories_deduplicate_and_account_reads_lots(db: AsyncSession) -> None:
    org_id, org = await _org(db)
    await _rule(db, provider="google", model_glob="google/gemma-*", category="text", scope="free_tier")
    await _rule(db, provider="openai", model_glob="gpt-*", category="vision", scope=None)
    await _lot(db, org, "5")
    adapter = NorthRouterBillingAdapter(db)
    await adapter.charge(
        organization_id=org_id,
        amount=Decimal("1"),
        billed=BilledModel(provider="google", model="google/gemma-4-12b", open_weights=True),
        tools=NO_TOOLS,
    )
    await db.refresh(org)
    assert org.ever_paid_model_at is None
    await adapter.charge(
        organization_id=org_id,
        amount=Decimal("1"),
        billed=BilledModel(provider="openai", model="gpt-4o", open_weights=False),
        tools=NO_TOOLS,
    )
    paid_at = org.ever_paid_model_at
    await adapter.charge(
        organization_id=org_id,
        amount=Decimal("1"),
        billed=BilledModel(provider="openai", model="gpt-4o", open_weights=False),
        tools=NO_TOOLS,
    )
    await db.refresh(org)
    assert paid_at is not None and _aware(org.ever_paid_model_at) == paid_at
    assert json.loads(org.categories_used) == ["text", "vision"]

    internal = await get_account(
        BillingReader(org_id, True),
        db,
        _settings(),
    )
    assert internal["ever_used_paid_model"] is True
    assert internal["categories_used"] == ["text", "vision"]
    assert _money(internal["free_credit"]["balance"]) == Decimal("4.000000")


@pytest.mark.asyncio
async def test_me_account_shows_public_free_credit_summary(db: AsyncSession) -> None:
    org_id, owner, _workspace, _key = await seed_tenancy_org(db)
    nr_org = await NorthRouterBillingAdapter(db).ensure_org(org_id)
    soon = datetime.now(UTC) + timedelta(days=2)
    await _lot(db, nr_org, "3", expires_at=soon)
    await _lot(db, nr_org, "1.5", expires_at=soon)
    await _lot(db, nr_org, "4", expires_at=soon + timedelta(days=30))
    # A lot that never expires does not hide the ones that do.
    await _lot(db, nr_org, "10")
    account = await get_my_account(owner, db)
    assert account["free_credit"] == {
        "balance": "18.500000",
        "nearest_expiry": soon.isoformat(),
        "nearest_expiry_amount": "4.500000",
    }

    internal = await get_account(BillingReader(org_id, True), db, _settings())
    assert internal["free_credit"]["nearest_expiry"] == soon.isoformat()
    assert internal["free_credit"]["nearest_expiry_amount"] == "4.500000"


@pytest.mark.asyncio
async def test_free_credit_with_no_expiring_lot_reports_no_nearest_expiry(db: AsyncSession) -> None:
    org_id, org = await _org(db)
    await _lot(db, org, "2")
    internal = await get_account(BillingReader(org_id, True), db, _settings())
    assert internal["free_credit"]["nearest_expiry"] is None
    assert internal["free_credit"]["nearest_expiry_amount"] is None


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("NORTHROUTER_MONTHLY_FREE_CREDIT_USD", "-0.01"),
        ("NORTHROUTER_ONBOARDING_EXPIRY_DAYS", "0"),
        ("NORTHROUTER_ONBOARDING_EXPIRY_DAYS", "-1"),
        ("NORTHROUTER_ONBOARDING_EXPIRY_DAYS", "366"),
    ],
)
def test_free_tier_settings_refuse_invalid_values(name: str, value: str) -> None:
    with pytest.raises(ValueError, match=name):
        _settings(**{name: value})


def test_free_tier_settings_default_to_disabled_monthly_credit_and_one_year_expiry() -> None:
    settings = _settings()
    assert settings.monthly_free_credit_usd == Decimal("0.000000")
    assert settings.onboarding_expiry_days == 365


@pytest.mark.asyncio
async def test_omitted_expiry_replays_as_omitted_and_conflicts_with_explicit(db: AsyncSession) -> None:
    """The fingerprint hashes the expiry as sent, not the defaulted one."""
    org_id, _org_row = await _org(db)
    body = GrantRequest(amount="5", idempotency_key="intent-a", reason="Milestone", scope="free_tier")
    first = await grant_funds(org_id, body, db, "service", _settings())
    assert first["granted"] is True
    replay = await grant_funds(org_id, body, db, "service", _settings())
    assert replay["replayed"] is True and replay["expires_at"] == first["expires_at"]
    explicit = GrantRequest(
        amount="5",
        idempotency_key="intent-a",
        reason="Milestone",
        scope="free_tier",
        expires_at=datetime.fromisoformat(first["expires_at"]),
    )
    with pytest.raises(HTTPException) as raised:
        await grant_funds(org_id, explicit, db, "service", _settings())
    assert raised.value.status_code == 409


@pytest.mark.asyncio
async def test_same_source_ref_under_new_key_replays_without_double_credit(db: AsyncSession) -> None:
    """Two keys, one source_ref: the lot is reused and no second grant lands."""
    org_id, org = await _org(db)
    first = await grant_funds(
        org_id,
        GrantRequest(
            amount="5", idempotency_key="key-a", reason="Milestone", scope="free_tier", source_ref="shared-ref"
        ),
        db,
        "service",
        _settings(),
    )
    second = await grant_funds(
        org_id,
        GrantRequest(
            amount="5", idempotency_key="key-b", reason="Milestone", scope="free_tier", source_ref="shared-ref"
        ),
        db,
        "service",
        _settings(),
    )
    assert second["granted"] is False and second["replayed"] is True
    assert second["lot_id"] == first["lot_id"]
    assert await db.scalar(select(func.count()).select_from(NrCreditLot).where(NrCreditLot.org_id == org.id)) == 1
    grants = list(
        await db.scalars(select(NrLedgerEntry).where(NrLedgerEntry.type == "grant", NrLedgerEntry.org_id == org.id))
    )
    assert len(grants) == 1


@pytest.mark.asyncio
async def test_lazy_allotment_and_scheduled_push_never_double_fund_one_period(db: AsyncSession) -> None:
    """apply_due_credit and a web-service push for the same period share one lot and one entry."""
    org_id, org = await _org(db)
    now = datetime.now(UTC)
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    org.program = "free_tier"
    # Enrolled inside the current month, so exactly one period (this month) is due.
    org.program_enrolled_at = month_start + timedelta(hours=1)
    adapter = NorthRouterBillingAdapter(db, _settings(NORTHROUTER_MONTHLY_FREE_CREDIT_USD="5"))
    await adapter.apply_due_credit(organization_id=org_id)
    period = now.strftime("%Y-%m")
    period_ref = f"free:{org_id}:{period}"
    assert (await db.scalar(select(func.count()).select_from(NrCreditLot))) == 1

    response = await grant_funds(
        org_id,
        GrantRequest(
            amount="5",
            idempotency_key=f"web-push:{period}",
            reason="Monthly allotment",
            scope="free_tier",
            source_ref=period_ref,
        ),
        db,
        "service",
        _settings(NORTHROUTER_MONTHLY_FREE_CREDIT_USD="5"),
    )
    assert response["granted"] is False and response["replayed"] is True
    assert await db.scalar(select(func.count()).select_from(NrCreditLot)) == 1
    scoped_grants = list(
        await db.scalars(
            select(NrLedgerEntry).where(
                NrLedgerEntry.type == "grant", NrLedgerEntry.org_id == org.id, NrLedgerEntry.scope != "general"
            )
        )
    )
    assert len(scoped_grants) == 1


@pytest.mark.asyncio
async def test_expire_lot_claws_back_and_records_writeoff(db: AsyncSession) -> None:
    """Mistaken or abused free credit has a revocation path, and it stays reconcilable."""
    org_id, _org_row = await _org(db)
    await _rule(db)
    response = await grant_funds(
        org_id,
        GrantRequest(amount="5", idempotency_key="claw", reason="Milestone", scope="free_tier"),
        db,
        "service",
        _settings(),
    )
    lot_id = uuid.UUID(response["lot_id"])
    clawback = ExpireLotRequest(reason="Duplicate signup")
    result = await expire_lot(org_id, lot_id, clawback, db, "service")
    assert result["written_off"] == "5.000000" and result["remaining"] == "0.000000"
    entry = await db.scalar(select(NrLedgerEntry).where(NrLedgerEntry.type == "expire"))
    assert entry is not None and entry.scope == "free_tier" and entry.ref == f"expire:{lot_id}"
    assert json.loads(entry.metadata_json or "{}") == {
        "lot_id": str(lot_id),
        "principal": "service",
        "reason": "Duplicate signup",
    }

    replay = await expire_lot(org_id, lot_id, clawback, db, "master")
    assert replay["written_off"] == "0.000000"
    assert await db.scalar(select(func.count()).select_from(NrLedgerEntry).where(NrLedgerEntry.type == "expire")) == 1
    with pytest.raises(HTTPException) as blank:
        await expire_lot(org_id, lot_id, ExpireLotRequest(reason="  "), db, "service")
    assert blank.value.status_code == 422

    adapter = NorthRouterBillingAdapter(db, _settings())
    with pytest.raises(InsufficientFundsError):
        await adapter.require_funds_on_deposit(
            organization_id=org_id,
            billed=BilledModel(provider="google", model="google/gemma-4-12b", open_weights=True),
            tools=frozenset(),
            actor_user_id=None,
        )
    with pytest.raises(HTTPException) as raised:
        await expire_lot(org_id, uuid.uuid4(), clawback, db, "service")
    assert raised.value.status_code == 404


@pytest.mark.asyncio
async def test_monthly_lot_is_found_through_the_account_and_expired(db: AsyncSession) -> None:
    """A lot the lazy hook granted has no grant response, so its id comes from the internal account read."""
    org_id, org = await _org(db)
    org.program = "free_tier"
    org.program_enrolled_at = datetime.now(UTC)
    await NorthRouterBillingAdapter(db, _settings(NORTHROUTER_MONTHLY_FREE_CREDIT_USD="5")).apply_due_credit(
        organization_id=org_id
    )
    account = await get_account(BillingReader(org_id, True), db, _settings())
    [listed] = account["free_credit"]["lots"]
    result = await expire_lot(org_id, uuid.UUID(listed["id"]), ExpireLotRequest(reason="Abuse"), db, "service")
    assert result["written_off"] == "5.000000"
