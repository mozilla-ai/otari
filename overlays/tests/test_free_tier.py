"""Free-credit lots, model rules, the free-tier listing, and evidence behavior."""

import asyncio
import hashlib
import json
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from conftest import SERVICE_TOKEN, seed_tenancy_org
from gateway.api.deps import get_config, get_db
from gateway.container import build_container
from gateway.core.config import GatewayConfig
from gateway.exceptions import TenancyError
from gateway.exceptions.organizations_exceptions import NotAuthorizedError, OrganizationNotFoundError
from gateway.models.tenancy import DashboardSession, Organization
from gateway.ports.billing_port import NO_TOOLS, BilledModel, InsufficientFundsError, ToolUse
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token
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
    _aware,
    billing_router,
    expire_lot,
    get_account,
    get_my_account,
    get_my_free_credit,
    grant_funds,
)
from northrouter_billing.settings import BillingSettings, load_settings

MASTER_KEY = "master-secret-token"
SERVICE = {"Authorization": f"Bearer {SERVICE_TOKEN}"}
MASTER = {"Authorization": f"Bearer {MASTER_KEY}"}
# A model the default rule makes free-tier, served on the instance that rule names.
FREE = BilledModel(provider="openai", model="google/gemma-4-12b", open_weights=True, instance="lan_free")
PAID = BilledModel(provider="openai", model="gpt-4o", open_weights=False, instance="openai")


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
    provider: str = "lan_free",
    model: str = "google/gemma-4-12b",
    category: str = "text",
    scope: str | None = "free_tier",
) -> NrModelRule:
    """Add a model registry row."""
    rule = NrModelRule(
        provider=provider,
        model=model,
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
            "provider": "lan_free",
            "model": "google/gemma-4-12b",
            "category": "text",
            "free_tier_scope": "free_tier",
        }
        assert (await client.put(path, json=payload)).status_code == 401
        assert (await client.put(path, json=payload, headers={"Authorization": "Bearer org-key"})).status_code == 401
        assert (await client.get(path, headers={"Authorization": "Bearer org-key"})).status_code == 401
        assert (await client.put(path, json=payload, headers=MASTER)).status_code == 200
        payload["category"] = "vision"
        updated = await client.put(path, json=payload, headers=SERVICE)
        assert updated.status_code == 200 and updated.json()["category"] == "vision"
        assert await db.scalar(select(func.count()).select_from(NrModelRule)) == 1
        await client.put(
            path,
            json={"provider": "openai", "model": "gpt-4o", "category": "vision", "free_tier_scope": None},
            headers=SERVICE,
        )
        listed = await client.get(path, headers=SERVICE)
        assert listed.status_code == 200
        assert [(rule["provider"], rule["model"], rule["free_tier_scope"]) for rule in listed.json()["data"]] == [
            ("lan_free", "google/gemma-4-12b", "free_tier"),
            ("openai", "gpt-4o", None),
        ]
        glob = {**payload, "model_glob": "google/*"}
        assert (await client.put(path, json=glob, headers=SERVICE)).status_code == 422
        target = {"provider": "lan_free", "model": "google/gemma-4-12b"}
        assert (await client.delete(path, params=target, headers=SERVICE)).status_code == 200
        assert (await client.delete(path, params=target, headers=SERVICE)).status_code == 404


@pytest.mark.asyncio
async def test_rule_matches_the_exact_model_on_the_named_instance_only(db: AsyncSession) -> None:
    org_id, org = await _org(db)
    await _lot(db, org, "0.25")
    await _rule(db)
    adapter = NorthRouterBillingAdapter(db)
    await adapter.require_funds_on_deposit(organization_id=org_id, billed=FREE, tools=frozenset(), actor_user_id=None)
    # A region of the named instance falls back to its rule.
    region = BilledModel(provider="openai", model=FREE.model, open_weights=True, instance="lan_free@ca-east")
    await adapter.require_funds_on_deposit(organization_id=org_id, billed=region, tools=frozenset(), actor_user_id=None)
    for unmatched in (
        BilledModel(provider="openai", model=FREE.model, open_weights=True, instance="other"),
        BilledModel(provider="openai", model="google/gemma-4-27b", open_weights=True, instance="lan_free"),
        # A call whose instance was not recorded is billed as paid.
        BilledModel(provider="openai", model=FREE.model, open_weights=True),
    ):
        with pytest.raises(InsufficientFundsError):
            await adapter.require_funds_on_deposit(
                organization_id=org_id, billed=unmatched, tools=frozenset(), actor_user_id=None
            )


@pytest.mark.asyncio
async def test_a_region_rule_overrides_its_provider_rule(db: AsyncSession) -> None:
    org_id, org = await _org(db)
    await _lot(db, org, "5")
    await _rule(db)
    await _rule(db, provider="lan_free@us-west", scope=None)
    region = BilledModel(provider="openai", model=FREE.model, open_weights=True, instance="lan_free@us-west")

    with pytest.raises(InsufficientFundsError):
        await NorthRouterBillingAdapter(db).require_funds_on_deposit(
            organization_id=org_id, billed=region, tools=frozenset(), actor_user_id=None
        )
    offerings = frozenset({("lan_free", FREE.model), ("lan_free@us-west", FREE.model), ("lan_free@ca", FREE.model)})
    assert await NorthRouterBillingAdapter(db).free_tier_offerings(offerings) == {
        ("lan_free", FREE.model),
        ("lan_free@ca", FREE.model),
    }


@pytest.mark.asyncio
async def test_free_tier_offerings_names_only_rules_with_a_scope(db: AsyncSession) -> None:
    await _rule(db)
    await _rule(db, provider="openai", model="gpt-4o", category="vision", scope=None)
    adapter = NorthRouterBillingAdapter(db)
    asked = frozenset({("lan_free", FREE.model), ("openai", "gpt-4o"), ("other", FREE.model)})
    assert await adapter.free_tier_offerings(asked) == {("lan_free", FREE.model)}
    assert await adapter.free_tier_offerings(frozenset()) == frozenset()


@pytest.mark.asyncio
async def test_free_tier_gate_matrix(db: AsyncSession) -> None:
    free = FREE
    paid = PAID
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
        billed=FREE,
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
        billed=FREE,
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


@pytest.mark.asyncio
async def test_free_tier_overshoot_draws_paid_balance_before_absorbing(db: AsyncSession) -> None:
    org_id, org = await _org(db)
    await _rule(db)
    await _lot(db, org, "1")
    await post_ledger(db, org_id=org.id, entry_type="grant", amount=Decimal("0.5"), ref="small-paid")
    await NorthRouterBillingAdapter(db).charge(
        organization_id=org_id,
        amount=Decimal("2"),
        billed=FREE,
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
        billed=PAID,
        tools=NO_TOOLS,
    )
    assert (await db.get(NrOrg, org.id)).balance == Decimal("-1.000000")
    assert await db.scalar(select(NrLedgerEntry).where(NrLedgerEntry.ref.like("%:absorbed"))) is None


@pytest.mark.asyncio
async def test_tool_calls_in_a_free_model_charge_are_paid_from_the_balance(db: AsyncSession) -> None:
    """Free credit pays for the model's share only; gateway-run tools are paid usage, debt included."""
    org_id, org = await _org(db)
    await _rule(db)
    lot = await _lot(db, org, "5")
    await NorthRouterBillingAdapter(db).charge(
        organization_id=org_id,
        amount=Decimal("1.5"),
        billed=FREE,
        tools={"otari:web_search": ToolUse(calls=2, amount=Decimal("0.5"))},
    )
    await db.refresh(lot)
    assert lot.remaining == Decimal("4.000000")
    assert (await db.get(NrOrg, org.id)).balance == Decimal("-0.500000")
    general = await db.scalar(
        select(NrLedgerEntry).where(NrLedgerEntry.type == "consume", NrLedgerEntry.scope == "general")
    )
    assert general is not None and general.amount == Decimal("0.500000")
    assert await db.scalar(select(NrLedgerEntry).where(NrLedgerEntry.ref.like("%:absorbed"))) is None


@pytest.mark.asyncio
async def test_tools_take_the_paid_balance_before_an_overshoot_is_absorbed(db: AsyncSession) -> None:
    org_id, org = await _org(db)
    await _rule(db)
    await _lot(db, org, "1")
    await post_ledger(db, org_id=org.id, entry_type="grant", amount=Decimal("0.75"), ref="some-paid")
    await NorthRouterBillingAdapter(db).charge(
        organization_id=org_id,
        amount=Decimal("2.5"),
        billed=FREE,
        tools={"otari:code_execution": ToolUse(calls=1, amount=Decimal("0.5"))},
    )
    # The tools take 0.50 of the 0.75; the model's 2.00 draws the 1.00 lot, then the 0.25 left; 0.75 is absorbed.
    assert (await db.get(NrOrg, org.id)).balance == Decimal("0.000000")
    absorbed = await db.scalar(select(NrLedgerEntry).where(NrLedgerEntry.ref.like("%:absorbed")))
    assert absorbed is not None and absorbed.amount == Decimal("0.750000")


@pytest.mark.asyncio
async def test_a_free_only_org_calling_a_paid_model_is_told_free_credit_does_not_cover_it(db: AsyncSession) -> None:
    org_id, org = await _org(db)
    await _rule(db)
    await _lot(db, org, "5")
    with pytest.raises(InsufficientFundsError) as raised:
        await NorthRouterBillingAdapter(db).require_funds_on_deposit(
            organization_id=org_id, billed=PAID, tools=frozenset(), actor_user_id=None
        )
    assert "Free credit only pays for free-tier models" in raised.value.public_message

    no_credit_id, _no_credit = await _org(db)
    with pytest.raises(InsufficientFundsError) as plain:
        await NorthRouterBillingAdapter(db).require_funds_on_deposit(
            organization_id=no_credit_id, billed=PAID, tools=frozenset(), actor_user_id=None
        )
    assert "Free credit" not in plain.value.public_message


@pytest.mark.asyncio
async def test_apply_due_credit_grants_nothing(db: AsyncSession) -> None:
    org_id, org = await _org(db)
    await NorthRouterBillingAdapter(db).apply_due_credit(organization_id=org_id)
    assert await db.scalar(select(func.count()).select_from(NrCreditLot).where(NrCreditLot.org_id == org.id)) == 0
    assert await db.scalar(select(func.count()).select_from(NrLedgerEntry).where(NrLedgerEntry.org_id == org.id)) == 0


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
async def test_charge_evidence_categories_deduplicate_and_account_reads_lots(db: AsyncSession) -> None:
    org_id, org = await _org(db)
    await _rule(db)
    await _rule(db, provider="openai", model="gpt-4o", category="vision", scope=None)
    await _lot(db, org, "5")
    adapter = NorthRouterBillingAdapter(db)
    await adapter.charge(
        organization_id=org_id,
        amount=Decimal("1"),
        billed=FREE,
        tools=NO_TOOLS,
    )
    await db.refresh(org)
    assert org.ever_paid_model_at is None
    await adapter.charge(
        organization_id=org_id,
        amount=Decimal("1"),
        billed=PAID,
        tools=NO_TOOLS,
    )
    paid_at = org.ever_paid_model_at
    await adapter.charge(
        organization_id=org_id,
        amount=Decimal("1"),
        billed=PAID,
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
async def test_member_reads_aggregate_free_credit_without_lot_details(db: AsyncSession) -> None:
    org_id, member, _workspace, _key = await seed_tenancy_org(db, role="member")
    nr_org = await NorthRouterBillingAdapter(db).ensure_org(org_id)
    soon = datetime.now(UTC) + timedelta(days=2)
    await _lot(db, nr_org, "3", expires_at=soon, source_ref="private-one")
    await _lot(db, nr_org, "1.5", expires_at=soon, source_ref="private-two")
    await _lot(db, nr_org, "4", expires_at=soon + timedelta(days=30))
    await _lot(db, nr_org, "10")

    credit = await get_my_free_credit(member, db)

    assert credit == {
        "balance": "18.500000",
        "nearest_expiry": soon.isoformat(),
        "nearest_expiry_amount": "4.500000",
    }
    assert set(credit) == {"balance", "nearest_expiry", "nearest_expiry_amount"}


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["owner", "admin"])
async def test_managers_also_read_member_free_credit(db: AsyncSession, role: str) -> None:
    org_id, user, _workspace, _key = await seed_tenancy_org(db, role=role)
    nr_org = await NorthRouterBillingAdapter(db).ensure_org(org_id)
    await _lot(db, nr_org, "6")

    assert await get_my_free_credit(user, db) == {
        "balance": "6.000000",
        "nearest_expiry": None,
        "nearest_expiry_amount": None,
    }


@pytest.mark.asyncio
async def test_member_free_credit_with_no_lots_is_zero(db: AsyncSession) -> None:
    org_id, member, _workspace, _key = await seed_tenancy_org(db, role="member")
    await NorthRouterBillingAdapter(db).ensure_org(org_id)

    assert await get_my_free_credit(member, db) == {
        "balance": "0.000000",
        "nearest_expiry": None,
        "nearest_expiry_amount": None,
    }


@pytest.mark.asyncio
async def test_member_free_credit_excludes_expired_and_sums_nearest_expiry(db: AsyncSession) -> None:
    org_id, member, _workspace, _key = await seed_tenancy_org(db, role="member")
    nr_org = await NorthRouterBillingAdapter(db).ensure_org(org_id)
    soon = datetime.now(UTC) + timedelta(days=2)
    await _lot(db, nr_org, "100", expires_at=datetime.now(UTC) - timedelta(days=1))
    await _lot(db, nr_org, "7")
    await _lot(db, nr_org, "2", expires_at=soon)
    await _lot(db, nr_org, "3", expires_at=soon)
    await _lot(db, nr_org, "4", expires_at=soon + timedelta(days=30))

    assert await get_my_free_credit(member, db) == {
        "balance": "16.000000",
        "nearest_expiry": soon.isoformat(),
        "nearest_expiry_amount": "5.000000",
    }


@pytest.mark.asyncio
async def test_member_free_credit_returns_404_when_billing_is_not_provisioned(db: AsyncSession) -> None:
    _org_id, member, _workspace, _key = await seed_tenancy_org(db, role="member")

    with pytest.raises(OrganizationNotFoundError) as raised:
        await get_my_free_credit(member, db)

    assert raised.value.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("member_status", ["none", "invited", "suspended"])
async def test_member_free_credit_refuses_non_active_membership(db: AsyncSession, member_status: str) -> None:
    """Only a live membership reads the pool: no row, an invitation, or a suspension all get 403."""
    _org_id, user, _workspace, _key = await seed_tenancy_org(db, member_status=member_status)

    with pytest.raises(NotAuthorizedError) as raised:
        await get_my_free_credit(user, db)

    assert raised.value.status_code == 403


@pytest.mark.asyncio
async def test_member_free_credit_route_requires_session_and_returns_aggregate(db: AsyncSession) -> None:
    org_id, member, _workspace, _key = await seed_tenancy_org(db, role="member")
    nr_org = await NorthRouterBillingAdapter(db).ensure_org(org_id)
    soon = datetime.now(UTC) + timedelta(days=2)
    await _lot(db, nr_org, "3", expires_at=soon)
    await _lot(db, nr_org, "1.5", expires_at=soon)
    expected = {
        "balance": "4.500000",
        "nearest_expiry": soon.isoformat(),
        "nearest_expiry_amount": "4.500000",
    }
    session_token = "dashboard-free-credit-session-token"
    db.add(
        DashboardSession(
            user_id=member.id,
            token_hash=hash_session_token(session_token),
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        )
    )
    await db.commit()

    async with _client(db) as client:
        assert (await client.get("/api/v1/nr/billing/me/free-credit")).status_code == 401
        # An API key in the header is refused too: this route authenticates dashboard
        # sessions and the master key only, so a non-master bearer never reads it.
        assert (
            await client.get(
                "/api/v1/nr/billing/me/free-credit",
                headers={"Authorization": "Bearer not-a-master-key"},
            )
        ).status_code == 401
        client.cookies.set(SESSION_COOKIE_NAME, session_token)
        response = await client.get("/api/v1/nr/billing/me/free-credit")
        assert response.status_code == 200
        assert response.json() == expected


@pytest.mark.asyncio
async def test_free_credit_with_no_expiring_lot_reports_no_nearest_expiry(db: AsyncSession) -> None:
    org_id, org = await _org(db)
    await _lot(db, org, "2")
    internal = await get_account(BillingReader(org_id, True), db, _settings())
    assert internal["free_credit"]["nearest_expiry"] is None
    assert internal["free_credit"]["nearest_expiry_amount"] is None


@pytest.mark.parametrize("value", ["0", "-1", "366", "soon"])
def test_free_credit_default_expiry_refuses_invalid_values(value: str) -> None:
    with pytest.raises(ValueError, match="NORTHROUTER_FREE_CREDIT_DEFAULT_EXPIRY_DAYS"):
        _settings(NORTHROUTER_FREE_CREDIT_DEFAULT_EXPIRY_DAYS=value)


def test_free_credit_default_expiry_defaults_to_one_year() -> None:
    assert _settings().free_credit_default_expiry_days == 365
    assert _settings(NORTHROUTER_FREE_CREDIT_DEFAULT_EXPIRY_DAYS="30").free_credit_default_expiry_days == 30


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
async def test_a_monthly_allotment_is_a_grant_keyed_by_month(db: AsyncSession) -> None:
    """Two senders pushing one month's allotment (a retry, a second worker) land one lot."""
    org_id, org = await _org(db)
    now = datetime.now(UTC)
    month_end = datetime(now.year + (now.month == 12), 1 if now.month == 12 else now.month + 1, 1, tzinfo=UTC)
    period_ref = f"monthly:{org_id}:{now:%Y-%m}"
    responses = [
        await grant_funds(
            org_id,
            GrantRequest(
                amount="5",
                idempotency_key=f"{sender}:{now:%Y-%m}",
                reason="Monthly allotment",
                scope="free_tier",
                source_ref=period_ref,
                expires_at=max(month_end, now + timedelta(hours=2)),
            ),
            db,
            "service",
            _settings(),
        )
        for sender in ("scheduler-a", "scheduler-b")
    ]
    assert [response["granted"] for response in responses] == [True, False]
    assert await db.scalar(select(func.count()).select_from(NrCreditLot).where(NrCreditLot.org_id == org.id)) == 1
    grants = await db.scalar(
        select(func.count())
        .select_from(NrLedgerEntry)
        .where(NrLedgerEntry.type == "grant", NrLedgerEntry.org_id == org.id)
    )
    assert grants == 1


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
            billed=FREE,
            tools=frozenset(),
            actor_user_id=None,
        )
    with pytest.raises(HTTPException) as raised:
        await expire_lot(org_id, uuid.uuid4(), clawback, db, "service")
    assert raised.value.status_code == 404


@pytest.mark.asyncio
async def test_a_lot_is_found_through_the_account_and_expired(db: AsyncSession) -> None:
    """A lot whose grant response was not kept is found, by id, through the internal account read."""
    org_id, org = await _org(db)
    await _lot(db, org, "5", expires_at=datetime.now(UTC) + timedelta(days=30))
    account = await get_account(BillingReader(org_id, True), db, _settings())
    [listed] = account["free_credit"]["lots"]
    result = await expire_lot(org_id, uuid.UUID(listed["id"]), ExpireLotRequest(reason="Abuse"), db, "service")
    assert result["written_off"] == "5.000000"


# PostgreSQL concurrency: the lot spend-down rests on row locks SQLite cannot run,
# so these pin on real locks what every other lot test can only assume.


@pytest.mark.asyncio
async def test_pg_concurrent_charges_drain_one_lot_without_double_spend(pg_session_factory: Any) -> None:
    """Two requests drawing one lot settle serially: the lot pays exactly what it holds, and no more."""
    async with pg_session_factory() as setup_db:
        org_id, org = await _org(setup_db)
        await _rule(setup_db)
        lot = await _lot(setup_db, org, "5")
        await setup_db.commit()
    lot_id, billing_org_id = lot.id, org.id

    async def charge() -> None:
        async with pg_session_factory() as session:
            await NorthRouterBillingAdapter(session).charge(
                organization_id=org_id, amount=Decimal("4"), billed=FREE, tools=NO_TOOLS
            )
            await session.commit()

    # Each charge costs 4 against a lot of 5 and no general balance: the first
    # drains 4, the second drains the last 1 and absorbs 3. A lost lock would
    # let both read 5 remaining and drive the lot negative.
    await asyncio.gather(charge(), charge())
    async with pg_session_factory() as verify_db:
        row = await verify_db.get(NrCreditLot, lot_id)
        assert row is not None and row.remaining == Decimal("0.000000")
        assert (await verify_db.get(NrOrg, billing_org_id)).balance == Decimal("0.000000")
        consumes = list(
            await verify_db.scalars(
                select(NrLedgerEntry).where(NrLedgerEntry.type == "consume", NrLedgerEntry.org_id == billing_org_id)
            )
        )
        assert sum(entry.amount for entry in consumes) == Decimal("8.000000")
        absorbed = [entry for entry in consumes if entry.ref.endswith(":absorbed")]
        assert len(absorbed) == 1 and absorbed[0].amount == Decimal("3.000000")


@pytest.mark.asyncio
async def test_pg_concurrent_grants_same_source_ref_settle_to_one_lot(pg_session_factory: Any) -> None:
    """Two schedulers pushing one month's allotment at once, under different keys, land one lot."""
    async with pg_session_factory() as setup_db:
        org_id, org = await _org(setup_db)
        await setup_db.commit()
    billing_org_id = org.id

    async def push(sender: str) -> dict[str, Any]:
        async with pg_session_factory() as session:
            return await grant_funds(
                org_id,
                GrantRequest(
                    amount="5",
                    idempotency_key=f"{sender}:pg-race",
                    reason="Monthly allotment",
                    scope="free_tier",
                    source_ref=f"monthly:{org_id}:pg-race",
                ),
                session,
                "service",
                _settings(),
            )

    results = await asyncio.gather(push("scheduler-a"), push("scheduler-b"))
    assert sorted(result["granted"] for result in results) == [False, True]
    assert {result["lot_id"] for result in results} == {max(results, key=lambda r: r["granted"])["lot_id"]}
    async with pg_session_factory() as verify_db:
        assert (
            await verify_db.scalar(
                select(func.count()).select_from(NrCreditLot).where(NrCreditLot.org_id == billing_org_id)
            )
            == 1
        )
        grants = await verify_db.scalar(
            select(func.count())
            .select_from(NrLedgerEntry)
            .where(NrLedgerEntry.type == "grant", NrLedgerEntry.org_id == billing_org_id)
        )
        assert grants == 1
