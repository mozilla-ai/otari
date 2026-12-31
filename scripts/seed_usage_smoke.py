import random
import sys
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import create_engine, delete
from sqlalchemy.orm import sessionmaker
from sqlmodel import col

from gateway.models.api_keys import APIKey
from gateway.models.pricing import ModelPricing
from gateway.models.tenancy import Organization, Workspace
from gateway.models.usage import UsageHourly, UsageHourlyCoverage, UsageLog
from gateway.models.users import User
from gateway.schemas.usage_and_telemetry import TOOL_METER_NAMESPACE
from gateway.services.pricing_service import gateway_tool_pricing_key

URL = sys.argv[1] if len(sys.argv) > 1 else "sqlite:///./smoke.db"
rng = random.Random(303)

MODELS = [
    ("gpt-5.6", "openai", 0.020, 900),
    ("claude-sonnet-5", "anthropic", 0.012, 1300),
    ("gemini-2.5-flash", "google", 0.002, 600),
    ("gpt-4o-mini", "openai", 0.001, 500),
]
USERS = ["alice", "bob", "carol", "dave"]

TOOL_UNIT_RATES = {"web_search": 0.01, "code_execution": None}
KEYS = [("key-prod", "alice"), ("key-staging", "bob"), ("key-batch", "carol")]

engine = create_engine(URL)
Session = sessionmaker(bind=engine)
db = Session()


def default_workspace_id() -> uuid.UUID:
    """``api_keys`` and ``usage_logs`` have a NOT NULL ``workspace_id`` and the ORM sends explicit
    NULL, so ``server_default`` does not apply.
    """
    workspace = (
        db.query(Workspace)
        .join(Organization, col(Organization.id) == col(Workspace.organization_id))
        .filter(col(Organization.slug) == "default")
        .first()
    )
    if workspace is not None:
        return workspace.id

    organization = db.query(Organization).filter(col(Organization.slug) == "default").first()
    if organization is None:
        organization = Organization(name="Default organization", slug="default")
        db.add(organization)
        db.flush()
    workspace = Workspace(name="Default workspace", organization_id=organization.id)
    db.add(workspace)
    db.flush()
    return workspace.id


WORKSPACE_ID = default_workspace_id()

for uid in USERS:
    if db.query(User).filter(User.user_id == uid).first() is None:
        db.add(User(user_id=uid, alias=uid.capitalize(), spend=0.0, blocked=False))
for kid, owner in KEYS:
    if db.query(APIKey).filter(APIKey.id == kid).first() is None:
        db.add(
            APIKey(
                id=kid,
                key_hash=f"hash-{kid}",
                key_name=kid,
                user_id=owner,
                is_active=True,
                workspace_id=WORKSPACE_ID,
            )
        )
db.flush()

# Price web search so its calls carry a cost (the stored convention is USD per
# million calls, so a cent per call is 10000).
if db.query(ModelPricing).filter(ModelPricing.model_key == gateway_tool_pricing_key("web_search")).first() is None:
    db.add(
        ModelPricing(
            model_key=gateway_tool_pricing_key("web_search"),
            input_price_per_million=(TOOL_UNIT_RATES["web_search"] or 0.0) * 1_000_000,
            output_price_per_million=0.0,
            unit="request",
            effective_at=datetime.now(UTC) - timedelta(days=60),
        )
    )
db.flush()

# The pricing row is created only when absent, so an instance priced differently would seed rows
# contradicting the pricing table.
for tool in list(TOOL_UNIT_RATES):
    row = (
        db.query(ModelPricing)
        .filter(ModelPricing.model_key == gateway_tool_pricing_key(tool))
        .order_by(ModelPricing.effective_at.desc())
        .first()
    )
    TOOL_UNIT_RATES[tool] = float(row.input_price_per_million / 1_000_000) if row else None
print(f"tool rates in effect: {TOOL_UNIT_RATES}")

now = datetime.now(UTC)
n = 0
tool_rows = 0
for _ in range(1500):
    age_days = rng.random() ** 2 * 50
    ts = now - timedelta(days=age_days, hours=rng.random() * 24)
    model, provider, unit_cost, base_latency = rng.choice(MODELS)
    is_error = rng.random() < 0.04
    kid, owner = rng.choice(KEYS)
    prompt = rng.randint(200, 4000)
    completion = 0 if is_error else rng.randint(50, 1500)
    # Cache reads are part of the prompt.
    cache_read = rng.choice([0, 0, 0, rng.randint(100, prompt)])

    tool_meters: dict[str, dict[str, float]] = {}
    tool_lines: list[dict[str, float | int | str]] = []
    tool_cost = 0.0
    if not is_error and rng.random() < 0.12:
        tool = "web_search" if rng.random() < 0.8 else "code_execution"
        billed = rng.randint(1, 4)
        errors = 1 if rng.random() < 0.15 else 0
        entry: dict[str, float] = {"billed": billed, "errors": errors}
        rate = TOOL_UNIT_RATES[tool]
        if rate is not None:
            entry["unit_rate"] = rate
            tool_cost = round(billed * rate, 6)
            tool_lines.append({"meter": f"{tool}_calls", "units": billed, "unit_rate": rate, "cost": tool_cost})
        tool_meters[tool] = entry
        tool_rows += 1

    token_cost = None if is_error else round((prompt + completion) / 1000 * unit_cost, 6)

    # The dashboard's token bar and the "needs pricing" predicate read the normalized token meters,
    # so seeded rows must carry them.
    token_meters: dict[str, float] = {}
    if token_cost is not None:
        token_meters = {
            "total_input_tokens": prompt,
            "fresh_input_tokens": prompt - cache_read,
            "cache_read_tokens": cache_read,
            "cache_write_tokens": 0,
            "cache_write_1h_tokens": 0,
            "completion_tokens": completion,
        }
    db.add(
        UsageLog(
            id=str(uuid.uuid4()),
            workspace_id=WORKSPACE_ID,
            user_id=owner,
            api_key_id=kid,
            timestamp=ts,
            model=model,
            provider=provider,
            endpoint="/v1/chat/completions",
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
            cache_read_tokens=cache_read or None,
            cache_write_tokens=None,
            cost=token_cost if not tool_cost else round((token_cost or 0.0) + tool_cost, 6),
            billing_meters=({**token_meters, **({TOOL_METER_NAMESPACE: tool_meters} if tool_meters else {})} or None),
            pricing_breakdown=tool_lines or None,
            status="error" if is_error else "success",
            error_message="provider quota exceeded" if is_error else None,
            latency_ms=None if is_error else base_latency + rng.randint(-200, 800) + (1800 if tool_meters else 0),
        )
    )
    n += 1

# The seeded rows go back weeks, into hours the rollup worker may already have built;
# emptied, the rollup is built again over the worker's next passes.
db.execute(delete(UsageHourly))
db.execute(delete(UsageHourlyCoverage))
db.commit()
print(f"Seeded {n} usage rows into {URL} ({tool_rows} of them ran a gateway tool)")
