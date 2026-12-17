"""The model list and GET /models/{selector} show the rate in force, not one scheduled for later."""

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.main import create_app
from gateway.models.pricing import ModelPricing

AUTH = {API_KEY_HEADER: "Bearer test-master-key"}


def test_model_detail_uses_the_rate_in_force_not_a_future_rate(tmp_path: Path) -> None:
    config = GatewayConfig(
        database_url=f"sqlite:///{tmp_path / 'models-future.db'}",
        master_key="test-master-key",
        providers={"openai": {"api_key": "sk-test"}},
        model_discovery=False,
        require_pricing=False,
        bootstrap_api_key=False,
    )
    with TestClient(create_app(config)) as client:
        for effective_at, input_price, output_price in (
            ("2020-01-01T00:00:00Z", 1.0, 2.0),
            ("2099-01-01T00:00:00Z", 99.0, 199.0),
        ):
            response = client.post(
                f"{API_ROOT}/pricing",
                json={
                    "model_key": "openai:gpt-4o",
                    "input_price_per_million": input_price,
                    "output_price_per_million": output_price,
                    "effective_at": effective_at,
                },
                headers=AUTH,
            )
            assert response.status_code == 200, response.text

        response = client.post(
            f"{API_ROOT}/pricing",
            json={
                "model_key": "openai:gpt-4o-mini",
                "input_price_per_million": 3.0,
                "output_price_per_million": 4.0,
                "effective_at": "2099-01-01T00:00:00Z",
            },
            headers=AUTH,
        )
        assert response.status_code == 200, response.text

        detail = client.get(f"{API_ROOT}/models/openai:gpt-4o", headers=AUTH)
        assert detail.status_code == 200, detail.text
        assert detail.json()["pricing"]["input_price_per_million"] == 1.0

        listing = client.get(f"{API_ROOT}/models", headers=AUTH)
        assert listing.status_code == 200, listing.text
        listed = {model["id"]: model["pricing"]["input_price_per_million"] for model in listing.json()["data"]}
        assert listed["openai/gpt-4o"] == 1.0
        # Nothing is in force yet, so the queued rate shows, as on the current price list.
        assert listed["openai/gpt-4o-mini"] == 3.0
        queued = client.get(f"{API_ROOT}/models/openai:gpt-4o-mini", headers=AUTH)
        assert queued.status_code == 200, queued.text
        assert queued.json()["pricing"]["input_price_per_million"] == 3.0


def test_model_detail_shows_the_legacy_rate_settlement_bills(tmp_path: Path) -> None:
    """A rate in force under the legacy spelling wins over a canonical one scheduled for later."""
    database = tmp_path / "models-legacy.db"
    config = GatewayConfig(
        database_url=f"sqlite:///{database}",
        master_key="test-master-key",
        providers={"openai": {"api_key": "sk-test"}},
        model_discovery=False,
        require_pricing=False,
        bootstrap_api_key=False,
    )
    with TestClient(create_app(config)) as client:
        engine = create_engine(f"sqlite:///{database}")
        with Session(engine) as session:
            for model_key, effective_at, price in (
                ("openai/gpt-4o", datetime(2020, 1, 1, tzinfo=UTC), "1"),
                ("openai:gpt-4o", datetime(2099, 1, 1, tzinfo=UTC), "99"),
            ):
                session.add(
                    ModelPricing(
                        model_key=model_key,
                        effective_at=effective_at,
                        input_price_per_million=Decimal(price),
                        output_price_per_million=Decimal(price),
                    )
                )
            session.commit()
        engine.dispose()

        detail = client.get(f"{API_ROOT}/models/openai:gpt-4o", headers=AUTH)

        assert detail.status_code == 200, detail.text
        assert detail.json()["id"] == "openai:gpt-4o"
        assert detail.json()["pricing"]["input_price_per_million"] == 1.0
