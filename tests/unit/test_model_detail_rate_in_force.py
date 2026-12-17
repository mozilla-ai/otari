"""GET /models/{selector} shows the rate in force, not one scheduled for later."""

from fastapi.testclient import TestClient

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.main import create_app

AUTH = {API_KEY_HEADER: "Bearer test-master-key"}


def test_model_detail_uses_the_rate_in_force_not_a_future_rate(tmp_path) -> None:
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

        detail = client.get(f"{API_ROOT}/models/openai:gpt-4o", headers=AUTH)

        assert detail.status_code == 200, detail.text
        assert detail.json()["pricing"]["input_price_per_million"] == 1.0
