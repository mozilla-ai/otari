"""The public invitation routes reuse the sign-in rate limiter, and accepting does not.

`throttle_public_auth` (`api/routes/_public_auth.py`) has no test of its own
elsewhere: `test_invitations_api.py` runs against the shared Postgres-backed
`client` fixture, whose config leaves `dashboard_login_rate_limit_per_minute`
at its default, too high to exercise in a handful of requests. Without a test
pinned to a low limit, a refactor that dropped the call from either public
route would stay green everywhere else.

Accepting is the one route here that is not public, so the limiter is the wrong
control for it and the last test pins its absence.
"""

from pathlib import Path

from fastapi.testclient import TestClient

from gateway.core.config import API_ROOT, GatewayConfig
from gateway.main import create_app

MASTER_KEY = "sk-test-master"


def _rate_limited_config(tmp_path: Path, *, limit: int | None) -> GatewayConfig:
    return GatewayConfig(
        database_url=f"sqlite:///{tmp_path / 'invitation-rate-limit-test.db'}",
        master_key=MASTER_KEY,
        require_pricing=False,
        dashboard_login_rate_limit_per_minute=limit,
    )


def test_repeated_invitation_validate_calls_get_throttled(tmp_path: Path) -> None:
    with TestClient(create_app(_rate_limited_config(tmp_path, limit=2))) as client:
        for _ in range(2):
            response = client.post(f"{API_ROOT}/invitations/validate", json={"token": "not-a-real-token"})
            assert response.status_code == 404

        throttled = client.post(f"{API_ROOT}/invitations/validate", json={"token": "not-a-real-token"})
        assert throttled.status_code == 429
        assert "Retry-After" in throttled.headers


def test_repeated_invitation_decline_calls_get_throttled(tmp_path: Path) -> None:
    with TestClient(create_app(_rate_limited_config(tmp_path, limit=2))) as client:
        for _ in range(2):
            response = client.post(f"{API_ROOT}/invitations/decline", json={"token": "not-a-real-token"})
            assert response.status_code == 404

        throttled = client.post(f"{API_ROOT}/invitations/decline", json={"token": "not-a-real-token"})
        assert throttled.status_code == 429


def test_the_public_invitation_routes_share_one_budget(tmp_path: Path) -> None:
    """Both routes draw on the one limiter, not one budget each."""
    with TestClient(create_app(_rate_limited_config(tmp_path, limit=2))) as client:
        assert client.post(f"{API_ROOT}/invitations/validate", json={"token": "x"}).status_code == 404
        assert client.post(f"{API_ROOT}/invitations/decline", json={"token": "x"}).status_code == 404

        # The two routes share one budget, so either one is throttled once the other has spent it.
        assert client.post(f"{API_ROOT}/invitations/validate", json={"token": "x"}).status_code == 429


def test_accepting_spends_no_sign_in_budget_and_refuses_without_a_session(tmp_path: Path) -> None:
    """Accepting is refused before anything is read, so the sign-in limiter is not its control.

    A caller with no session is answered 401 by the authentication the route takes, so the route
    is no oracle for a token and needs no limiter against one. Spending the sign-in budget here
    would also let one organization's acceptances throttle its members' sign-ins.
    """
    with TestClient(create_app(_rate_limited_config(tmp_path, limit=2))) as client:
        for _ in range(4):
            response = client.post(f"{API_ROOT}/invitations/accept", json={"token": "not-a-real-token"})
            assert response.status_code == 401

        # The budget the two public routes share is untouched by the calls above.
        assert client.post(f"{API_ROOT}/invitations/validate", json={"token": "x"}).status_code == 404


def test_invitation_rate_limit_disabled_by_config(tmp_path: Path) -> None:
    with TestClient(create_app(_rate_limited_config(tmp_path, limit=None))) as client:
        for _ in range(5):
            response = client.post(f"{API_ROOT}/invitations/validate", json={"token": "not-a-real-token"})
            assert response.status_code == 404
