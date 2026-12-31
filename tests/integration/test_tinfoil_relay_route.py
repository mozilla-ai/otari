"""The Tinfoil relay route: admission on headers alone, the key swap, and settlement on the reported usage."""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator, Callable, Generator, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from gateway.api.routes import tinfoil
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.error_codes import BUDGET_EXCEEDED
from gateway.models.usage import UsageLog
from gateway.services import budgets
from gateway.services.providers import (
    EnclaveEvidence,
    EnclaveOrigin,
    RelayedResponse,
    TinfoilAnswerLostError,
    TinfoilEnclaveUnverifiedError,
    TinfoilRelay,
    TinfoilRelayError,
)
from gateway.types.traces import TraceWrite

from .conftest import build_test_client, declared_test_providers, shared_test_config

TINFOIL_KEY = "tinfoil-test-key"
MODEL = "gpt-oss-120b"
CIPHERTEXT = b"\x00\x01sealed-request\xff" * 8
SEALED_CHUNKS = (b"sealed-1", b"sealed-2")
ENCLAVE_URL = "https://inference.tinfoil.sh"
USAGE = "prompt=1000,completion=2000,total=3000,model=gpt-oss-120b,cost_usd=0.5"


@pytest.fixture(scope="session")
def test_config(postgres_url: str) -> GatewayConfig:
    return shared_test_config(postgres_url, {**declared_test_providers(), "tinfoil": {"api_key": TINFOIL_KEY}})


@pytest.fixture
def client(test_config: GatewayConfig, clean_database: None) -> Generator[TestClient]:
    yield from build_test_client(test_config)


ENCLAVE_EVIDENCE = EnclaveEvidence(
    host="inference.tinfoil.sh",
    tls_public_key="ac" * 32,
    hpke_public_key="3d" * 32,
    measurement_type="https://tinfoil.sh/predicate/sev-snp-guest/v2",
    measurement="2a" * 48,
    release_digest="65" * 32,
    release_tag="v0.9.1",
    config_repo="tinfoilsh/confidential-model-router",
    verified_at="2026-12-01T09:00:00Z",
    verifier="tinfoil 0.15.0",
)


@dataclass
class FakeRelay:
    """Stands in for the enclave: records what it was sent and answers as configured."""

    status_code: int = 200
    usage_header: str | None = None
    usage_trailer: str | None = USAGE
    fail: bool = False
    # Raised from ``send`` in place of an answer, for a failure the relay does not expect.
    crash: BaseException | None = None
    # Whether the answer carries the EHBP nonce, as everything an enclave seals to the client does.
    sealed: bool = True
    content_type: str = "text/event-stream"
    chunks: tuple[bytes, ...] = SEALED_CHUNKS
    # Headers the enclave adds beyond its own, and whether its body breaks off before the end.
    extra_headers: list[tuple[str, str]] = field(default_factory=list)
    cut_off: bool = False
    # Ends without saying where it ends, as a response with no length or chunked framing cut by a close.
    unframed: bool = False
    deadlines: list[float | None] = field(default_factory=list)
    forgot_attestations: bool = False
    sent: list[tuple[EnclaveOrigin, str, list[tuple[str, str]], bytes]] = field(default_factory=list)

    def forget_attestations(self) -> None:
        self.forgot_attestations = True

    async def send(
        self,
        origin: EnclaveOrigin,
        path: str,
        headers: Sequence[tuple[str, str]],
        body: bytes,
        *,
        deadline: float | None = None,
    ) -> RelayedResponse:
        self.sent.append((origin, path, list(headers), body))
        self.deadlines.append(deadline)
        if self.fail:
            msg = "could not connect"
            raise TinfoilRelayError(msg)
        if self.crash is not None:
            raise self.crash
        response_headers = [("content-type", self.content_type)]
        if self.sealed:
            response_headers.append(("ehbp-response-nonce", "ab" * 32))
        if self.usage_header:
            response_headers.append(("x-tinfoil-usage-metrics", self.usage_header))
        response_headers.extend(self.extra_headers)
        response = RelayedResponse(
            status_code=self.status_code, headers=response_headers, body=_nothing(), enclave=ENCLAVE_EVIDENCE
        )

        async def body_chunks() -> AsyncGenerator[bytes, None]:
            for chunk in self.chunks:
                yield chunk
            if self.cut_off:
                raise TinfoilRelayError("the enclave broke off its response")
            if self.usage_trailer:
                response.trailers = {"x-tinfoil-usage-metrics": self.usage_trailer}
            response.complete = not self.unframed

        response.body = body_chunks()
        return response


async def _nothing() -> AsyncGenerator[bytes, None]:
    return
    yield


@pytest.fixture
def unpriced_relay(client: TestClient) -> Generator[FakeRelay]:
    """The fake enclave, on a deployment that has set no rate for the model."""
    fake = FakeRelay()
    client.app.dependency_overrides[tinfoil._relay] = lambda: fake  # type: ignore[attr-defined]
    try:
        yield fake
    finally:
        client.app.dependency_overrides.pop(tinfoil._relay, None)  # type: ignore[attr-defined]


@pytest.fixture
def relay(unpriced_relay: FakeRelay, client: TestClient, master_key_header: dict[str, str]) -> FakeRelay:
    """The fake enclave, with the model priced, as the relay requires of a key that is not budget-exempt."""
    _set_price(client, master_key_header)
    return unpriced_relay


def _headers(api_key_header: dict[str, str], **extra: str) -> dict[str, str]:
    """What a Tinfoil SDK sends: the Otari key as its bearer token, beside the protocol's own headers."""
    return {
        **{"Authorization": value for value in api_key_header.values()},
        "Content-Type": "application/json",
        "Ehbp-Encapsulated-Key": "cd" * 32,
        "X-Tinfoil-Model": MODEL,
        "X-Tinfoil-Enclave-Url": ENCLAVE_URL,
        **extra,
    }


def _rows(db_session_factory: Callable[[], Session], *, expected: int = 1, timeout: float = 3.0) -> list[UsageLog]:
    """The relay's usage rows, polled because the background log writer can lag the response."""
    deadline = time.monotonic() + timeout
    while True:
        with db_session_factory() as db:
            rows = list(db.execute(select(UsageLog).where(UsageLog.endpoint.like("/v1/tinfoil/%"))).scalars().all())
        if len(rows) >= expected or time.monotonic() >= deadline:
            return rows
        time.sleep(0.1)


def _set_price(client: TestClient, master_key_header: dict[str, str]) -> None:
    response = client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": f"tinfoil:{MODEL}", "input_price_per_million": 1.0, "output_price_per_million": 2.0},
        headers=master_key_header,
    )
    assert response.status_code == 200, response.text


def test_a_request_is_relayed_sealed_with_the_tinfoil_key_and_settled_on_its_trailer(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    test_config: GatewayConfig,
) -> None:
    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert response.status_code == 200
    assert response.content == b"".join(SEALED_CHUNKS)
    assert response.headers["ehbp-response-nonce"] == "ab" * 32
    origin, path, sent, body = relay.sent[0]
    assert origin.host == "inference.tinfoil.sh"
    assert path == "chat/completions"
    assert body == CIPHERTEXT
    sent_headers = {name.lower(): value for name, value in sent}
    assert sent_headers["authorization"] == f"Bearer {TINFOIL_KEY}"
    assert sent_headers["ehbp-encapsulated-key"] == "cd" * 32
    assert sent_headers["x-tinfoil-model"] == MODEL
    assert sent_headers["x-tinfoil-request-usage-metrics"] == "true"
    assert sent_headers["x-tinfoil-max-output-tokens"] == str(test_config.tinfoil_max_output_tokens)
    assert sent_headers["x-tinfoil-completion-count"] == "1"
    assert "x-tinfoil-enclave-url" not in sent_headers
    otari_key = next(iter(api_key_header.values())).removeprefix("Bearer ")
    assert otari_key not in str(sent)

    [row] = _rows(db_session_factory)
    assert row.status == "success"
    assert row.provider == "tinfoil"
    assert row.model == MODEL
    assert (row.prompt_tokens, row.completion_tokens, row.total_tokens) == (1000, 2000, 3000)
    # The deployment's rate, not the cost_usd Tinfoil reported: 1000 * $1/M + 2000 * $2/M.
    assert row.cost == Decimal("0.005")
    assert row.enclave_attestation == ENCLAVE_EVIDENCE.record()
    # The deployment's declared key is the operator's own, not one a hosted provider charges for.
    assert row.deployment_paid is False
    assert row.error_message is None


def test_usage_in_a_header_settles_a_whole_response(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    relay.usage_header, relay.usage_trailer = "prompt=5,completion=7,cost_usd=0.25", None

    response = client.post(f"{API_ROOT}/tinfoil/embeddings", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert response.status_code == 200
    [row] = _rows(db_session_factory)
    assert (row.prompt_tokens, row.completion_tokens) == (5, 7)
    # The deployment's rate, not Tinfoil's cost_usd: 5 * $1/M + 7 * $2/M.
    assert row.cost == Decimal("0.000019")


def test_a_caller_may_lower_the_output_cap_but_not_raise_it(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    test_config: GatewayConfig,
) -> None:
    for asked, sent in (("100", "100"), ("99999999", str(test_config.tinfoil_max_output_tokens))):
        headers = _headers(api_key_header, **{"X-Tinfoil-Max-Output-Tokens": asked})
        assert client.post(f"{API_ROOT}/tinfoil/responses", content=CIPHERTEXT, headers=headers).status_code == 200
        assert dict((n.lower(), v) for n, v in relay.sent[-1][2])["x-tinfoil-max-output-tokens"] == sent


def test_an_enclave_refusal_is_relayed_and_refunded(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    relay.status_code, relay.usage_trailer = 400, None

    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert response.status_code == 400
    [row] = _rows(db_session_factory)
    assert row.status == "error"
    assert row.status_code == 400
    assert row.cost is None


def test_an_encrypted_server_error_without_usage_is_charged_its_hold(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    # The enclave decrypted the request to encrypt this, and a 5xx can follow billable work, a tool step
    # failing after the model ran, so it proves nothing was spent.
    relay.status_code, relay.usage_trailer = 502, None

    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert response.status_code == 502
    [row] = _rows(db_session_factory)
    assert row.status == "error"
    assert row.cost is not None
    assert row.cost > 0
    assert _reserved(db_session_factory) == 0


def test_a_server_error_from_in_front_of_the_enclave_is_refunded(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    # Not encrypted to the client: whatever answered never decrypted the request, so the model cannot have run.
    relay.status_code, relay.usage_trailer, relay.sealed = 503, None, False

    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert response.status_code == 502
    [row] = _rows(db_session_factory)
    assert row.status == "error"
    assert row.status_code == 503
    assert row.cost is None
    assert _reserved(db_session_factory) == 0


def test_the_hold_bounds_the_prompt_at_a_token_per_encrypted_byte(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held: dict[str, Any] = {}
    reserve = budgets.reserve_budget

    async def spy(*args: Any, **kwargs: Any) -> Any:
        held.update(kwargs, estimate=args[2])
        return await reserve(*args, **kwargs)

    monkeypatch.setattr(tinfoil, "reserve_budget", spy)
    headers = {**_headers(api_key_header), "X-Tinfoil-Max-Output-Tokens": "1"}

    client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=headers)

    assert held["estimated_tokens"] == len(CIPHERTEXT) + 1
    # $1 per million input tokens and $2 per million output tokens, as _set_price sets.
    assert held["estimate"] == (Decimal(len(CIPHERTEXT)) * 1 + 1 * 2) / Decimal(1_000_000)


def test_an_embeddings_request_holds_no_output_tokens(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held: dict[str, Any] = {}
    reserve = budgets.reserve_budget

    async def spy(*args: Any, **kwargs: Any) -> Any:
        held.update(kwargs, estimate=args[2])
        return await reserve(*args, **kwargs)

    monkeypatch.setattr(tinfoil, "reserve_budget", spy)

    client.post(f"{API_ROOT}/tinfoil/embeddings", content=CIPHERTEXT, headers=_headers(api_key_header))

    # The enclave generates no output for an embedding, so only the encrypted prompt is held.
    assert held["estimated_tokens"] == len(CIPHERTEXT)
    assert held["reserved_output_tokens"] == 0
    assert held["estimate"] == Decimal(len(CIPHERTEXT)) / Decimal(1_000_000)


def test_a_rate_limited_refusal_relays_tinfoils_retry_after(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
) -> None:
    relay.status_code, relay.sealed, relay.extra_headers = 429, False, [("retry-after", "30")]

    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "30"


def test_a_rate_limited_refusal_drops_a_retry_after_that_is_not_a_delay(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
) -> None:
    relay.status_code, relay.sealed = 429, False
    relay.extra_headers = [("retry-after", "Wed, 21 Oct 2026 07:28:00 GMT")]

    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert response.status_code == 429
    assert "Retry-After" not in response.headers


@pytest.mark.parametrize("outcome", ["no usage", "lost answer"])
def test_a_charged_hold_charges_its_tokens_too(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
    test_config: GatewayConfig,
) -> None:
    settled: list[int] = []
    reconcile = budgets.reconcile_reservation

    async def spy(*args: Any, **kwargs: Any) -> None:
        settled.append(kwargs.get("actual_tokens", 0))
        await reconcile(*args, **kwargs)

    monkeypatch.setattr(tinfoil, "reconcile_reservation", spy)
    if outcome == "no usage":
        relay.usage_trailer = None
    else:
        relay.crash = TinfoilAnswerLostError("inference.tinfoil.sh sent no response", enclave=ENCLAVE_EVIDENCE)

    client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert settled == [len(CIPHERTEXT) + test_config.tinfoil_max_output_tokens]


def test_a_served_request_whose_usage_never_arrived_is_charged_its_hold(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    relay.usage_trailer = None

    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert response.status_code == 200
    [row] = _rows(db_session_factory)
    assert row.cost is not None
    assert row.cost > 0
    assert row.error_message == "Tinfoil reported no usage; charged the reservation"


def test_an_unreachable_enclave_is_a_502_and_refunded(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    relay.fail = True

    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert response.status_code == 502
    [row] = _rows(db_session_factory)
    assert row.status == "error"
    assert row.cost is None


def test_an_enclave_that_fails_verification_is_a_502_and_refunded(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    relay.crash = TinfoilEnclaveUnverifiedError(
        "inference.tinfoil.sh presented a TLS key its attestation does not name"
    )

    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert response.status_code == 502
    assert response.json()["detail"] == tinfoil._UNVERIFIED_DETAIL
    [row] = _rows(db_session_factory)
    assert row.status == "error"
    assert row.cost is None
    assert row.enclave_attestation is None
    assert _reserved(db_session_factory) == 0


def test_the_usage_api_returns_the_enclave_attestation(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))
    _rows(db_session_factory)

    entries = client.get(
        f"{API_ROOT}/usage", params={"endpoint": "/v1/tinfoil/chat/completions"}, headers=master_key_header
    )

    [entry] = entries.json()
    assert entry["enclave_attestation"] == ENCLAVE_EVIDENCE.record()


@pytest.mark.parametrize(
    ("path", "extra", "status_code"),
    [
        ("chat/completions", {"X-Tinfoil-Model": ""}, 400),
        ("chat/completions", {"Ehbp-Encapsulated-Key": ""}, 400),
        ("chat/completions", {"Ehbp-Encapsulated-Key": "not-a-key"}, 400),
        ("chat/completions", {"Ehbp-Encapsulated-Key": "CD" * 32}, 400),
        ("chat/completions", {"X-Tinfoil-Enclave-Url": "https://evil.example.com"}, 400),
        ("chat/completions", {"X-Tinfoil-Enclave-Url": "http://inference.tinfoil.sh"}, 400),
        ("chat/completions", {"X-Tinfoil-Enclave-Url": "https://status.tinfoil.sh"}, 400),
        ("chat/completions", {"X-Tinfoil-Enclave-Url": "https://x..tinfoil.sh"}, 400),
        ("chat/completions", {"X-Tinfoil-Max-Output-Tokens": "0"}, 400),
        ("images/generations", {}, 404),
    ],
)
def test_a_request_the_relay_cannot_admit_never_reaches_the_enclave(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    path: str,
    extra: dict[str, str],
    status_code: int,
) -> None:
    response = client.post(f"{API_ROOT}/tinfoil/{path}", content=CIPHERTEXT, headers=_headers(api_key_header, **extra))

    assert response.status_code == status_code
    assert relay.sent == []


def test_the_relay_requires_an_otari_key(client: TestClient, relay: FakeRelay) -> None:
    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers({}))

    assert response.status_code == 401
    assert relay.sent == []


def test_a_model_outside_the_keys_allow_list_is_refused(
    client: TestClient, relay: FakeRelay, master_key_header: dict[str, str]
) -> None:
    created = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "narrow", "allowed_models": ["openai:gpt-4o"]},
        headers=master_key_header,
    )
    assert created.status_code == 200, created.text
    narrow = {"Authorization": f"Bearer {created.json()['key']}"}

    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(narrow))

    assert response.status_code == 403
    assert relay.sent == []


def test_tinfoil_is_not_served_where_the_gateway_would_read_the_request(
    client: TestClient, api_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def must_not_build(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a Tinfoil provider was built outside the relay")

    monkeypatch.setattr("gateway.services.providers._provider_clients.AnyLLM.create", must_not_build)

    response = client.post(
        f"{API_ROOT}/chat/completions",
        json={"model": f"tinfoil:{MODEL}", "messages": [{"role": "user", "content": "hi"}]},
        headers=api_key_header,
    )

    assert response.status_code == 400


def _reserved(db_session_factory: Callable[[], Session]) -> Decimal:
    """What every user together holds in open reservations."""
    from gateway.models.users import User

    with db_session_factory() as db:
        return sum((user.reserved for user in db.execute(select(User)).scalars()), Decimal(0))


def test_an_unpriced_model_is_refused_even_where_pricing_is_optional(
    client: TestClient,
    unpriced_relay: FakeRelay,
    api_key_header: dict[str, str],
    test_config: GatewayConfig,
) -> None:
    assert test_config.require_pricing is False

    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert response.status_code == 402
    assert unpriced_relay.sent == []


def test_a_budget_exempt_key_may_use_an_unpriced_model_at_tinfoils_cost(
    client: TestClient,
    unpriced_relay: FakeRelay,
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    created = client.post(
        f"{API_ROOT}/keys", json={"key_name": "exempt", "exclude_from_budget": True}, headers=master_key_header
    )
    assert created.status_code == 200, created.text
    exempt = {"Authorization": f"Bearer {created.json()['key']}"}

    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(exempt))

    assert response.status_code == 200
    [row] = _rows(db_session_factory)
    assert row.cost == Decimal("0.5")


def test_an_answer_tinfoil_did_not_seal_is_never_relayed(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    relay.sealed = False

    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert response.status_code == 502
    for chunk in SEALED_CHUNKS:
        assert chunk not in response.content
    [row] = _rows(db_session_factory)
    # Closed unread, so no usage arrived: it may have been served, so it is charged its hold.
    assert row.status == "error"
    assert row.cost is not None
    assert row.cost > 0
    assert _reserved(db_session_factory) == 0


def test_an_unsealed_refusal_of_the_deployments_key_is_a_424(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    relay.sealed, relay.status_code, relay.usage_trailer = False, 401, None

    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert response.status_code == 424
    assert b"sealed" not in response.content
    [row] = _rows(db_session_factory)
    assert row.cost is None
    assert _reserved(db_session_factory) == 0


def test_the_key_rotation_answer_is_relayed_so_the_client_can_attest_again(
    client: TestClient, relay: FakeRelay, api_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    problem = b'{"type": "urn:ietf:params:ehbp:error:key-config", "title": "key configuration mismatch"}'
    relay.sealed, relay.status_code, relay.usage_trailer = False, 422, None
    relay.content_type, relay.chunks = "application/problem+json", (problem,)

    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert response.status_code == 422
    assert response.headers["content-type"].startswith("application/problem+json")
    assert response.content == problem
    assert relay.forgot_attestations
    [row] = _rows(db_session_factory)
    assert row.cost is None
    assert _reserved(db_session_factory) == 0


def test_another_unsealed_problem_is_not_relayed(
    client: TestClient, relay: FakeRelay, api_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    relay.sealed, relay.status_code, relay.usage_trailer = False, 422, None
    relay.content_type = "application/problem+json"
    relay.chunks = (b'{"type": "about:blank", "detail": "account acct_123 is over its quota"}',)

    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert response.status_code == 502
    assert b"acct_123" not in response.content
    [row] = _rows(db_session_factory)
    assert row.cost is None


def test_a_sealed_refusal_says_its_reason_is_with_the_client(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    relay.status_code, relay.usage_trailer = 400, None

    client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    [row] = _rows(db_session_factory)
    assert row.error_message is not None
    assert "encrypted for the client" in row.error_message


def test_an_unexpected_failure_after_the_hold_releases_it(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    relay.crash = UnicodeError("label too long")

    with pytest.raises(UnicodeError):
        client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert _reserved(db_session_factory) == 0


def test_the_relay_refuses_where_the_organization_does_not_allow_private_inference(
    client: TestClient, relay: FakeRelay, api_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from gateway.services.tenancy import OrganizationService

    async def refuse(self: OrganizationService, **_: Any) -> str:
        return "Private inference is turned off for this organization"

    monkeypatch.setattr(OrganizationService, "private_inference_refusal", refuse)

    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert response.status_code == 403
    assert response.headers.get("otari-error-code") == "private_inference_not_allowed"
    assert relay.sent == []


def test_an_oversized_body_is_refused_before_it_is_read(
    client: TestClient, relay: FakeRelay, api_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client.app.state.config, "tinfoil_max_request_bytes", 64)  # type: ignore[attr-defined]

    response = client.post(
        f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT * 4, headers=_headers(api_key_header)
    )

    assert response.status_code == 413
    assert relay.sent == []


def test_a_request_tinfoil_received_and_never_answered_is_charged_its_hold(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    relay.crash = TinfoilAnswerLostError(
        "inference.tinfoil.sh sent no response: TimeoutError", enclave=ENCLAVE_EVIDENCE
    )

    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert response.status_code == 504
    [row] = _rows(db_session_factory)
    assert row.status == "error"
    assert row.cost is not None
    assert row.cost > 0
    # No answer came back encrypted, so nothing proves the request was: the row claims no TEE.
    assert row.enclave_attestation is None
    assert _reserved(db_session_factory) == 0


def test_an_attestation_question_for_another_enclave_is_a_400(client: TestClient) -> None:
    response = client.post(f"{API_ROOT}/tinfoil/attestation", json={"enclaveUrl": "https://example.com"})

    assert response.status_code == 400


def test_usage_reported_for_another_model_is_charged_its_hold(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    relay.usage_trailer = "prompt=1,completion=1,total=2,model=kimi-k3-1-pro"

    client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    [row] = _rows(db_session_factory)
    assert row.status == "error"
    assert row.error_message == "Tinfoil reported usage for another model; charged the reservation"
    assert row.cost is not None
    assert row.cost > Decimal("0.00001")
    assert _reserved(db_session_factory) == 0


@pytest.mark.parametrize("nonce", ["", "x", "ab" * 31])
def test_a_malformed_nonce_counts_as_unencrypted_everywhere(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
    nonce: str,
) -> None:
    relay.sealed, relay.status_code, relay.usage_trailer = False, 500, None
    send = relay.send

    async def with_nonce(*args: Any, **kwargs: Any) -> RelayedResponse:
        response = await send(*args, **kwargs)
        response.headers.append(("ehbp-response-nonce", nonce))
        return response

    monkeypatch.setattr(relay, "send", with_nonce)

    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    # Answered by something that never decrypted the request: not relayed, and refunded.
    assert response.status_code == 502
    [row] = _rows(db_session_factory)
    assert row.cost is None
    assert row.enclave_attestation is None
    assert _reserved(db_session_factory) == 0


def test_the_attestation_endpoint_answers_json_or_a_fixed_502(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers = iter([(200, "text/html", b'{"domain": "inference.tinfoil.sh"}'), (503, "text/html", b"<h1>down</h1>")])

    async def attestation(self: Any, body: bytes | None) -> tuple[int, str | None, bytes]:
        return next(answers)

    monkeypatch.setattr(TinfoilRelay, "attestation", attestation)

    served = client.get(f"{API_ROOT}/tinfoil/attestation")
    down = client.get(f"{API_ROOT}/tinfoil/attestation")

    assert served.status_code == 200
    assert served.headers["content-type"] == "application/json"
    assert served.headers["content-security-policy"] == "sandbox"
    assert down.status_code == 502
    assert b"<h1>" not in down.content


def _post(client: TestClient, api_key_header: dict[str, str], **extra: str) -> Any:
    return client.post(
        f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header, **extra)
    )


def test_tinfoils_other_costs_are_added_to_a_priced_request(
    client: TestClient, relay: FakeRelay, api_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    relay.usage_trailer = "prompt=1000,completion=2000,other_cost_usd=0.5"

    _post(client, api_key_header)

    [row] = _rows(db_session_factory)
    assert row.cost == Decimal("0.505")


def test_a_search_with_no_price_is_charged_at_least_tinfoils_cost(
    client: TestClient, relay: FakeRelay, api_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    relay.usage_trailer = "prompt=1000,completion=2000,web_search_calls=2,cost_usd=0.9"

    _post(client, api_key_header)

    [row] = _rows(db_session_factory)
    assert row.cost == Decimal("0.9")
    assert row.tool_cost == Decimal(0)
    assert (row.billing_meters or {})["tools"]["web_search"]["billed"] == 1


def test_a_search_is_billed_once_at_the_operators_rate_beside_the_tokens(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    master_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
) -> None:
    priced = client.post(
        f"{API_ROOT}/pricing",
        json={"model_key": "tinfoil:web_search", "input_price_per_million": 20_000.0, "output_price_per_million": 0.0},
        headers=master_key_header,
    )
    assert priced.status_code == 200, priced.text
    relay.usage_trailer = "prompt=1000,completion=2000,web_search_calls=3,other_cost_usd=0.5,cost_usd=9"

    _post(client, api_key_header)

    [row] = _rows(db_session_factory)
    # 1000 * $1/M + 2000 * $2/M for the tokens, Tinfoil's other costs, and one search at $0.02.
    assert row.cost == Decimal("0.525")
    assert row.tool_cost == Decimal("0.02")
    assert (row.billing_meters or {})["tools"]["web_search"]["billed"] == 1
    [line] = [entry for entry in (row.pricing_breakdown or []) if entry.get("label") == "tinfoil:web_search"]
    assert (line["units"], line["cost"]) == (1, 0.02)


def test_a_connection_lost_while_pricing_a_search_still_charges_tinfoils_cost(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def lose_the_connection(db: AsyncSession, *args: Any, **kwargs: Any) -> None:
        await db.execute(text("SELECT pg_terminate_backend(pg_backend_pid())"))

    monkeypatch.setattr(tinfoil, "price_tool_calls", lose_the_connection)
    relay.usage_trailer = "prompt=1000,completion=2000,web_search_calls=1,cost_usd=0.9"

    _post(client, api_key_header)

    [row] = _rows(db_session_factory)
    assert (row.status, row.cost, row.tool_cost) == ("success", Decimal("0.9"), None)
    assert (row.billing_meters or {})["tools"]["web_search"]["billed"] == 1
    assert _reserved(db_session_factory) == 0


def test_a_request_that_did_not_search_has_no_tool_charge(
    client: TestClient, relay: FakeRelay, api_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    relay.usage_trailer = "prompt=1000,completion=2000,web_search_calls=0,cost_usd=0.9"

    _post(client, api_key_header)

    [row] = _rows(db_session_factory)
    assert row.cost == Decimal("0.005")
    assert row.tool_cost == Decimal(0)
    assert "tools" not in (row.billing_meters or {})


def test_a_request_settles_its_total_tokens(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settled: list[int] = []
    reconcile = budgets.reconcile_reservation

    async def spy(*args: Any, **kwargs: Any) -> None:
        settled.append(kwargs["actual_tokens"])
        await reconcile(*args, **kwargs)

    monkeypatch.setattr(tinfoil, "reconcile_reservation", spy)

    _post(client, api_key_header)
    _rows(db_session_factory)

    assert settled == [3000]


def test_the_enclaves_other_headers_never_reach_the_client(
    client: TestClient, relay: FakeRelay, api_key_header: dict[str, str]
) -> None:
    relay.extra_headers = [("set-cookie", "session=tinfoil"), ("x-tinfoil-account", "acct_123")]
    relay.usage_header = "prompt=1,completion=1"

    response = _post(client, api_key_header)

    assert "set-cookie" not in response.headers
    assert "x-tinfoil-account" not in response.headers
    assert "x-tinfoil-usage-metrics" not in response.headers
    assert response.headers["ehbp-response-nonce"] == "ab" * 32


def test_a_request_belonging_to_no_organization_is_refused(
    client: TestClient, relay: FakeRelay, api_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_organization(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(tinfoil, "organization_for_workspace_id", no_organization)

    response = _post(client, api_key_header)

    assert response.status_code == 403
    assert response.headers["Otari-Error-Code"] == "private_inference_not_allowed"
    assert relay.sent == []


def test_the_answer_must_end_before_its_hold_may_be_reclaimed(
    client: TestClient, relay: FakeRelay, api_key_header: dict[str, str], test_config: GatewayConfig
) -> None:
    before = time.monotonic()

    _post(client, api_key_header)

    ttl = test_config.budget_reservation_ttl_sec
    [deadline] = relay.deadlines
    assert deadline is not None
    assert before < deadline <= time.monotonic() + ttl - min(30.0, ttl / 4)


def test_an_answer_with_two_nonces_counts_as_unencrypted(
    client: TestClient, relay: FakeRelay, api_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    relay.extra_headers = [("ehbp-response-nonce", "cd" * 32)]

    response = _post(client, api_key_header)

    assert response.status_code == 502
    assert b"sealed" not in response.content


def test_a_key_rotation_answer_that_breaks_off_is_not_relayed(
    client: TestClient, relay: FakeRelay, api_key_header: dict[str, str]
) -> None:
    relay.sealed, relay.status_code, relay.usage_trailer = False, 422, None
    relay.content_type, relay.cut_off = "application/problem+json", True
    relay.chunks = (b'{"type": "urn:ietf:params:ehbp:error:key-config"}',)

    response = _post(client, api_key_header)

    assert response.status_code == 502
    assert not relay.forgot_attestations


def test_a_missing_model_header_says_so(client: TestClient, relay: FakeRelay, api_key_header: dict[str, str]) -> None:
    response = _post(client, api_key_header, **{"X-Tinfoil-Model": ""})

    assert response.status_code == 400
    assert response.json()["detail"] == tinfoil._MISSING_MODEL_DETAIL


class _Abandoned(BaseException):
    """Not an ``Exception``: what a cancellation or a shutdown looks like to the route."""


@pytest.mark.parametrize("delivered", [True, False])
def test_a_request_abandoned_mid_send_is_charged_only_once_it_was_written(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    db_session_factory: Callable[[], Session],
    delivered: bool,
) -> None:
    settled: list[str] = []

    async def reconcile(*args: Any, **kwargs: Any) -> None:
        settled.append("charged")

    async def refund(*args: Any, **kwargs: Any) -> None:
        settled.append("refunded")

    monkeypatch.setattr(tinfoil, "reconcile_reservation", reconcile)
    monkeypatch.setattr(tinfoil, "refund_reservation", refund)
    abandoned = _Abandoned()
    if delivered:
        abandoned.tinfoil_delivered = True  # type: ignore[attr-defined]
    relay.crash = abandoned

    app = client._transport.app  # type: ignore[attr-defined]

    async def surviving(scope: Any, receive: Any, send: Any) -> None:
        # The route settles and re-raises; this stands in for the server the abandonment ends at.
        try:
            await app(scope, receive, send)
        except _Abandoned:
            await send({"type": "http.response.start", "status": 499, "headers": []})
            await send({"type": "http.response.body", "body": b""})

    # The same client, so its event loop and database pool stay the app's own.
    monkeypatch.setattr(client._transport, "app", surviving)
    response = _post(client, api_key_header)

    assert response.status_code == 499
    assert settled == (["charged"] if delivered else ["refunded"])
    if delivered:
        [row] = _rows(db_session_factory)
        assert row.status == "error"
        assert row.cost is not None
        assert row.cost > 0
        assert row.error_message == tinfoil._ABANDONED_DETAIL


def test_a_hosted_key_for_another_provider_never_reaches_tinfoil(
    client: TestClient, relay: FakeRelay, api_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from any_llm import LLMProvider

    async def another_provider(config: Any, port: Any, resolved: Any, **kwargs: Any) -> Any:
        return replace(resolved, provider=LLMProvider.OPENAI, kwargs={"api_key": "sk-openai-fleet"})

    monkeypatch.setattr(tinfoil, "serve_on_hosted_provider", another_provider)

    response = _post(client, api_key_header)

    assert response.status_code == 502
    assert relay.sent == []


def test_a_selector_that_resolves_to_another_model_is_refused(
    client: TestClient, relay: FakeRelay, api_key_header: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from gateway.services.provider_kwargs import resolve_provider_selector as resolve

    def elsewhere(*args: Any, **kwargs: Any) -> Any:
        return replace(resolve(*args, **kwargs), model="kimi-k3-1-pro")

    monkeypatch.setattr(tinfoil, "resolve_provider_selector", elsewhere)

    response = _post(client, api_key_header)

    assert response.status_code == 400
    assert relay.sent == []


def test_a_key_rotation_answer_without_framing_is_not_relayed(
    client: TestClient, relay: FakeRelay, api_key_header: dict[str, str]
) -> None:
    relay.sealed, relay.status_code, relay.usage_trailer = False, 422, None
    relay.content_type, relay.unframed = "application/problem+json", True
    relay.chunks = (b'{"type": "urn:ietf:params:ehbp:error:key-config"}',)

    response = _post(client, api_key_header)

    assert response.status_code == 502


class _RecordingTraceWriter:
    def __init__(self) -> None:
        self.writes: list[TraceWrite] = []

    def submit(self, trace: TraceWrite, *, truncated: int = 0) -> None:
        self.writes.append(trace)


def test_a_conversations_requests_share_its_session_and_their_traces_hold_no_content(
    client: TestClient,
    relay: FakeRelay,
    api_key_header: dict[str, str],
    db_session_factory: Callable[[], Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = cast(FastAPI, client.app)
    writer = _RecordingTraceWriter()
    monkeypatch.setattr(app.state, "trace_writer", writer)
    monkeypatch.setattr(app.state.config, "trace_capture_enabled", True)
    session = _headers(api_key_header, **{"Otari-Conversation-Id": "pi-session-1"})

    for _ in range(2):
        response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=session)
        assert response.status_code == 200

    rows = _rows(db_session_factory, expected=2)
    [label] = {row.source_label for row in rows}
    assert label is not None
    assert [write.trace_id for write in writer.writes] == [label, label]
    assert {write.session_source for write in writer.writes} == {"client"}
    spans = [span for write in writer.writes for span in write.spans]
    assert sorted(span.kind for span in spans) == ["llm", "llm", "step", "step"]
    assert all(span.content == {} for span in spans)
    assert all(write.content_generation is None for write in writer.writes)


def test_a_request_naming_no_session_is_labeled_with_none(
    client: TestClient, relay: FakeRelay, api_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    response = client.post(f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header))

    assert response.status_code == 200
    [row] = _rows(db_session_factory)
    assert row.source_label is None


def test_a_refused_request_keeps_its_session(
    client: TestClient, relay: FakeRelay, api_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    named = {"Otari-Conversation-Id": "pi-session-1"}
    served = client.post(
        f"{API_ROOT}/tinfoil/chat/completions", content=CIPHERTEXT, headers=_headers(api_key_header, **named)
    )
    refused = client.post(
        f"{API_ROOT}/tinfoil/chat/completions",
        content=CIPHERTEXT,
        headers=_headers(api_key_header, **named, **{"X-Tinfoil-Model": "no-such-model"}),
    )

    assert served.status_code == 200
    # Refused for having no price, through the relay's own refusal path.
    assert refused.status_code == 402
    rows = _rows(db_session_factory, expected=2)
    assert {row.status for row in rows} == {"success", "error"}
    [label] = {row.source_label for row in rows}
    assert label is not None


def test_a_request_refused_over_budget_records_why(
    client: TestClient, relay: FakeRelay, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    budget = client.post(f"{API_ROOT}/budgets", json={"max_budget": 0.000001}, headers=master_key_header).json()
    user = {"user_id": "broke", "budget_id": budget["budget_id"]}
    assert client.post(f"{API_ROOT}/users", json=user, headers=master_key_header).status_code == 200
    key = client.post(f"{API_ROOT}/keys", json={"key_name": "broke", "user_id": "broke"}, headers=master_key_header)

    response = client.post(
        f"{API_ROOT}/tinfoil/chat/completions",
        content=CIPHERTEXT,
        headers=_headers({"Authorization": f"Bearer {key.json()['key']}"}),
    )

    assert response.status_code == 403, response.text
    [row] = _rows(db_session_factory)
    assert (row.status, row.error_code) == ("error", BUDGET_EXCEEDED)
    assert relay.sent == []
