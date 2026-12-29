"""An endpoint serves only a provider any-llm flags for it: a catalog id lands on one that is, and a provider
that is not is refused by name, before anything is sent.
"""

import asyncio
import concurrent.futures
from collections.abc import Generator, Iterator
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from any_llm import LLMProvider
from any_llm.types.audio import Transcription
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.core.error_codes import ERROR_CODE_HEADER, UNSUPPORTED_ENDPOINT
from gateway.core.run_to_completion import run_to_completion
from gateway.models.routing import RoutingConfig
from gateway.ports.model_provider_port import HostedAccessDeniedError
from gateway.services import catalog as selectors
from gateway.services.budgets import refund_reservation as real_refund
from gateway.services.provider_kwargs import ResolvedProvider

from .conftest import ALL_KEY_SCOPES, build_test_client, shared_test_config

_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
_OVH = "ovhcloud:whisper-large-v3"
_OPENAI = "openai:whisper-large-v3"
_ID = "openai/whisper-large-v3"


@pytest.fixture
def ovhcloud_first() -> Iterator[None]:
    rows = [
        selectors.OfferingRow(_OVH, "ovhcloud", "ovhcloud", 0.1),
        selectors.OfferingRow(_OPENAI, "openai", "openai", 0.2),
    ]
    selectors.set_selector_index(selectors.build_selector_index(rows, {_ID: ("whisper-large-v3", (_OVH, _OPENAI))}))
    yield
    selectors.reset_selector_index()


def _transcribe(client: TestClient, headers: dict[str, str], model: str) -> Any:
    return client.post(
        f"{API_ROOT}/audio/transcriptions",
        files={"file": ("test.mp3", b"audio-data", "audio/mpeg")},
        data={"model": model},
        headers=headers,
    )


def test_a_catalog_id_is_transcribed_by_the_offering_that_can(
    client: TestClient, api_key_header: dict[str, str], ovhcloud_first: None
) -> None:
    with patch(
        "gateway.api.routes.audio.atranscription", new_callable=AsyncMock, return_value=Transcription(text="hi")
    ) as mock:
        response = _transcribe(client, api_key_header, _ID)

    assert response.status_code == 200
    assert mock.await_args is not None
    assert mock.await_args.kwargs["provider"] == LLMProvider.OPENAI


def test_a_provider_that_cannot_transcribe_is_refused_by_name(
    client: TestClient, api_key_header: dict[str, str], ovhcloud_first: None
) -> None:
    with patch("gateway.api.routes.audio.atranscription", new_callable=AsyncMock) as mock:
        response = _transcribe(client, api_key_header, _OVH)

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Provider 'ovhcloud' does not offer audio transcription through Otari. "
        "Choose another model from /api/v1/models."
    )
    mock.assert_not_awaited()


_SPEECH = {"model": "anthropic:claude-x", "input": "Hello", "voice": "alloy"}
_IMAGE = {"model": "anthropic:claude-x", "prompt": "a cat"}
_EMBEDDING = {"model": "anthropic:claude-x", "input": "hello"}
_RERANK = {"model": "openai:gpt-x", "query": "q", "documents": ["a", "b"]}


@pytest.mark.parametrize(
    ("path", "call", "target", "noun", "provider"),
    [
        ("audio/speech", {"json": _SPEECH}, "audio.aspeech", "speech generation", "anthropic"),
        ("images/generations", {"json": _IMAGE}, "images.aimage_generation", "image generation", "anthropic"),
        (
            "images/edits",
            {"data": _IMAGE, "files": {"image": ("cat.png", _PNG, "image/png")}},
            "images.aimage_edit",
            "image editing",
            "anthropic",
        ),
        ("embeddings", {"json": _EMBEDDING}, "embeddings.aembedding", "embeddings", "anthropic"),
        ("rerank", {"json": _RERANK}, "rerank.arerank", "reranking", "openai"),
    ],
)
def test_every_endpoint_refuses_a_provider_it_cannot_serve(
    client: TestClient,
    api_key_header: dict[str, str],
    path: str,
    call: dict[str, Any],
    target: str,
    noun: str,
    provider: str,
) -> None:
    with patch(f"gateway.api.routes.{target}", new_callable=AsyncMock) as mock:
        response = client.post(f"{API_ROOT}/{path}", headers=api_key_header, **call)

    assert response.status_code == 400
    assert response.json()["detail"] == (
        f"Provider '{provider}' does not offer {noun} through Otari. Choose another model from /api/v1/models."
    )
    mock.assert_not_awaited()


def _key(client: TestClient, master_key_header: dict[str, str], allowed_models: list[str]) -> dict[str, str]:
    minted = client.post(
        f"{API_ROOT}/keys",
        json={"key_name": "narrow", "scopes": ALL_KEY_SCOPES, "allowed_models": allowed_models},
        headers=master_key_header,
    )
    assert minted.status_code == 200, minted.text
    return {API_KEY_HEADER: f"Bearer {minted.json()['key']}"}


@pytest.mark.parametrize(
    ("allowed", "status_code", "provider"),
    [
        (["ovhcloud:*", "openai:*"], 200, LLMProvider.OPENAI),
        (["ovhcloud:*"], 403, None),
        (["together:*"], 403, None),
        ([], 403, None),
    ],
)
def test_a_key_is_only_ever_sent_to_an_offering_it_may_use(
    client: TestClient,
    master_key_header: dict[str, str],
    ovhcloud_first: None,
    allowed: list[str],
    status_code: int,
    provider: LLMProvider | None,
) -> None:
    headers = _key(client, master_key_header, allowed)
    with patch(
        "gateway.api.routes.audio.atranscription", new_callable=AsyncMock, return_value=Transcription(text="hi")
    ) as mock:
        response = _transcribe(client, headers, _ID)

    assert response.status_code == status_code, response.text
    if provider is None:
        mock.assert_not_awaited()
    else:
        assert mock.await_args is not None
        assert mock.await_args.kwargs["provider"] == provider


@pytest.fixture
def strict_client(postgres_url: str) -> Generator[TestClient]:
    """Priced strictly, so a request that reached the pricing gate would be refused 402."""
    config = GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        host="127.0.0.1",
        port=8000,
        auto_migrate=False,
        require_pricing=True,
        default_pricing=False,
        model_discovery=False,
        providers={"anthropic": {"api_key": "sk-test"}},
        aliases={"house-voice": "anthropic:claude-x"},
        routing=RoutingConfig.model_validate(
            {"policies": {"voice-policy": {"select": [{"default": "anthropic:claude-x"}]}}}
        ),
    )
    yield from build_test_client(config)


@pytest.mark.parametrize(
    ("model", "names_the_provider"),
    [("anthropic:claude-x", True), ("house-voice", False), ("voice-policy", False)],
)
def test_the_refusal_comes_before_pricing_and_hides_the_provider_behind_an_alias_or_policy(
    strict_client: TestClient, master_key_header: dict[str, str], model: str, names_the_provider: bool
) -> None:
    strict_client.post(f"{API_ROOT}/users", json={"user_id": "u"}, headers=master_key_header)
    with patch("gateway.api.routes.audio.aspeech", new_callable=AsyncMock) as mock:
        response = strict_client.post(
            f"{API_ROOT}/audio/speech",
            json={"model": model, "input": "Hello", "voice": "alloy", "user": "u"},
            headers=master_key_header,
        )

    # An unpriced model would be refused 402 once it reached the pricing gate.
    assert response.status_code == 400, response.text
    assert response.headers[ERROR_CODE_HEADER] == UNSUPPORTED_ENDPOINT
    detail = response.json()["detail"]
    assert ("anthropic" in detail) is names_the_provider
    if not names_the_provider:
        assert detail.startswith(f"The provider behind model '{model}' does not offer speech generation")
    mock.assert_not_awaited()

    (row,) = strict_client.get(f"{API_ROOT}/usage", params={"status": "error"}, headers=master_key_header).json()
    assert row["status_code"] == 400
    assert row["error_message"] == detail


def test_the_refusal_runs_under_run_to_completion(client: TestClient, api_key_header: dict[str, str]) -> None:
    """Proves the refusal is shielded the way the provider-error path is; it does not cancel a request."""
    shielded: list[str] = []

    async def spy(work: Any) -> Any:
        shielded.append(work.__name__)
        return await run_to_completion(work)

    with patch("gateway.api.routes._passthrough.run_to_completion", spy):
        response = client.post(f"{API_ROOT}/embeddings", json=_EMBEDDING, headers=api_key_header)

    assert response.status_code == 400
    assert shielded.count("_refuse") == 1


@pytest.fixture
def hosted_client(postgres_url: str) -> Generator[TestClient]:
    """Declares no provider, so a request is served on the hosted credential the port supplies."""
    yield from build_test_client(shared_test_config(postgres_url, {}))


def _hosted(provider: LLMProvider) -> AsyncMock:
    return AsyncMock(
        side_effect=lambda _config, _port, resolved, **_: ResolvedProvider(
            instance=resolved.instance,
            provider=provider,
            model=resolved.model,
            kwargs={"api_key": "hosted"},
            alias=resolved.alias,
            deployment_paid=True,
        )
    )


def test_a_hosted_provider_without_the_endpoint_is_refused_before_funds_are_taken(
    hosted_client: TestClient, master_key_header: dict[str, str]
) -> None:
    admit = AsyncMock()
    with (
        patch("gateway.api.routes._passthrough.serve_on_hosted_provider", _hosted(LLMProvider("ovhcloud"))),
        patch("gateway.api.routes._passthrough.admit_deployment_paid", admit),
        patch("gateway.api.routes.audio.atranscription", new_callable=AsyncMock) as mock,
    ):
        response = _transcribe(hosted_client, _key(hosted_client, master_key_header, ["ovhcloud:*"]), _OVH)

    assert response.status_code == 400, response.text
    assert response.headers[ERROR_CODE_HEADER] == UNSUPPORTED_ENDPOINT
    assert "'ovhcloud' does not offer audio transcription" in response.json()["detail"]
    admit.assert_not_awaited()
    mock.assert_not_awaited()


def test_a_hosted_upstream_with_the_endpoint_serves_though_the_name_in_front_has_none(
    hosted_client: TestClient, master_key_header: dict[str, str]
) -> None:
    with (
        patch("gateway.api.routes._passthrough.serve_on_hosted_provider", _hosted(LLMProvider.OPENAI)),
        patch(
            "gateway.api.routes.audio.atranscription", new_callable=AsyncMock, return_value=Transcription(text="hi")
        ) as mock,
    ):
        response = _transcribe(hosted_client, _key(hosted_client, master_key_header, ["ovhcloud:*"]), _OVH)

    assert response.status_code == 200, response.text
    assert mock.await_args is not None
    assert mock.await_args.kwargs["provider"] == LLMProvider.OPENAI


def test_the_final_authorization_reads_the_key_allow_list_again(
    client: TestClient, api_key_header: dict[str, str]
) -> None:
    """Routing uses the list read first; a narrowing committed since must still refuse before anything is sent."""
    reads = [None, ["anthropic:*"]]
    with (
        patch("gateway.api.routes._passthrough.resolve_request_allowlist", AsyncMock(side_effect=reads)),
        patch("gateway.api.routes.embeddings.aembedding", new_callable=AsyncMock) as mock,
    ):
        response = client.post(
            f"{API_ROOT}/embeddings",
            json={"model": "openai:text-embedding-3-small", "input": "hello"},
            headers=api_key_header,
        )

    assert response.status_code == 403, response.text
    assert response.json()["code"] == "model_not_allowed"
    mock.assert_not_awaited()


def test_a_hosted_upstream_without_the_endpoint_is_refused_though_the_name_in_front_has_it(
    hosted_client: TestClient, master_key_header: dict[str, str]
) -> None:
    admit = AsyncMock()
    with (
        patch("gateway.api.routes._passthrough.serve_on_hosted_provider", _hosted(LLMProvider("ovhcloud"))),
        patch("gateway.api.routes._passthrough.admit_deployment_paid", admit),
        patch("gateway.api.routes.audio.atranscription", new_callable=AsyncMock) as mock,
    ):
        response = _transcribe(hosted_client, _key(hosted_client, master_key_header, ["openai:*"]), "openai:whisper-1")

    assert response.status_code == 400, response.text
    assert response.headers[ERROR_CODE_HEADER] == UNSUPPORTED_ENDPOINT
    admit.assert_not_awaited()
    mock.assert_not_awaited()


def _hosted_lookup_failing(failure: BaseException) -> Any:
    async def failing(*_args: Any, **_kwargs: Any) -> None:
        raise failure

    return failing


def _spy_refunds() -> tuple[list[object], Any]:
    completed: list[object] = []

    async def refund(db: Any, reservation: Any) -> None:
        await real_refund(db, reservation)
        completed.append(reservation)

    return completed, refund


def test_a_request_canceled_during_the_hosted_lookup_gives_its_reservation_back(
    hosted_client: TestClient, master_key_header: dict[str, str]
) -> None:
    completed, refund = _spy_refunds()
    headers = _key(hosted_client, master_key_header, ["ovhcloud:*"])
    with (
        patch(
            "gateway.api.routes._passthrough.serve_on_hosted_provider", _hosted_lookup_failing(asyncio.CancelledError())
        ),
        patch("gateway.api.routes._passthrough.refund_reservation", refund),
        patch("gateway.api.routes.audio.atranscription", new_callable=AsyncMock) as mock,
        pytest.raises(concurrent.futures.CancelledError),
    ):
        _transcribe(hosted_client, headers, _OVH)

    assert len(completed) == 1
    mock.assert_not_awaited()


def test_a_hosted_denial_found_while_checking_the_endpoint_is_answered_by_the_dispatch(
    hosted_client: TestClient, master_key_header: dict[str, str]
) -> None:
    """The lookup's own refusal is left to the dispatch, which still holds the key the request was admitted with."""
    headers = _key(hosted_client, master_key_header, ["ovhcloud:*"])
    with (
        patch(
            "gateway.api.routes._passthrough.serve_on_hosted_provider",
            _hosted_lookup_failing(HostedAccessDeniedError("no")),
        ),
        patch("gateway.api.routes.audio.atranscription", new_callable=AsyncMock) as mock,
    ):
        response = _transcribe(hosted_client, headers, _OVH)

    assert response.status_code == 403, response.text
    assert response.headers[ERROR_CODE_HEADER] == "model_not_allowed"
    mock.assert_not_awaited()


def test_a_database_error_in_the_hosted_lookup_ends_the_request_and_gives_its_reservation_back(
    hosted_client: TestClient, master_key_header: dict[str, str]
) -> None:
    completed, refund = _spy_refunds()
    headers = _key(hosted_client, master_key_header, ["ovhcloud:*"])
    with (
        patch(
            "gateway.api.routes._passthrough.serve_on_hosted_provider",
            _hosted_lookup_failing(OperationalError("select 1", {}, Exception("down"))),
        ),
        patch("gateway.api.routes._passthrough.refund_reservation", refund),
        patch("gateway.api.routes.audio.atranscription", new_callable=AsyncMock) as mock,
        pytest.raises(OperationalError),
    ):
        _transcribe(hosted_client, headers, _OVH)

    assert len(completed) == 1
    mock.assert_not_awaited()
