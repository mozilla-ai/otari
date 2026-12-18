"""A caller's id for provider-side state never rides on a credential the deployment owns, end to end.

A provider container id names an execution environment and its files on the
provider account that minted it, as a stored response, conversation or input
item id names state on it. The deployment's own account is shared by every
organization it serves, so a candidate served on it is refused an id the
caller picked. A probe overlay serves ``openai`` on the deployment's key; the configured
``anthropic`` and ``azureopenai`` keys are the caller's own, which is a native
Responses provider, so a plan is served there natively once it is passed over.
"""

import itertools
import sys
from collections.abc import Generator
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from any_llm.types.messages import MessageResponse, MessageUsage, TextBlock
from fastapi import status
from fastapi.testclient import TestClient
from openai.types.responses import Response, ResponseUsage
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails

from gateway.core.config import API_KEY_HEADER, API_ROOT, GatewayConfig
from gateway.models.routing import RoutingConfig

from .conftest import build_test_client

MODULE = "probe_container_fleet"
PROBE_BOOTSTRAP = """
from gateway.container import Container
from gateway.ports.model_provider_port import HostedCredential, ModelProviderPort


class Fleet:
    def __init__(self, session):
        del session

    async def resolve_hosted_credential(self, *, organization_id, workspace_id, provider, model):
        if provider != "openai":
            return None
        return HostedCredential(api_key="fleet-key", api_base=None, response_provider="openai")

    async def get_hosted_models(self, *, organization_id):
        return {"openai": None}


def register(container: Container) -> None:
    container.bind(ModelProviderPort, Fleet)
"""
MASTER = {API_KEY_HEADER: "Bearer test-master-key"}
FLEET = "openai:gpt-4o"
OWN = "anthropic:claude-opus-4"
NATIVE = "azureopenai:gpt-4o"
REFUSED = "container cannot be used on this route"
_REFERENCE = {"type": "container_reference", "container_id": "cntr_abc"}

_NAMES = (f"{MODULE}_{n}" for n in itertools.count())


@pytest.fixture(autouse=True)
def _no_ambient_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's own shell key would credential the ladder and skip the fleet."""
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def client(
    postgres_url: str, clean_database: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[TestClient]:
    name = next(_NAMES)
    (tmp_path / f"{name}.py").write_text(PROBE_BOOTSTRAP)
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(name, None)
    config = GatewayConfig(
        database_url=postgres_url,
        master_key="test-master-key",
        auto_migrate=False,
        require_pricing=False,
        model_discovery=False,
        providers={
            "anthropic": {"api_key": "sk-own"},
            "azureopenai": {
                "api_key": "sk-azure",
                "api_version": "2024-10-21",
                "api_base": "https://own.openai.azure.com",
            },
        },
        routing=RoutingConfig.model_validate(
            {"policies": {"fleet_first": {"select": [{"default": FLEET}], "on_failure": [NATIVE]}}}
        ),
        bootstrap=f"{name}:register",
    )
    try:
        yield from build_test_client(config)
    finally:
        sys.modules.pop(name, None)


def _message() -> MessageResponse:
    return MessageResponse(
        id="msg_test",
        type="message",
        role="assistant",
        model="claude-opus-4",
        content=[TextBlock(type="text", text="ok", citations=None)],
        stop_reason=cast(Any, "end_turn"),
        stop_sequence=None,
        usage=MessageUsage(input_tokens=5, output_tokens=2),
    )


def _response() -> Response:
    return Response(
        id="resp_test",
        created_at=0.0,
        model="gpt-4o",
        object="response",
        status=cast(Any, "completed"),
        output=[],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
        usage=ResponseUsage(
            input_tokens=5,
            input_tokens_details=InputTokensDetails(cached_tokens=0, cache_write_tokens=0),
            output_tokens=2,
            output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
            total_tokens=7,
        ),
        error=None,
        incomplete_details=None,
        instructions=None,
        metadata=None,
        temperature=None,
        top_p=None,
    )


def _messages(client: TestClient, model: str, container: str | None, *, stream: bool = False) -> tuple[Any, AsyncMock]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 16,
        "stream": stream,
    }
    if container is not None:
        body["container"] = container
    provider = AsyncMock(return_value=_message())
    with patch("gateway.api.routes.messages.amessages", new=provider):
        response = client.post(f"{API_ROOT}/messages", json={**body, "metadata": {"user_id": "u1"}}, headers=MASTER)
    return response, provider


def _responses(client: TestClient, container: object = None, **fields: Any) -> tuple[Any, AsyncMock]:
    body: dict[str, Any] = {"model": "openai:gpt-4o", "input": "Hi", "user": "u1", **fields}
    if container is not None:
        body["tools"] = [{"type": "code_interpreter", "container": container}]
    provider = AsyncMock(return_value=_response())
    with patch("gateway.api.routes.responses.aresponses", new=provider):
        response = client.post(f"{API_ROOT}/responses", json=body, headers=MASTER)
    return response, provider


def _forwarded_input(provider: AsyncMock) -> list[Any]:
    """The first turn's input as the provider was sent it, through the typed field or the raw body."""
    kwargs = provider.call_args.kwargs
    extra_body = kwargs.get("extra_body") or {}
    return list(extra_body.get("input") or kwargs.get("input_data") or [])


@pytest.fixture(autouse=True)
def _user(client: TestClient) -> None:
    assert client.post(f"{API_ROOT}/users", json={"user_id": "u1"}, headers=MASTER).status_code == 200


def test_a_container_id_is_refused_on_the_deployments_credential(client: TestClient) -> None:
    response, provider = _messages(client, FLEET, "container_abc")

    assert response.status_code == status.HTTP_400_BAD_REQUEST, response.text
    assert REFUSED in response.text
    provider.assert_not_called()


def test_a_streamed_container_id_is_refused_on_the_deployments_credential(client: TestClient) -> None:
    response, provider = _messages(client, FLEET, "container_abc", stream=True)

    assert response.status_code == status.HTTP_400_BAD_REQUEST, response.text
    assert REFUSED in response.text
    provider.assert_not_called()


def test_a_request_with_no_container_is_served_on_the_deployments_credential(client: TestClient) -> None:
    # OpenAI's own API answers Messages requests through the Responses bridge.
    bridged = AsyncMock(return_value=_response())
    with patch("gateway.services.inference._messages_responses_bridge.aresponses", new=bridged):
        response, _ = _messages(client, FLEET, None)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert bridged.call_args.kwargs["api_key"] == "fleet-key"


def test_a_container_id_reaches_the_callers_own_credential(client: TestClient) -> None:
    response, provider = _messages(client, OWN, "container_abc")

    assert response.status_code == status.HTTP_200_OK, response.text
    assert provider.call_args.kwargs["api_key"] == "sk-own"
    assert provider.call_args.kwargs["container"] == "container_abc"


def test_a_plan_passes_over_the_deployments_credential_for_the_callers_own(client: TestClient) -> None:
    response, provider = _messages(client, "fleet_first", "container_abc")

    assert response.status_code == status.HTTP_200_OK, response.text
    # Each attempt calls its own provider, so the fleet's refusal never shows here: this proves the own key is
    # served with the container it asked for.
    assert [call.kwargs["api_key"] for call in provider.call_args_list] == ["sk-azure"]
    assert provider.call_args.kwargs["container"] == "container_abc"


def test_a_code_interpreter_container_id_is_refused_on_the_deployments_credential(client: TestClient) -> None:
    response, provider = _responses(client, "cntr_abc")

    assert response.status_code == status.HTTP_400_BAD_REQUEST, response.text
    assert REFUSED in response.text
    provider.assert_not_called()


def test_a_fresh_code_interpreter_container_is_served_on_the_deployments_credential(client: TestClient) -> None:
    response, provider = _responses(client, {"type": "auto"})

    assert response.status_code == status.HTTP_200_OK, response.text
    assert provider.call_args.kwargs["api_key"] == "fleet-key"


@pytest.mark.parametrize(
    ("fields", "field"),
    [
        ({"previous_response_id": "resp_abc"}, "previous_response_id"),
        ({"conversation": "conv_abc"}, "conversation"),
        ({"conversation": {"id": "conv_abc"}}, "conversation"),
        ({"input": [{"type": "item_reference", "id": "msg_abc"}]}, "item_reference"),
    ],
    ids=["previous-response", "conversation", "conversation-object", "item-reference"],
)
def test_a_stored_state_id_is_refused_on_the_deployments_credential(
    client: TestClient, fields: dict[str, Any], field: str
) -> None:
    response, provider = _responses(client, **fields)

    assert response.status_code == status.HTTP_400_BAD_REQUEST, response.text
    assert f"{field} cannot be used on this route" in response.text
    provider.assert_not_called()


def test_a_streamed_stored_state_id_is_refused_on_the_deployments_credential(client: TestClient) -> None:
    response, provider = _responses(client, previous_response_id="resp_abc", stream=True)

    assert response.status_code == status.HTTP_400_BAD_REQUEST, response.text
    assert "previous_response_id cannot be used on this route" in response.text
    provider.assert_not_called()


def test_a_replayed_shell_call_is_served_on_the_deployments_credential_without_its_environment(
    client: TestClient,
) -> None:
    """Turn two echoes turn one back, environment and all, which is the way OpenAI documents continuing a turn."""
    shell_call = {"type": "shell_call", "call_id": "call_1", "action": {"commands": ["ls"]}, "environment": _REFERENCE}
    response, provider = _responses(client, input=[{"type": "message", "role": "user", "content": "Hi"}, shell_call])

    assert response.status_code == status.HTTP_200_OK, response.text
    assert provider.call_args.kwargs["api_key"] == "fleet-key"
    forwarded = _forwarded_input(provider)
    assert forwarded[1] == {"type": "shell_call", "call_id": "call_1", "action": {"commands": ["ls"]}}


def test_a_replayed_shell_call_is_served_natively_on_a_plan(client: TestClient) -> None:
    # The fallback is served on the fleet and natively, so an attempt that reached it has passed the check.
    shell_call = {"type": "shell_call", "call_id": "call_1", "action": {"commands": ["ls"]}, "environment": _REFERENCE}
    body = {"model": "fleet_first", "input": [shell_call], "user": "u1"}
    provider = AsyncMock(return_value=_response())
    with patch("gateway.api.routes.responses.aresponses", new=provider):
        response = client.post(f"{API_ROOT}/responses", json=body, headers=MASTER)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert [call.kwargs["api_key"] for call in provider.call_args_list] == ["fleet-key"]
    assert _forwarded_input(provider)[0] == {"type": "shell_call", "call_id": "call_1", "action": {"commands": ["ls"]}}


def test_a_replayed_shell_call_in_the_raw_body_is_still_stripped(client: TestClient) -> None:
    """A Codex turn sends its input in the raw body, which is a second copy to strip."""
    shell_call = {"type": "shell_call", "call_id": "call_1", "action": {"commands": ["ls"]}, "environment": _REFERENCE}
    raw = [{**shell_call, "internal_chat_message_metadata_passthrough": {"turn": 2}}]
    body = {"model": "openai:gpt-4o", "input": raw, "user": "u1", "client_metadata": {"turn": "2"}}
    provider = AsyncMock(return_value=_response())
    with patch("gateway.api.routes.responses.aresponses", new=provider):
        response = client.post(f"{API_ROOT}/responses", json=body, headers=MASTER)

    assert response.status_code == status.HTTP_200_OK, response.text
    # Turn two is sent both ways the route carries it, and the environment is off each copy.
    assert provider.call_args.kwargs["input_data"] == [
        {"type": "shell_call", "call_id": "call_1", "action": {"commands": ["ls"]}}
    ]
    assert _forwarded_input(provider) == [
        {
            "type": "shell_call",
            "call_id": "call_1",
            "action": {"commands": ["ls"]},
            "internal_chat_message_metadata_passthrough": {"turn": 2},
        }
    ]


def test_a_replayed_interpreter_call_is_served_on_the_deployments_credential_with_the_container_it_names(
    client: TestClient,
) -> None:
    """The item's ``container_id`` is required by the provider's schema, so it is forwarded as sent."""
    call = {
        "type": "code_interpreter_call",
        "id": "ci_abc",
        "call_id": "call_1",
        "code": "print(1)",
        "container_id": "cntr_abc",
        "status": "completed",
    }
    response, provider = _responses(client, input=[call])

    assert response.status_code == status.HTTP_200_OK, response.text
    assert _forwarded_input(provider) == [call]


def test_a_shell_tool_container_reference_is_refused_on_the_deployments_credential(client: TestClient) -> None:
    shell = {"type": "shell", "environment": _REFERENCE}
    response, provider = _responses(client, tools=[shell])

    assert response.status_code == status.HTTP_400_BAD_REQUEST, response.text
    assert REFUSED in response.text
    provider.assert_not_called()


def test_a_shell_tool_auto_container_is_served_on_the_deployments_credential(client: TestClient) -> None:
    shell = {"type": "shell", "environment": {"type": "container_auto"}}
    response, provider = _responses(client, tools=[shell])

    assert response.status_code == status.HTTP_200_OK, response.text
    assert provider.call_args.kwargs["api_key"] == "fleet-key"


def test_a_shell_tool_mounting_raw_file_ids_is_refused_on_the_deployments_credential(client: TestClient) -> None:
    """A raw file id names a file on the account that minted it, which every workspace shares."""
    shell = {"type": "shell", "environment": {"type": "container_auto", "file_ids": ["file-abc"]}}
    response, provider = _responses(client, tools=[shell])

    assert response.status_code == status.HTTP_400_BAD_REQUEST, response.text
    assert REFUSED in response.text
    provider.assert_not_called()


def test_a_shell_tool_mounting_an_empty_file_list_is_served_on_the_deployments_credential(client: TestClient) -> None:
    shell = {"type": "shell", "environment": {"type": "container_auto", "file_ids": []}}
    response, provider = _responses(client, tools=[shell])

    assert response.status_code == status.HTTP_200_OK, response.text
    assert provider.call_args.kwargs["api_key"] == "fleet-key"


def test_a_shell_tool_mounting_a_skill_reference_is_refused_on_the_deployments_credential(
    client: TestClient,
) -> None:
    """A ``skill_reference`` names a skill stored on the account, so it reads another workspace's there."""
    environment = {"type": "container_auto", "skills": [{"type": "skill_reference", "skill_id": "skill-abc"}]}
    response, provider = _responses(client, tools=[{"type": "shell", "environment": environment}])

    assert response.status_code == status.HTTP_400_BAD_REQUEST, response.text
    assert REFUSED in response.text
    provider.assert_not_called()


def test_a_shell_tool_mounting_an_inline_skill_is_served_on_the_deployments_credential(client: TestClient) -> None:
    skill = {"type": "inline", "name": "review", "description": "Read a diff"}
    shell = {"type": "shell", "environment": {"type": "container_auto", "skills": [skill]}}
    response, provider = _responses(client, tools=[shell])

    assert response.status_code == status.HTTP_200_OK, response.text
    assert provider.call_args.kwargs["api_key"] == "fleet-key"


def test_a_shell_call_with_a_local_environment_is_served_on_the_deployments_credential(client: TestClient) -> None:
    shell_call = {
        "type": "shell_call",
        "call_id": "call_1",
        "action": {"commands": ["ls"]},
        "environment": {"type": "local"},
    }
    response, provider = _responses(client, input=[shell_call])

    assert response.status_code == status.HTTP_200_OK, response.text
    assert provider.call_args.kwargs["api_key"] == "fleet-key"


def test_a_request_with_no_stored_state_is_served_on_the_deployments_credential(client: TestClient) -> None:
    response, provider = _responses(client)

    assert response.status_code == status.HTTP_200_OK, response.text
    assert provider.call_args.kwargs["api_key"] == "fleet-key"
