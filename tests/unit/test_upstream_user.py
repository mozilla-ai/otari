"""The end-user identifier sent to providers, and the field each provider reads it from."""

import hashlib
import hmac
import json
import re
from typing import Any, cast
from unittest.mock import patch

import pytest
from any_llm import LLMProvider, acompletion
from pydantic import ValidationError

from gateway.api.routes import chat
from gateway.core.config import GatewayConfig
from gateway.services.inference import (
    UPSTREAM_USER_FIELD,
    UnidentifiedEndUserError,
    bind_upstream_user,
    chat_user_fields,
    end_user_identifier,
    messages_user_fields,
    responses_user_fields,
    upstream_user_identifier,
)

_KEY = "k" * 32

# Every any-llm provider, classified. A provider any-llm adds fails
# ``test_every_provider_is_classified`` until it is placed here, because sending
# ``user`` to an API that does not take it fails the call.
_FIELD_BY_PROVIDER: dict[LLMProvider, str | None] = {
    # Their chat APIs document ``user`` as an end-user id for abuse monitoring.
    LLMProvider.CEREBRAS: "user",
    LLMProvider.FIREWORKS: "user",
    LLMProvider.GROQ: "user",
    LLMProvider.OPENROUTER: "user",
    LLMProvider.XAI: "user",
    # any-llm sends it as DeepSeek's own ``user_id``.
    LLMProvider.DEEPSEEK: "user",
    LLMProvider.ANTHROPIC: "metadata",
    LLMProvider.AZUREANTHROPIC: "metadata",
    LLMProvider.VERTEXAIANTHROPIC: "metadata",
    LLMProvider.BEDROCK: "requestMetadata",
    # Gemini API documents a ``safety_identifier`` label for aggregators.
    LLMProvider.GEMINI: "labels",
    # Their chat APIs document ``safety_identifier`` and deprecate ``user``.
    LLMProvider.OPENAI: "safety_identifier",
    LLMProvider.AZUREOPENAI: "safety_identifier",
    LLMProvider.META: "safety_identifier",
    # The SDK any-llm calls has no ``user`` argument, so the call would fail.
    LLMProvider.COHERE: None,
    LLMProvider.HUGGINGFACE: None,
    LLMProvider.OLLAMA: None,
    LLMProvider.TOGETHER: None,
    # No end-user field on the provider's API.
    LLMProvider.LINER: None,
    LLMProvider.MISTRAL: None,
    LLMProvider.SARVAM: None,
    LLMProvider.VERDA: None,
    # Vertex AI documents ``labels`` for billing and reporting, not abuse monitoring.
    LLMProvider.VERTEXAI: None,
    # The operator's own model server: nobody upstream enforces a policy.
    LLMProvider.LLAMACPP: None,
    LLMProvider.LLAMAFILE: None,
    LLMProvider.LMSTUDIO: None,
    LLMProvider.SAGEMAKER: None,
    LLMProvider.VLLM: None,
    # Not checked: whether the API accepts ``user`` is unknown.
    LLMProvider.ATLASCLOUD: None,
    LLMProvider.AZURE: None,
    LLMProvider.CASCADIA: None,
    LLMProvider.DASHSCOPE: None,
    LLMProvider.DATABRICKS: None,
    LLMProvider.DEEPINFRA: None,
    LLMProvider.EDENAI: None,
    LLMProvider.GITHUB: None,
    LLMProvider.GMI: None,
    LLMProvider.INCEPTION: None,
    LLMProvider.KENARI: None,
    LLMProvider.LLAMA: None,
    LLMProvider.MINIMAX: None,
    LLMProvider.MOONSHOT: None,
    LLMProvider.MZAI: None,
    LLMProvider.NEBIUS: None,
    LLMProvider.NEOSANTARA: None,
    LLMProvider.PERPLEXITY: None,
    LLMProvider.PORTKEY: None,
    LLMProvider.QINIU: None,
    LLMProvider.REQUESTY: None,
    LLMProvider.SAMBANOVA: None,
    LLMProvider.TELNYX: None,
    LLMProvider.TINFOIL: None,
    LLMProvider.WATSONX: None,
    LLMProvider.ZAI: None,
    # Another Otari reads ``user`` as the billed user, and a strict key refuses one that is not its own.
    LLMProvider.OTARI: None,
    # Embeddings only.
    LLMProvider.VOYAGE: None,
    # No chat or Messages API.
    LLMProvider.TYPESAFE: None,
}


def test_the_identifier_is_a_keyed_digest_of_workspace_and_subject() -> None:
    payload = json.dumps(["otari-upstream-user-v1", "ws", "alice"], separators=(",", ":")).encode()

    assert upstream_user_identifier("ws", "alice", _KEY) == hmac.new(_KEY.encode(), payload, hashlib.sha256).hexdigest()


def test_without_a_key_the_identifier_is_an_unkeyed_digest() -> None:
    payload = json.dumps(["otari-upstream-user-v1", "ws", "alice"], separators=(",", ":")).encode()

    assert upstream_user_identifier("ws", "alice", None) == hashlib.sha256(payload).hexdigest()


def test_a_tag_is_digested_after_its_user() -> None:
    payload = json.dumps(["otari-upstream-user-v1", "ws", "alice", "end-user-7"], separators=(",", ":")).encode()

    assert upstream_user_identifier("ws", "alice", None, tag="end-user-7") == hashlib.sha256(payload).hexdigest()


def test_the_identifier_is_stable_and_never_the_raw_value() -> None:
    identifier = upstream_user_identifier("ws", "alice@example.com", _KEY)

    assert identifier == upstream_user_identifier("ws", "alice@example.com", _KEY)
    assert "alice" not in identifier
    assert len(identifier) == 64


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (("ws", "alice", _KEY), ("ws", "bob", _KEY)),
        (("ws-1", "alice", _KEY), ("ws-2", "alice", _KEY)),
        (("ws", "alice", _KEY), ("ws", "alice", "j" * 32)),
        (("ws", "alice", _KEY), ("ws", "alice", None)),
    ],
)
def test_the_identifier_changes_with_each_input(
    first: tuple[str, str, str | None], second: tuple[str, str, str | None]
) -> None:
    assert upstream_user_identifier(*first) != upstream_user_identifier(*second)


def test_every_provider_is_classified() -> None:
    assert set(_FIELD_BY_PROVIDER) == set(LLMProvider)


@pytest.mark.parametrize(("provider", "field"), list(_FIELD_BY_PROVIDER.items()))
def test_each_provider_gets_its_own_field(provider: LLMProvider, field: str | None) -> None:
    expected = {
        "user": {"user": "id"},
        "metadata": {"metadata": {"user_id": "id"}},
        "requestMetadata": {"requestMetadata": {"otari_user": "id"}},
        "labels": {"http_options": {"extra_body": {"labels": {"safety_identifier": "id"}}}},
        "safety_identifier": {"safety_identifier": "id"},
        None: {},
    }[field]

    assert chat_user_fields(provider, "id") == expected
    assert chat_user_fields(provider.value, "id") == expected


def _gemini_label(identifier: str) -> str:
    return cast(
        str,
        chat_user_fields(LLMProvider.GEMINI, identifier)["http_options"]["extra_body"]["labels"]["safety_identifier"],
    )


def test_gemini_gets_a_label_value_it_accepts() -> None:
    identifier = upstream_user_identifier("ws", "alice", _KEY)

    label = _gemini_label(identifier)

    # A Gemini label value is at most 63 lowercase letters, digits, underscores and dashes.
    assert re.fullmatch(r"[a-z0-9_-]{1,63}", label)
    assert identifier.startswith(label)
    assert label == _gemini_label(identifier)


def test_an_unknown_provider_gets_nothing() -> None:
    assert chat_user_fields("not-a-provider", "id") == {}
    assert chat_user_fields(None, "id") == {}
    assert responses_user_fields("not-a-provider", "id") == {}
    assert responses_user_fields(None, "id") == {}


@pytest.mark.parametrize("model", ["Kimi-K3.1-Pro", "kimi-k2.5", "deepseek-v4-pro", "claude-sonnet-4-6"])
def test_an_azure_deployment_for_another_lab_gets_no_safety_identifier(model: str) -> None:
    """A third-party deployment on Azure's shared v1 endpoint rejects the OpenAI-only field."""
    assert chat_user_fields(LLMProvider.AZUREOPENAI, "id", model=model) == {}
    assert responses_user_fields(LLMProvider.AZUREOPENAI, "id", model=model) == {}
    assert messages_user_fields(LLMProvider.AZUREOPENAI, "id", native=False, model=model) == {}


@pytest.mark.parametrize("model", ["gpt-5.2", "o3", "my-deployment", "prod-gpt4o", "ft:gpt-4o:acme::abc"])
def test_an_azure_openai_or_unknown_deployment_keeps_the_field(model: str) -> None:
    """Unknown names keep today's behavior: only a positively identified third-party model opts out."""
    expected = {"safety_identifier": "id"}

    assert chat_user_fields(LLMProvider.AZUREOPENAI, "id", model=model) == expected
    assert responses_user_fields(LLMProvider.AZUREOPENAI, "id", model=model) == expected


def test_a_model_does_not_change_another_providers_field() -> None:
    assert chat_user_fields(LLMProvider.OPENAI, "id", model="Kimi-K3.1-Pro") == {"safety_identifier": "id"}


def test_an_operator_can_restore_the_user_field_for_an_azure_model() -> None:
    assert chat_user_fields(
        LLMProvider.AZUREOPENAI,
        "id",
        model="Kimi-K3.1-Pro",
        overrides={"azureopenai:Kimi-K3.1-Pro": "user"},
    ) == {"user": "id"}


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ("default", {}),
        ("none", {}),
        ("safety_identifier", {"safety_identifier": "id"}),
        ("user", {"user": "id"}),
    ],
)
def test_an_end_user_field_override_wins(override: str, expected: dict[str, str]) -> None:
    assert (
        chat_user_fields(
            LLMProvider.AZUREOPENAI, "id", model="Kimi-K3.1-Pro", overrides={"azureopenai:Kimi-K3.1-Pro": override}
        )
        == expected
    )


def test_the_most_specific_end_user_field_key_wins() -> None:
    overrides = {"Kimi-K3.1-Pro": "none", "azureopenai/Kimi-K3.1-Pro": "user"}

    assert chat_user_fields(LLMProvider.AZUREOPENAI, "id", model="Kimi-K3.1-Pro", overrides=overrides) == {"user": "id"}


def test_an_end_user_field_override_also_applies_to_native_messages() -> None:
    assert (
        messages_user_fields(
            LLMProvider.AZUREANTHROPIC,
            "id",
            native=True,
            model="claude-sonnet-4-6",
            overrides={"azureanthropic:claude-sonnet-4-6": "none"},
        )
        == {}
    )


def test_a_configured_end_user_field_reaches_the_call_without_the_internal_handoff() -> None:
    fields = bind_upstream_user(
        {"model": "azureopenai:Kimi-K3.1-Pro"},
        "id",
        overrides={"azureopenai:Kimi-K3.1-Pro": "user"},
    )

    assert chat._with_upstream_user(fields) == {"model": "azureopenai:Kimi-K3.1-Pro", "user": "id"}


@pytest.mark.parametrize("provider", [LLMProvider.OPENAI, LLMProvider.AZUREOPENAI])
def test_a_safety_identifier_fits_the_apis_64_character_limit(provider: LLMProvider) -> None:
    identifier = upstream_user_identifier("ws", "alice", _KEY)
    assert len(identifier) == 64

    assert chat_user_fields(provider, identifier * 2, model="gpt-4o") == {"safety_identifier": identifier}
    assert responses_user_fields(provider, identifier * 2, model="gpt-4o") == {"safety_identifier": identifier}


def test_the_end_user_field_config_is_normalized_and_validated() -> None:
    config = GatewayConfig.model_validate({"model_end_user_fields": {"azureopenai:Kimi-K3.1-Pro": " USER "}})

    assert config.model_end_user_fields == {"azureopenai:Kimi-K3.1-Pro": "user"}
    with pytest.raises(ValidationError):
        GatewayConfig.model_validate({"model_end_user_fields": {"azureopenai:Kimi-K3.1-Pro": "prompt_cache_key"}})


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        # A native Responses API that documents it.
        (LLMProvider.OPENAI, {"safety_identifier": "id"}),
        (LLMProvider.AZUREOPENAI, {"safety_identifier": "id"}),
        # Served as a chat completion, where the bridge puts it in the chat field.
        (LLMProvider.ANTHROPIC, {"safety_identifier": "id"}),
        (LLMProvider.BEDROCK, {"safety_identifier": "id"}),
        (LLMProvider.MISTRAL, {"safety_identifier": "id"}),
        # A native Responses API not known to take it.
        (LLMProvider.GROQ, {}),
        (LLMProvider.GEMINI, {}),
        (LLMProvider.OPENROUTER, {}),
    ],
)
def test_a_responses_call_carries_a_safety_identifier_where_it_is_read(
    provider: LLMProvider, expected: dict[str, Any]
) -> None:
    assert responses_user_fields(provider, "id") == expected


@pytest.mark.asyncio
async def test_the_chat_tool_loop_gets_the_providers_field(monkeypatch: pytest.MonkeyPatch) -> None:
    received: list[dict[str, Any]] = []

    async def fake_loop(*, completion_kwargs: dict[str, Any], **_: Any) -> None:
        received.append(completion_kwargs)

    monkeypatch.setattr(chat, "mcp_tool_loop", fake_loop)
    kwargs = {"model": "anthropic:claude-sonnet-4-5", UPSTREAM_USER_FIELD: "id"}

    await chat._ADAPTER.run_tool_loop(kwargs, cast(Any, None), 3)

    assert received == [{"model": "anthropic:claude-sonnet-4-5", "metadata": {"user_id": "id"}}]


def test_chat_kwargs_without_an_identifier_pass_through() -> None:
    kwargs = {"model": "openai:gpt-4o-mini"}

    assert chat._with_upstream_user(kwargs) is kwargs


class _Stop(Exception):
    """Ends a provider call once the SDK has been handed its arguments."""


@pytest.mark.asyncio
async def test_the_anthropic_sdk_receives_metadata_user_id() -> None:
    captured: dict[str, Any] = {}

    async def fake_create(*_: Any, **kwargs: Any) -> None:
        captured.update(kwargs)
        raise _Stop

    with patch("anthropic.resources.messages.AsyncMessages.create", new=fake_create), pytest.raises(_Stop):
        await acompletion(
            model="anthropic:claude-sonnet-4-5",
            messages=[{"role": "user", "content": "hi"}],
            api_key="sk-ant",
            **chat_user_fields(LLMProvider.ANTHROPIC, "id"),
        )

    assert captured["metadata"] == {"user_id": "id"}
    assert "user" not in captured


@pytest.mark.asyncio
async def test_the_bedrock_converse_call_receives_request_metadata() -> None:
    captured: dict[str, Any] = {}

    class _Client:
        def converse(self, **kwargs: Any) -> None:
            captured.update(kwargs)
            raise _Stop

    with pytest.raises(_Stop):
        await acompletion(
            model="bedrock:anthropic.claude-3-5-sonnet-20241022-v2:0",
            messages=[{"role": "user", "content": "hi"}],
            client_args={"client": _Client(), "region_name": "us-east-1"},
            **chat_user_fields(LLMProvider.BEDROCK, "id"),
        )

    assert captured["requestMetadata"] == {"otari_user": "id"}
    assert "user" not in captured


@pytest.mark.asyncio
async def test_the_gemini_request_body_carries_a_safety_identifier_label() -> None:
    captured: dict[str, Any] = {}

    async def fake_request(_: Any, http_request: Any, *__: Any, **___: Any) -> None:
        captured.update(http_request.data)
        raise _Stop

    # Patched below the SDK's request conversion, which refuses a ``labels`` config
    # field on the Gemini API.
    with (
        patch("google.genai._api_client.BaseApiClient._async_request", new=fake_request),
        pytest.raises(_Stop),
    ):
        await acompletion(
            model="gemini:gemini-2.5-flash",
            messages=[{"role": "user", "content": "hi"}],
            api_key="gemini-key",
            **chat_user_fields(LLMProvider.GEMINI, "id"),
        )

    assert captured["labels"] == {"safety_identifier": "id"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "model"),
    [(LLMProvider.META, "Llama-4-Maverick-17B-128E-Instruct-FP8"), (LLMProvider.OPENAI, "gpt-4o-mini")],
)
async def test_the_call_receives_a_safety_identifier(provider: LLMProvider, model: str) -> None:
    captured: dict[str, Any] = {}

    async def fake_create(*_: Any, **kwargs: Any) -> None:
        captured.update(kwargs)
        raise _Stop

    with patch("openai.resources.chat.completions.AsyncCompletions.create", new=fake_create), pytest.raises(_Stop):
        await acompletion(
            model=f"{provider.value}:{model}",
            messages=[{"role": "user", "content": "hi"}],
            api_key="key",
            **chat_user_fields(provider, "id"),
        )

    assert captured["safety_identifier"] == "id"
    assert "user" not in captured


@pytest.mark.asyncio
async def test_an_azure_third_party_call_sends_neither_end_user_field() -> None:
    captured: dict[str, Any] = {}

    async def fake_create(*_: Any, **kwargs: Any) -> None:
        captured.update(kwargs)
        raise _Stop

    with patch("openai.resources.chat.completions.AsyncCompletions.create", new=fake_create), pytest.raises(_Stop):
        await acompletion(
            model="azureopenai:Kimi-K3.1-Pro",
            messages=[{"role": "user", "content": "hi"}],
            api_key="key",
            api_base="https://example.openai.azure.com",
            **chat_user_fields(LLMProvider.AZUREOPENAI, "id", model="Kimi-K3.1-Pro"),
        )

    assert "safety_identifier" not in captured
    assert "user" not in captured


def _identifier(**overrides: Any) -> str:
    inputs: dict[str, Any] = {"key": None, "workspace_id": "ws", "tag": None, "user_id": "alice"}
    return end_user_identifier(**{**inputs, **overrides})


def test_a_tag_subdivides_the_resolved_users_identifier() -> None:
    assert _identifier(tag="end-user-7") == upstream_user_identifier("ws", "alice", None, tag="end-user-7")
    assert _identifier(tag="end-user-7") != _identifier(tag="end-user-8")
    assert _identifier() == upstream_user_identifier("ws", "alice", None)


def test_no_tag_gives_one_user_anothers_identifier() -> None:
    """A caller who tags with another user's id gets an identifier of their own, not that user's."""
    assert _identifier(tag="bob") != _identifier(user_id="bob")
    assert _identifier(tag="bob") != _identifier(user_id="bob", tag="bob")


def test_tagging_with_your_own_user_is_no_tag() -> None:
    assert _identifier(tag="alice") == _identifier()


def test_a_session_s_tag_is_ignored() -> None:
    assert _identifier(tag="end-user-7", session=True) == upstream_user_identifier("ws", "alice", None)


def test_binding_replaces_both_caller_tags_with_the_identifier() -> None:
    fields = {"model": "m", "user": "alice", "safety_identifier": "end-user-7"}

    assert bind_upstream_user(fields, "id") == {"model": "m", UPSTREAM_USER_FIELD: "id"}


@pytest.mark.parametrize(
    "missing",
    [{"workspace_id": None}, {"user_id": None}, {"workspace_id": None, "tag": "end-user-7"}],
    ids=["no-workspace", "no-user-no-tag", "tag-but-no-workspace"],
)
def test_a_request_with_nothing_to_derive_it_from_is_refused(missing: dict[str, Any]) -> None:
    with pytest.raises(UnidentifiedEndUserError):
        _identifier(**missing)


@pytest.mark.parametrize(
    ("provider", "native", "expected"),
    [
        (LLMProvider.ANTHROPIC, True, {"metadata": {"user_id": "id"}}),
        (LLMProvider.OPENAI, False, {"safety_identifier": "id"}),
        (LLMProvider.BEDROCK, False, {"requestMetadata": {"otari_user": "id"}}),
        (LLMProvider.GEMINI, False, {"http_options": {"extra_body": {"labels": {"safety_identifier": "id"}}}}),
    ],
)
def test_messages_use_metadata_natively_and_the_chat_field_otherwise(
    provider: LLMProvider, native: bool, expected: dict[str, Any]
) -> None:
    assert messages_user_fields(provider, "id", native=native) == expected
