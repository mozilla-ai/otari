"""The container vocabulary a request speaks, and which of it names provider-side state."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import HTTPException

from gateway.api.routes._pipeline import refuse_provider_state_on_deployment_credential
from gateway.services.code_execution import (
    CONTAINER_AUTO,
    names_provider_container,
    requested_container,
)

_REFERENCE = {"type": "container_reference", "container_id": "cntr_abc"}


class _Adapter:
    """A formatter whose only job here is to render a refusal's status and message."""

    @staticmethod
    def error(status_code: int, message: str, kind: object, *, headers: object = None) -> HTTPException:
        del kind, headers
        return HTTPException(status_code=status_code, detail=message)


def _sent(call_kwargs: dict[str, Any]) -> dict[str, Any]:
    """What a deployment-paid candidate is sent for ``call_kwargs``."""
    return refuse_provider_state_on_deployment_credential(_Adapter(), call_kwargs, deployment_paid=True)  # type: ignore[arg-type]


def _shell_call(container_id: str) -> dict[str, Any]:
    """An OpenAI Responses ``shell_call`` input item, as a client echoes one back carrying its environment."""
    environment: object = {"type": "local"} if container_id == "local" else {**_REFERENCE, "container_id": container_id}
    return {"type": "shell_call", "call_id": "call_1", "action": {"commands": ["ls"]}, "environment": environment}


def test_what_a_container_field_asks_for_is_read_in_both_vocabularies() -> None:
    """An id resumes one, ``auto`` asks for one, and nothing asks for nothing.

    OpenAI spells the ask as the object ``{"type": "auto"}`` on a
    ``code_interpreter`` entry, which is why the string spelling is not the only
    one: the dialects with no object form (Anthropic's top-level field, the
    gateway's own entry) use ``"auto"``.
    """
    assert requested_container("otari_cntr_1") == "otari_cntr_1"
    assert requested_container({"id": "otari_cntr_2"}) == "otari_cntr_2"
    assert requested_container("auto") == CONTAINER_AUTO
    assert requested_container(" AUTO ") == CONTAINER_AUTO, "case and padding are the client's, not the meaning"
    assert requested_container({"type": "auto"}) == CONTAINER_AUTO
    # An object naming an id means that id, whatever its type says.
    assert requested_container({"type": "auto", "id": "otari_cntr_4"}) == "otari_cntr_4"

    # Nothing asked for: the request holds no sandbox past itself.
    assert requested_container(None) is None
    assert requested_container("") is None
    assert requested_container("   ") is None
    assert requested_container({}) is None
    assert requested_container({"type": "something_else"}) is None
    assert requested_container(7) is None


@pytest.mark.parametrize(
    "call_kwargs",
    [
        {"container": "container_abc"},
        {"tools": [{"type": "code_interpreter", "container": "cntr_abc"}]},
        {"tools": [{"type": "code_interpreter", "container": {"id": "cntr_abc"}}]},
        # OpenAI's shell tool resumes a container through its environment.
        {"tools": [{"type": "shell", "environment": {"type": "container_reference", "container_id": "cntr_abc"}}]},
        {
            "tools": [
                {"type": "web_search"},
                {"type": "shell", "environment": {"type": "container_reference", "container_id": "cntr_abc"}},
            ]
        },
        {"container": {"skills": [{"type": "custom", "skill_id": "skill_abc"}]}},
        {
            "container": {
                "skills": [
                    {"type": "anthropic", "skill_id": "pdf"},
                    {"type": "custom", "skill_id": "skill_abc"},
                ]
            }
        },
    ],
    ids=[
        "anthropic-id",
        "openai-id",
        "openai-object-id",
        "openai-shell-id",
        "openai-shell-after-another-tool",
        "anthropic-custom-skill",
        "anthropic-custom-skill-after-a-provider-skill",
    ],
)
def test_a_providers_container_id_is_named(call_kwargs: dict[str, object]) -> None:
    assert names_provider_container(call_kwargs) is True


@pytest.mark.parametrize(
    "call_kwargs",
    [
        {},
        {"container": None},
        {"container": "auto"},
        {"container": "otari_cntr_1"},
        {"container": {"skills": [{"type": "anthropic", "skill_id": "pdf"}]}},
        {"container": {"skills": [{"type": "custom"}]}},
        {"tools": [{"type": "code_interpreter", "container": {"type": "auto"}}]},
        {"tools": [{"type": "code_interpreter", "container": "otari_cntr_1"}]},
        {"tools": [{"type": "function", "container": "cntr_abc"}]},
        {"tools": [{"type": "shell", "environment": {"type": "container_auto"}}]},
        {"tools": [{"type": "shell", "environment": {"type": "local"}}]},
        {"tools": [{"type": "shell", "environment": {"type": "container_reference", "container_id": "otari_cntr_1"}}]},
        {"tools": [{"type": "shell"}]},
        # A replayed item names where an earlier call ran, and is stripped rather than refused.
        {"input_data": [_shell_call("cntr_abc")]},
        {"input_data": [_shell_call("otari_cntr_1")]},
        {"extra_body": {"input": [_shell_call("cntr_abc")]}},
        {"input_data": [{"type": "message", "role": "user", "content": "Hi"}]},
    ],
    ids=[
        "none",
        "null",
        "auto",
        "gateway-id",
        "anthropic-provider-skill",
        "anthropic-skill-with-no-id",
        "openai-auto",
        "openai-gateway-id",
        "not-code-interpreter",
        "openai-shell-auto",
        "openai-shell-local",
        "openai-shell-gateway-id",
        "openai-shell-no-environment",
        "openai-shell-call",
        "openai-shell-call-gateway-id",
        "openai-shell-call-codex-input",
        "openai-message-input",
    ],
)
def test_nothing_else_names_a_providers_container(call_kwargs: dict[str, object]) -> None:
    assert names_provider_container(call_kwargs) is False


def _container_auto(**fields: Any) -> dict[str, Any]:
    return {"tools": [{"type": "shell", "environment": {"type": "container_auto", **fields}}]}


@pytest.mark.parametrize(
    "call_kwargs",
    [
        _container_auto(file_ids=["file-abc"]),
        _container_auto(file_ids=["file-abc", ""]),
        _container_auto(skills=[{"type": "skill_reference", "skill_id": "skill-abc"}]),
        _container_auto(file_ids=["file-abc"], skills=[{"type": "skill_reference", "skill_id": "skill-abc"}]),
    ],
    ids=["file-id", "file-id-beside-an-empty-one", "skill-reference", "file-and-skill"],
)
def test_a_shell_tool_auto_container_mounts_provider_state_by_id(call_kwargs: dict[str, Any]) -> None:
    """``container_auto`` mints a container the deployment's account owns, so no id is resumed.

    The files and skills it mounts are ids too, and a raw one names state on that account rather than on
    the caller's workspace.
    """
    assert names_provider_container(call_kwargs) is True


@pytest.mark.parametrize(
    "call_kwargs",
    [
        _container_auto(),
        _container_auto(file_ids=[]),
        _container_auto(file_ids=[""]),
        # An inline skill is the tool's own content, mounted from the request rather than named on the account.
        _container_auto(skills=[{"type": "inline", "name": "review", "description": "Read a diff"}]),
        _container_auto(skills=[{"type": "skill_reference"}]),
        _container_auto(skills=[{"type": "skill_reference", "skill_id": ""}]),
        {"tools": [{"type": "shell", "environment": {"type": "local", "file_ids": ["file-abc"]}}]},
        {"tools": [{"type": "code_interpreter", "container": {"type": "auto"}, "file_ids": ["file-abc"]}]},
        # The interpreter's own file ids are copies this gateway makes into the caller's account.
        {"tools": [{"type": "code_interpreter", "container": {"type": "auto"}}]},
        {},
    ],
    ids=[
        "no-mounts",
        "empty-file-list",
        "empty-file-id",
        "inline-skill",
        "skill-without-an-id",
        "empty-skill-id",
        "local-environment",
        "interpreter-with-mounts",
        "interpreter",
        "none",
    ],
)
def test_nothing_else_names_a_providers_state(call_kwargs: dict[str, Any]) -> None:
    assert names_provider_container(call_kwargs) is False


def test_a_replayed_shell_call_environment_is_dropped_rather_than_naming_a_container() -> None:
    """Turn two echoes turn one's ``shell_call`` back, with the environment turn one was answered with.

    The environment names where the earlier call ran, not where this one should: keeping it asks a
    provider account shared by every workspace to resume one workspace's sandbox.
    """
    replay = [
        {"type": "message", "role": "user", "content": "Hi"},
        _shell_call("cntr_abc"),
        {"type": "shell_call", "call_id": "call_2", "action": {"commands": ["pwd"]}},
    ]

    stripped = _sent({"input_data": replay})["input_data"]

    assert stripped == [
        {"type": "message", "role": "user", "content": "Hi"},
        {"type": "shell_call", "call_id": "call_1", "action": {"commands": ["ls"]}},
        {"type": "shell_call", "call_id": "call_2", "action": {"commands": ["pwd"]}},
    ]
    assert names_provider_container({"input_data": stripped}) is False
    # The caller's own items are left as they were sent.
    assert replay[1]["environment"] == _REFERENCE


def test_a_replayed_shell_call_in_the_raw_body_is_stripped_too() -> None:
    """A Codex turn carries its input in the raw body, which is a second copy to strip."""
    call_kwargs: dict[str, Any] = {
        "extra_body": {"input": [_shell_call("cntr_abc")], "other": True},
        "input_data": "Hi",
    }

    stripped = _sent(call_kwargs)

    assert stripped["extra_body"] == {
        "input": [{"type": "shell_call", "call_id": "call_1", "action": {"commands": ["ls"]}}],
        "other": True,
    }
    assert call_kwargs["extra_body"]["input"][0]["environment"] == _REFERENCE


def test_a_replayed_interpreter_call_keeps_the_container_it_names() -> None:
    """The item's ``container_id`` is required, so taking it off would refuse every replayed interpreter turn."""
    replay: list[Any] = [
        {
            "type": "code_interpreter_call",
            "id": "ci_abc",
            "call_id": "call_1",
            "code": "print(1)",
            "container_id": "cntr_abc",
            "status": "completed",
        }
    ]

    assert _sent({"input_data": replay}) == {"input_data": replay}


def test_kwargs_with_no_replayed_item_are_returned_as_they_are() -> None:
    call_kwargs: dict[str, Any] = {"input_data": "Hi", "extra_body": {"input": "Hello"}}

    assert _sent(call_kwargs) == call_kwargs
    # A shell tool's own environment is where the caller asks a new container be resumed, and is refused instead.
    tool: dict[str, Any] = {"tools": [{"type": "shell", "environment": {"type": "local"}}]}
    assert _sent(tool) == tool
