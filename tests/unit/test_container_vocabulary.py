"""The container vocabulary a request speaks, and which of it names a container on the provider's account."""

from __future__ import annotations

from typing import Any

import pytest

from gateway.services.code_execution import (
    CONTAINER_AUTO,
    names_provider_container,
    names_provider_file,
    requested_container,
    without_replayed_container_environment,
)

_REFERENCE = {"type": "container_reference", "container_id": "cntr_abc"}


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
    ],
    ids=[
        "anthropic-id",
        "openai-id",
        "openai-object-id",
        "openai-shell-id",
        "openai-shell-after-another-tool",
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


def test_a_shell_tool_auto_container_names_no_container_but_its_file_ids_do() -> None:
    """``container_auto`` mints a container the deployment's account owns, so no id is resumed.

    The files it mounts are ids too, though, and a raw one names a file on that account rather than
    on the caller's workspace.
    """
    plain = {"tools": [{"type": "shell", "environment": {"type": "container_auto"}}]}
    with_files = {"tools": [{"type": "shell", "environment": {"type": "container_auto", "file_ids": ["file-abc"]}}]}
    without_files = {"tools": [{"type": "shell", "environment": {"type": "container_auto", "file_ids": []}}]}

    assert names_provider_file(with_files) is True
    assert names_provider_file(plain) is False
    assert names_provider_file(without_files) is False
    assert (
        names_provider_file(
            {
                "tools": [
                    {
                        "type": "shell",
                        "environment": {"type": "container_auto", "skills": [{"type": "skill_reference"}]},
                    }
                ]
            }
        )
        is False
    ), "a skill reference names a skill the tool carries, not a file on the account"
    assert names_provider_file({"tools": [{"type": "code_interpreter", "container": {"type": "auto"}}]}) is False, (
        "the interpreter's file_ids are copied into the tenant's own account instead"
    )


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

    stripped = without_replayed_container_environment(replay)

    assert stripped == [
        {"type": "message", "role": "user", "content": "Hi"},
        {"type": "shell_call", "call_id": "call_1", "action": {"commands": ["ls"]}},
        {"type": "shell_call", "call_id": "call_2", "action": {"commands": ["pwd"]}},
    ]
    assert names_provider_container({"input_data": stripped}) is False
    # The caller's own items are left as they were sent.
    assert replay[1]["environment"] == _REFERENCE
    # Anything but a list is passed through untouched.
    assert without_replayed_container_environment("Hi") == "Hi"


def test_a_replayed_interpreter_call_is_stripped_of_the_container_it_names() -> None:
    """The item names the container it ran in, which is a provider id like any other on a shared account."""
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

    stripped = without_replayed_container_environment(replay)

    assert stripped == [
        {
            "type": "code_interpreter_call",
            "id": "ci_abc",
            "call_id": "call_1",
            "code": "print(1)",
            "status": "completed",
        }
    ]
    assert replay[0]["container_id"] == "cntr_abc"
    # A shell tool's own environment is where the caller asks a new container be resumed, and is refused instead.
    tool = {"tools": [{"type": "shell", "environment": _REFERENCE}]}
    assert without_replayed_container_environment(tool) is tool
