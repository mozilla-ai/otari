"""Attempt-local Code Interpreter rewriting keeps credentials and originals isolated."""

import copy
import uuid
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from gateway.api.routes._normalize import interpreter_copies_step
from gateway.services.files import FileService, StagedFile
from gateway.services.provider_kwargs import ProviderAccounts


@pytest.mark.asyncio
async def test_attempts_rewrite_from_originals_for_each_credential() -> None:
    files = AsyncMock(spec=FileService)
    files.provider_file_ids.side_effect = [{"file-original": "file-first"}, {"file-original": "file-second"}]
    prepare = interpreter_copies_step(
        files=cast(FileService, files),
        inputs=[StagedFile("file-original", "data.csv", "text/csv", "ref")],
        accounts=ProviderAccounts(pepper="test-pepper", workspace_id=uuid.uuid4()),
        render=lambda exc: HTTPException(exc.status_code, str(exc)),
    )
    original: dict[str, Any] = {
        "provider": "openai",
        "tools": [
            {
                "type": "code_interpreter",
                "container": {
                    "type": "auto",
                    "memory_limit": "4g",
                    "file_ids": ["file-original", "file-original"],
                },
            }
        ],
    }
    snapshot = copy.deepcopy(original)
    first = await prepare("openai", {**original, "api_key": "first", "api_base": "https://first.example"})
    second = await prepare("openai", {**original, "api_key": "second", "api_base": "https://second.example"})
    assert first["tools"][0]["container"]["file_ids"] == ["file-first"] * 2
    assert second["tools"][0]["container"]["file_ids"] == ["file-second"] * 2
    assert original == snapshot
    calls = files.provider_file_ids.call_args_list
    assert calls[0].args[1].identity != calls[1].args[1].identity
    assert calls[1].args[2].api_base == "https://second.example"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,tools",
    [
        (
            "anthropic",
            [
                {
                    "type": "code_interpreter",
                    "container": {
                        "type": "auto",
                        "file_ids": ["file-original"],
                    },
                }
            ],
        ),
        ("openai", [{"type": "function", "name": "code_execution"}]),
    ],
)
async def test_incompatible_attempt_refuses_before_copy(provider: str, tools: list[dict[str, Any]]) -> None:
    files = AsyncMock(spec=FileService)
    prepare = interpreter_copies_step(
        files=cast(FileService, files),
        inputs=[],
        accounts=ProviderAccounts(pepper="test-pepper", workspace_id=uuid.uuid4()),
        render=lambda exc: HTTPException(exc.status_code, str(exc)),
    )
    with pytest.raises(HTTPException, match="") as error:
        await prepare(provider, {"provider": provider, "tools": tools})
    assert error.value.status_code == 400
    assert "attach the file as input_file" in error.value.detail
    files.provider_file_ids.assert_not_called()
