"""A container claim taken at admission is given back only where no admitted candidate runs in it."""

import asyncio
import logging
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from sqlalchemy.exc import OperationalError

from gateway.api.routes import _pipeline as pipeline
from gateway.api.routes import messages
from gateway.api.routes._pipeline import (
    _admit_candidates,
    _DeclaredClaims,
    _refuse_after_admission,
    _release_unused_claims,
    _ToolRefusal,
)
from gateway.core.config import GatewayConfig
from gateway.core.error_codes import ErrorKind
from gateway.exceptions.tools_exceptions import WebToolDeclarationError
from gateway.models.tools import ResolvedWebSearchConfig
from gateway.services.code_execution.containers import ContainerLease
from gateway.services.sandbox_backend import CODE_EXECUTION_TOOL_NAME
from gateway.services.tools import WEB_SEARCH_TOOL_NAME, CandidateTools

# What a candidate is refused with after its admission: the declaration this
# deployment cannot serve. A missing scope is refused before any admission.
_REFUSAL = WebToolDeclarationError("this deployment serves no web search")


def _admitted(release: AsyncMock, *, held: bool = True) -> Any:
    lease = (
        ContainerLease(
            container_id="cntr_held",
            provider="local",
            provider_session_id="session",
            expires_at=datetime.now(UTC),
            hard_expires_at=datetime.now(UTC),
        )
        if held
        else None
    )
    return SimpleNamespace(container_lease=lease, containers=SimpleNamespace(release=release))


def _refused(admitted: Any) -> _ToolRefusal:
    return _refuse_after_admission(messages._ADAPTER, admitted, _REFUSAL)


def test_a_refusal_keeps_its_claim_for_the_caller_to_settle() -> None:
    release = AsyncMock()
    admitted = _admitted(release)

    refusal = _refused(admitted)

    assert refusal.error.status_code == 400
    assert refusal.admitted is admitted
    release.assert_not_called()


@pytest.mark.asyncio
async def test_a_claim_only_refused_candidates_took_is_given_back_once() -> None:
    release = AsyncMock()
    admitted = _admitted(release)

    await _release_unused_claims([_refused(admitted), _refused(admitted)])

    release.assert_awaited_once_with(admitted.container_lease)


@pytest.mark.asyncio
async def test_a_claim_an_admitted_candidate_runs_in_stays_held() -> None:
    """The head runs in the sandbox while a fallback is refused: the shared claim must stay."""
    release = AsyncMock()
    admitted = _admitted(release)
    head = _DeclaredClaims(code=admitted, web=SimpleNamespace())  # type: ignore[arg-type]

    await _release_unused_claims([head, _refused(admitted)])
    await _release_unused_claims([_refused(admitted), head])

    release.assert_not_called()


@pytest.mark.asyncio
async def test_a_refusal_with_no_claim_releases_nothing() -> None:
    release = AsyncMock()

    await _release_unused_claims([_refused(_admitted(release, held=False))])

    release.assert_not_called()


@pytest.mark.asyncio
async def test_a_release_that_fails_is_logged_without_its_statement(caplog: pytest.LogCaptureFixture) -> None:
    release = AsyncMock(side_effect=OperationalError("UPDATE secret", {"token": "s3cr3t"}, Exception("down")))

    with caplog.at_level(logging.WARNING):
        await _release_unused_claims([_refused(_admitted(release))])

    assert "could not release container claim cntr_held" in caplog.text
    assert "s3cr3t" not in caplog.text


class _WebOff:
    async def read(self, requested_tools: Any) -> ResolvedWebSearchConfig:
        del requested_tools
        return ResolvedWebSearchConfig(
            enabled=True,
            max_results=None,
            purpose_hint=None,
            allowed_domains=None,
            blocked_domains=None,
            provider_options=None,
            authorized_tools=frozenset(),
        )


def _chat_adapter() -> Any:
    return SimpleNamespace(
        name="chat",
        endpoint="/v1/chat/completions",
        error=lambda status_code, message, kind=ErrorKind.API, headers=None: HTTPException(
            status_code, message, headers
        ),
    )


@pytest.mark.asyncio
async def test_web_refusal_after_code_admission_releases_the_container_claim() -> None:
    release = AsyncMock()
    lease = ContainerLease(
        container_id="otari_cntr_abc",
        provider="local",
        provider_session_id="session",
        expires_at=datetime.now(UTC),
        hard_expires_at=datetime.now(UTC),
    )
    admitted = SimpleNamespace(
        container_lease=lease,
        containers=SimpleNamespace(release=release),
        tools_after_sandbox=[{"type": "otari_web_search"}],
        use_sandbox=True,
        session_image=None,
    )

    class _Code:
        async def admit(self, *, claimed: bool, beside_sandbox: bool) -> Any:
            del claimed, beside_sandbox
            return admitted

    ctx: Any = SimpleNamespace(config=GatewayConfig(), workspace_id=None)
    code: Any = _Code()
    web_policy: Any = _WebOff()
    claimed = frozenset({CODE_EXECUTION_TOOL_NAME, WEB_SEARCH_TOOL_NAME})
    answers = await _admit_candidates(
        _chat_adapter(), ctx, code, [CandidateTools(claimed=claimed)], web_policy=web_policy
    )

    refusal = answers[claimed]
    assert isinstance(refusal, _ToolRefusal)
    assert refusal.error.status_code == 403
    release.assert_awaited_once_with(lease)


@pytest.mark.parametrize(
    "failure",
    [asyncio.CancelledError(), OperationalError("SELECT", {}, Exception("down"))],
    ids=["cancelled", "database"],
)
@pytest.mark.asyncio
async def test_an_admission_that_breaks_off_releases_the_container_claim(
    monkeypatch: pytest.MonkeyPatch, failure: BaseException
) -> None:
    release = AsyncMock()
    admitted = _admitted(release)
    admitted.tools_after_sandbox = []
    admitted.use_sandbox = True
    admitted.session_image = None
    monkeypatch.setattr(pipeline, "_unpriced_tool", AsyncMock(side_effect=failure))

    class _Code:
        async def admit(self, *, claimed: bool, beside_sandbox: bool) -> Any:
            del claimed, beside_sandbox
            return admitted

    ctx: Any = SimpleNamespace(config=GatewayConfig(), workspace_id=None, reservation=None, uow=AsyncMock())
    code: Any = _Code()
    web_policy: Any = _WebOff()

    with pytest.raises(type(failure)):
        await _admit_candidates(
            _chat_adapter(),
            ctx,
            code,
            [CandidateTools(claimed=frozenset({CODE_EXECUTION_TOOL_NAME}))],
            web_policy=web_policy,
        )

    ctx.uow.abandon.assert_awaited_once()
    release.assert_awaited_once_with(admitted.container_lease)
