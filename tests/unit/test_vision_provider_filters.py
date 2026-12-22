"""The image describe side-call obeys the billed workspace's provider filters."""

import uuid
from unittest.mock import AsyncMock

import pytest

from gateway.core.config import GatewayConfig
from gateway.repositories.providers import StoredProviderFilter
from gateway.services.content_normalizer import normalize_messages
from gateway.services.model_capabilities import Capabilities
from gateway.services.providers import _workspace_hosted_access as access
from gateway.services.vision import describe_image

IMAGE = "data:image/png;base64,AA=="


@pytest.fixture
def called(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock(side_effect=RuntimeError("stubbed"))
    monkeypatch.setattr("gateway.services.vision.acompletion", mock)
    return mock


def _blocked_workspace(monkeypatch: pytest.MonkeyPatch, **lists: frozenset[str]) -> uuid.UUID:
    workspace_id, organization_id = uuid.uuid4(), uuid.uuid4()
    stored = StoredProviderFilter(
        allowed_providers=lists.get("allowed_providers"),
        blocked_providers=lists.get("blocked_providers", frozenset()),
        allowed_vendors=None,
        blocked_vendors=lists.get("blocked_vendors", frozenset()),
    )
    monkeypatch.setattr(access, "_org_filters", {organization_id: stored})
    monkeypatch.setattr(access, "_workspace_orgs", {workspace_id: organization_id})
    return workspace_id


def _config() -> GatewayConfig:
    return GatewayConfig(
        providers={"openai": {"api_key": "sk-test"}}, vision_strategy="describe", vision_describe_model="openai:gpt-4o"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lists", "is_sent"),
    [
        ({"blocked_providers": frozenset({"openai"})}, False),
        ({"allowed_providers": frozenset({"mistral"})}, False),
        ({"blocked_vendors": frozenset({"openai"})}, False),
        ({"blocked_providers": frozenset({"mistral"})}, True),
    ],
)
async def test_an_image_is_described_only_where_the_filters_allow(
    monkeypatch: pytest.MonkeyPatch, called: AsyncMock, lists: dict[str, frozenset[str]], is_sent: bool
) -> None:
    workspace_id = _blocked_workspace(monkeypatch, **lists)
    await describe_image(_config(), IMAGE, upstream_user=None, workspace_id=workspace_id)
    assert called.await_count == int(is_sent)


@pytest.mark.asyncio
async def test_an_attached_image_never_reaches_a_blocked_describe_provider(
    monkeypatch: pytest.MonkeyPatch, called: AsyncMock
) -> None:
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": IMAGE}}]}]

    async def send(workspace_id: uuid.UUID | None) -> None:
        await normalize_messages(
            messages,
            config=_config(),
            caps=Capabilities(image=False, pdf=False, source="test"),
            fmt="openai",
            files=None,
            user_id=None,
            may_read_files=False,
            billed_workspace_id=workspace_id,
        )

    await send(_blocked_workspace(monkeypatch, blocked_providers=frozenset({"openai"})))
    called.assert_not_awaited()
    await send(None)
    called.assert_awaited_once()
