"""A stream the client left is billed as the provider bills it: its tokens, or its per-request price."""

import uuid
from decimal import Decimal
from typing import Any

import pytest
from any_llm.types.completion import CompletionUsage

from gateway.api.routes import _pipeline as pipeline
from gateway.models.pricing import ModelPricing
from gateway.services.pricing_service import ResolvedPricing


class _Prices:
    def __init__(self, pricing: ModelPricing) -> None:
        self._resolved = ResolvedPricing(pricing, "defaults")

    async def resolve(self, *_: Any, **__: Any) -> ResolvedPricing:
        return self._resolved


class _Writer:
    def __init__(self) -> None:
        self.rows: list[Any] = []

    async def put(self, row: Any) -> None:
        self.rows.append(row)


async def _record(
    pricing: ModelPricing, *, incomplete: bool, stream_cut_by: Any = None, error: str | None = None
) -> tuple[Any, Any]:
    writer = _Writer()
    logged = await pipeline.record_usage(
        db=None,  # type: ignore[arg-type]
        log_writer=writer,  # type: ignore[arg-type]
        api_key_id=None,
        model="m",
        provider="p",
        endpoint="/v1/chat/completions",
        user_id=None,
        usage_override=CompletionUsage(prompt_tokens=1_000_000, completion_tokens=0, total_tokens=1_000_000),
        error=error,
        incomplete=incomplete,
        stream_cut_by=stream_cut_by,
        workspace_id=uuid.uuid4(),
        prices=_Prices(pricing),  # type: ignore[arg-type]
    )
    return logged, writer.rows[0]


_PER_REQUEST = ModelPricing(
    model_key="p:m", input_price_per_million=Decimal(5000), output_price_per_million=Decimal(0), unit="request"
)


@pytest.mark.asyncio
async def test_a_stream_the_client_left_is_charged_its_per_request_price() -> None:
    """The provider was answering the request when the client left, and bills it."""
    done, _ = await _record(_PER_REQUEST, incomplete=False)
    estimated, row = await _record(_PER_REQUEST, incomplete=True, stream_cut_by="client")
    reported, _ = await _record(
        _PER_REQUEST, incomplete=False, stream_cut_by="client", error="client disconnected before the stream completed"
    )

    assert done.cost == estimated.cost == reported.cost == Decimal("0.005")
    assert row.status == "incomplete"


@pytest.mark.asyncio
async def test_a_failed_call_is_not_charged_a_per_request_price() -> None:
    failed, _ = await _record(_PER_REQUEST, incomplete=False, error="upstream broke")
    cut, _ = await _record(_PER_REQUEST, incomplete=False, error="upstream broke", stream_cut_by="provider")

    assert failed.cost is None
    assert cut.cost is None


@pytest.mark.asyncio
async def test_an_incomplete_row_is_still_billed_its_estimated_tokens() -> None:
    per_token = ModelPricing(model_key="p:m", input_price_per_million=Decimal(3), output_price_per_million=Decimal(6))

    abandoned, row = await _record(per_token, incomplete=True, stream_cut_by="client")

    assert abandoned.cost == Decimal(3)
    assert row.prompt_tokens == 1_000_000


@pytest.mark.asyncio
async def test_an_incomplete_row_counts_as_a_failed_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[bool] = []
    monkeypatch.setattr(pipeline, "record_attempt", lambda *_, failed, **__: attempts.append(failed))
    per_token = ModelPricing(model_key="p:m", input_price_per_million=Decimal(3), output_price_per_million=Decimal(6))

    await _record(per_token, incomplete=False)
    await _record(per_token, incomplete=True, stream_cut_by="client")

    assert attempts == [False, True]
