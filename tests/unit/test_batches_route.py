import logging
import uuid
from collections.abc import Awaitable, Callable
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.routes.batches import (
    BatchRequestItem,
    CreateBatchRequest,
    _authorize_legacy_batch,
    _authorize_record,
    _holding_provider,
    _lifecycle_workspace_id,
    batch_estimate,
    cancel_batch,
    retrieve_batch,
    retrieve_batch_results,
)
from gateway.core.config import GatewayConfig
from gateway.log_config import logger as gateway_logger
from gateway.models.money import MAX_USD_COST
from gateway.models.pricing import ModelPricing
from gateway.services.batch_service import record_batch
from gateway.services.providers import _hosted_name_index


class TestBatchRequestItem:
    def test_valid_item(self) -> None:
        item = BatchRequestItem(
            custom_id="req-1",
            body={"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 100},
        )
        assert item.custom_id == "req-1"
        assert "messages" in item.body

    def test_missing_custom_id_rejected(self) -> None:
        with pytest.raises(ValidationError, match="custom_id"):
            BatchRequestItem(body={"messages": []})  # type: ignore[call-arg]


class TestCreateBatchRequest:
    def test_valid_request(self) -> None:
        request = CreateBatchRequest(
            model="openai:gpt-4o-mini",
            requests=[
                BatchRequestItem(
                    custom_id="req-1",
                    body={"messages": [{"role": "user", "content": "Hello"}]},
                ),
            ],
        )
        assert request.model == "openai:gpt-4o-mini"
        assert len(request.requests) == 1
        assert request.completion_window == "24h"
        assert request.metadata is None

    def test_empty_requests_rejected(self) -> None:
        with pytest.raises(ValidationError, match="List should have at least 1 item"):
            CreateBatchRequest(model="openai:gpt-4o-mini", requests=[])

    def test_too_many_requests_rejected(self) -> None:
        items = [BatchRequestItem(custom_id=f"req-{i}", body={}) for i in range(10_001)]
        with pytest.raises(ValidationError, match="List should have at most 10000 items"):
            CreateBatchRequest(model="openai:gpt-4o-mini", requests=items)

    def test_missing_model_rejected(self) -> None:
        with pytest.raises(ValidationError, match="model"):
            CreateBatchRequest(
                requests=[BatchRequestItem(custom_id="req-1", body={})],
            )  # type: ignore[call-arg]

    def test_optional_metadata(self) -> None:
        request = CreateBatchRequest(
            model="openai:gpt-4o-mini",
            requests=[BatchRequestItem(custom_id="req-1", body={})],
            metadata={"team": "ml-ops"},
        )
        assert request.metadata == {"team": "ml-ops"}

    def test_custom_completion_window(self) -> None:
        request = CreateBatchRequest(
            model="openai:gpt-4o-mini",
            requests=[BatchRequestItem(custom_id="req-1", body={})],
            completion_window="48h",
        )
        assert request.completion_window == "48h"


class TestLifecycleWorkspaceId:
    """A master-key or cross-workspace retrieve, cancel or results call resolves credentials from
    the organization that created the batch, not the retriever's own workspace.
    """

    @pytest.mark.asyncio
    async def test_uses_the_batch_records_own_workspace_when_present(self) -> None:
        creating_workspace_id = uuid.uuid4()
        record = SimpleNamespace(workspace_id=creating_workspace_id)

        resolved = await _lifecycle_workspace_id(db=AsyncMock(), record=record, api_key=None)  # type: ignore[arg-type]

        assert resolved == creating_workspace_id

    @pytest.mark.asyncio
    async def test_falls_back_to_the_callers_workspace_for_a_legacy_batch_with_no_record(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        caller_workspace_id = uuid.uuid4()
        monkeypatch.setattr(
            "gateway.api.routes.batches.resolve_workspace_id",
            AsyncMock(return_value=caller_workspace_id),
        )

        resolved = await _lifecycle_workspace_id(db=AsyncMock(), record=None, api_key=None)

        assert resolved == caller_workspace_id

    @pytest.mark.asyncio
    async def test_falls_back_to_the_callers_workspace_when_the_record_predates_the_column(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        caller_workspace_id = uuid.uuid4()
        monkeypatch.setattr(
            "gateway.api.routes.batches.resolve_workspace_id",
            AsyncMock(return_value=caller_workspace_id),
        )
        record = SimpleNamespace(workspace_id=None)

        resolved = await _lifecycle_workspace_id(db=AsyncMock(), record=record, api_key=None)  # type: ignore[arg-type]

        assert resolved == caller_workspace_id


_WORKSPACE = uuid.UUID("00000000-0000-4000-8000-00000000d3fa")
_OTHER_WORKSPACE = uuid.UUID("00000000-0000-4000-8000-0000000007e5")


class TestAuthorizeRecord:
    """Runs before the batch's originating-organization credential is used, so it takes no `Batch`:
    needing one would force the credential-bearing dispatch first.
    """

    def test_master_key_is_always_authorized(self) -> None:
        record = SimpleNamespace(user_id="someone-else", workspace_id=_WORKSPACE)
        _authorize_record(record, "batch-1", api_key=None, is_master_key=True)  # type: ignore[arg-type]

    def test_the_records_own_user_in_its_own_workspace_is_authorized(self) -> None:
        record = SimpleNamespace(user_id="user-1", workspace_id=_WORKSPACE)
        api_key = SimpleNamespace(user_id="user-1", workspace_id=_WORKSPACE)
        _authorize_record(record, "batch-1", api_key=api_key, is_master_key=False)  # type: ignore[arg-type]

    def test_a_different_user_is_refused_with_404_not_403(self) -> None:
        """404, not 403: a foreign key must not be able to probe which batch
        ids exist by distinguishing "not yours" from "no such batch"."""
        record = SimpleNamespace(user_id="the-owner", workspace_id=_WORKSPACE)
        api_key = SimpleNamespace(user_id="someone-else", workspace_id=_WORKSPACE)

        with pytest.raises(HTTPException) as exc_info:
            _authorize_record(record, "batch-1", api_key=api_key, is_master_key=False)  # type: ignore[arg-type]

        assert exc_info.value.status_code == 404

    def test_the_same_user_in_another_workspace_is_refused(self) -> None:
        """A key confined to one workspace must not reach a batch created in another: the lifecycle
        call would dispatch with the creating workspace's organization credential.
        """
        record = SimpleNamespace(user_id="user-1", workspace_id=_WORKSPACE)
        api_key = SimpleNamespace(user_id="user-1", workspace_id=_OTHER_WORKSPACE)

        with pytest.raises(HTTPException) as exc_info:
            _authorize_record(record, "batch-1", api_key=api_key, is_master_key=False)  # type: ignore[arg-type]

        assert exc_info.value.status_code == 404

    def test_a_record_with_no_workspace_is_refused_to_its_own_user(self) -> None:
        record = SimpleNamespace(user_id="user-1", workspace_id=None)
        api_key = SimpleNamespace(user_id="user-1", workspace_id=_WORKSPACE)

        with pytest.raises(HTTPException) as exc_info:
            _authorize_record(record, "batch-1", api_key=api_key, is_master_key=False)  # type: ignore[arg-type]

        assert exc_info.value.status_code == 404

    def test_a_record_with_no_workspace_is_open_to_the_master_key(self) -> None:
        record = SimpleNamespace(user_id="user-1", workspace_id=None)
        _authorize_record(record, "batch-1", api_key=None, is_master_key=True)  # type: ignore[arg-type]

    def test_no_api_key_is_refused(self) -> None:
        record = SimpleNamespace(user_id="the-owner", workspace_id=_WORKSPACE)

        with pytest.raises(HTTPException) as exc_info:
            _authorize_record(record, "batch-1", api_key=None, is_master_key=False)  # type: ignore[arg-type]

        assert exc_info.value.status_code == 404


class TestAuthorizeLegacyBatch:
    """Only reachable once the batch has been fetched from the provider. That is safe here because a
    record-less batch has no stored workspace, so credentials already resolved to the caller's
    own.
    """

    def test_master_key_is_always_authorized(self) -> None:
        batch = SimpleNamespace(metadata={"otari_user_id": "someone-else"})
        _authorize_legacy_batch(batch, "batch-1", api_key=None, is_master_key=True)  # type: ignore[arg-type]

    def test_a_batch_with_no_marker_is_refused_with_404(self) -> None:
        batch = SimpleNamespace(metadata=None)
        api_key = SimpleNamespace(user_id="anyone")

        with pytest.raises(HTTPException) as exc_info:
            _authorize_legacy_batch(batch, "batch-1", api_key=api_key, is_master_key=False)  # type: ignore[arg-type]

        assert exc_info.value.status_code == 404

    def test_a_batch_with_other_metadata_but_no_marker_is_refused_with_404(self) -> None:
        batch = SimpleNamespace(metadata={"team": "ml-ops"})
        api_key = SimpleNamespace(user_id="anyone")

        with pytest.raises(HTTPException) as exc_info:
            _authorize_legacy_batch(batch, "batch-1", api_key=api_key, is_master_key=False)  # type: ignore[arg-type]

        assert exc_info.value.status_code == 404

    def test_a_matching_marker_is_authorized(self) -> None:
        batch = SimpleNamespace(metadata={"otari_user_id": "user-1"})
        api_key = SimpleNamespace(user_id="user-1")
        _authorize_legacy_batch(batch, "batch-1", api_key=api_key, is_master_key=False)  # type: ignore[arg-type]

    def test_a_mismatched_marker_is_refused_with_404(self) -> None:
        batch = SimpleNamespace(metadata={"otari_user_id": "the-owner"})
        api_key = SimpleNamespace(user_id="someone-else")

        with pytest.raises(HTTPException) as exc_info:
            _authorize_legacy_batch(batch, "batch-1", api_key=api_key, is_master_key=False)  # type: ignore[arg-type]

        assert exc_info.value.status_code == 404


class TestRecordBatch:
    @staticmethod
    async def _record(session: AsyncMock) -> bool:
        return await record_batch(
            session,
            batch_id="batch-1",
            provider="openai",
            user_id="owner",
            api_key_id=None,
            model="gpt-4o",
            deployment_paid=True,
        )

    @staticmethod
    def _session(*, landed: bool = False) -> AsyncMock:
        session = AsyncMock(spec=AsyncSession)
        found = MagicMock()
        found.scalar_one_or_none.return_value = object() if landed else None
        session.execute.return_value = found
        return session

    @pytest.mark.asyncio
    async def test_a_write_that_fails_once_is_tried_again(self) -> None:
        session = self._session()
        session.commit.side_effect = [OperationalError("INSERT", {}, Exception("down")), None]

        assert await self._record(session) is True
        assert session.add.call_count == 2
        assert session.add.call_args.args[0].deployment_paid is True

    @pytest.mark.asyncio
    async def test_a_write_over_a_dropped_connection_is_tried_again(self) -> None:
        session = self._session()
        # asyncpg's refused and reset connections reach the caller unwrapped.
        session.commit.side_effect = [ConnectionResetError("reset"), None]

        assert await self._record(session) is True
        assert session.add.call_count == 2

    @pytest.mark.asyncio
    async def test_a_write_whose_commit_landed_before_it_raised_is_not_written_again(self) -> None:
        session = self._session(landed=True)
        session.commit.side_effect = OperationalError("COMMIT", {}, Exception("connection lost"))

        assert await self._record(session) is True
        assert session.add.call_count == 1

    @pytest.mark.asyncio
    async def test_a_write_that_fails_twice_is_reported_without_its_message(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        session = self._session()
        session.commit.side_effect = OperationalError("INSERT 'sk-leak'", {}, Exception("sk-leak"))
        # The gateway logger does not propagate, so caplog sees it only with its handler attached.
        gateway_logger.addHandler(caplog.handler)
        try:
            with caplog.at_level(logging.WARNING, logger=gateway_logger.name):
                assert await self._record(session) is False
        finally:
            gateway_logger.removeHandler(caplog.handler)

        assert session.commit.await_count == 2
        attempts = [record for record in caplog.records if "batch-1" in record.getMessage()]
        assert len(attempts) == 2
        assert all(record.exc_info is None and record.exc_text is None for record in attempts)
        assert "sk-leak" not in caplog.text
        assert "Traceback" not in caplog.text


def _per_token_pricing() -> ModelPricing:
    return ModelPricing(
        model_key="openai:gpt-4o", input_price_per_million=1_000_000.0, output_price_per_million=1_000_000.0
    )


def test_a_batch_line_holds_its_tool_definitions_as_input() -> None:
    bare = BatchRequestItem(custom_id="a", body={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0})
    with_tools = BatchRequestItem(
        custom_id="b",
        body={
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 0,
            "tools": [{"description": "d" * 4_000}],
        },
    )

    pricing = _per_token_pricing()
    assert (
        batch_estimate(pricing, [with_tools], default_output_tokens=0)
        - batch_estimate(pricing, [bare], default_output_tokens=0)
        >= 1_000
    )


def test_a_batch_line_with_no_output_cap_holds_the_models_output_limit() -> None:
    line = BatchRequestItem(custom_id="a", body={"messages": []})
    pricing = _per_token_pricing()

    known = batch_estimate(pricing, [line], default_output_tokens=10, model_output_limit=5_000)
    unknown = batch_estimate(pricing, [line], default_output_tokens=10)

    assert known - unknown == 5_000 - 10


def test_a_batch_line_with_a_null_output_cap_holds_the_cap_it_does_name() -> None:
    line = BatchRequestItem(custom_id="a", body={"max_completion_tokens": None, "max_tokens": 100_000})

    assert batch_estimate(_per_token_pricing(), [line], default_output_tokens=10) >= 100_000


def _output_price() -> Decimal:
    return Decimal(str(_per_token_pricing().output_price_per_million)) / 1_000_000


@pytest.mark.parametrize("choices", [1, 2, 8, 100, 8.0, "8"])
def test_a_batch_line_holds_the_output_of_every_choice_it_asks_for(choices: int | float | str) -> None:
    """The line's own prompt is held once, so the choices' output is what grows. The prompt it
    writes for ``n`` itself is counted too, at most a few characters.
    """
    one = BatchRequestItem(custom_id="a", body={"max_tokens": 4_000})
    some = BatchRequestItem(custom_id="a", body={"max_tokens": 4_000, "n": choices})
    pricing = _per_token_pricing()
    output_price = _output_price()

    grew = batch_estimate(pricing, [some], default_output_tokens=0) - batch_estimate(
        pricing, [one], default_output_tokens=0
    )
    choices_only = (int(choices) - 1) * 4_000 * output_price

    assert choices_only <= grew < choices_only + (len(str(choices)) + 6) * output_price


def test_a_batch_line_holds_every_choice_capped_at_the_models_output_limit() -> None:
    uncapped = BatchRequestItem(custom_id="a", body={"max_tokens": 8_000})
    capped = BatchRequestItem(custom_id="a", body={"max_tokens": 16_000, "n": 2})
    pricing = _per_token_pricing()
    output_price = _output_price()

    grew = batch_estimate(pricing, [capped], default_output_tokens=0, model_output_limit=8_000) - batch_estimate(
        pricing, [uncapped], default_output_tokens=0, model_output_limit=8_000
    )

    assert 8_000 * output_price <= grew < 8_000 * output_price + 8 * output_price


@pytest.mark.parametrize("choices", [None, "missing", 0, True, "eight", 8.5, -3])
def test_a_batch_line_asking_for_no_usable_number_of_choices_holds_one(choices: object) -> None:
    body: dict[str, object] = {"max_tokens": 4_000}
    if choices != "missing":
        body["n"] = choices
    some = BatchRequestItem(custom_id="a", body=body)
    one = BatchRequestItem(custom_id="a", body={"max_tokens": 4_000})
    pricing = _per_token_pricing()
    one_choice = batch_estimate(pricing, [one], default_output_tokens=0)

    # Only the characters ``n`` itself adds to the prompt may differ.
    held = batch_estimate(pricing, [some], default_output_tokens=0)
    assert one_choice <= held <= one_choice + 4 * _output_price()


def test_a_batch_line_holds_more_output_than_a_response_may_report() -> None:
    line = BatchRequestItem(custom_id="a", body={"max_tokens": 32_000, "n": 100})

    held = batch_estimate(_per_token_pricing(), [line], default_output_tokens=0)

    assert held >= 100 * 32_000 * _output_price()


@pytest.mark.parametrize("body", [{"max_tokens": 4_000, "n": 10**30}, {"max_tokens": 10**30}], ids=["n", "max_tokens"])
def test_a_batch_line_holds_a_bounded_number_of_output_tokens(body: dict[str, object]) -> None:
    line = BatchRequestItem(custom_id="a", body=body)

    held = batch_estimate(_per_token_pricing(), [line], default_output_tokens=0)

    bound = (2**31 - 1) * _output_price()
    assert bound <= held < bound + 100 * _output_price()
    assert held <= MAX_USD_COST


def test_a_batch_estimate_never_exceeds_the_largest_amount_that_can_be_stored() -> None:
    line = BatchRequestItem(custom_id="a", body={"max_tokens": 10**30})
    pricing = ModelPricing(model_key="openai:gpt-4o", input_price_per_million=1e9, output_price_per_million=1e9)

    assert batch_estimate(pricing, [line], default_output_tokens=0) == MAX_USD_COST


class _Resolved(Exception):
    """Stops a route once it has named the provider to resolve."""


@pytest.mark.parametrize("route", [retrieve_batch, cancel_batch, retrieve_batch_results])
@pytest.mark.parametrize(
    ("accepted_by", "asked", "resolved"),
    [
        ("acme@sg", "acme", "acme@sg"),
        ("acme@sg", "acme@eu", "acme@eu"),
        ("other@sg", "acme", "acme"),
        (None, "acme", "acme"),
    ],
    ids=["its-region", "a-named-region", "another-provider", "no-record"],
)
@pytest.mark.asyncio
async def test_a_batch_is_read_from_the_region_that_accepted_it(
    monkeypatch: pytest.MonkeyPatch,
    route: Callable[..., Awaitable[object]],
    accepted_by: str | None,
    asked: str,
    resolved: str,
) -> None:
    module = "gateway.api.routes.batches"
    record = None if accepted_by is None else SimpleNamespace(provider=accepted_by)
    resolve = AsyncMock(side_effect=_Resolved)
    monkeypatch.setattr("gateway.services.providers._hosted_name_index._providers", frozenset({"acme", "other"}))
    monkeypatch.setattr(
        "gateway.services.providers._hosted_name_index._served_regions", frozenset({"acme@sg", "other@sg"})
    )
    monkeypatch.setattr(f"{module}.get_batch_record", AsyncMock(return_value=record))
    monkeypatch.setattr(f"{module}._authorize_record", MagicMock())
    for name in ("_lifecycle_workspace_id", "organization_for_workspace_id", "country_gate_for"):
        monkeypatch.setattr(f"{module}.{name}", AsyncMock())
    monkeypatch.setattr(f"{module}.model_provider_port_on", MagicMock())
    monkeypatch.setattr(f"{module}.resolve_provider_by_name", resolve)
    extra = {"log_writer": MagicMock(), "batch_results": MagicMock()} if route is retrieve_batch_results else {}

    with pytest.raises(_Resolved):
        await route(
            batch_id="batch_1",
            provider=asked,
            raw_request=MagicMock(),
            auth_result=(None, True),
            db=AsyncMock(),
            config=MagicMock(),
            **extra,
        )

    assert resolve.await_args is not None
    assert resolve.await_args.args[1] == resolved


@pytest.mark.parametrize(
    ("regions", "resolved"),
    [([], "acme"), ([("sg", False)], "acme"), ([("sg", True)], "acme@sg")],
    ids=["removed", "switched-off", "served"],
)
@pytest.mark.asyncio
async def test_a_recorded_region_is_named_only_while_it_is_served(
    monkeypatch: pytest.MonkeyPatch, regions: list[tuple[str, bool]], resolved: str
) -> None:
    row = SimpleNamespace(
        id=uuid.uuid4(), name="acme", provider="openai", zero_data_retention=False, data_location=None
    )
    rows = [SimpleNamespace(slug=slug, enabled=enabled, data_location=None) for slug, enabled in regions]
    providers = MagicMock(return_value=SimpleNamespace(list_all=AsyncMock(return_value=[row])))
    listed = MagicMock(return_value=SimpleNamespace(list_for_providers=AsyncMock(return_value={row.id: rows})))
    monkeypatch.setattr(_hosted_name_index, "HostedProviderRepository", providers)
    monkeypatch.setattr(_hosted_name_index, "HostedProviderRegionRepository", listed)
    _hosted_name_index.reset_hosted_name_index()
    try:
        await _hosted_name_index.refresh_hosted_name_index(AsyncMock(), GatewayConfig())

        assert _holding_provider(SimpleNamespace(provider="acme@sg"), "acme") == resolved  # type: ignore[arg-type]
    finally:
        _hosted_name_index.reset_hosted_name_index()
