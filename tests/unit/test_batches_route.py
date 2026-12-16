"""Unit tests for batch route Pydantic request models and helpers."""

import logging
import uuid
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
    _lifecycle_workspace_id,
    batch_estimate,
)
from gateway.log_config import logger as gateway_logger
from gateway.models.pricing import ModelPricing
from gateway.services.batch_service import record_batch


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
    """`_lifecycle_workspace_id` picks the batch's own workspace over the
    caller's, per the CodeRabbit finding on otari#643: a master-key or
    cross-workspace retrieve/cancel/results must resolve credentials from the
    organization that created the batch, not the retriever's own workspace.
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
        """A record persisted before this migration has ``workspace_id is None``,
        the same as a legacy record-less batch, not the creating workspace.
        """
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
    """`_authorize_record` runs *before* the batch's originating-organization
    credential is used to call the provider (see `_lifecycle_workspace_id`),
    so an unauthorized caller for another organization's batch is refused
    before that organization's credential is ever spent. It therefore takes
    no `Batch`, deliberately: needing one would force the credential-bearing
    dispatch to happen first."""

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
        """The half the user check alone cannot see (otari-ai#1643).

        A key confined to one workspace reaching a batch created in another
        would dispatch the lifecycle call against the *creating* workspace's
        organization credential, which is exactly what running this check before
        the dispatch exists to prevent.
        """
        record = SimpleNamespace(user_id="user-1", workspace_id=_WORKSPACE)
        api_key = SimpleNamespace(user_id="user-1", workspace_id=_OTHER_WORKSPACE)

        with pytest.raises(HTTPException) as exc_info:
            _authorize_record(record, "batch-1", api_key=api_key, is_master_key=False)  # type: ignore[arg-type]

        assert exc_info.value.status_code == 404

    def test_a_record_with_no_workspace_is_refused_to_its_own_user(self) -> None:
        """NULL workspace names nothing to match, so only the master key reaches it (otari#787)."""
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
    """The metadata-anchored fallback for a record-less batch. Only reachable
    once the batch has already been fetched from the provider, which
    `_authorize_record`'s docstring explains is safe only in this case: a
    record-less batch has no stored workspace to leak, so credentials there
    already resolved to the caller's own."""

    def test_master_key_is_always_authorized(self) -> None:
        batch = SimpleNamespace(metadata={"otari_user_id": "someone-else"})
        _authorize_legacy_batch(batch, "batch-1", api_key=None, is_master_key=True)  # type: ignore[arg-type]

    def test_a_batch_with_no_marker_is_refused_with_404(self) -> None:
        """A batch naming no owner belongs to nobody, so only the master key reaches it (otari#787)."""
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
    """The ownership record of a batch the provider accepted: tried twice, never failing the request."""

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
    """A line's tools are billed as input with its messages, so the estimate counts them."""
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
    """A line that sets no limit may write up to the model's own, which the default stands in for only when unknown."""
    line = BatchRequestItem(custom_id="a", body={"messages": []})
    pricing = _per_token_pricing()

    known = batch_estimate(pricing, [line], default_output_tokens=10, model_output_limit=5_000)
    unknown = batch_estimate(pricing, [line], default_output_tokens=10)

    assert known - unknown == 5_000 - 10
