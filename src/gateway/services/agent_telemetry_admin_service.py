"""Captured telemetry never counts toward budget or spend, so no imported-only safety scoping is
needed; ``TelemetryStoragePort`` removes the rows.
"""

from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gateway.core.sql import MAX_FILTER_VALUES
from gateway.ports.telemetry_storage_port import TelemetryFilter, TelemetryStoragePort

# Matches UsageSelection's ids cap, so a single request cannot name an unbounded set.
_MAX_IDS = 1000

_CappedValues = Annotated[list[str], Field(max_length=MAX_FILTER_VALUES)]


class AgentTelemetrySelection(BaseModel):
    """Which `agent_telemetry` rows an operation targets.

    Exactly one of two modes: a non-empty `ids` list, or `by_filter=True` with
    optional filter fields. `by_filter` is required for the filter path, so an
    empty body is a 422 rather than a match of every row.
    """

    # A filter it does not have would widen the purge if it were dropped.
    model_config = ConfigDict(extra="forbid")

    ids: list[str] | None = Field(default=None, max_length=_MAX_IDS)
    by_filter: bool = False
    user_id: str | _CappedValues | None = None
    api_key_id: str | _CappedValues | None = None
    name: str | None = None
    start_date: datetime | None = None
    end_date: datetime | None = None

    @model_validator(mode="after")
    def _require_exactly_one_mode(self) -> "AgentTelemetrySelection":
        has_ids = bool(self.ids)
        if has_ids == self.by_filter:
            raise ValueError("provide a non-empty `ids` list or set `by_filter` true (exactly one)")
        return self


class AgentTelemetryDeleteRequest(AgentTelemetrySelection):
    """Selection of agent_telemetry rows to delete."""

    ...


class AgentTelemetryDeleteResult(BaseModel):
    """How many rows the delete removed."""

    deleted: int = 0


def _values(value: str | list[str] | None) -> tuple[str, ...]:
    if value is None:
        return ()
    return (value,) if isinstance(value, str) else tuple(value)


def _selection_filter(selection: AgentTelemetrySelection) -> TelemetryFilter:
    return TelemetryFilter(
        start=selection.start_date,
        end=selection.end_date,
        user_ids=_values(selection.user_id),
        api_key_ids=_values(selection.api_key_id),
        name=selection.name,
    )


async def delete_agent_telemetry(
    request: AgentTelemetryDeleteRequest,
    *,
    storage: TelemetryStoragePort,
) -> AgentTelemetryDeleteResult:
    """No anti-replay guarantee: a purged event re-exported later is treated as new by ``POST
    /v1/logs`` and may be re-stored.
    """
    deleted = await storage.purge(ids=tuple(request.ids or ()), filters=_selection_filter(request))
    return AgentTelemetryDeleteResult(deleted=deleted)
