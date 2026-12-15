"""The usage domain: the rows each request served or imported leaves behind.

``UsageService`` is its service. The bulk mutations are still in the old shape
(``services/usage_admin_service.py``) and move here when the rest of the domain does.
"""

from gateway.repositories.usage_and_telemetry import ServedTraffic, UsageFilters, UsageScope, install_usage_rollup
from gateway.services.usage_and_telemetry._rollup import UsageRollupRefresh
from gateway.services.usage_and_telemetry._service import UsageService
from gateway.services.usage_and_telemetry._speed import OfferingSpeed
from gateway.services.usage_and_telemetry._task_retention import TaskContextRetention
from gateway.services.usage_and_telemetry._video_usage_writer import VideoUsageWriter
from gateway.services.usage_and_telemetry._window import (
    MAX_SERIES_POINTS,
    SERIES_TOP_N,
    dense_series,
    error_class_for,
    parse_tag_filters,
    resolve_window,
)

__all__ = [
    "MAX_SERIES_POINTS",
    "SERIES_TOP_N",
    "OfferingSpeed",
    "ServedTraffic",
    "TaskContextRetention",
    "UsageFilters",
    "UsageScope",
    "UsageRollupRefresh",
    "UsageService",
    "VideoUsageWriter",
    "dense_series",
    "install_usage_rollup",
    "error_class_for",
    "parse_tag_filters",
    "resolve_window",
]
