"""The trace middleware takes the trace back once the response is sent, the one point every request
passes exactly once, streamed or not.
"""

from gateway.services.traces._collector import RequestTrace


class RequestTraces:
    """No lock: every mutation is a single dict operation on the event loop's thread."""

    def __init__(self) -> None:
        self._open: dict[str, RequestTrace] = {}

    def begin(self, trace: RequestTrace) -> None:
        self._open[trace.request_id] = trace

    def get(self, request_id: str | None) -> RequestTrace | None:
        return self._open.get(request_id) if request_id is not None else None

    def finish(self, request_id: str | None) -> RequestTrace | None:
        return self._open.pop(request_id, None) if request_id is not None else None

    def __len__(self) -> int:
        return len(self._open)

    def clear(self) -> None:
        self._open.clear()
