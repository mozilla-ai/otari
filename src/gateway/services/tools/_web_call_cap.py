"""Each search and fetch call takes a slot, an invalid one included; enriching a search's hits takes
none.
"""

SEARCH_CALL_LIMIT_TEXT = "[tool error] web search call limit reached for this request"
FETCH_CALL_LIMIT_TEXT = "[tool error] web fetch call limit reached for this request"


class WebToolCallCap:
    __slots__ = ("_limit", "_used")

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._used = 0

    @property
    def used(self) -> int:
        return self._used

    @property
    def reached(self) -> bool:
        return self._used >= self._limit

    def claim(self) -> bool:
        if self.reached:
            return False
        self._used += 1
        return True
