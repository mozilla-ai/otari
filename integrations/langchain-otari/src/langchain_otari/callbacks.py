"""Summarize Otari metadata on completed LangChain chat calls."""

from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal
from threading import Lock
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import ChatGeneration, LLMResult


class OtariUsageCallbackHandler(BaseCallbackHandler):
    """Count chat calls with Otari metadata and sum their known USD costs."""

    def __init__(self) -> None:
        self.calls = 0
        self.fallbacks = 0
        self.providers: Counter[str] = Counter()
        self.total_cost_usd = Decimal(0)
        self.missing_costs = 0
        self._lock = Lock()

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        # All choices for one prompt share the same request cost and route.
        for choices in response.generations:
            if not choices or not isinstance(choices[0], ChatGeneration):
                continue
            route = choices[0].message.response_metadata.get("otari")
            if not isinstance(route, dict):
                continue
            cost = route.get("cost_usd")
            provider = route.get("provider")
            with self._lock:
                self.calls += 1
                if route.get("fallback") is True:
                    self.fallbacks += 1
                if isinstance(provider, str) and provider:
                    self.providers[provider] += 1
                if isinstance(cost, str) and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", cost):
                    self.total_cost_usd += Decimal(cost)
                else:
                    self.missing_costs += 1
