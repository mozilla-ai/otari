"""The decisions scaffold never charges past its hold, so ``hold`` prices the most one call can use
and the call is charged for tokens used.
"""

from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal

from gateway.core.metered_pricing import COST_QUANTUM

# Twice the 32,000 characters of task (``MAX_TASK_CHARS``), leaving room for the other fields and
# for text splitting into several tokens a character.
HOLD_INPUT_TOKENS = 65_536
HOLD_OUTPUT_TOKENS = 1_024

_PER_MILLION = Decimal(1_000_000)


@dataclass(frozen=True)
class RecommenderPrice:
    input_price_per_million: Decimal = Decimal(0)
    output_price_per_million: Decimal = Decimal(0)

    def _exact(self, input_tokens: int, output_tokens: int) -> Decimal:
        tokens = input_tokens * self.input_price_per_million + output_tokens * self.output_price_per_million
        return tokens / _PER_MILLION

    def charge(self, *, input_tokens: int, output_tokens: int) -> Decimal:
        return self._exact(input_tokens, output_tokens).quantize(COST_QUANTUM, rounding=ROUND_HALF_UP)

    def hold(self) -> Decimal:
        return self._exact(HOLD_INPUT_TOKENS, HOLD_OUTPUT_TOKENS).quantize(COST_QUANTUM, rounding=ROUND_CEILING)
