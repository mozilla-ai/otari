from dataclasses import dataclass
from decimal import Decimal

__all__ = ["OfferingRates"]


@dataclass(frozen=True)
class OfferingRates:
    """An offering's list rates in USD per million tokens when a request was routed."""

    input_per_million: Decimal
    output_per_million: Decimal
    cache_read_per_million: Decimal | None = None
    cache_write_per_million: Decimal | None = None
