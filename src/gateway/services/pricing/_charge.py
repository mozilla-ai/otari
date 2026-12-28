from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal

from gateway.core.metered_pricing import ChargeLine


@dataclass(frozen=True)
class UsageCharge:
    """A free attempt carries no meter and no line; a meter holds a whole count or the fraction a
    measured quantity is, as seconds and megapixels.
    """

    cost: Decimal
    meters: Mapping[str, int | float]
    lines: list[ChargeLine]
    token_rates: Mapping[str, Decimal] = field(default_factory=dict)
    """Empty unless the cost came from token pricing."""
