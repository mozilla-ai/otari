"""A ``float`` is coerced through its shortest decimal and quantized half-up to the column scale at
bind; SQLite still stores REAL, so exactness at rest needs PostgreSQL.
"""

from decimal import Decimal
from typing import Annotated, Any

from pydantic import Field
from sqlalchemy import Numeric
from sqlalchemy.engine.interfaces import Dialect
from sqlalchemy.types import TypeDecorator

from gateway.core.metered_pricing import COST_SCALE, RATE_SCALE, quantize_cost, quantize_rate

# Room far past any real rate or cost, so no arithmetic here can overflow the column and abort a
# settlement.
RATE_PRECISION = 18
COST_PRECISION = 18

MAX_USD_COST = Decimal(10) ** (COST_PRECISION - COST_SCALE) - Decimal(1).scaleb(-COST_SCALE)

# One dollar below the column ceiling: the ceiling with a fraction is not representable in the wire
# float, and PostgreSQL refuses wider values with a bare numeric overflow.
MAX_USD_RATE = float(Decimal(10) ** (RATE_PRECISION - RATE_SCALE) - 1)

USDRate = Annotated[float, Field(ge=0, le=MAX_USD_RATE)]
"""A rate per million units, bounded to what its column holds.

One bound for every writer: the wire bodies, an organization's override, a
hosted model's price and a configured one all store these same columns, so a
rate that one surface accepts and another refuses would be a stored row nobody
can edit back.
"""

# A whole dollar below ``MAX_USD_COST`` because ``float(MAX_USD_COST)`` rounds up to 1e12, which the
# column refuses (surfacing as a 500).
MAX_USD_LIMIT = 999_999_999_999.0


def to_usd(value: Decimal | float | int | str) -> Decimal:
    """Unlike ``gateway.core.metered_pricing.to_decimal``, this raises on a value it cannot read and
    passes a negative through: the sign is the check constraints' business.
    """
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        raise TypeError("A boolean is not a USD amount")
    if isinstance(value, int | float | str):
        return Decimal(str(value))
    raise TypeError(f"Cannot store {type(value).__name__} as a USD amount")


class UsdRate(TypeDecorator[Decimal]):
    """A price in USD per million tokens, stored exactly to 1e-8."""

    impl = Numeric(RATE_PRECISION, RATE_SCALE)
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: Dialect) -> Decimal | None:
        if value is None:
            return None
        return quantize_rate(to_usd(value))


class UsdCost(TypeDecorator[Decimal]):
    """A settled USD amount, stored exactly to the micro-dollar."""

    impl = Numeric(COST_PRECISION, COST_SCALE)
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: Dialect) -> Decimal | None:
        if value is None:
            return None
        return quantize_cost(to_usd(value))


def to_usd_or_none(value: Decimal | float | int | str | None) -> Decimal | None:
    return None if value is None else to_usd(value)


def as_float(value: Decimal | float | None) -> float | None:
    """JSON has no exact decimal and the dashboard client is generated from ``float`` schemas. A
    display conversion that never feeds settlement arithmetic.
    """
    return None if value is None else float(value)
