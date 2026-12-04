"""What one router decision cost the caller, and the facts that price it.

A router backend that pays for its own answer (``decisions``, which asks a
decision model) reports one of these on its :class:`~gateway.services.routing.
backends.RoutingDecision`; the pipeline then bills it onto the request the
decision was made for. A backend that answers from the policy alone
(``weighted``, ``priority``) charges nothing and reports nothing.

It lives here, beside :mod:`gateway.types.attempt`, because both sides need it and
neither may import the other: the routing service builds it, and the API layer
reads it off a compiled plan to write the usage row. A service may not import the
API layer, and code outside a service package imports only what that package's
root exports, so the type has to sit below both.
"""

from dataclasses import dataclass
from decimal import Decimal

__all__ = ["DecisionCharge"]


@dataclass(frozen=True)
class DecisionCharge:
    """One answered router decision, as the row that bills it names it.

    ``provider`` and ``model`` are the decision model that answered, so a decision
    call is visible in usage by the model that made it rather than by the model it
    chose. ``cost`` is the decision model's tokens at the rates stored with it, the
    same price a subagent recommendation of that model is charged.
    """

    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost: Decimal
