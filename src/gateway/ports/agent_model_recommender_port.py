"""The port only recommends; the caller meters it by asking :meth:`quote`, holding, and settling
:class:`RecommendationUsage`.
"""

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

from gateway.exceptions.routing_exceptions import (
    RecommendationFailedError,
    RecommenderNotConfiguredError,
    UnreadableRecommendationError,
)


@dataclass(frozen=True)
class SubagentSpawn:
    harness: str
    """The harness asking, such as ``claude-code``."""
    session_id: str
    tool_use_id: str
    agent_type: str
    """A built-in such as ``Explore``, or a custom agent's name."""
    description: str
    prompt: str
    """The task the subagent is given. Read for the recommendation, never stored or logged."""
    parent_model: str
    requested_model: str | None
    """The model the harness asked for, if any: a fact, not a hint. The recommendation is the gateway's."""


@dataclass(frozen=True)
class Quote:
    """``None`` ``charge`` is pass-through (caller pays what upstream charged). When ``provider`` and
    ``model`` are labels, ``served_by`` and ``served_model`` must name the real ones: the country gate
    and the provider filters judge the label otherwise. A wrapper keeps them with ``replace``.
    """

    provider: str
    model: str
    charge: Decimal | None = None
    served_by: str | None = None
    served_model: str | None = None
    hosted_provider_name: str | None = None
    hosted_provider_id: uuid.UUID | None = None
    hosted_implementation: str | None = None

    def __post_init__(self) -> None:
        if (self.served_by is None) != (self.served_model is None):
            raise RecommenderNotConfiguredError(
                "A quote names served_by and served_model together, or the provider filters can't judge it"
            )


@dataclass(frozen=True)
class RecommendationUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    charge: Decimal | None = None
    """The final price where the recommender names one. ``None`` leaves it to the caller's rows, or to the quote."""


@dataclass(frozen=True)
class ModelRecommendation:
    model: str
    """One of the candidates, as the harness spells it."""
    reason: str | None
    probabilities: Mapping[str, float] | None
    usage: RecommendationUsage


class AgentModelRecommenderPort(Protocol):
    def quote(self) -> Quote:
        """Asked before every call and before anything is held, so it reads configuration and
        nothing else.
        """
        ...

    async def recommend(self, spawn: SubagentSpawn, *, candidates: Mapping[str, str | None]) -> ModelRecommendation:
        """``candidates`` maps each model name, as the harness spells it, to what it is for or
        ``None``; the answer's ``model`` is one of its keys.
        """
        ...


__all__ = [
    "AgentModelRecommenderPort",
    "ModelRecommendation",
    "Quote",
    "RecommendationFailedError",
    "RecommendationUsage",
    "RecommenderNotConfiguredError",
    "SubagentSpawn",
    "UnreadableRecommendationError",
]
