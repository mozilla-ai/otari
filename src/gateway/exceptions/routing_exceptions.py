"""Recommendation errors are plain exceptions the route renders generically so no upstream text
reaches the caller.
"""

from gateway.exceptions._base import TenancyConflictError, TenancyNotFoundError, TenancyValidationError


class CandidatesNotAllowedError(Exception): ...


class RecommenderNotConfiguredError(Exception): ...


class RecommendationFailedError(Exception):
    """``upstream_status`` is the upstream's HTTP status when given; the message may name the
    upstream.
    """

    def __init__(self, message: str, *, upstream_status: int | None = None) -> None:
        super().__init__(message)
        self.upstream_status = upstream_status


class UnreadableRecommendationError(ValueError): ...


class UnresolvedModelKeyError(LookupError): ...


class InvalidAgentRecommenderError(TenancyValidationError): ...


class AgentRecommenderUnsafeApiBaseError(TenancyValidationError): ...


class AgentRecommenderNotFoundError(TenancyNotFoundError):
    def __init__(self) -> None:
        super().__init__("No subagent router has this id")


class SubagentDecisionNotFoundError(TenancyNotFoundError):
    def __init__(self) -> None:
        super().__init__("No subagent decision has this id")


class AgentRecommenderSwitchConflictError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__("Another subagent router was switched on at the same moment. Reload and try again.")
