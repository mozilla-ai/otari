"""Plain core code with no port: whether ``RoutingPort`` should exist is an open maintainer
decision, so this does not presume one.
"""

from gateway.exceptions.routing_exceptions import UnreadableRecommendationError
from gateway.services.routing._agent_recommender_price import HOLD_INPUT_TOKENS, HOLD_OUTPUT_TOKENS, RecommenderPrice
from gateway.services.routing._agent_recommender_rules import check_recommender
from gateway.services.routing._agent_recommender_service import AgentRecommenderService
from gateway.services.routing._agent_recommenders import (
    StoredRecommender,
    active_agent_recommender,
    apply_agent_recommenders,
    current_recommender_hosted_credential,
    load_agent_recommenders_at_startup,
    refresh_agent_recommenders,
    replace_agent_recommenders,
    reset_agent_recommenders,
    run_agent_recommender_refresher,
    stored_decision_model,
    using_recommender_hosted_credential,
)
from gateway.services.routing._automatic import AutomaticObservation, AutomaticRouter, preferred_region
from gateway.services.routing._service import (
    FALLBACK_WINDOW,
    AutomaticFallback,
    FallbackOffering,
    PinnedTraffic,
    RoutingService,
)
from gateway.services.routing._subagent_decision_service import SubagentDecisionService, SubagentRateLookup
from gateway.services.routing.backends import (
    PRIORITY_BACKEND,
    WEIGHTED_BACKEND,
    RouterBackend,
    RoutingContext,
    RoutingDecision,
    backend_is_priority,
    backend_is_weighted,
    clear_router_backend_cache,
    get_router_backend,
    known_backends,
)
from gateway.services.routing.compiler import (
    CompiledPlan,
    DroppedCandidate,
    NoEligibleCandidatesError,
    PlanRanking,
    RouterOrdering,
    compile_catalog_plan,
    compile_policy,
    needs_budget_state,
    selection_consults_router,
)
from gateway.services.routing.decide import RoutingSignal, decide_ordering, explain_router_ordering
from gateway.services.routing.recommend import (
    ROUTER_LABEL,
    ROUTER_LABEL_MODEL,
    ROUTER_LABEL_PROVIDER,
    build_decision_request,
    candidates_for,
    recommendation_from_decision,
)
from gateway.types.budget_state import BudgetState

__all__ = [
    "AutomaticObservation",
    "AutomaticRouter",
    "preferred_region",
    "FALLBACK_WINDOW",
    "HOLD_INPUT_TOKENS",
    "HOLD_OUTPUT_TOKENS",
    "PRIORITY_BACKEND",
    "ROUTER_LABEL",
    "ROUTER_LABEL_MODEL",
    "ROUTER_LABEL_PROVIDER",
    "WEIGHTED_BACKEND",
    "AgentRecommenderService",
    "BudgetState",
    "AutomaticFallback",
    "CompiledPlan",
    "PlanRanking",
    "DroppedCandidate",
    "FallbackOffering",
    "NoEligibleCandidatesError",
    "PinnedTraffic",
    "RecommenderPrice",
    "RouterBackend",
    "RouterOrdering",
    "RoutingContext",
    "RoutingDecision",
    "RoutingService",
    "RoutingSignal",
    "StoredRecommender",
    "SubagentDecisionService",
    "SubagentRateLookup",
    "UnreadableRecommendationError",
    "active_agent_recommender",
    "apply_agent_recommenders",
    "current_recommender_hosted_credential",
    "backend_is_priority",
    "backend_is_weighted",
    "build_decision_request",
    "candidates_for",
    "check_recommender",
    "clear_router_backend_cache",
    "compile_catalog_plan",
    "compile_policy",
    "decide_ordering",
    "explain_router_ordering",
    "get_router_backend",
    "known_backends",
    "load_agent_recommenders_at_startup",
    "needs_budget_state",
    "recommendation_from_decision",
    "refresh_agent_recommenders",
    "replace_agent_recommenders",
    "reset_agent_recommenders",
    "run_agent_recommender_refresher",
    "selection_consults_router",
    "stored_decision_model",
    "using_recommender_hosted_credential",
]
