"""Nothing else is dispatched here, which is why any active API key may ask rather than only an
operator.
"""

import uuid
from collections.abc import Mapping
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from gateway.api.deps import AgentModelRecommenderPortDep, get_config, verify_api_key_or_master_key
from gateway.api.deps.routing import CallerWorkspaceDep, SubagentDecisionServiceDep
from gateway.api.key_scopes import key_scope
from gateway.api.routes._passthrough import (
    ESTIMATED_OUTPUT_TOKENS_PER_QUESTION,
    DecisionCallError,
    DecisionOutcome,
    DecisionQuote,
    DecisionScaffold,
    DecisionUnavailableError,
    decision_input_chars,
    decision_status_error,
    get_decision_scaffold,
)
from gateway.core.config import GatewayConfig
from gateway.exceptions.routing_exceptions import (
    CandidatesNotAllowedError,
    RecommendationFailedError,
    RecommenderNotConfiguredError,
    UnreadableRecommendationError,
)
from gateway.models.api_keys import APIKey
from gateway.ports.agent_model_recommender_port import AgentModelRecommenderPort, ModelRecommendation, SubagentSpawn
from gateway.ports.model_provider_port import HostedCredential, ModelProviderPort
from gateway.schemas.routing import (
    AgentModelRecommendation,
    AgentModelRecommendationRequest,
    RecommendationRefusal,
    SubagentOutcomeReport,
)
from gateway.services.inference import UnknownDecisionProviderError, decision_provider_from_hosted
from gateway.services.providers import ensure_hosted_country, hosted_credential_for
from gateway.services.routing import (
    ROUTER_LABEL,
    build_decision_request,
    candidates_for,
    using_recommender_hosted_credential,
)
from gateway.services.upstream_redaction import PASSTHROUGH_PROVIDER_ERROR_DETAIL
from gateway.types.country_gate import CountryGate
from gateway.types.key_scope import KeyScope

router = APIRouter(prefix="/routing", tags=["routing"])


class _RecommenderCall:
    def __init__(
        self,
        recommender: AgentModelRecommenderPort,
        spawn: SubagentSpawn,
        candidates: Mapping[str, str | None],
        *,
        model_provider: ModelProviderPort,
    ) -> None:
        self._recommender = recommender
        self._spawn = spawn
        self._candidates = candidates
        self._model_provider = model_provider
        self._hosted_credential: HostedCredential | None = None

    async def resolve(
        self,
        *,
        organization_id: uuid.UUID | None,
        workspace_id: uuid.UUID | None,
        country_gate: CountryGate | None = None,
    ) -> DecisionQuote:
        try:
            quote = self._recommender.quote()
        except RecommenderNotConfiguredError as exc:
            raise DecisionUnavailableError(str(exc)) from exc
        if quote.hosted_provider_name is not None:
            credential = await hosted_credential_for(
                self._model_provider,
                organization_id=organization_id,
                workspace_id=workspace_id,
                provider=quote.hosted_provider_name,
                model=quote.served_model,
            )
            if (
                credential is None
                or credential.provider_id != quote.hosted_provider_id
                or credential.upstream != quote.hosted_implementation
            ):
                raise DecisionUnavailableError("No subagent recommender is configured on this deployment.")
            credential = await ensure_hosted_country(country_gate, credential)
            try:
                decision_provider_from_hosted(
                    credential.response_provider,
                    credential.upstream,
                    api_key=credential.api_key,
                    api_base=credential.api_base,
                )
            except UnknownDecisionProviderError as exc:
                raise DecisionUnavailableError(str(exc)) from exc
            self._hosted_credential = credential
            return DecisionQuote(
                provider=quote.provider,
                model=quote.model,
                provider_type=credential.upstream,
                charge=quote.charge,
                served_by=credential.response_provider,
                served_model=quote.served_model,
            )
        return DecisionQuote(
            provider=quote.provider,
            model=quote.model,
            charge=quote.charge,
            served_by=quote.served_by,
            served_model=quote.served_model,
        )

    async def dispatch(self) -> DecisionOutcome[ModelRecommendation]:
        try:
            with using_recommender_hosted_credential(self._hosted_credential):
                recommendation = await self._recommender.recommend(self._spawn, candidates=self._candidates)
        except RecommendationFailedError as exc:
            raise DecisionCallError(
                str(exc),
                logged_status=exc.upstream_status or status.HTTP_502_BAD_GATEWAY,
                response=decision_status_error(exc.upstream_status),
            ) from exc
        except UnreadableRecommendationError as exc:
            unreadable = HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY, detail=PASSTHROUGH_PROVIDER_ERROR_DETAIL
            )
            raise DecisionCallError(str(exc), logged_status=status.HTTP_502_BAD_GATEWAY, response=unreadable) from exc
        usage = recommendation.usage
        return DecisionOutcome(
            result=recommendation,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            charge=usage.charge,
        )


@router.post(
    "/recommend",
    responses={
        status.HTTP_400_BAD_REQUEST: {
            "model": RecommendationRefusal,
            "description": "No subagent router is switched on, or a master-key call names no `user`.",
        },
    },
    openapi_extra=key_scope(KeyScope.AGENTS_WRITE),
)
async def recommend_model_for_agent(
    raw_request: Request,
    response: Response,
    request: AgentModelRecommendationRequest,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    caller_workspace: CallerWorkspaceDep,
    recommender: AgentModelRecommenderPortDep,
    scaffold: Annotated[DecisionScaffold, Depends(get_decision_scaffold)],
    decisions: SubagentDecisionServiceDep,
) -> AgentModelRecommendation:
    """Recommend the model a subagent about to start should run on.

    The harness sends the facts it holds at spawn time: its own ids for the
    session and the spawning tool call, the subagent type, the task, the
    parent's model and the model the caller asked for, if any. The recommender
    this build binds picks one of the candidate models and the answer names it.
    By default the deployment asks the subagent router an operator switched on
    in the dashboard to choose among `agent_recommender_candidates` for Claude Code and
    among the request's own `candidates` for pi; a bootstrap may bind a
    recommender of its own, which the caller never configures. Where
    the recommender reports them, the answer also carries a one-line reason
    and its probability for each candidate. `decision_id` names the record of
    this answer, and is absent where the record could not be kept.

    Authentication modes:
    - Master key: the ``user`` field is required and names who the decision is billed to.
    - API key: the decision is billed to the key's own user.
    """
    spawn = SubagentSpawn(
        harness=request.harness,
        session_id=request.session_id,
        tool_use_id=request.tool_use_id,
        agent_type=request.agent_type,
        description=request.description,
        prompt=request.prompt,
        parent_model=request.parent_model,
        requested_model=request.requested_model,
    )
    api_key, _ = auth_result
    workspace_id = await caller_workspace() if request.harness == "pi" else None
    try:
        candidates = candidates_for(
            request.harness,
            sent=request.candidates,
            claude_code=config.agent_recommender_candidates,
            workspace_id=workspace_id,
        )
    except CandidatesNotAllowedError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    question = build_decision_request(spawn, decision_model=ROUTER_LABEL, candidates=candidates)
    settled = await scaffold.run_call(
        raw_request=raw_request,
        response=response,
        auth_result=auth_result,
        selector=ROUTER_LABEL,
        user=request.user,
        prompt_chars=decision_input_chars(question),
        default_output_tokens=ESTIMATED_OUTPUT_TOKENS_PER_QUESTION,
        call=_RecommenderCall(recommender, spawn, candidates, model_provider=scaffold.model_provider),
    )
    recommendation = settled.result
    decision_id = await decisions.record(
        decision_id=uuid.UUID(settled.request_id),
        workspace_id=settled.workspace_id,
        user_id=settled.user_id,
        api_key_id=api_key.id if api_key else None,
        spawn=spawn,
        recommended_model=recommendation.model,
        router_cost=settled.cost,
    )
    return AgentModelRecommendation(
        model=recommendation.model,
        reason=recommendation.reason,
        probabilities=dict(recommendation.probabilities) if recommendation.probabilities is not None else None,
        decision_id=decision_id,
    )


@router.put(
    "/decisions/{decision_id}/outcome",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={
        status.HTTP_404_NOT_FOUND: {
            "model": RecommendationRefusal,
            "description": "No decision of the caller's has this id.",
        },
    },
    openapi_extra=key_scope(KeyScope.AGENTS_WRITE),
)
async def report_subagent_outcome(
    decision_id: uuid.UUID,
    report: SubagentOutcomeReport,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    decisions: SubagentDecisionServiceDep,
) -> None:
    """Report what the subagent a recommendation started has consumed.

    The harness sends the token counts it holds for the subagent, one line per
    model it ran on, as running totals: each report replaces the one before
    it. The gateway prices those tokens twice, at the models named and at the
    model the subagent would have started on without the recommendation, and
    keeps both amounts as an estimate. No content is sent, nothing is charged
    and no usage row is written.

    Authentication modes:
    - Master key: any decision.
    - API key: a decision made for the key's own user in the key's workspace.
    """
    api_key, _ = auth_result
    await decisions.report_outcome(
        decision_id,
        user_id=api_key.user_id if api_key else None,
        workspace_id=api_key.workspace_id if api_key else None,
        api_key_id=api_key.id if api_key is not None and api_key.user_id is None else None,
        lines=report.usage,
    )
