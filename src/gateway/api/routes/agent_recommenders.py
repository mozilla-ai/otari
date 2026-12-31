"""The router has two gates, authentication and the operator gate, and this surface never returns a
key.
"""

import uuid

from fastapi import APIRouter, Depends, status

from gateway.api.deps import AgentRecommenderServiceDep, require_deployment_operator_or_absent, verify_master_key
from gateway.core.surface import Surface
from gateway.schemas.routing import (
    AgentRecommenderCreate,
    AgentRecommenderPublic,
    AgentRecommendersPublic,
    AgentRecommenderUpdate,
    DecisionModelsPublic,
)

router = APIRouter(
    prefix="/routing/recommenders",
    tags=["agent-recommenders"],
    dependencies=[Depends(verify_master_key), Depends(require_deployment_operator_or_absent)],
)

SURFACE = Surface("agent_recommenders")


@router.get("")
async def list_agent_recommenders(service: AgentRecommenderServiceDep) -> AgentRecommendersPublic:
    """List the subagent routers."""
    return await service.list()


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_agent_recommender(
    service: AgentRecommenderServiceDep, body: AgentRecommenderCreate
) -> AgentRecommenderPublic:
    """Add a subagent router: a decision model, its key, and the prices a recommendation is charged at.

    The first router added is switched on; a later one waits to be switched
    on in place of the one that is.
    """
    return await service.create(body)


@router.patch("/{recommender_id}")
async def update_agent_recommender(
    service: AgentRecommenderServiceDep, recommender_id: uuid.UUID, body: AgentRecommenderUpdate
) -> AgentRecommenderPublic:
    """Change a subagent router, or switch it on in place of the one that is.

    An omitted field keeps its stored value, the key included while the
    provider and the API base stay the same.
    """
    return await service.update(recommender_id, body)


@router.delete("/{recommender_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_agent_recommender(service: AgentRecommenderServiceDep, recommender_id: uuid.UUID) -> None:
    """Remove a subagent router and its key. With none left, no recommendation is served."""
    await service.delete(recommender_id)


# The chooser a policy form needs, rather than the admin surface above. Any
# authenticated management caller reads it, because an organization's owner or
# admin writes policies too and cannot administer the deployment. It returns
# names only: which decision models exist is not a secret, and no key or price
# leaves the rows here.
decision_models_router = APIRouter(
    prefix="/routing/decision-models",
    tags=["routing"],
    dependencies=[Depends(verify_master_key)],
)


@decision_models_router.get("")
async def list_decision_models(service: AgentRecommenderServiceDep) -> DecisionModelsPublic:
    """List the decision models a routing policy may name.

    A policy with `router: decisions` names one in `model`, as
    `<provider>:<model>`, and asks it which candidate should serve a task. The
    switch on the Subagent router page decides which of these answers subagent
    recommendations; it has no bearing on which ones policies may ask.
    """
    return await service.decision_models()
