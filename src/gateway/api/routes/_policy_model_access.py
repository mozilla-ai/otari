"""Bind a workspace's model access rules to the authenticated request."""

import uuid
from collections.abc import Callable

from fastapi import HTTPException, status

from gateway.api.deps._base import PortSessionDep, get_unit_of_work
from gateway.api.deps.routing import get_policy_model_access_service
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.error_codes import MODEL_POLICY_ONLY, error_headers
from gateway.services.alias_service import resolve_effective_alias
from gateway.services.policy_store import is_workspace_policy, resolve_effective_policy
from gateway.services.providers import HostedRegionIndex

POLICY_ONLY_DETAIL = f"This model requires an approved routing policy. See GET {API_ROOT}/models for available models."


async def model_access_check(
    db: PortSessionDep,
    config: GatewayConfig,
    workspace_id: uuid.UUID,
    user_id: str | None,
    selector: str,
    *,
    static_only: bool = False,
    allow_policy: bool = True,
) -> Callable[[str], bool]:
    """Bind the rule snapshot to the policy this request can actually execute."""
    access = await get_policy_model_access_service(get_unit_of_work(db), config).load(workspace_id)
    policy = None
    if allow_policy and is_workspace_policy(config, selector, user_id, workspace_id=workspace_id):
        policy = resolve_effective_policy(config, selector, user_id, workspace_id=workspace_id)
        if (
            static_only
            and policy is not None
            and (
                policy.is_dynamic
                or policy.on_failure
                or policy.guardrails
                or resolve_effective_alias(config, selector, user_id, workspace_id=workspace_id) is not None
            )
        ):
            policy = None

    def allows(candidate: str) -> bool:
        instance, _, model = candidate.partition(":")
        parent = HostedRegionIndex.parent_of(instance)
        policy_name = selector if policy is not None else None
        return access.allows(candidate, policy_name=policy_name, policy_spec=policy) and (
            parent is None or access.allows(f"{parent}:{model}", policy_name=policy_name, policy_spec=policy)
        )

    return allows


def policy_only_error() -> HTTPException:
    """Return a refusal without naming unavailable policies or upstream targets."""
    return HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail=POLICY_ONLY_DETAIL,
        headers=error_headers(MODEL_POLICY_ONLY),
    )
