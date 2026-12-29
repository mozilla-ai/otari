"""Every method is fire-and-forget on the caller's ``BackgroundTasks`` and never raises, so a vendor
outage cannot affect the request.
"""

import uuid
from collections.abc import Mapping
from datetime import datetime
from enum import StrEnum
from typing import Any, Protocol

from fastapi import BackgroundTasks


class GrowthActivationEvent(StrEnum):
    """Nothing in this tree emits ``SIGNED_UP``, so it is an overlay's own vocabulary."""

    SIGNED_UP = "signed_up"
    API_KEY_CREATED = "api_key_created"  # pragma: allowlist secret
    FIRST_ROUTE_CONFIGURED = "first_route_configured"
    FIRST_REQUEST_ROUTED = "first_request_routed"
    BUDGET_RULE_SET = "budget_rule_set"
    FIRST_GUARDRAIL_CONFIGURED = "first_guardrail_configured"


class GrowthAction(StrEnum):
    API_KEY_CREATED = "api_key_created"  # pragma: allowlist secret
    GUARDRAIL_CREATED = "guardrail_created"
    MEMBER_INVITED = "member_invited"
    PROVIDER_KEY_ADDED = "provider_key_added"  # pragma: allowlist secret
    MCP_SERVER_CREATED = "mcp_server_created"
    WEB_SEARCH_KEY_ADDED = "web_search_key_added"  # pragma: allowlist secret
    ROUTING_POLICY_CREATED = "routing_policy_created"
    BUDGET_CREATED = "budget_created"


class GrowthSignalPort(Protocol):
    async def record_signup(
        self,
        *,
        background_tasks: BackgroundTasks,
        user_id: uuid.UUID,
        email: str,
        full_name: str | None,
        created_at: datetime,
    ) -> None: ...

    async def record_sign_in(
        self,
        *,
        background_tasks: BackgroundTasks,
        user_id: uuid.UUID,
        email: str,
        signed_in_at: datetime,
    ) -> None:
        """Master-key sign-ins and re-minting a held session are not reported, so adapters writing a
        date throttle themselves.
        """
        ...

    async def record_activation(
        self,
        *,
        background_tasks: BackgroundTasks,
        event: GrowthActivationEvent,
        user_id: uuid.UUID,
        email: str,
    ) -> None:
        """First occurrence is read from current state, not a once-per-person guarantee, so adapters
        de-duplicate themselves.
        """
        ...

    async def record_action(
        self,
        *,
        background_tasks: BackgroundTasks,
        action: GrowthAction,
        user_id: uuid.UUID,
        email: str | None,
        organization_id: uuid.UUID,
        details: Mapping[str, str] | None = None,
    ) -> None:
        """``details`` is categorical only (no name, address, URL or key material) and ``email`` is
        ``None`` for an identity with no address.
        """
        ...

    async def record_onboarding_completed(
        self,
        *,
        background_tasks: BackgroundTasks,
        user_id: uuid.UUID,
        email: str,
        answers: Mapping[str, Any],
        full_name: str | None,
    ) -> None:
        """Nothing calls this yet and the tenancy schema has no onboarding columns."""
        ...

    async def record_account_deleted(
        self,
        *,
        background_tasks: BackgroundTasks,
        user_id: uuid.UUID,
        email: str,
    ) -> None:
        """Called after the deletion commits, with primitives captured before it, so an adapter must
        not assume the user row still exists when its background task runs.
        """
        ...
