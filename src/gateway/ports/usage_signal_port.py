"""Fire-and-forget: must return promptly and never raise since it runs on the settlement path."""

import uuid
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Protocol


@dataclass(frozen=True)
class RecordedUsage:
    usage_id: str
    request_group_id: str | None
    timestamp: datetime
    workspace_id: uuid.UUID
    user_id: str | None
    api_key_id: str | None
    provider: str | None
    model: str
    # The usage-log label of what was called (``/v1/chat/completions``, the
    # Playground's own label, ...): an identifier, not the URL that served it.
    endpoint: str
    # ``gateway`` for a request this deployment served itself.
    source: str
    # ``success``, ``error`` or ``absorbed`` (a failed attempt a routing policy
    # recovered from on a later candidate).
    status: str
    status_code: int | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    # USD, exact; ``None`` when nothing priced the row.
    cost: Decimal | None
    latency_ms: int | None
    # Served here from somebody's own code rather than from the dashboard's
    # Playground: the traffic the setup guide counts as integrating Otari.
    integration_traffic: bool
    # Served on a credential ``ModelProviderPort`` handed out, which the
    # deployment pays for (``UsageLog.deployment_paid``).
    deployment_paid: bool
    # The client ID of the registered OAuth app whose key sent the request
    # (``otari-cli``), or ``None`` for any other credential, an open app's key, or
    # a row written outside an inference request.
    key_app: str | None = None
    # The agent or client the request's headers name (``claude-code``, ``codex``,
    # ``openai``, ``python-httpx``), as a trace's harness is detected; ``None``
    # when they name none. Not only coding agents: an SDK or HTTP library that
    # names itself is reported too.
    harness: str | None = None


class UsageSignalPort(Protocol):
    async def usage_recorded(self, usage: RecordedUsage) -> None: ...
