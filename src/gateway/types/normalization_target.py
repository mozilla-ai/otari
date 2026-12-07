"""What a completion request's preamble resolved that its attachments are normalized against."""

import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from any_llm import LLMProvider
from any_llm.types.completion import CompletionUsage

from gateway.models.tools import CodeExecutor
from gateway.types.country_gate import CountryGate
from gateway.types.provider_account import ResolvedCredential


@dataclass(slots=True)
class VisionSpend:
    """The tokens the vision describe side-calls spent while a request's attachments were normalized.

    Kept apart from the normalizer's result because the calls are paid for as
    they run: a normalization that fails afterwards still owes them.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add(self, usage: CompletionUsage) -> None:
        """Count one describe call's usage."""
        self.prompt_tokens += usage.prompt_tokens or 0
        self.completion_tokens += usage.completion_tokens or 0

    def usage(self) -> CompletionUsage | None:
        """The summed usage, or ``None`` when no describe call reported any."""
        if not (self.prompt_tokens or self.completion_tokens):
            return None
        return CompletionUsage(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.prompt_tokens + self.completion_tokens,
        )


@dataclass(frozen=True, slots=True)
class NormalizationTarget:
    """The resolved facts a request's attachments are normalized against.

    Two workspaces, because they answer different questions.
    ``file_workspace_id`` is the caller's own, so a key confined to one
    workspace reaches only its files, and it is ``None`` for the master key,
    which sees every workspace.
    ``credential_workspace_id`` is the one the request dispatches under, so
    anything done at a provider is done with the credential the request will use.
    ``candidate_providers`` is the provider of every candidate the request may
    dispatch to, head first, which is what the code-execution executor decides against.
    ``upstream_user`` is the end-user identifier the request's provider calls carry,
    which a side-call the normalizer makes carries too.
    ``hosted_credential`` resolves the deployment's hosted provider for the head
    candidate, the rung dispatch falls back to when no stored key serves it, so
    an attachment moved to the provider ahead of the call uses the same key.
    ``country_gate`` is the request's country gate, which keeps such a side-call
    within ``provider_supported_countries`` as the main call is.
    ``file_user_id`` is the user whose stored files a ``file_id`` resolves among,
    and ``None`` for a request with no resolved user, which owns none.
    ``may_read_files`` is whether the caller may resolve one at all.
    ``vision_spend`` collects what the describe side-calls spend, which the
    request owes whether or not normalization then succeeds.
    """

    file_user_id: str | None
    may_read_files: bool
    provider: LLMProvider | None
    model: str
    instance: str | None
    file_workspace_id: uuid.UUID | None
    credential_workspace_id: uuid.UUID | None
    workspace_executor: CodeExecutor | None
    candidate_providers: tuple[LLMProvider | None, ...]
    upstream_user: str | None
    hosted_credential: Callable[[], Awaitable[ResolvedCredential | None]] | None = None
    country_gate: CountryGate | None = None
    vision_spend: VisionSpend = field(default_factory=VisionSpend)
