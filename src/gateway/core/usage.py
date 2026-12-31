"""CompletionUsage has no cache-write charge, which Anthropic bills separately, so GatewayUsage
carries explicit cache counts.
"""

import math
from typing import Any

from any_llm.types.completion import CompletionUsage
from openai.types.responses.response_usage import InputTokensDetails
from openresponses_types.types import InputTokensDetails as OpenResponsesInputTokensDetails
from pydantic import Field


class GatewayUsage(CompletionUsage):
    cache_read_tokens: int = 0
    cache_read_tokens_reported: bool = Field(default=True, exclude=True)
    cache_write_tokens: int = 0
    cache_write_1h_tokens: int = 0
    cache_tokens_in_prompt: bool = True
    """Whether ``cache_read_tokens`` / ``cache_write_tokens`` are already counted
    within ``prompt_tokens``.

    ``True`` for OpenAI-shaped usage, where cached tokens are a subset of
    ``prompt_tokens`` (the whole prompt is billed and the cached slice is merely a
    re-priced discount). ``False`` for the Anthropic path, where ``input_tokens``
    excludes cache reads/writes and they are reported as separate additive buckets.
    The cost calculation reads this to normalize both shapes onto a single
    convention (see ``calculate_metered_cost`` in ``metered_pricing.py``). Defaults to ``True`` so a
    plain ``CompletionUsage`` and every OpenAI-style path need no change.
    """
    reasoning_tokens: int = 0
    """Reasoning (OpenAI) or thinking (Anthropic) tokens, a subset of ``completion_tokens``.

    Recorded for attribution only: the provider already bills them as output, so they
    are never priced on top of ``completion_tokens``.
    """
    image_output_tokens: int = 0
    """Image tokens, a subset of ``completion_tokens`` that bills at the rate's image output price."""
    provider_web_searches: int = 0
    """Searches the provider ran itself during the call and bills per search.

    Anthropic reports these as ``usage.server_tool_use.web_search_requests``. They
    are not tokens: settlement prices them as ``web_search`` calls under the
    ``<provider>:web_search`` label, never through the token meters.
    """
    provider_code_executions: int = 0
    """Container sessions the provider ran code in during the call, which it bills by container time.

    No provider reports that time, so settlement prices each session as an
    estimate under the ``<provider>:code_execution`` label, never through the
    token meters.
    """
    service_tier: str | None = None
    """The tier the provider says it served the call at, ``None`` where it says none.

    Settlement prices the call at this tier, not the one the request asked
    for: a provider may serve a request at another tier than it asked.
    """

    @staticmethod
    def external_extras(usage: CompletionUsage) -> dict[str, Any]:
        """Extras are provider-controlled and splatted into the constructor, so an unfiltered
        ``cache_write_tokens`` would set a billed field.
        """
        return {k: v for k, v in (usage.model_extra or {}).items() if k not in GatewayUsage.model_fields}

    @classmethod
    def from_completion_usage(
        cls,
        usage: CompletionUsage,
        *,
        cache_read_tokens: int | None = None,
        cache_write_tokens: int | None = None,
        cache_write_1h_tokens: int | None = None,
        cache_tokens_in_prompt: bool | None = None,
        reasoning_tokens: int | None = None,
        service_tier: str | None = None,
    ) -> "GatewayUsage":
        """An explicit 0 is honored and does not trigger the fallback to what ``usage`` already
        carries.
        """
        cache_read_tokens_reported = cache_read_tokens is not None or cache_read_tokens_reported_of(usage)
        if cache_read_tokens is None:
            cache_read_tokens = cache_read_tokens_of(usage)
        if cache_write_tokens is None:
            cache_write_tokens = cache_write_tokens_of(usage)
        if cache_write_1h_tokens is None:
            cache_write_1h_tokens = cache_write_1h_tokens_of(usage)
        if cache_tokens_in_prompt is None:
            cache_tokens_in_prompt = cache_tokens_in_prompt_of(usage)
        if reasoning_tokens is None:
            reasoning_tokens = reasoning_tokens_of(usage)
        # external_extras drops extras naming our fields; any-llm's own are forwarded so
        # provider_latency_ms_of can read them.
        fields = cls.external_extras(usage)
        fields.update(
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            completion_tokens_details=usage.completion_tokens_details,
            prompt_tokens_details=usage.prompt_tokens_details,
            cache_read_tokens=cache_read_tokens,
            cache_read_tokens_reported=cache_read_tokens_reported,
            cache_write_tokens=cache_write_tokens,
            cache_write_1h_tokens=cache_write_1h_tokens,
            cache_tokens_in_prompt=cache_tokens_in_prompt,
            reasoning_tokens=reasoning_tokens,
            image_output_tokens=image_output_tokens_of(usage),
            provider_web_searches=provider_web_searches_of(usage),
            provider_code_executions=provider_code_executions_of(usage),
            service_tier=service_tier if service_tier is not None else service_tier_of(usage),
            inference_geo=usage.inference_geo,
        )
        return cls(**fields)


def image_output_tokens_of(usage: CompletionUsage) -> int:
    if isinstance(usage, GatewayUsage):
        return usage.image_output_tokens
    details = usage.completion_tokens_details
    return max(int(getattr(details, "image_tokens", None) or 0), 0) if details is not None else 0


def cache_read_tokens_of(usage: CompletionUsage) -> int:
    if isinstance(usage, GatewayUsage):
        return usage.cache_read_tokens
    if usage.prompt_tokens_details is not None:
        return usage.prompt_tokens_details.cached_tokens or 0
    return 0


def cache_read_tokens_reported_of(usage: CompletionUsage) -> bool:
    """Whether the provider actually reported a cache-read count, rather than omitting it."""
    if isinstance(usage, GatewayUsage):
        return usage.cache_read_tokens_reported
    details = usage.prompt_tokens_details
    return details is not None and details.cached_tokens is not None


def reported_cache_read_tokens_of(usage: CompletionUsage) -> int | None:
    """The cache-read count for tracing, or None when the provider did not report one."""
    return cache_read_tokens_of(usage) if cache_read_tokens_reported_of(usage) else None


def reported_responses_cache_read_tokens_of(
    details: InputTokensDetails | OpenResponsesInputTokensDetails | None,
) -> int | None:
    # The Responses SDK requires a numeric cached_tokens field on the wire.
    # Synthesized defaults keep the field unset internally.
    if details is None or "cached_tokens" not in details.model_fields_set:
        return None
    return details.cached_tokens


def cache_write_tokens_of(usage: CompletionUsage) -> int:
    if isinstance(usage, GatewayUsage):
        return usage.cache_write_tokens
    if usage.prompt_tokens_details is not None:
        return usage.prompt_tokens_details.cache_write_tokens or 0
    return 0


def cache_write_1h_tokens_of(usage: CompletionUsage) -> int:
    if isinstance(usage, GatewayUsage):
        return usage.cache_write_1h_tokens
    details = usage.prompt_tokens_details
    if details is not None and details.cache_creation_token_details is not None:
        return details.cache_creation_token_details.ephemeral_1h_input_tokens or 0
    return 0


def cache_tokens_in_prompt_of(usage: CompletionUsage) -> bool:
    """A plain CompletionUsage is OpenAI-shaped, so cached_tokens is a subset of prompt_tokens; the
    Anthropic path sets the flag False.
    """
    if isinstance(usage, GatewayUsage):
        return usage.cache_tokens_in_prompt
    return True


def provider_web_searches_of(usage: CompletionUsage) -> int:
    if isinstance(usage, GatewayUsage):
        return usage.provider_web_searches
    server_tool_use = usage.server_tool_use
    return (server_tool_use.web_search_requests or 0) if server_tool_use is not None else 0


def fold_code_sessions(usage: Any, containers: set[str], *, completed: set[str] | None = None) -> None:
    # Private SDK model attributes survive model copies but are not serialized to the client.
    if usage is not None and containers:
        usage._otari_code_sessions = len(containers)
        usage._otari_code_containers = frozenset(containers)
        if completed is not None:
            usage._otari_completed_code_containers = frozenset(completed)


def folded_code_sessions(usage: Any) -> int:
    count = getattr(usage, "__dict__", {}).get("_otari_code_sessions")
    return count if isinstance(count, int) else 0


def folded_code_containers(usage: Any) -> frozenset[str]:
    containers = getattr(usage, "__dict__", {}).get("_otari_code_containers")
    return containers if isinstance(containers, frozenset) else frozenset()


def folded_completed_code_containers(usage: Any) -> frozenset[str]:
    """The folded containers whose code call completed, for a stream cut before its terminal usage."""
    containers = getattr(usage, "__dict__", {}).get("_otari_completed_code_containers")
    return containers if isinstance(containers, frozenset) else frozenset()


def provider_code_executions_of(usage: CompletionUsage) -> int:
    """Return the container sessions the provider ran code in, which only a :class:`GatewayUsage` carries."""
    return usage.provider_code_executions if isinstance(usage, GatewayUsage) else 0


def service_tier_of(usage: CompletionUsage) -> str | None:
    return usage.service_tier if isinstance(usage, GatewayUsage) else None


def reasoning_tokens_of(usage: CompletionUsage) -> int:
    if isinstance(usage, GatewayUsage):
        return usage.reasoning_tokens
    if usage.completion_tokens_details is not None:
        return usage.completion_tokens_details.reasoning_tokens or 0
    return 0


def provider_reported_cost_of(usage: CompletionUsage, provider: str | None) -> float | None:
    """Only OpenRouter states a cost; in BYOK mode usage.cost is its fee alone, so
    upstream_inference_cost is added. Other providers' cost is ignored.
    """
    if provider != "openrouter":
        return None
    extras = usage.model_extra or {}
    parts = [extras.get("cost")]
    if extras.get("is_byok") is True:
        details = extras.get("cost_details")
        parts.append(details.get("upstream_inference_cost") if isinstance(details, dict) else None)
    amounts = [
        part
        for part in parts
        if isinstance(part, int | float) and not isinstance(part, bool) and math.isfinite(part) and part >= 0
    ]
    if len(amounts) != len(parts):
        return None
    try:
        total = math.fsum(amounts)
    except OverflowError:
        return None
    return total if math.isfinite(total) else None


# Ollama's total_duration includes model load, so compute time is prompt_eval_duration plus
# eval_duration; absent here means not reported.
_PROVIDER_LATENCY_FIELDS: dict[str, tuple[tuple[str, ...], float]] = {
    "groq": (("total_time",), 1_000.0),  # seconds
    "ollama": (("prompt_eval_duration", "eval_duration"), 1e-6),  # nanoseconds
}


def provider_latency_ms_of(usage: CompletionUsage, provider: str | None) -> int | None:
    """Best-effort enrichment only: must never raise or affect billing."""
    if provider is None:
        return None
    field = _PROVIDER_LATENCY_FIELDS.get(provider)
    if field is None:
        return None
    keys, to_ms = field
    extras = usage.model_extra or {}
    raw_values: list[int | float] = []
    for key in keys:
        raw = extras.get(key)
        if isinstance(raw, bool) or not isinstance(raw, int | float) or raw < 0:
            return None
        raw_values.append(raw)
    try:
        scaled = sum(raw_values) * to_ms
    except OverflowError:
        return None
    if not math.isfinite(scaled):
        return None
    return round(scaled)


# Below this many output tokens a rate is mostly fixed overhead (connection, prompt, first token).
MIN_THROUGHPUT_TOKENS = 20


def output_tokens_per_second(completion_tokens: int | None, latency_ms: int | None) -> float | None:
    """Same definition OpenRouter publishes, so the numbers compare; None below
    MIN_THROUGHPUT_TOKENS or with no duration.
    """
    if completion_tokens is None or completion_tokens < MIN_THROUGHPUT_TOKENS or not latency_ms or latency_ms <= 0:
        return None
    return completion_tokens * 1000 / latency_ms
