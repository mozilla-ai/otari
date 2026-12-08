"""Internal usage carrier that extends the provider usage shape with cache counts.

The provider-neutral usage object that flows through the request pipeline is
``any_llm``'s :class:`CompletionUsage` (the OpenAI shape). It exposes a single
``prompt_tokens_details.cached_tokens`` read slot and has no representation for a
cache *write* (creation) charge, which Anthropic bills separately.

:class:`GatewayUsage` subclasses ``CompletionUsage`` so it remains type-compatible
with every signature that already accepts a ``CompletionUsage`` while carrying two
explicit integers: ``cache_read_tokens`` and ``cache_write_tokens``. Capturing these
as plain integers (rather than relying on ``prompt_tokens_details``) lets the report
builder forward them uniformly across providers, including Anthropic cache writes.
"""

import math
from typing import Any

from any_llm.types.completion import CompletionUsage


class GatewayUsage(CompletionUsage):
    """Usage with explicit provider cache-token counts.

    ``cache_read_tokens`` and ``cache_write_tokens`` default to ``0`` so the carrier
    behaves like a plain ``CompletionUsage`` for providers that report no cache usage.
    """

    cache_read_tokens: int = 0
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
    service_tier: str | None = None
    """The tier the provider says it served the call at, ``None`` where it says none.

    Settlement prices the call at this tier, not the one the request asked
    for: a provider may serve a request at another tier than it asked.
    """

    @staticmethod
    def external_extras(usage: CompletionUsage) -> dict[str, Any]:
        """``usage.model_extra`` with any key that names a ``GatewayUsage`` field dropped.

        Extras are provider-controlled and splatted into the constructor, so an
        unfiltered key such as ``cache_write_tokens`` would set a billed field.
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
        """Build a ``GatewayUsage`` from a base ``CompletionUsage`` plus cache counts.

        When ``cache_read_tokens`` / ``cache_write_tokens`` are left as ``None`` they
        fall back to whatever ``usage`` already carries: the explicit fields when
        ``usage`` is itself a :class:`GatewayUsage`, otherwise the OpenAI-style
        ``prompt_tokens_details.cached_tokens`` (a subset of ``prompt_tokens``, purely
        informational for re-pricing). An explicit ``0`` is honored and does not
        trigger the fallback. ``cache_tokens_in_prompt`` defaults to the source's
        value (``True`` for a plain ``CompletionUsage``).
        """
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
        # Forward any-llm's own extras (otari#337) so provider_latency_ms_of can
        # still read them; external_extras drops any that name one of our fields.
        fields = cls.external_extras(usage)
        fields.update(
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            completion_tokens_details=usage.completion_tokens_details,
            prompt_tokens_details=usage.prompt_tokens_details,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            cache_write_1h_tokens=cache_write_1h_tokens,
            cache_tokens_in_prompt=cache_tokens_in_prompt,
            reasoning_tokens=reasoning_tokens,
            image_output_tokens=image_output_tokens_of(usage),
            provider_web_searches=provider_web_searches_of(usage),
            service_tier=service_tier if service_tier is not None else service_tier_of(usage),
            inference_geo=usage.inference_geo,
        )
        return cls(**fields)


def image_output_tokens_of(usage: CompletionUsage) -> int:
    """The image tokens among ``usage``'s completion tokens, as a model that draws images reports them."""
    if isinstance(usage, GatewayUsage):
        return usage.image_output_tokens
    details = usage.completion_tokens_details
    return max(int(getattr(details, "image_tokens", None) or 0), 0) if details is not None else 0


def cache_read_tokens_of(usage: CompletionUsage) -> int:
    """Return the cache-read count carried by ``usage``.

    Handles both :class:`GatewayUsage` (explicit field) and a plain
    ``CompletionUsage`` (falls back to ``prompt_tokens_details.cached_tokens``).
    """
    if isinstance(usage, GatewayUsage):
        return usage.cache_read_tokens
    if usage.prompt_tokens_details is not None:
        return usage.prompt_tokens_details.cached_tokens or 0
    return 0


def cache_write_tokens_of(usage: CompletionUsage) -> int:
    """Return the cache-write count carried by ``usage``.

    Handles both :class:`GatewayUsage` (explicit field) and a plain
    ``CompletionUsage`` (falls back to ``prompt_tokens_details.cache_write_tokens``,
    which any-llm fills for the providers that bill a cache write on Chat
    Completions, such as Anthropic and Gemini's context caches).
    """
    if isinstance(usage, GatewayUsage):
        return usage.cache_write_tokens
    if usage.prompt_tokens_details is not None:
        return usage.prompt_tokens_details.cache_write_tokens or 0
    return 0


def cache_write_1h_tokens_of(usage: CompletionUsage) -> int:
    """Return the 1-hour cache-write subset carried by ``usage``.

    Handles both :class:`GatewayUsage` (explicit field) and a plain
    ``CompletionUsage`` (falls back to
    ``prompt_tokens_details.cache_creation_token_details.ephemeral_1h_input_tokens``,
    which any-llm fills on Chat Completions for Anthropic and Gemini's context caches).
    """
    if isinstance(usage, GatewayUsage):
        return usage.cache_write_1h_tokens
    details = usage.prompt_tokens_details
    if details is not None and details.cache_creation_token_details is not None:
        return details.cache_creation_token_details.ephemeral_1h_input_tokens or 0
    return 0


def cache_tokens_in_prompt_of(usage: CompletionUsage) -> bool:
    """Whether the usage's cache counts are already included in ``prompt_tokens``.

    A plain ``CompletionUsage`` is always OpenAI-shaped (``cached_tokens`` is a
    subset of ``prompt_tokens``), so it returns ``True``. A :class:`GatewayUsage`
    reports its explicit flag; the Anthropic path sets it ``False``.
    """
    if isinstance(usage, GatewayUsage):
        return usage.cache_tokens_in_prompt
    return True


def provider_web_searches_of(usage: CompletionUsage) -> int:
    """Return the searches the provider ran itself.

    Handles both :class:`GatewayUsage` (explicit field) and a plain
    ``CompletionUsage`` (falls back to ``server_tool_use.web_search_requests``,
    which any-llm fills for Gemini's Google Search grounding).
    """
    if isinstance(usage, GatewayUsage):
        return usage.provider_web_searches
    server_tool_use = usage.server_tool_use
    return (server_tool_use.web_search_requests or 0) if server_tool_use is not None else 0


def service_tier_of(usage: CompletionUsage) -> str | None:
    """Return the tier the provider served the call at, which only a :class:`GatewayUsage` carries."""
    return usage.service_tier if isinstance(usage, GatewayUsage) else None


def reasoning_tokens_of(usage: CompletionUsage) -> int:
    """Return the reasoning-token count carried by ``usage``.

    Handles both :class:`GatewayUsage` (explicit field) and a plain
    ``CompletionUsage`` (falls back to ``completion_tokens_details.reasoning_tokens``).
    """
    if isinstance(usage, GatewayUsage):
        return usage.reasoning_tokens
    if usage.completion_tokens_details is not None:
        return usage.completion_tokens_details.reasoning_tokens or 0
    return 0


def provider_reported_cost_of(usage: CompletionUsage, provider: str | None) -> float | None:
    """What ``provider`` says the call cost, in USD, or ``None`` where it says nothing usable.

    Only OpenRouter states one, as ``usage.cost``. On a key in its BYOK mode
    that is OpenRouter's fee alone, and the upstream's charge to the key is
    ``cost_details.upstream_inference_cost``, so the two are summed. Any other
    provider's ``cost`` extra is ignored: nothing says what unit it is in.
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


# Provider-specific field(s) any-llm leaves in ``usage.model_extra`` that sum to
# actual compute time, and the multiplier that converts the sum's unit to
# milliseconds (otari#337). Absent here means "not reported": most providers
# expose no server-side timing in the response body at all.
#
# Ollama's own ``total_duration`` is the whole server-side request, including
# ``load_duration`` (loading the model into memory), which dominates on a cold
# model and is not compute time in the sense this column reports for Groq.
# any-llm forwards ``prompt_eval_duration`` and ``eval_duration`` separately
# (see any_llm.providers.ollama.utils._extract_ollama_timing_details); their
# sum is Ollama's actual prompt+generation compute time, excluding load.
_PROVIDER_LATENCY_FIELDS: dict[str, tuple[tuple[str, ...], float]] = {
    "groq": (("total_time",), 1_000.0),  # seconds
    "ollama": (("prompt_eval_duration", "eval_duration"), 1e-6),  # nanoseconds
}


def provider_latency_ms_of(usage: CompletionUsage, provider: str | None) -> int | None:
    """Best-effort provider-reported compute time for ``provider``, in ms.

    ``None`` when the provider is not in the table, any of its fields is
    absent, negative, or not a plain finite number: this only enriches a
    row and must never raise or affect billing.
    """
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


# Below this many output tokens a request's rate is mostly fixed overhead (the
# connection, the prompt, the first token), so it says little about how fast the
# provider generates.
MIN_THROUGHPUT_TOKENS = 20


def output_tokens_per_second(completion_tokens: int | None, latency_ms: int | None) -> float | None:
    """Output tokens over the request's whole duration, time to first token included.

    The same definition OpenRouter publishes, so the two numbers compare. ``None``
    for a response shorter than ``MIN_THROUGHPUT_TOKENS`` or with no duration.
    """
    if completion_tokens is None or completion_tokens < MIN_THROUGHPUT_TOKENS or not latency_ms or latency_ms <= 0:
        return None
    return completion_tokens * 1000 / latency_ms
