from __future__ import annotations

import uuid

from any_llm.types.completion import CompletionUsage

from gateway.core.config import GatewayConfig
from gateway.log_config import logger
from gateway.services.inference import chat_user_fields
from gateway.services.provider_kwargs import require_declared_credential, resolve_provider_selector
from gateway.services.providers import (
    CountryGate,
    CountryNotServedError,
    acompletion,
    ensure_provider_country,
    filter_names_of,
    hosted_implementation,
    provider_filter_refusal,
)

_DESCRIBE_PROMPT = (
    "You are assisting a text-only language model that cannot see images. "
    "Describe the following image thoroughly and objectively so the model can "
    "reason about it: transcribe any visible text verbatim, and describe layout, "
    "charts, diagrams, tables, and notable visual details. Reply with the "
    "description only."
)


async def describe_image(
    config: GatewayConfig,
    image_data_url: str,
    *,
    upstream_user: str | None,
    country_gate: CountryGate | None = None,
    workspace_id: uuid.UUID | None = None,
) -> tuple[str | None, CompletionUsage | None]:
    """description is None for no model or a failed side-call, so the caller falls back to OCR or
    drop instead of failing the request.
    """
    model = config.vision_describe_model
    if not model:
        return None, None

    resolved = resolve_provider_selector(config, model)
    try:
        ensure_provider_country(config, country_gate, resolved.instance, resolved.provider.value)
    except CountryNotServedError as exc:
        logger.info("vision describe via %s skipped: provider_supported_countries closes it to %s", model, exc.closed)
        return None, None
    refusal = provider_filter_refusal(
        workspace_id,
        names=filter_names_of(resolved.instance),
        implementation=hosted_implementation(resolved.instance) or resolved.provider.value,
        model=resolved.model,
    )
    if refusal is not None:
        logger.info("vision describe via %s skipped: the %s's provider filters refuse it", model, refusal.level)
        return None, None
    provider, model_name = resolved.provider, resolved.model
    provider_kwargs = resolved.kwargs
    user_fields = (
        chat_user_fields(provider, upstream_user, model=model_name, overrides=config.model_end_user_fields)
        if upstream_user is not None
        else {}
    )

    try:
        require_declared_credential(config, resolved.instance, provider, provider_kwargs)
        completion = await acompletion(
            model=model_name,
            provider=provider,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _DESCRIBE_PROMPT},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ],
                }
            ],
            max_tokens=config.vision_describe_max_tokens,
            **provider_kwargs,
            **user_fields,
        )
    except Exception as exc:  # noqa: BLE001 - captioning is best-effort
        logger.warning("vision describe via %s failed: %s", model, exc)
        return None, None

    usage = getattr(completion, "usage", None)
    try:
        content = completion.choices[0].message.content  # type: ignore[union-attr]
    except (AttributeError, IndexError):
        return None, usage
    if isinstance(content, str) and content.strip():
        return content.strip(), usage
    return None, usage
