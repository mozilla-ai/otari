from types import SimpleNamespace
from typing import Any

from gateway.api.routes.catalog import _summary


def _offering(provider: str, *, described: bool, price: float) -> Any:
    metadata = (
        SimpleNamespace(
            name="GPT OSS 120B",
            description="Open-weight reasoning model",
            family="gpt-oss",
            reasoning=True,
            tool_call=True,
            structured_output=True,
            attachment=False,
            temperature=True,
            input_modalities=["text"],
            output_modalities=["text"],
            release_date="2025-08-05",
            knowledge_cutoff="2024-06",
            open_weights=True,
            deprecated=False,
        )
        if described
        else None
    )
    wire = SimpleNamespace(
        provider=provider,
        provider_type="openai",
        selector=f"{provider}:openai/gpt-oss-120b",
        pricing=SimpleNamespace(input_price_per_million=price, output_price_per_million=price * 5, unit="token"),
        context_window=131072 if described else None,
        max_output_tokens=131072 if described else None,
        zero_data_retention=False,
        data_locations=[],
        price_source="deployment",
        discovered=False,
    )
    return SimpleNamespace(wire=wire, metadata=metadata, model_id="openai/gpt-oss-120b", type=None)


def test_a_model_left_one_undescribed_offering_is_still_described_by_all_of_them() -> None:
    identity: Any = SimpleNamespace(id="openai/gpt-oss-120b", name="gpt-oss-120b", vendor="OpenAI")
    described = _offering("deepinfra", described=True, price=0.09)
    allowed = _offering("groq-cloud", described=False, price=0.0855)

    bare = _summary(identity, [allowed])
    summary = _summary(identity, [allowed], described_by=[allowed, described])

    assert (bare.context_window, bare.capabilities.reasoning) == (None, False)
    assert summary.context_window == 131072
    assert summary.capabilities.reasoning and summary.open_weights
    assert summary.description == "Open-weight reasoning model"
    # Who serves it and at what price stay the allowed offering's.
    assert summary.providers == ["groq-cloud"]
    assert summary.offering_count == 1
    assert summary.min_input_price_per_million == 0.0855
