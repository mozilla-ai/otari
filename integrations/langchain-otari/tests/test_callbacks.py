from decimal import Decimal

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, Generation, LLMResult
from langchain_otari import OtariUsageCallbackHandler


def test_usage_per_prompt() -> None:
    def choice(**route: object) -> ChatGeneration:
        return ChatGeneration(message=AIMessage(content="ok", response_metadata={"otari": route}))

    priced = choice(cost_usd="0.12", tool_cost_usd="0.02", provider="one", fallback=True)
    usage = OtariUsageCallbackHandler()
    usage.on_llm_end(
        LLMResult(
            generations=[
                [priced, priced],
                [choice(provider="two", attempt_count=2)],
                [choice(cost_usd="NaN")],
                [choice(cost_usd="0.00", provider="one")],
                [ChatGeneration(message=AIMessage(content="other"))],
                [Generation(text="other")],
                [],
            ]
        )
    )
    assert usage.total_cost_usd == Decimal("0.12")
    assert usage.calls == 4
    assert usage.missing_costs == 2
    assert usage.fallbacks == 1
    assert usage.providers == {"one": 2, "two": 1}
