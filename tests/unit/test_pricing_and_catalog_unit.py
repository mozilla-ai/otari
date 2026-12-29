from __future__ import annotations

from decimal import Decimal

import pytest
from any_llm import LLMProvider
from fastapi import status

import any_fetch
import any_search
from gateway.api.routes._pipeline import names_stored_provider_state
from gateway.core.metered_pricing import allocate_rounded_total
from gateway.exceptions.inference_exceptions import EmbeddingOptionUnsupportedError
from gateway.services.inference import InferenceService
from gateway.services.merged_catalog_service import DataLocations
from gateway.services.providers._hosted_vendors import OTHER_VENDOR, vendor_of
from gateway.services.routing import HOLD_INPUT_TOKENS, HOLD_OUTPUT_TOKENS, RecommenderPrice
from gateway.services.tools._search_provider_catalog import _option_schemas

_LOCATIONS = DataLocations(
    hosted={"berlin": ("DE", "US"), "legacy@eu": ("DE",)},
    regions={"berlin@virginia": ("US",)},
)
_RECOMMENDER_PRICE = RecommenderPrice(input_price_per_million=Decimal("3"), output_price_per_million=Decimal("15"))


def _served_search_options(kind: str, *, reports_cost: bool = False) -> dict[str, tuple[bool, bool]]:
    update = {"reports_cost": reports_cost}
    metadata: any_search.ProviderMetadata | any_fetch.ProviderMetadata = (
        any_search.AnySearch.get_provider_metadata("fake").model_copy(update=update)
        if kind == "search"
        else any_fetch.AnyFetch.get_provider_metadata("fake").model_copy(update=update)
    )
    return {option.name: (option.cost_tier, option.operator_only) for option in _option_schemas(metadata)}


def test_batch_cost_allocation_uses_result_order_for_equal_remainders() -> None:
    total, costs = allocate_rounded_total([Decimal("0.0000005"), Decimal("0.0000005")])

    assert total == Decimal("0.000001")
    assert costs == [Decimal("0.000001"), Decimal("0.000000")]


def test_batch_cost_allocation_preserves_unpriced_lines() -> None:
    total, costs = allocate_rounded_total([None, Decimal("0.0000014"), None])

    assert total == Decimal("0.000001")
    assert costs == [None, Decimal("0.000001"), None]


def test_batch_cost_allocation_without_priced_lines() -> None:
    assert allocate_rounded_total([None, None]) == (None, [None, None])


def test_hosted_vendor_known_org_prefix_names_its_vendor() -> None:
    assert vendor_of("together", "Qwen/Qwen3.5-9B") == "Alibaba"
    assert vendor_of("together", "deepseek-ai/DeepSeek-V3.2") == "DeepSeek"


def test_hosted_vendor_unknown_org_prefix_is_kept_as_spelled() -> None:
    assert vendor_of("together", "black-forest-labs/FLUX.1-schnell") == "black-forest-labs"


def test_hosted_vendor_own_provider_names_it_for_a_bare_model() -> None:
    assert vendor_of("openai", "dall-e-3") == "OpenAI"


def test_hosted_vendor_bare_model_on_a_reseller_is_other() -> None:
    assert vendor_of("together", "m2-bert-80M-retrieval") == OTHER_VENDOR


def test_hosted_vendor_another_otari_is_read_under_the_vendor_segment() -> None:
    assert vendor_of("otari", "z-ai/glm-5.3") == "Z.ai"


@pytest.mark.parametrize("provider", [LLMProvider.COHERE, LLMProvider.VOYAGE])
def test_embedding_input_type_is_forwarded_to_a_provider_that_reads_it(provider: LLMProvider) -> None:
    assert InferenceService.embedding_provider_options(provider, selector="m", input_type="search_query") == {
        "input_type": "search_query"
    }


@pytest.mark.parametrize("provider", [LLMProvider.COHERE, LLMProvider.OPENAI])
def test_embedding_no_option_sent_adds_nothing(provider: LLMProvider) -> None:
    assert InferenceService.embedding_provider_options(provider, selector="m", input_type=None) == {}


def test_embedding_input_type_for_another_provider_is_a_400_naming_the_requested_selector() -> None:
    with pytest.raises(EmbeddingOptionUnsupportedError) as caught:
        InferenceService.embedding_provider_options(LLMProvider.OPENAI, selector="my-alias", input_type="search_query")
    assert caught.value.status_code == status.HTTP_400_BAD_REQUEST
    assert caught.value.message == "'input_type' is not supported for model 'my-alias'"


def test_data_locations_for_a_hosted_offering_use_its_provider() -> None:
    assert _LOCATIONS.of("berlin", "hosted") == ["DE", "US"]
    assert _LOCATIONS.of("legacy@eu", "hosted") == ["DE"]


def test_data_locations_for_a_pinned_region_use_that_region() -> None:
    assert _LOCATIONS.of("berlin@virginia", "hosted") == ["US"]
    assert _LOCATIONS.of("berlin@virginia", "organization") == ["US"]


def test_data_locations_ignore_non_hosted_instances_sharing_a_name() -> None:
    assert _LOCATIONS.of("berlin", "organization") == []
    assert _LOCATIONS.of("berlin", "deployment") == []
    assert _LOCATIONS.of("legacy@eu", "organization") == []
    assert _LOCATIONS.of("nebius", "hosted") == []


def test_data_locations_ignore_deployment_instances_named_like_a_region() -> None:
    assert _LOCATIONS.of("berlin@virginia", "deployment") == []


@pytest.mark.parametrize("kind", ["search", "fetch"])
def test_a_cost_tier_is_operator_only_where_no_cost_is_reported(kind: str) -> None:
    served = _served_search_options(kind)
    assert served["depth"] == (True, True)
    assert served["account"] == (False, True)
    assert served["delay"] == (False, False)


@pytest.mark.parametrize("kind", ["search", "fetch"])
def test_a_cost_tier_is_open_where_the_provider_reports_the_cost(kind: str) -> None:
    served = _served_search_options(kind, reports_cost=True)
    assert served["depth"] == (True, False)
    assert served["account"] == (False, True)


@pytest.mark.parametrize(
    ("call_kwargs", "field"),
    [
        ({"previous_response_id": "resp_abc"}, "previous_response_id"),
        ({"conversation": "conv_abc"}, "conversation"),
        ({"conversation": {"id": "conv_abc"}}, "conversation"),
        ({"input_data": [{"type": "item_reference", "id": "msg_abc"}]}, "item_reference"),
        ({"extra_body": {"input": [{"type": "item_reference", "id": "msg_abc"}]}}, "item_reference"),
    ],
    ids=["previous-response", "conversation-id", "conversation-object", "item-reference", "codex-input"],
)
def test_a_stored_provider_state_id_is_named(call_kwargs: dict[str, object], field: str) -> None:
    assert names_stored_provider_state(call_kwargs) == field


@pytest.mark.parametrize(
    "call_kwargs",
    [
        {},
        {"previous_response_id": None, "conversation": None},
        {"input_data": "Hi"},
        {"input_data": [{"type": "message", "role": "user", "content": "Hi", "id": "msg_abc"}]},
        {"extra_body": {"input": "Hi"}},
    ],
    ids=["none", "null", "text-input", "echoed-item", "codex-text-input"],
)
def test_nothing_else_names_stored_provider_state(call_kwargs: dict[str, object]) -> None:
    assert names_stored_provider_state(call_kwargs) is None


def test_recommender_charge_is_the_tokens_at_the_rates() -> None:
    assert _RECOMMENDER_PRICE.charge(input_tokens=1_000_000, output_tokens=1_000_000) == Decimal("18.000000")
    assert _RECOMMENDER_PRICE.charge(input_tokens=2_000, output_tokens=100) == Decimal("0.007500")


def test_recommender_no_tokens_charge_nothing() -> None:
    assert _RECOMMENDER_PRICE.charge(input_tokens=0, output_tokens=0) == Decimal("0.000000")


def test_recommender_charge_is_rounded_half_up_to_the_micro_dollar() -> None:
    assert _RECOMMENDER_PRICE.charge(input_tokens=1, output_tokens=0) == Decimal("0.000003")
    assert RecommenderPrice(input_price_per_million=Decimal("0.5")).charge(input_tokens=1, output_tokens=0) == Decimal(
        "0.000001"
    )
    assert RecommenderPrice(input_price_per_million=Decimal("0.4")).charge(input_tokens=1, output_tokens=0) == Decimal(
        "0.000000"
    )


def test_recommender_hold_covers_the_largest_call_and_rounds_up() -> None:
    hold = _RECOMMENDER_PRICE.hold()

    assert hold == _RECOMMENDER_PRICE.charge(input_tokens=HOLD_INPUT_TOKENS, output_tokens=HOLD_OUTPUT_TOKENS)
    assert hold >= _RECOMMENDER_PRICE.charge(input_tokens=HOLD_INPUT_TOKENS, output_tokens=HOLD_OUTPUT_TOKENS)
    tiny = RecommenderPrice(input_price_per_million=Decimal("0.00000001"))
    assert tiny.hold() == Decimal("0.000001")
    assert tiny.hold() > tiny.charge(input_tokens=HOLD_INPUT_TOKENS, output_tokens=0)


def test_recommender_default_price_is_free() -> None:
    assert RecommenderPrice().hold() == Decimal("0.000000")
