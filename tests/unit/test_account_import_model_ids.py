"""How an OpenRouter model id reads in Otari."""

import pytest

from gateway.services.account_import._model_ids import match_allowed_models, translate_model_id
from gateway.services.pricing import bundled_catalog


@pytest.mark.parametrize(
    ("source", "after", "change"),
    [
        ("openai/gpt-4o", "openai/gpt-4o", "none"),
        ("openai/gpt-4o:nitro", "openai/gpt-4o", "variant_dropped"),
        ("openai/gpt-4o:floor", "openai/gpt-4o", "variant_dropped"),
        ("openai/gpt-4o:exacto", "openai/gpt-4o", "variant_dropped"),
        ("openai/gpt-4o:online", "openai/gpt-4o", "variant_dropped"),
        ("openai/gpt-5.2:nitro:exacto", "openai/gpt-5.2", "variant_dropped"),
        ("meta-llama/llama-3.3-70b-instruct:free", "meta-llama/llama-3.3-70b-instruct", "free_to_paid"),
        ("poolside/laguna-s-2.1:free:nitro", "poolside/laguna-s-2.1", "free_to_paid"),
        ("~anthropic/claude-sonnet-latest", "~anthropic/claude-sonnet-latest", "latest_alias"),
        ("openrouter/auto", "openrouter/auto", "router_unsupported"),
        ("@preset/my-preset", "@preset/my-preset", "preset_unsupported"),
        ("vendor/model:unknown", "vendor/model:unknown", "none"),
    ],
)
def test_translation(source: str, after: str, change: str) -> None:
    translated = translate_model_id(source)
    assert (translated.before, translated.after, translated.change) == (source, after, change)


def test_allowed_models_match_the_providers_own_ids_and_nothing_more() -> None:
    catalog = bundled_catalog()
    listed = ["gpt-4.1-mini", "gpt-4o", "gpt-4o-mini", "o3", "gpt-4.1"]
    assert match_allowed_models(catalog, "openai", ["openai/gpt-4.1-mini", "openai/gpt-4o"], listed) == [
        "gpt-4.1-mini",
        "gpt-4o",
    ]
    assert match_allowed_models(None, "openai", ["openai/gpt-4o"], listed) == ["gpt-4o"]
    assert match_allowed_models(catalog, "openai", ["openai/not-a-model"], listed) == []


def test_a_listed_model_of_another_vendor_with_the_same_name_is_not_matched() -> None:
    listed = ["vendor-a/foo-1", "vendor-b/foo-1"]
    assert match_allowed_models(None, "together", ["vendor-a/foo-1"], listed) == ["vendor-a/foo-1"]
    assert match_allowed_models(None, "together", ["openai/foo-1"], listed) == []


def test_a_dotted_vendor_prefix_names_the_maker() -> None:
    listed = ["anthropic.shared-model", "openai.shared-model"]
    assert match_allowed_models(None, "bedrock", ["anthropic/shared-model"], listed) == ["anthropic.shared-model"]


def test_a_serving_path_is_not_read_as_a_maker() -> None:
    listed = ["accounts/fireworks/models/glm-5p3"]
    assert match_allowed_models(bundled_catalog(), "fireworks", ["z-ai/glm-5.3"], listed) == listed


def test_an_id_naming_no_maker_matches_only_an_unambiguous_allowed_model() -> None:
    assert match_allowed_models(None, "together", ["vendor-a/foo-1"], ["foo-1"]) == ["foo-1"]
    assert match_allowed_models(None, "together", ["vendor-a/foo-1", "vendor-b/foo-1"], ["foo-1"]) == []
