"""Who made a recorded model id, as the catalog or the id itself says."""

from collections.abc import Iterator

import pytest

from gateway.services import catalog as selectors
from gateway.services.catalog import ModelNames


@pytest.fixture(autouse=True)
def _index() -> Iterator[None]:
    selectors.set_selector_index(
        selectors.build_selector_index(
            [
                selectors.OfferingRow("moonshot:kimi-k2.6", "moonshot", "moonshot", 0.9),
                selectors.OfferingRow("local:inkling", "local", "openai", None),
            ],
            {
                "moonshotai/kimi-k2.6": ("kimik26", ("moonshot:kimi-k2.6",)),
                "inkling": ("inkling", ("local:inkling",)),
            },
            names={"moonshotai/kimi-k2.6": "Kimi K2.6", "inkling": "Inkling"},
        )
    )
    yield
    selectors.reset_selector_index()


def _makers(*model_ids: str) -> dict[str, str | None]:
    return {model_id: name.maker for model_id, name in ModelNames.current().of(model_ids).items()}


def test_a_catalog_model_is_made_by_the_vendor_its_catalog_id_starts_with() -> None:
    """A catalog id with no vendor prefix names no maker, rather than reading the model's own name as one."""
    assert _makers("kimi-k2.6", "inkling") == {"kimi-k2.6": "moonshotai", "inkling": None}


def test_an_id_the_catalog_lacks_is_made_by_its_org_or_its_family() -> None:
    assert _makers("anthropic/claude-sonnet-5", "claude-sonnet-5", "deepseek-ai/DeepSeek-V9") == {
        "anthropic/claude-sonnet-5": "anthropic",
        "claude-sonnet-5": "anthropic",
        "deepseek-ai/DeepSeek-V9": "deepseek",
    }


def test_an_id_that_names_its_owner_or_an_unknown_org_has_no_maker() -> None:
    """Someone's own model, a fine-tune say, is not credited to the lab it may have started from."""
    assert _makers("accounts/acme/models/llama-tuned", "acme/Llama-3.1-8B-Instruct") == {
        "accounts/acme/models/llama-tuned": None,
        "acme/Llama-3.1-8B-Instruct": None,
    }
