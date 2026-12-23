from types import SimpleNamespace
from typing import Any

from gateway.api.routes.catalog import _filter_display_name


def _grouped(**providers: str) -> Any:
    return SimpleNamespace(
        catalog=SimpleNamespace(providers={key: SimpleNamespace(name=name) for key, name in providers.items()})
    )


def test_a_hosted_name_that_is_a_models_dev_provider_reads_as_it() -> None:
    grouped = _grouped(**{"amazon-bedrock": "Amazon Bedrock", "openai": "OpenAI"})

    assert _filter_display_name(grouped, "amazon-bedrock", "openai") == "Amazon Bedrock"


def test_any_other_name_reads_as_its_implementation() -> None:
    grouped = _grouped(openai="OpenAI", deepinfra="Deep Infra")

    assert _filter_display_name(grouped, "deepinfra", "deepinfra") == "Deep Infra"
    assert _filter_display_name(grouped, "groq-cloud", "openai") == "OpenAI (groq-cloud)"


def test_without_a_catalog_the_name_stands() -> None:
    no_catalog: Any = SimpleNamespace(catalog=None)

    assert _filter_display_name(no_catalog, "groq-cloud", "openai") == "groq-cloud"
