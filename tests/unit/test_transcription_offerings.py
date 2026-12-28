"""A model reaches a provider that has the endpoint, is not listed where none does, and a provider that lacks it
is refused by name.
"""

from collections.abc import Iterator

import pytest
from any_llm import AnyLLM, LLMProvider
from any_llm.providers.together import TogetherProvider

from gateway.core.config import GatewayConfig
from gateway.models.routing import RoutingConfig
from gateway.services import catalog as selectors
from gateway.services.catalog import (
    EMBEDDING,
    RERANK,
    SPEECH,
    TRANSCRIPTION,
    provider_supports,
    unsupported_detail,
)
from gateway.services.merged_catalog_service import ModelObject, ModelPricingInfo
from gateway.services.provider_kwargs import resolve_provider_selector
from gateway.services.selector_index_service import models_by_identity
from gateway.types.models_dev import ModelsDevCatalog, ModelsDevModel, ModelsDevProvider, models_dev_provider_id

_OVH = "ovhcloud:openai/whisper-large-v3"
_TOGETHER = "together:openai/whisper-large-v3"
_DEEPINFRA = "deepinfra:openai/whisper-large-v3"
_ID = "openai/whisper-large-v3"


@pytest.fixture
def config() -> GatewayConfig:
    return GatewayConfig(
        master_key="k",
        providers={"ovhcloud": {"api_key": "x"}, "together": {"api_key": "x"}, "deepinfra": {"api_key": "x"}},
    )


@pytest.fixture(autouse=True)
def _no_index() -> Iterator[None]:
    selectors.reset_selector_index()
    yield
    selectors.reset_selector_index()


def _index(*selector_list: str) -> None:
    rows = [
        selectors.OfferingRow(selector, selector.partition(":")[0], selector.partition(":")[0], 0.1 * (n + 1))
        for n, selector in enumerate(selector_list)
    ]
    selectors.set_selector_index(
        selectors.build_selector_index(rows, {_ID: ("whisper-large-v3", tuple(selector_list))})
    )


def _catalog(**types: str) -> ModelsDevCatalog:
    """One provider per keyword, each serving the whisper model as the given type."""
    return ModelsDevCatalog(
        providers={
            models_dev_provider_id(provider): ModelsDevProvider(
                id=models_dev_provider_id(provider),
                name=provider,
                doc=None,
                models={"openai/whisper-large-v3": ModelsDevModel(id="openai/whisper-large-v3", type=kind)},
            )
            for provider, kind in types.items()
        }
    )


def _offering(selector: str) -> ModelObject:
    return ModelObject(
        id=selector,
        created=0,
        owned_by=selector.partition(":")[0],
        pricing=ModelPricingInfo(input_price_per_million=1.0, output_price_per_million=1.0),
    )


def test_ovhcloud_resolves_to_a_class_that_cannot_transcribe() -> None:
    config = GatewayConfig(master_key="k", providers={"ovhcloud": {"api_key": "x"}})
    resolved = resolve_provider_selector(config, _OVH)

    assert AnyLLM.get_provider_class(resolved.provider).__name__ == "OvhcloudProvider"
    assert not provider_supports(resolved.provider, TRANSCRIPTION)


def test_a_catalog_id_reaches_the_offering_that_can_transcribe(config: GatewayConfig) -> None:
    _index(_OVH, _TOGETHER, _DEEPINFRA)

    assert resolve_provider_selector(config, _ID).instance == "ovhcloud"
    assert resolve_provider_selector(config, _ID, capability=TRANSCRIPTION).instance == "deepinfra"


def test_a_catalog_id_nobody_can_transcribe_keeps_the_best_offering_to_name_it(config: GatewayConfig) -> None:
    _index(_OVH, _TOGETHER)

    assert resolve_provider_selector(config, _ID, capability=TRANSCRIPTION).instance == "ovhcloud"


def test_a_named_provider_is_never_moved(config: GatewayConfig) -> None:
    _index(_OVH, _DEEPINFRA)

    assert resolve_provider_selector(config, _OVH, capability=TRANSCRIPTION).instance == "ovhcloud"


def test_the_flag_decides_so_an_upgrade_enables_a_provider(
    config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    _index(_TOGETHER, _DEEPINFRA)
    assert resolve_provider_selector(config, _ID, capability=TRANSCRIPTION).instance == "deepinfra"

    monkeypatch.setattr(TogetherProvider, "SUPPORTS_AUDIO_TRANSCRIPTION", True)

    assert resolve_provider_selector(config, _ID, capability=TRANSCRIPTION).instance == "together"


def test_a_class_any_llm_cannot_load_counts_as_capable() -> None:
    assert provider_supports("no-such-provider", TRANSCRIPTION)


@pytest.mark.parametrize(
    ("provider", "capability", "supported"),
    [
        (LLMProvider.OPENAI, TRANSCRIPTION, True),
        (LLMProvider.DEEPINFRA, TRANSCRIPTION, True),
        (LLMProvider.MISTRAL, TRANSCRIPTION, False),
        (LLMProvider.TOGETHER, TRANSCRIPTION, False),
        (LLMProvider.GROQ, SPEECH, True),
        (LLMProvider.ANTHROPIC, SPEECH, False),
        (LLMProvider.OPENAI, EMBEDDING, True),
        (LLMProvider.ANTHROPIC, EMBEDDING, False),
        (LLMProvider.COHERE, RERANK, True),
        (LLMProvider.OPENAI, RERANK, False),
    ],
)
def test_support_is_read_from_the_any_llm_flag(provider: LLMProvider, capability: object, supported: bool) -> None:
    assert provider_supports(provider, capability) is supported  # type: ignore[arg-type]


def test_the_refusal_for_an_alias_or_policy_names_the_model_sent_not_the_provider() -> None:
    detail = unsupported_detail(LLMProvider("ovhcloud"), TRANSCRIPTION, alias="house-stt")

    assert detail == (
        "The provider behind model 'house-stt' does not offer audio transcription through Otari. "
        "Choose another model from /api/v1/models."
    )
    assert "ovhcloud" not in detail


def test_the_refusal_names_the_provider_and_points_at_the_listing() -> None:
    detail = unsupported_detail(LLMProvider("ovhcloud"), TRANSCRIPTION)

    assert detail == (
        "Provider 'ovhcloud' does not offer audio transcription through Otari. "
        "Choose another model from /api/v1/models."
    )


def test_a_model_no_provider_can_transcribe_is_not_listed(config: GatewayConfig) -> None:
    catalog = _catalog(ovhcloud="transcription", together="transcription")

    assert models_by_identity(config, catalog, [_offering(_OVH), _offering(_TOGETHER)]) == []


def test_a_model_one_provider_can_transcribe_stays_listed_on_that_provider(config: GatewayConfig) -> None:
    catalog = _catalog(ovhcloud="transcription", together="transcription", deepinfra="transcription")
    _index(_OVH, _TOGETHER, _DEEPINFRA)

    listed = models_by_identity(config, catalog, [_offering(_OVH), _offering(_TOGETHER), _offering(_DEEPINFRA)])

    assert [row.id for row in listed] == [_ID]
    assert selectors.resolve_catalog_offerings(_ID)[0] == _OVH


def test_a_provider_that_gains_the_flag_is_listed(config: GatewayConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = _catalog(together="transcription")
    assert models_by_identity(config, catalog, [_offering(_TOGETHER)]) == []

    monkeypatch.setattr(TogetherProvider, "SUPPORTS_AUDIO_TRANSCRIPTION", True)

    assert [row.id for row in models_by_identity(config, catalog, [_offering(_TOGETHER)])] == [_ID]


@pytest.mark.parametrize("kind", ["chat", "other", None])
def test_a_model_that_is_not_known_to_be_transcription_stays_listed(config: GatewayConfig, kind: str | None) -> None:
    catalog = _catalog(ovhcloud=kind or "chat") if kind else None
    if kind == "other":
        catalog = _catalog(ovhcloud="unrecognized")

    assert [row.id for row in models_by_identity(config, catalog, [_offering(_OVH)])] == [_ID]


def test_an_embedding_model_on_a_provider_without_embeddings_is_not_listed(config: GatewayConfig) -> None:
    catalog = ModelsDevCatalog(
        providers={
            "anthropic": ModelsDevProvider(
                id="anthropic", name="a", doc=None, models={"embed-x": ModelsDevModel(id="embed-x", type="embedding")}
            ),
            "openai": ModelsDevProvider(
                id="openai", name="o", doc=None, models={"embed-y": ModelsDevModel(id="embed-y", type="embedding")}
            ),
        }
    )
    config = GatewayConfig(master_key="k", providers={"anthropic": {"api_key": "x"}, "openai": {"api_key": "x"}})

    listed = models_by_identity(config, catalog, [_offering("anthropic:embed-x"), _offering("openai:embed-y")])

    assert [row.id for row in listed] == ["embed-y"]


def test_a_policy_targeting_a_catalog_id_reaches_the_offering_that_can_transcribe() -> None:
    config = GatewayConfig(
        master_key="k",
        providers={"ovhcloud": {"api_key": "x"}, "deepinfra": {"api_key": "x"}},
        routing=RoutingConfig.model_validate({"policies": {"stt": {"select": [{"default": _ID}]}}}),
    )
    _index(_OVH, _DEEPINFRA)

    assert resolve_provider_selector(config, "stt").instance == "ovhcloud"
    resolved = resolve_provider_selector(config, "stt", capability=TRANSCRIPTION)
    assert (resolved.instance, resolved.alias) == ("deepinfra", "stt")


_MINIMAX = "minimax:speech-2.6-turbo"
_TOGETHER_SPEECH = "together:minimax/speech-2.6-turbo"
_SPEECH_ID = "minimax/speech-2.6-turbo"


def test_a_catalog_id_that_reads_as_provider_slash_model_moves_to_a_capable_offering() -> None:
    config = GatewayConfig(master_key="k", providers={"minimax": {"api_key": "x"}, "together": {"api_key": "x"}})
    rows = [
        selectors.OfferingRow(_MINIMAX, "minimax", "minimax", 0.1),
        selectors.OfferingRow(_TOGETHER_SPEECH, "together", "together", 0.2),
    ]
    selectors.set_selector_index(
        selectors.build_selector_index(rows, {_SPEECH_ID: ("speech-2.6-turbo", (_MINIMAX, _TOGETHER_SPEECH))})
    )

    assert resolve_provider_selector(config, _SPEECH_ID).instance == "minimax"
    assert resolve_provider_selector(config, _SPEECH_ID, capability=SPEECH).instance == "together"
    # A pinned spelling is the caller's choice.
    assert resolve_provider_selector(config, _MINIMAX, capability=SPEECH).instance == "minimax"


def test_a_policy_targeting_a_slash_spelled_catalog_id_reaches_a_capable_offering() -> None:
    config = GatewayConfig(
        master_key="k",
        providers={"minimax": {"api_key": "x"}, "together": {"api_key": "x"}},
        routing=RoutingConfig.model_validate({"policies": {"voice": {"select": [{"default": _SPEECH_ID}]}}}),
    )
    rows = [
        selectors.OfferingRow(_MINIMAX, "minimax", "minimax", 0.1),
        selectors.OfferingRow(_TOGETHER_SPEECH, "together", "together", 0.2),
    ]
    selectors.set_selector_index(
        selectors.build_selector_index(rows, {_SPEECH_ID: ("speech-2.6-turbo", (_MINIMAX, _TOGETHER_SPEECH))})
    )

    assert resolve_provider_selector(config, "voice", capability=SPEECH).instance == "together"


def test_a_catalog_id_skips_the_offerings_the_key_may_not_use(config: GatewayConfig) -> None:
    _index(_OVH, _TOGETHER, _DEEPINFRA)

    picked = resolve_provider_selector(config, _ID, capability=TRANSCRIPTION, allowlist=["ovhcloud:*", "deepinfra:*"])
    assert picked.instance == "deepinfra"
    # Nothing the key may use can transcribe, so the first offering stays and the allow-list refuses it.
    refused = resolve_provider_selector(config, _ID, capability=TRANSCRIPTION, allowlist=["ovhcloud:*", "together:*"])
    assert refused.instance == "ovhcloud"
    assert resolve_provider_selector(config, _ID, capability=TRANSCRIPTION, allowlist=[]).instance == "ovhcloud"


def test_a_configured_instance_is_judged_by_its_own_provider_not_a_hosted_one_of_the_same_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "gateway.services.selector_index_service.hosted_implementation",
        lambda name: "anthropic" if name == "my-provider" else None,
    )
    catalog = ModelsDevCatalog(
        providers={
            "openai": ModelsDevProvider(
                id="openai", name="m", doc=None, models={"embed-z": ModelsDevModel(id="embed-z", type="embedding")}
            )
        }
    )
    config = GatewayConfig(master_key="k", providers={"my-provider": {"provider_type": "openai", "api_key": "x"}})

    listed = models_by_identity(config, catalog, [_offering("my-provider:embed-z")])

    assert [row.id for row in listed] == ["embed-z"]
