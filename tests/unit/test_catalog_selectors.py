"""The spellings a request may use for a model, and where they resolve."""

import uuid
from collections.abc import Iterator

import pytest
from any_llm.exceptions import AnyLLMError

from gateway.core.config import GatewayConfig
from gateway.services import catalog as selectors
from gateway.services.model_identity import OfferingSeed, group_offerings
from gateway.services.pricing import bundled_catalog
from gateway.services.provider_kwargs import resolve_catalog_fallback, resolve_provider_selector
from gateway.types.models_dev import ModelsDevCatalog

_ROWS = [
    selectors.OfferingRow("nebius:zai-org/GLM-5.3", "nebius", "nebius", 0.5),
    selectors.OfferingRow("fireworks:accounts/fireworks/models/glm-5p3", "fireworks", "fireworks", 0.7),
    selectors.OfferingRow("fireworks:accounts/fireworks/models/glm-5p3-fp8", "fireworks", "fireworks", 0.6),
    selectors.OfferingRow("cerebras:gpt-oss-120b", "cerebras", "cerebras", None),
]
_IDENTITIES = {
    "z-ai/glm-5.3": (
        "glm-5.3",
        (
            "nebius:zai-org/GLM-5.3",
            "fireworks:accounts/fireworks/models/glm-5p3",
            "fireworks:accounts/fireworks/models/glm-5p3-fp8",
        ),
    ),
    "openai/gpt-oss-120b": ("gpt-oss-120b", ("cerebras:gpt-oss-120b",)),
}


@pytest.fixture
def index() -> Iterator[selectors.SelectorIndex]:
    built = selectors.build_selector_index(_ROWS, _IDENTITIES)
    selectors.set_selector_index(built)
    yield built
    selectors.reset_selector_index()


def test_a_cleaned_id_is_not_a_spelling(index: selectors.SelectorIndex) -> None:
    """Only the catalog id and the pinned form are accepted; ``instance:<cleaned id>`` goes to the provider as is."""
    assert selectors.resolve_catalog_selector("nebius:glm-5.3") is None
    assert selectors.resolve_catalog_selector("fireworks:glm-5p3") is None


def test_a_pinned_spelling_reaches_the_cheapest_build_on_its_instance(index: selectors.SelectorIndex) -> None:
    """``instance:<catalog id>`` names the model on one provider, and never leaves it."""
    assert index.pinned["nebius:z-ai/glm-5.3"] == "nebius:zai-org/GLM-5.3"
    assert index.pinned["fireworks:z-ai/glm-5.3"] == "fireworks:accounts/fireworks/models/glm-5p3-fp8"
    assert (
        selectors.resolve_catalog_selector("fireworks:z-ai/glm-5.3")
        == "fireworks:accounts/fireworks/models/glm-5p3-fp8"
    )
    assert (
        selectors.resolve_catalog_selector("Fireworks:Z-AI/GLM-5.3")
        == "fireworks:accounts/fireworks/models/glm-5p3-fp8"
    )
    assert selectors.resolve_catalog_selector("cerebras:z-ai/glm-5.3") is None


def test_the_catalog_advertises_the_pinned_spelling(index: selectors.SelectorIndex) -> None:
    assert selectors.short_selector_for("nebius:zai-org/GLM-5.3") == "nebius:z-ai/glm-5.3"
    assert selectors.short_selector_for("fireworks:accounts/fireworks/models/glm-5p3-fp8") == "fireworks:z-ai/glm-5.3"
    # The dearer build is not what the pin reaches, so it advertises nothing.
    assert selectors.short_selector_for("fireworks:accounts/fireworks/models/glm-5p3") is None


def test_a_slug_resolves_to_the_cheapest_priced_offering(index: selectors.SelectorIndex) -> None:
    assert selectors.model_selector_for_slug("z-ai/glm-5.3") == "nebius:zai-org/GLM-5.3"
    # ``openai`` is a provider's own name, but OpenAI serves nothing here, so the
    # model is reached through the one provider that does.
    assert selectors.model_selector_for_slug("openai/gpt-oss-120b") == "cerebras:gpt-oss-120b"


def test_a_slug_whose_vendor_is_a_provider_prefers_that_provider() -> None:
    """The caller who names OpenAI's model while OpenAI serves it means OpenAI's price.

    Where OpenAI serves nothing, the model is reached through whoever resells
    it: the alternative is a selector that fails for a model the deployment
    demonstrably serves.
    """
    rows = [
        selectors.OfferingRow("azure:gpt-4o", "azure", "azure", 2.5),
        selectors.OfferingRow("openai-eu:gpt-4o", "openai-eu", "openai", 3.0),
    ]
    identities: dict[str, tuple[str, tuple[str, ...]]] = {
        "openai/gpt-4o": ("gpt-4o", ("azure:gpt-4o", "openai-eu:gpt-4o"))
    }

    azure_only = selectors.build_selector_index(rows[:1], identities)
    assert azure_only.models["openai/gpt-4o"] == "azure:gpt-4o"

    both = selectors.build_selector_index(rows, identities)
    # The cheaper offering is Azure's; the slug still reaches OpenAI's, because
    # that is the vendor the caller named and OpenAI serves it.
    assert both.models["openai/gpt-4o"] == "openai-eu:gpt-4o"


def test_a_catalog_id_orders_its_offerings_cheapest_first(index: selectors.SelectorIndex) -> None:
    assert index.offerings["z-ai/glm-5.3"] == (
        "nebius:zai-org/GLM-5.3",
        "fireworks:accounts/fireworks/models/glm-5p3-fp8",
        "fireworks:accounts/fireworks/models/glm-5p3",
    )


def test_a_catalog_id_orders_the_vendors_provider_first_then_unpriced_last_then_a_to_z() -> None:
    rows = [
        selectors.OfferingRow("together:gpt-4o", "together", "together", None),
        selectors.OfferingRow("groq:gpt-4o", "groq", "groq", 2.5),
        selectors.OfferingRow("azure:gpt-4o", "azure", "azure", 2.5),
        selectors.OfferingRow("openai-eu:gpt-4o", "openai-eu", "openai", 3.0),
    ]
    identities: dict[str, tuple[str, tuple[str, ...]]] = {
        "openai/gpt-4o": ("gpt-4o", tuple(row.selector for row in rows))
    }

    built = selectors.build_selector_index(rows, identities)

    assert built.offerings["openai/gpt-4o"] == ("openai-eu:gpt-4o", "azure:gpt-4o", "groq:gpt-4o", "together:gpt-4o")
    assert built.models["openai/gpt-4o"] == "openai-eu:gpt-4o"


def test_a_priced_reseller_comes_before_the_vendors_unpriced_provider() -> None:
    rows = [
        selectors.OfferingRow("openai-eu:gpt-4o", "openai-eu", "openai", None),
        selectors.OfferingRow("azure:gpt-4o", "azure", "azure", 2.5),
    ]
    identities: dict[str, tuple[str, tuple[str, ...]]] = {
        "openai/gpt-4o": ("gpt-4o", tuple(row.selector for row in rows))
    }

    built = selectors.build_selector_index(rows, identities)

    assert built.offerings["openai/gpt-4o"] == ("azure:gpt-4o", "openai-eu:gpt-4o")


def test_offerings_answer_only_a_catalog_id(index: selectors.SelectorIndex) -> None:
    assert selectors.resolve_catalog_offerings("Z-AI/GLM-5.3") == index.offerings["z-ai/glm-5.3"]
    assert selectors.resolve_catalog_offerings("fireworks:z-ai/glm-5.3") == ()
    assert selectors.resolve_catalog_offerings("nebius:zai-org/GLM-5.3") == ()
    assert selectors.resolve_catalog_offerings("cerebras/gpt-oss-120b") == ()
    assert selectors.resolve_catalog_offerings("nope") == ()


@pytest.fixture
def legacy_index() -> Iterator[selectors.SelectorIndex]:
    """``openai/gpt-4o`` is the legacy spelling of ``openai:gpt-4o`` and the id of a model three providers serve."""
    rows = [
        selectors.OfferingRow("azure:gpt-4o", "azure", "azureopenai", 2.5),
        selectors.OfferingRow("groq:gpt-4o", "groq", "groq", 2.0),
        selectors.OfferingRow("openai:gpt-4o", "openai", "openai", None),
        selectors.OfferingRow("openai:gpt-4o-mini", "openai", "openai", 0.1),
    ]
    identities: dict[str, tuple[str, tuple[str, ...]]] = {
        "openai/gpt-4o": ("gpt-4o", ("azure:gpt-4o", "groq:gpt-4o", "openai:gpt-4o")),
        "openai/gpt-4o-mini": ("gpt-4o-mini", ("openai:gpt-4o-mini",)),
    }
    built = selectors.build_selector_index(rows, identities)
    selectors.set_selector_index(built)
    yield built
    selectors.reset_selector_index()


def test_a_legacy_spelling_of_a_catalog_id_lists_the_offering_it_names_first(
    legacy_index: selectors.SelectorIndex,
) -> None:
    assert legacy_index.offerings["openai/gpt-4o"] == ("groq:gpt-4o", "azure:gpt-4o", "openai:gpt-4o")
    assert selectors.resolve_catalog_offerings("openai/gpt-4o") == ("openai:gpt-4o", "groq:gpt-4o", "azure:gpt-4o")
    # Alone, the spelling resolves to the offering it names.
    assert selectors.resolve_catalog_selector("openai/gpt-4o") is None
    assert selectors.resolve_catalog_offerings("openai/gpt-4o-mini") == ("openai:gpt-4o-mini",)


def test_the_colon_spelling_of_an_offering_lists_no_other_offering(legacy_index: selectors.SelectorIndex) -> None:
    assert selectors.resolve_catalog_offerings("openai:gpt-4o") == ()
    assert selectors.resolve_catalog_offerings("azure:gpt-4o") == ()


def test_a_legacy_spelling_of_an_organizations_own_offering_lists_it_first() -> None:
    deployment = [selectors.OfferingRow("azure:gpt-4o", "azure", "azureopenai", 2.5)]
    own = [selectors.OfferingRow("openai:gpt-4o", "openai", "openai", None)]
    identities: dict[str, tuple[str, tuple[str, ...]]] = {
        "openai/gpt-4o": ("gpt-4o", ("azure:gpt-4o", "openai:gpt-4o"))
    }
    view = selectors.build_organization_selectors(deployment, own, identities)
    selectors.set_selector_index(
        selectors.build_selector_index(
            deployment, {"openai/gpt-4o": ("gpt-4o", ("azure:gpt-4o",))}, organizations={_ORG_A: view}
        )
    )
    try:
        assert view.offerings["openai/gpt-4o"] == ("azure:gpt-4o", "openai:gpt-4o")
        assert selectors.resolve_catalog_offerings("openai/gpt-4o", organization_id=_ORG_A) == (
            "openai:gpt-4o",
            "azure:gpt-4o",
        )
        assert selectors.resolve_catalog_offerings("openai/gpt-4o", organization_id=_ORG_B) == ("azure:gpt-4o",)
    finally:
        selectors.reset_selector_index()


def test_organization_offerings_name_only_that_organizations_own_keys() -> None:
    deployment = [selectors.OfferingRow("azure:gpt-4o", "azure", "azureopenai", 2.5)]
    own = [selectors.OfferingRow("openai:gpt-4o", "openai", "openai", 2.5)]
    identities: dict[str, tuple[str, tuple[str, ...]]] = {
        "openai/gpt-4o": ("gpt-4o", ("azure:gpt-4o", "openai:gpt-4o"))
    }
    view = selectors.build_organization_selectors(deployment, own, identities)
    selectors.set_selector_index(
        selectors.build_selector_index(
            deployment, {"openai/gpt-4o": ("gpt-4o", ("azure:gpt-4o",))}, organizations={_ORG_A: view}
        )
    )
    try:
        assert selectors.organization_offerings(organization_id=_ORG_A) == frozenset({"openai:gpt-4o"})
        assert selectors.organization_offerings(organization_id=_ORG_B) == frozenset()
        assert selectors.organization_offerings() == frozenset()
    finally:
        selectors.reset_selector_index()


def test_a_vendor_is_matched_to_its_own_provider_by_the_identity_table() -> None:
    """``moonshotai`` is the vendor's id segment; ``moonshot`` is the provider it publishes on."""
    rows = [
        selectors.OfferingRow("nebius:moonshotai/Kimi-K3", "nebius", "nebius", 0.5),
        selectors.OfferingRow("moonshot:kimi-k3", "moonshot", "moonshot", 0.9),
    ]
    identities: dict[str, tuple[str, tuple[str, ...]]] = {
        "moonshotai/kimi-k3": ("kimik3", ("nebius:moonshotai/Kimi-K3", "moonshot:kimi-k3"))
    }
    assert selectors.build_selector_index(rows, identities).models["moonshotai/kimi-k3"] == "moonshot:kimi-k3"


def test_a_real_selector_is_never_rewritten(index: selectors.SelectorIndex) -> None:
    assert selectors.resolve_catalog_selector("cerebras:gpt-oss-120b") is None
    # The legacy slash spelling of a real offering is that offering, not a model id.
    assert selectors.resolve_catalog_selector("cerebras/gpt-oss-120b") is None
    assert selectors.resolve_catalog_selector("nebius:zai-org/GLM-5.3") is None
    assert selectors.resolve_catalog_selector("z-ai/glm-5.3") == "nebius:zai-org/GLM-5.3"
    assert selectors.resolve_catalog_selector("nope") is None


def test_the_resolver_relabels_a_pinned_or_model_selector_like_an_alias(index: selectors.SelectorIndex) -> None:
    config = GatewayConfig(
        master_key="k",
        providers={"nebius": {"api_key": "x"}, "fireworks": {"api_key": "x"}, "cerebras": {"api_key": "x"}},
    )
    pinned = resolve_provider_selector(config, "fireworks:z-ai/glm-5.3")
    assert (pinned.instance, pinned.model, pinned.alias) == (
        "fireworks",
        "accounts/fireworks/models/glm-5p3-fp8",
        "fireworks:z-ai/glm-5.3",
    )
    slug = resolve_provider_selector(config, "z-ai/glm-5.3")
    assert (slug.instance, slug.model, slug.alias) == ("nebius", "zai-org/GLM-5.3", "z-ai/glm-5.3")
    verbatim = resolve_provider_selector(config, "cerebras:gpt-oss-120b")
    assert (verbatim.model, verbatim.alias) == ("gpt-oss-120b", None)


def test_an_empty_index_resolves_nothing() -> None:
    selectors.reset_selector_index()
    assert selectors.resolve_catalog_selector("z-ai/glm-5.3") is None
    assert selectors.short_selector_for("nebius:zai-org/GLM-5.3") is None


_ORG_A = uuid.uuid4()
_ORG_B = uuid.uuid4()
_WORKSPACE_A = uuid.uuid4()
_WORKSPACE_B = uuid.uuid4()
_BYO_DEEPSEEK = "nebius:deepseek-ai/DeepSeek-V4.1-Flash"


@pytest.fixture
def organization_index() -> Iterator[selectors.SelectorIndex]:
    """Organization A offers DeepSeek on its own nebius key; the deployment serves it nowhere."""
    own = [selectors.OfferingRow(_BYO_DEEPSEEK, "nebius", "nebius", 0.3)]
    identities = {
        **_IDENTITIES,
        "deepseek/deepseek-v4.1-flash": ("deepseekv4.1flash", (_BYO_DEEPSEEK,)),
    }
    view = selectors.build_organization_selectors(_ROWS, own, identities)
    built = selectors.build_selector_index(
        _ROWS,
        _IDENTITIES,
        organizations={_ORG_A: view},
        workspace_organization={_WORKSPACE_A: _ORG_A, _WORKSPACE_B: _ORG_B},
    )
    selectors.set_selector_index(built)
    yield built
    selectors.reset_selector_index()


def test_an_organization_reaches_its_own_offerings_by_every_spelling(
    organization_index: selectors.SelectorIndex,
) -> None:
    view = organization_index.organizations[_ORG_A]
    assert view.full == {_BYO_DEEPSEEK}
    for spelling in ("deepseek/deepseek-v4.1-flash", "nebius:deepseek/deepseek-v4.1-flash"):
        assert selectors.resolve_catalog_selector(spelling, organization_id=_ORG_A) == _BYO_DEEPSEEK
        assert selectors.resolve_catalog_selector(spelling, workspace_id=_WORKSPACE_A) == _BYO_DEEPSEEK
    assert selectors.resolve_catalog_selector(_BYO_DEEPSEEK, organization_id=_ORG_A) is None
    assert selectors.short_selector_for(_BYO_DEEPSEEK, organization_id=_ORG_A) == "nebius:deepseek/deepseek-v4.1-flash"
    assert selectors.model_selector_for_slug("deepseek/deepseek-v4.1-flash", organization_id=_ORG_A) == _BYO_DEEPSEEK
    # The deployment's own spellings still answer inside the organization's view.
    assert selectors.resolve_catalog_selector("z-ai/glm-5.3", organization_id=_ORG_A) == "nebius:zai-org/GLM-5.3"


def test_an_organizations_own_plus_tier_answers_its_old_id_for_that_organization_only() -> None:
    own = [selectors.OfferingRow("nano-gpt:cohere/command-r-plus", "nano-gpt", "nano-gpt", 1.0)]
    identities = {"cohere/cohere-command-r+": ("commandr+", ("nano-gpt:cohere/command-r-plus",))}
    selectors.set_selector_index(
        selectors.build_selector_index(
            [],
            {},
            organizations={_ORG_A: selectors.build_organization_selectors([], own, identities)},
            workspace_organization={_WORKSPACE_A: _ORG_A},
        )
    )
    try:
        assert selectors.resolve_catalog_selector("cohere/cohere-command-r", workspace_id=_WORKSPACE_A) is not None
        assert selectors.resolve_catalog_offerings("cohere/cohere-command-r", organization_id=_ORG_A) == (
            "nano-gpt:cohere/command-r-plus",
        )
        assert selectors.resolve_catalog_selector("cohere/cohere-command-r", organization_id=_ORG_B) is None
        assert selectors.resolve_catalog_offerings("cohere/cohere-command-r", organization_id=_ORG_B) == ()
    finally:
        selectors.reset_selector_index()


def test_an_offering_on_one_organizations_key_resolves_for_nobody_else(
    organization_index: selectors.SelectorIndex,
) -> None:
    for spelling in ("deepseek/deepseek-v4.1-flash", "nebius:deepseek/deepseek-v4.1-flash"):
        assert selectors.resolve_catalog_selector(spelling) is None
        assert selectors.resolve_catalog_selector(spelling, organization_id=_ORG_B) is None
        assert selectors.resolve_catalog_selector(spelling, workspace_id=_WORKSPACE_B) is None
    assert selectors.short_selector_for(_BYO_DEEPSEEK) is None
    assert selectors.model_selector_for_slug("deepseek/deepseek-v4.1-flash", organization_id=_ORG_B) is None


def test_offerings_come_from_the_callers_organization_view(organization_index: selectors.SelectorIndex) -> None:
    assert selectors.resolve_catalog_offerings("deepseek/deepseek-v4.1-flash", workspace_id=_WORKSPACE_A) == (
        _BYO_DEEPSEEK,
    )
    assert selectors.resolve_catalog_offerings("deepseek/deepseek-v4.1-flash", workspace_id=_WORKSPACE_B) == ()
    assert (
        selectors.resolve_catalog_offerings("z-ai/glm-5.3", organization_id=_ORG_A)
        == (organization_index.offerings["z-ai/glm-5.3"])
    )


def test_catalog_models_list_each_id_in_the_callers_view_with_its_order_and_name() -> None:
    """Each catalog ID with its offerings in ``resolve_catalog_offerings``'s order, and its own name."""
    own = [selectors.OfferingRow(_BYO_DEEPSEEK, "nebius", "nebius", 0.3)]
    identities = {**_IDENTITIES, "deepseek/deepseek-v4.1-flash": ("deepseekv4.1flash", (_BYO_DEEPSEEK,))}
    names = {"z-ai/glm-5.3": "GLM-5.3", "deepseek/deepseek-v4.1-flash": "DeepSeek V4.1 Flash"}
    selectors.set_selector_index(
        selectors.build_selector_index(
            _ROWS,
            _IDENTITIES,
            organizations={_ORG_A: selectors.build_organization_selectors(_ROWS, own, identities, names)},
            names=names,
        )
    )
    try:
        mine = {model.id: model for model in selectors.catalog_models(organization_id=_ORG_A)}
        theirs = {model.id: model for model in selectors.catalog_models(organization_id=_ORG_B)}
    finally:
        selectors.reset_selector_index()

    assert mine["deepseek/deepseek-v4.1-flash"].offerings == (_BYO_DEEPSEEK,)
    assert mine["deepseek/deepseek-v4.1-flash"].name == "DeepSeek V4.1 Flash"
    assert "deepseek/deepseek-v4.1-flash" not in theirs
    assert theirs["z-ai/glm-5.3"].name == "GLM-5.3"
    assert theirs["z-ai/glm-5.3"].offerings[0] == "nebius:zai-org/GLM-5.3"
    # No name indexed: the catalog ID stands in for one.
    assert theirs["openai/gpt-oss-120b"].name == "openai/gpt-oss-120b"


def test_an_offerings_input_rate_is_the_one_the_callers_organization_pays() -> None:
    """The organization's view answers for the offerings it touches, the deployment's for the rest."""
    own = [selectors.OfferingRow("together:zai-org/GLM-5.3", "together", "together", 0.9)]
    repriced = [selectors.OfferingRow("nebius:zai-org/GLM-5.3", "nebius", "nebius", 0.4), *_ROWS[1:]]
    identities = {
        **_IDENTITIES,
        "z-ai/glm-5.3": ("glm-5.3", (*_IDENTITIES["z-ai/glm-5.3"][1], "together:zai-org/GLM-5.3")),
    }
    selectors.set_selector_index(
        selectors.build_selector_index(
            _ROWS,
            _IDENTITIES,
            organizations={_ORG_A: selectors.build_organization_selectors(repriced, own, identities)},
        )
    )
    try:
        assert selectors.offering_input_rate("nebius:zai-org/GLM-5.3", organization_id=_ORG_A) == 0.4
        assert selectors.offering_input_rate("together:zai-org/GLM-5.3", organization_id=_ORG_A) == 0.9
        assert selectors.offering_input_rate("nebius:zai-org/GLM-5.3", organization_id=_ORG_B) == 0.5
        assert selectors.offering_input_rate("together:zai-org/GLM-5.3", organization_id=_ORG_B) is None
        assert selectors.offering_input_rate("cerebras:gpt-oss-120b", organization_id=_ORG_A) is None
    finally:
        selectors.reset_selector_index()


def test_an_organizations_unpriced_key_follows_the_priced_offerings() -> None:
    """An unpriced offering would settle at no cost, so a priced one answers first."""
    own = [selectors.OfferingRow("together:zai-org/GLM-5.3", "together", "together", None)]
    identities = {
        **_IDENTITIES,
        "z-ai/glm-5.3": ("glm-5.3", (*_IDENTITIES["z-ai/glm-5.3"][1], "together:zai-org/GLM-5.3")),
    }

    view = selectors.build_organization_selectors(_ROWS, own, identities)

    assert view.models["z-ai/glm-5.3"] == "nebius:zai-org/GLM-5.3"
    assert view.offerings["z-ai/glm-5.3"][-1] == "together:zai-org/GLM-5.3"


def test_an_organizations_view_is_narrowed_to_what_its_offerings_touch() -> None:
    """A model the organization offers nothing of stays the deployment's to resolve."""
    own = [selectors.OfferingRow(_BYO_DEEPSEEK, "nebius", "nebius", 0.3)]
    identities = {**_IDENTITIES, "deepseek/deepseek-v4.1-flash": ("deepseekv4.1flash", (_BYO_DEEPSEEK,))}
    view = selectors.build_organization_selectors(_ROWS, own, identities)
    assert set(view.models) == {"deepseek/deepseek-v4.1-flash"}
    assert set(view.pinned) == {"nebius:deepseek/deepseek-v4.1-flash", "nebius:z-ai/glm-5.3"}
    assert "fireworks:z-ai/glm-5.3" not in view.pinned
    assert "cerebras:gpt-oss-120b" not in view.model_selectors


def test_an_organizations_own_key_leads_its_catalog_id_even_when_it_costs_more() -> None:
    own = [selectors.OfferingRow("together:zai-org/GLM-5.3", "together", "together", 0.9)]
    identities = {
        **_IDENTITIES,
        "z-ai/glm-5.3": ("glm-5.3", (*_IDENTITIES["z-ai/glm-5.3"][1], "together:zai-org/GLM-5.3")),
    }
    view = selectors.build_organization_selectors(_ROWS, own, identities)
    assert view.models["z-ai/glm-5.3"] == "together:zai-org/GLM-5.3"
    assert view.offerings["z-ai/glm-5.3"] == (
        "together:zai-org/GLM-5.3",
        "nebius:zai-org/GLM-5.3",
        "fireworks:accounts/fireworks/models/glm-5p3-fp8",
        "fireworks:accounts/fireworks/models/glm-5p3",
    )
    assert view.pinned["together:z-ai/glm-5.3"] == "together:zai-org/GLM-5.3"
    # A pin on an instance the organization has no key for stays the deployment's to answer.
    assert "nebius:z-ai/glm-5.3" not in view.pinned


@pytest.mark.parametrize(("fetch", "expected_cached_only"), [(False, True), (True, False)])
@pytest.mark.asyncio
async def test_only_an_operator_triggered_rebuild_may_dial(fetch: bool, expected_cached_only: bool) -> None:
    """The scheduled rebuild reads the discovery cache; the requested one may dial.

    The refresher runs on a timer against every configured provider, so dialing
    there would put a fanout the operator never asked for on that timer, and
    would dial even while ``model_cache_ttl_seconds`` is 0, whose whole meaning
    is that the reads dial for themselves.
    """
    from unittest.mock import AsyncMock, patch

    from gateway.services import selector_index_service
    from gateway.services.merged_catalog_service import MergedCatalog

    empty = MergedCatalog(models={}, aliases={}, dynamic_policies={}, discovered_keys=set())
    config = GatewayConfig(master_key="k", providers={"nebius": {"api_key": "x"}})

    with (
        patch.object(selector_index_service, "build_merged_catalog", new=AsyncMock(return_value=empty)) as build,
        patch.object(selector_index_service, "resolve_all_organizations_offered_keys", new=AsyncMock(return_value={})),
    ):
        await selector_index_service.rebuild_selector_index(AsyncMock(), config, fetch=fetch)

    assert build.await_args is not None
    assert build.await_args.kwargs["cached_only"] is expected_cached_only
    # The deployment's view carries no organization's offerings; each gets a view of its own.
    assert build.await_args.kwargs["include_offered"] is False
    # No port was handed in, so none is asked; the lifespan worker hands one in.
    assert build.await_args.kwargs["model_provider"] is None
    # Indexed by real offering, so an aliased model keeps its selectors.
    assert build.await_args.kwargs["withhold_alias_targets"] is False


@pytest.mark.asyncio
async def test_a_build_that_started_first_does_not_replace_a_later_ones_index() -> None:
    """A slow build read the catalog before a write that a later build saw, so it must not publish over it."""
    import asyncio
    from unittest.mock import AsyncMock, MagicMock, patch

    from gateway.services import selector_index_service
    from gateway.services.merged_catalog_service import MergedCatalog

    config = GatewayConfig(master_key="k", providers={"nebius": {"api_key": "x"}})
    release_first = asyncio.Event()
    calls = 0

    async def merged(*_args: object, **_kwargs: object) -> MergedCatalog:
        nonlocal calls
        calls += 1
        if calls == 1:
            await release_first.wait()
        return MergedCatalog(models={}, aliases={}, dynamic_policies={}, discovered_keys=set())

    with (
        patch.object(selector_index_service, "build_merged_catalog", new=merged),
        patch.object(selector_index_service, "resolve_all_organizations_offered_keys", new=AsyncMock(return_value={})),
        patch.object(selector_index_service, "set_selector_index", new=MagicMock()) as publish,
    ):
        first = asyncio.create_task(selector_index_service.rebuild_selector_index(AsyncMock(), config))
        await asyncio.sleep(0)
        await selector_index_service.rebuild_selector_index(AsyncMock(), config)
        assert publish.call_count == 1
        release_first.set()
        await first

    assert publish.call_count == 1


@pytest.fixture
def claude_index() -> Iterator[selectors.SelectorIndex]:
    """Claude Code names models bare; ``llama-4`` ends two catalog ids."""
    rows = [
        selectors.OfferingRow("anthropic:claude-opus-5-5", "anthropic", "anthropic", 5.0),
        selectors.OfferingRow("bedrock:anthropic.claude-opus-5-5", "bedrock", "bedrock", 4.0),
        selectors.OfferingRow("groq:llama-4", "groq", "groq", 0.1),
        selectors.OfferingRow("together:llama-4", "together", "together", 0.2),
    ]
    identities: dict[str, tuple[str, tuple[str, ...]]] = {
        "anthropic/claude-opus-5-5": (
            "claude-opus-5-5",
            ("anthropic:claude-opus-5-5", "bedrock:anthropic.claude-opus-5-5"),
        ),
        "meta/llama-4": ("llama-4", ("groq:llama-4",)),
        "acme/llama-4": ("acme-llama-4", ("together:llama-4",)),
    }
    built = selectors.build_selector_index(rows, identities)
    selectors.set_selector_index(built)
    yield built
    selectors.reset_selector_index()


def test_a_bare_name_resolves_as_the_one_catalog_id_ending_in_it(claude_index: selectors.SelectorIndex) -> None:
    assert selectors.resolve_catalog_selector("claude-opus-5-5") == "anthropic:claude-opus-5-5"
    assert selectors.resolve_catalog_selector("Claude-Opus-5-5") == "anthropic:claude-opus-5-5"
    assert selectors.resolve_catalog_offerings("claude-opus-5-5") == claude_index.offerings["anthropic/claude-opus-5-5"]

    config = GatewayConfig(master_key="k", providers={"anthropic": {"api_key": "x"}, "bedrock": {"api_key": "x"}})
    resolved = resolve_provider_selector(config, "claude-opus-5-5")
    assert (resolved.instance, resolved.model, resolved.alias) == ("anthropic", "claude-opus-5-5", "claude-opus-5-5")


def test_a_bare_name_two_catalog_ids_end_in_resolves_to_nothing(claude_index: selectors.SelectorIndex) -> None:
    assert claude_index.bare["llama-4"] == ("meta/llama-4", "acme/llama-4")
    assert selectors.resolve_catalog_selector("llama-4") is None
    assert selectors.resolve_catalog_offerings("llama-4") == ()


def test_an_alias_wins_over_a_bare_name(claude_index: selectors.SelectorIndex) -> None:
    config = GatewayConfig(
        master_key="k",
        providers={"anthropic": {"api_key": "x"}, "bedrock": {"api_key": "x"}},
        aliases={"claude-opus-5-5": "bedrock:anthropic.claude-opus-5-5"},
    )
    resolved = resolve_provider_selector(config, "claude-opus-5-5")
    assert (resolved.instance, resolved.model) == ("bedrock", "anthropic.claude-opus-5-5")


@pytest.fixture
def dotted_index() -> Iterator[selectors.SelectorIndex]:
    """The catalog writes the version with a dot, Claude Code with a dash; ``gpt-4-1`` is its own model."""
    rows = [
        selectors.OfferingRow("anthropic:claude-opus-5-5", "anthropic", "anthropic", 5.0),
        selectors.OfferingRow("openai:gpt-4.1", "openai", "openai", 2.0),
        selectors.OfferingRow("acme:gpt-4-1", "acme", "acme", 1.0),
    ]
    identities: dict[str, tuple[str, tuple[str, ...]]] = {
        "anthropic/claude-opus-5.5": ("claude-opus-5.5", ("anthropic:claude-opus-5-5",)),
        "openai/gpt-4.1": ("gpt-4.1", ("openai:gpt-4.1",)),
        "acme/gpt-4-1": ("gpt-4-1", ("acme:gpt-4-1",)),
    }
    built = selectors.build_selector_index(rows, identities)
    selectors.set_selector_index(built)
    yield built
    selectors.reset_selector_index()


def test_a_bare_name_with_a_dashed_version_resolves_as_the_dotted_catalog_id(
    dotted_index: selectors.SelectorIndex,
) -> None:
    assert selectors.resolve_catalog_selector("claude-opus-5-5") == "anthropic:claude-opus-5-5"
    assert selectors.resolve_catalog_selector("claude-opus-5.5") == "anthropic:claude-opus-5-5"
    assert selectors.resolve_catalog_offerings("claude-opus-5-5") == dotted_index.offerings["anthropic/claude-opus-5.5"]


def test_a_bare_name_the_catalog_spells_exactly_wins_over_its_dashed_reading(
    dotted_index: selectors.SelectorIndex,
) -> None:
    assert dotted_index.dashed["gpt-4-1"] == ("openai/gpt-4.1", "acme/gpt-4-1")
    assert selectors.resolve_catalog_selector("gpt-4-1") == "acme:gpt-4-1"
    assert selectors.resolve_catalog_selector("gpt-4.1") == "openai:gpt-4.1"


@pytest.fixture
def dashed_vendor_index() -> Iterator[selectors.SelectorIndex]:
    rows = [
        selectors.OfferingRow("nebius:zai-org/GLM-5.4", "nebius", "nebius", 1.0),
        selectors.OfferingRow("mistral:zai-glm-5-4", "mistral", "mistral", 2.0),
        selectors.OfferingRow("nebius:other/glm-5.4", "nebius", "nebius", 0.5),
        selectors.OfferingRow("nebius:twin-1.5-0", "nebius", "nebius", 1.0),
        selectors.OfferingRow("nebius:twin-1-5.0", "nebius", "nebius", 1.0),
        selectors.OfferingRow("nebius:Qwen3.1-7B", "nebius", "nebius", 1.0),
        selectors.OfferingRow("openrouter:anthropic/claude-opus-5.5", "openrouter", "openrouter", 5.0),
    ]
    identities: dict[str, tuple[str, tuple[str, ...]]] = {
        "z-ai/glm-5.4": ("glm-5.4", ("nebius:zai-org/GLM-5.4", "mistral:zai-glm-5-4")),
        "other/glm-5.4": ("other-glm-5.4", ("nebius:other/glm-5.4",)),
        "acme/twin-1.5-0": ("twin-a", ("nebius:twin-1.5-0",)),
        "acme/twin-1-5.0": ("twin-b", ("nebius:twin-1-5.0",)),
        "qwen/qwen3.1-7b": ("qwen3.1-7b", ("nebius:Qwen3.1-7B",)),
        "anthropic/claude-opus-5.5": ("claude-opus-5.5", ("openrouter:anthropic/claude-opus-5.5",)),
    }
    built = selectors.build_selector_index(rows, identities)
    selectors.set_selector_index(built)
    yield built
    selectors.reset_selector_index()


@pytest.mark.parametrize("spelling", ["z-ai/glm-5-4", "Z-AI/GLM-5-4", "z-ai/glm-5.4"])
def test_a_catalog_id_with_a_dashed_version_resolves_as_the_dotted_one(
    dashed_vendor_index: selectors.SelectorIndex, spelling: str
) -> None:
    config = GatewayConfig(master_key="k")

    resolved = resolve_provider_selector(config, spelling)

    assert (resolved.instance, resolved.model, resolved.alias) == ("nebius", "zai-org/GLM-5.4", spelling)
    assert resolve_catalog_fallback(config, spelling) == dashed_vendor_index.offerings["z-ai/glm-5.4"]


@pytest.mark.parametrize("spelling", ["unknown/glm-5-4", "z-ai/glm-5-5", "acme/twin-1-5-0", "qwen/qwen3-1.7b"])
def test_a_dashed_catalog_id_that_names_no_one_model_of_its_vendor_is_unknown(
    dashed_vendor_index: selectors.SelectorIndex, spelling: str
) -> None:
    config = GatewayConfig(master_key="k")

    assert resolve_catalog_fallback(config, spelling) == ()
    with pytest.raises((ValueError, AnyLLMError)):
        resolve_provider_selector(config, spelling)


def test_a_dashed_catalog_id_whose_vendor_is_a_provider_stays_that_providers_own(
    dashed_vendor_index: selectors.SelectorIndex,
) -> None:
    config = GatewayConfig(master_key="k")

    resolved = resolve_provider_selector(config, "anthropic/claude-opus-5-5")

    assert (resolved.instance, resolved.model) == ("anthropic", "claude-opus-5-5")
    assert resolve_catalog_fallback(config, "anthropic/claude-opus-5-5") == ()


@pytest.mark.parametrize("addressed_by", ["instance", "hosted", "key", "endpoint"])
def test_a_dashed_catalog_id_stays_where_its_vendor_name_can_be_sent(
    dashed_vendor_index: selectors.SelectorIndex, monkeypatch: pytest.MonkeyPatch, addressed_by: str
) -> None:
    from gateway.services import provider_kwargs

    config = GatewayConfig(master_key="k")
    if addressed_by == "instance":
        config = GatewayConfig(
            master_key="k", providers={"z-ai": {"provider_type": "openai", "api_key": "x", "api_base": "http://glm"}}
        )
    elif addressed_by == "hosted":
        monkeypatch.setattr(provider_kwargs, "_hosted_names", lambda name: "openai" if name == "z-ai" else None)
    elif addressed_by == "key":
        monkeypatch.setattr(
            provider_kwargs, "cached_org_slug_provider", lambda _workspace, name: "openai" if name == "z-ai" else None
        )
    else:
        monkeypatch.setattr(
            provider_kwargs,
            "_resolve_owned_endpoint",
            lambda _config, split, *_: split if split is not None and split[0] == "z-ai" else None,
        )

    assert resolve_catalog_fallback(config, "z-ai/glm-5-4", workspace_id=_WORKSPACE_A) == ()
    if addressed_by != "endpoint":
        resolved = resolve_provider_selector(config, "z-ai/glm-5-4", workspace_id=_WORKSPACE_A)
        assert (resolved.instance, resolved.model) == ("z-ai", "glm-5-4")


def test_an_exact_catalog_id_wins_over_a_dotted_one_that_reads_the_same() -> None:
    rows = [
        selectors.OfferingRow("nebius:dotted", "nebius", "nebius", 1.0),
        selectors.OfferingRow("nebius:dashed", "nebius", "nebius", 1.0),
    ]
    identities: dict[str, tuple[str, tuple[str, ...]]] = {
        "acme/foo-1.5": ("dotted", ("nebius:dotted",)),
        "acme/foo-1-5": ("dashed", ("nebius:dashed",)),
    }
    selectors.set_selector_index(selectors.build_selector_index(rows, identities))
    try:
        assert resolve_provider_selector(GatewayConfig(master_key="k"), "acme/foo-1-5").model == "dashed"
        assert resolve_provider_selector(GatewayConfig(master_key="k"), "acme/foo-1.5").model == "dotted"
    finally:
        selectors.reset_selector_index()


def test_the_id_a_plus_tier_was_known_by_is_not_read_as_a_dotted_one() -> None:
    rows = [
        selectors.OfferingRow("nebius:plus", "nebius", "nebius", 1.0),
        selectors.OfferingRow("nebius:dotted", "nebius", "nebius", 1.0),
    ]
    identities: dict[str, tuple[str, tuple[str, ...]]] = {
        "acme/foo-1-5+": ("plus", ("nebius:plus",)),
        "acme/foo-1.5": ("dotted", ("nebius:dotted",)),
    }
    selectors.set_selector_index(selectors.build_selector_index(rows, identities))
    try:
        assert resolve_provider_selector(GatewayConfig(master_key="k"), "acme/foo-1-5").model == "plus"
    finally:
        selectors.reset_selector_index()


def test_a_dashed_catalog_id_reaches_only_the_organization_whose_key_serves_it() -> None:
    own = [selectors.OfferingRow("nebius:foo-1.5", "nebius", "nebius", 1.0)]
    identities: dict[str, tuple[str, tuple[str, ...]]] = {"acme/foo-1.5": ("foo", (own[0].selector,))}
    view = selectors.build_organization_selectors([], own, identities)
    selectors.set_selector_index(
        selectors.build_selector_index(
            [], {}, organizations={_ORG_A: view}, workspace_organization={_WORKSPACE_A: _ORG_A}
        )
    )
    try:
        assert selectors.dashed_catalog_id("acme/foo-1-5", workspace_id=_WORKSPACE_A) == "acme/foo-1.5"
        assert selectors.dashed_catalog_id("acme/foo-1-5") is None
    finally:
        selectors.reset_selector_index()


def test_a_bare_name_reaches_an_organizations_own_key_first() -> None:
    deployment = [selectors.OfferingRow("bedrock:anthropic.claude-opus-5-5", "bedrock", "bedrock", 4.0)]
    own = [selectors.OfferingRow("anthropic:claude-opus-5-5", "anthropic", "anthropic", 5.0)]
    identities: dict[str, tuple[str, tuple[str, ...]]] = {
        "anthropic/claude-opus-5-5": (
            "claude-opus-5-5",
            ("anthropic:claude-opus-5-5", "bedrock:anthropic.claude-opus-5-5"),
        )
    }
    view = selectors.build_organization_selectors(deployment, own, identities)
    selectors.set_selector_index(
        selectors.build_selector_index(
            deployment,
            {"anthropic/claude-opus-5-5": ("claude-opus-5-5", ("bedrock:anthropic.claude-opus-5-5",))},
            organizations={_ORG_A: view},
            workspace_organization={_WORKSPACE_A: _ORG_A},
        )
    )
    try:
        assert selectors.resolve_catalog_selector("claude-opus-5-5", workspace_id=_WORKSPACE_A) == (
            "anthropic:claude-opus-5-5"
        )
        assert selectors.resolve_catalog_selector("claude-opus-5-5", workspace_id=_WORKSPACE_B) == (
            "bedrock:anthropic.claude-opus-5-5"
        )
    finally:
        selectors.reset_selector_index()


def test_a_bare_name_an_organizations_own_model_makes_ambiguous_resolves_to_nothing_for_it() -> None:
    """The deployment serves one ``llama-4``; the organization's key adds another, so its callers get neither."""
    deployment = [selectors.OfferingRow("groq:llama-4", "groq", "groq", 0.1)]
    own = [selectors.OfferingRow("together:llama-4", "together", "together", 0.2)]
    union: dict[str, tuple[str, tuple[str, ...]]] = {
        "meta/llama-4": ("llama-4", ("groq:llama-4",)),
        "acme/llama-4": ("acme-llama-4", ("together:llama-4",)),
    }
    view = selectors.build_organization_selectors(deployment, own, union)
    selectors.set_selector_index(
        selectors.build_selector_index(
            deployment,
            {"meta/llama-4": ("llama-4", ("groq:llama-4",))},
            organizations={_ORG_A: view},
            workspace_organization={_WORKSPACE_A: _ORG_A},
        )
    )
    try:
        assert selectors.resolve_catalog_selector("llama-4", workspace_id=_WORKSPACE_A) is None
        assert selectors.resolve_catalog_offerings("llama-4", workspace_id=_WORKSPACE_A) == ()
        assert selectors.resolve_catalog_selector("llama-4", workspace_id=_WORKSPACE_B) == "groq:llama-4"
    finally:
        selectors.reset_selector_index()


# Every spelling of a Cohere model the snapshot serves, and what main's catalog answered for it.
#
# Generated by running main's own grouping and selector index over
# src/gateway/data/models_dev_catalog.json, in both seed orders, which answered
# the same, then reading the answer back for every vendor id, every bare model
# name, and every `instance:id` and `instance:<name>` form of the instances that
# serve them. None is a spelling main answered with no offering.
_MAIN_COHERE_ANSWERS: dict[str, str | None] = {
    "aimlapi:cohere/command-a": None,
    "aimlapi:cohere/command-r-08-2024": None,
    "aimlapi:cohere/command-r7b-12-2024": None,
    "aimlapi:command-a": None,
    "aimlapi:command-r-08-2024": None,
    "aimlapi:command-r7b-12-2024": None,
    "anyapi:cohere/command-r": "anyapi:cohere/command-r-plus-08-2024",
    "anyapi:command-r": None,
    "azure:cohere/command-a": "azure:cohere-command-a",
    "azure:command-a": None,
    "cohere-command-a": "kilo:cohere/command-a-plus",
    "cohere-command-r": "nano-gpt:cohere/command-r-plus-08-2024",
    "cohere/cohere-command-a": "kilo:cohere/command-a-plus",
    "cohere/cohere-command-r": "nano-gpt:cohere/command-r-plus-08-2024",
    "cohere/command-a": "cohere:command-a-03-2025",
    "cohere/command-a-03-2025": None,
    "cohere/command-a-plus": "cohere:command-a-plus-05-2026",
    "cohere/command-a-reasoning": "cohere:command-a-reasoning-08-2025",
    "cohere/command-a-translate": "cohere:command-a-translate-08-2025",
    "cohere/command-a-vision": "cohere:command-a-vision-07-2025",
    "cohere/command-r": "cohere:command-r-08-2024",
    "cohere/command-r-08-2024": None,
    "cohere/command-r7b": "cohere:command-r7b-12-2024",
    "cohere/command-r7b-12-2024": None,
    "cohere/command-r7b-arabic": "cohere:command-r7b-arabic-02-2025",
    "cohere:cohere/command-a": "cohere:command-a-03-2025",
    "cohere:cohere/command-a-plus": "cohere:command-a-plus-05-2026",
    "cohere:cohere/command-a-reasoning": "cohere:command-a-reasoning-08-2025",
    "cohere:cohere/command-a-translate": "cohere:command-a-translate-08-2025",
    "cohere:cohere/command-a-vision": "cohere:command-a-vision-07-2025",
    "cohere:cohere/command-r": "cohere:command-r-08-2024",
    "cohere:cohere/command-r7b": "cohere:command-r7b-12-2024",
    "cohere:cohere/command-r7b-arabic": "cohere:command-r7b-arabic-02-2025",
    "cohere:command-a": None,
    "cohere:command-a-plus": None,
    "cohere:command-a-reasoning": None,
    "cohere:command-a-translate": None,
    "cohere:command-a-vision": None,
    "cohere:command-r": None,
    "cohere:command-r7b": None,
    "cohere:command-r7b-arabic": None,
    "command-a": "cohere:command-a-03-2025",
    "command-a-03-2025": "merge-gateway:cohere/command-a-03-2025",
    "command-a-plus": "cohere:command-a-plus-05-2026",
    "command-a-reasoning": "cohere:command-a-reasoning-08-2025",
    "command-a-translate": "cohere:command-a-translate-08-2025",
    "command-a-vision": "cohere:command-a-vision-07-2025",
    "command-r": "cohere:command-r-08-2024",
    "command-r-08-2024": "merge-gateway:cohere/command-r-08-2024",
    "command-r7b": "cohere:command-r7b-12-2024",
    "command-r7b-12-2024": "merge-gateway:cohere/command-r7b-12-2024",
    "command-r7b-arabic": "cohere:command-r7b-arabic-02-2025",
    "edenai:cohere/command-a": "edenai:cohere/command-a-03-2025",
    "edenai:cohere/command-r": "edenai:cohere/command-r-08-2024",
    "edenai:cohere/command-r7b": "edenai:cohere/command-r7b-12-2024",
    "edenai:command-a": None,
    "edenai:command-r": None,
    "edenai:command-r7b": None,
    "kilo:cohere-command-a": None,
    "kilo:cohere/cohere-command-a": "kilo:cohere/command-a-plus",
    "kilo:cohere/command-a": None,
    "kilo:cohere/command-r": "kilo:cohere/command-r-08-2024",
    "kilo:cohere/command-r7b": "kilo:cohere/command-r7b-12-2024",
    "kilo:command-a": None,
    "kilo:command-r": None,
    "kilo:command-r7b": None,
    "merge-gateway:cohere/command-a-03-2025": None,
    "merge-gateway:cohere/command-r-08-2024": None,
    "merge-gateway:cohere/command-r7b-12-2024": None,
    "merge-gateway:command-a-03-2025": None,
    "merge-gateway:command-r-08-2024": None,
    "merge-gateway:command-r7b-12-2024": None,
    "nano-gpt:cohere-command-r": None,
    "nano-gpt:cohere/cohere-command-r": "nano-gpt:cohere/command-r-plus-08-2024",
    "openrouter:cohere/command-a": None,
    "openrouter:cohere/command-r": "openrouter:cohere/command-r-08-2024",
    "openrouter:cohere/command-r7b": "openrouter:cohere/command-r7b-12-2024",
    "openrouter:command-a": None,
    "openrouter:command-r": None,
    "openrouter:command-r7b": None,
    "sap-ai-core:cohere/command-a-reasoning": "sap-ai-core:cohere--command-a-reasoning",
    "sap-ai-core:command-a-reasoning": None,
    "vercel:cohere/command-a": None,
    "vercel:command-a": None,
}

# The spellings that answer differently now, each with why. main answered it with a `+`
# model's offering and it answers with none now: a base id pinned on an instance
# stopped settling on the `+` tier that costs more, which is the point of the split.
# Every other Cohere spelling, old ids and their bare forms included, answers what it
# did.
_INTENDED_DIFFERENCES: dict[str, str] = {
    "anyapi:cohere/command-r": "`anyapi:command-r` stopped reaching the R+ that instance serves",
}

# The `+` models the snapshot names, each under the id it carries now, and the offering a request on that id
# reaches. main had no id for the two a provider names for the vendor, and folded the other three into the
# base tier's id, which is why the base tier's id answered a plus model's offering.
_INTENDED_PLUS_IDS: dict[str, str] = {
    "cohere/cohere-command-a+": "kilo:cohere/command-a-plus",
    "cohere/cohere-command-r+": "nano-gpt:cohere/command-r-plus-08-2024",
    "cohere/command-a+": "openrouter:cohere/command-a-plus",
    "cohere/command-r+": "cohere:command-r-plus-08-2024",
    "cohere/command-r+-08-2024": "merge-gateway:cohere/command-r-plus-08-2024",
}


def _snapshot_seeds(catalog: ModelsDevCatalog, order: str) -> list[OfferingSeed]:
    """The snapshot's offerings, A-Z so grouping is stable, in the order the case asks for."""
    seeds = sorted(
        (
            OfferingSeed(f"{provider.id}:{model.id}", provider.id, model.id, model.name, model.canonical_model_id)
            for provider, model in catalog.models()
        ),
        key=lambda seed: seed.selector,
    )
    return seeds if order == "sorted" else list(reversed(seeds))


@pytest.fixture(params=["sorted", "reversed"])
def snapshot(request: pytest.FixtureRequest) -> Iterator[selectors.SelectorIndex]:
    """The index the deployment builds from the bundled snapshot, with its seeds in either order."""
    catalog = bundled_catalog()
    seeds = _snapshot_seeds(catalog, request.param)
    rows = []
    for seed in seeds:
        model = catalog.model_for(seed.provider_type, seed.model_id)
        listed = model.cost.rates.input if model is not None and model.cost is not None else None
        rows.append(
            selectors.OfferingRow(
                seed.selector,
                seed.selector.partition(":")[0],
                seed.provider_type,
                None if listed is None else float(listed),
            )
        )
    index = selectors.build_selector_index(
        rows, {identity.id: (identity.key, identity.selectors) for identity in group_offerings(seeds).values()}
    )
    selectors.set_selector_index(index)
    yield index
    selectors.reset_selector_index()


def test_five_plus_models_of_the_snapshot_are_models_of_their_own(snapshot: selectors.SelectorIndex) -> None:
    """Each `+` model the snapshot names has an id of its own, and that id reaches its own offering."""
    assert {cid for cid in snapshot.offerings if "+" in cid} == set(_INTENDED_PLUS_IDS)
    for plus_id, reached in _INTENDED_PLUS_IDS.items():
        assert selectors.resolve_catalog_selector(plus_id) == reached
        assert snapshot.model_selectors[reached] == f"{reached.partition(':')[0]}:{plus_id}"


def test_no_id_without_a_plus_reaches_a_plus_model_of_the_snapshot(snapshot: selectors.SelectorIndex) -> None:
    """Naming a base model never reaches a plus tier's offering, which is the whole point of two ids."""
    plus_offerings = set(_INTENDED_PLUS_IDS.values())
    for catalog_id, offerings in snapshot.offerings.items():
        if "+" not in catalog_id:
            assert set(offerings).isdisjoint(plus_offerings), catalog_id


def test_every_cohere_spelling_answers_what_main_answered_or_a_listed_difference(
    snapshot: selectors.SelectorIndex,
) -> None:
    """Each spelling answers what main answered, unless it is listed, and every listed one differs.

    The list is held both ways: an unlisted spelling that answers something else
    fails, and a listed one that answers what it always did fails too, so it cannot
    outlive the behavior it describes.
    """
    answers = {spelling: selectors.resolve_catalog_selector(spelling) for spelling in _MAIN_COHERE_ANSWERS}
    moved = {spelling for spelling, answer in answers.items() if answer != _MAIN_COHERE_ANSWERS[spelling]}
    assert moved == set(_INTENDED_DIFFERENCES)
    for spelling in moved:
        # A base id the instance serves no base model of now names nothing there.
        assert answers[spelling] is None, spelling


def test_a_plus_models_old_id_still_reaches_it(snapshot: selectors.SelectorIndex) -> None:
    """``cohere/cohere-command-a`` and ``-r`` are old ids of kilo's A+ and nano-gpt's R+, and still reach them.

    A pin or a client saved on either keeps reaching that offering, bare and on
    the instance that serves it, so the split costs nobody what they had saved.
    """
    for old in ("cohere/cohere-command-a", "cohere/cohere-command-r"):
        reached = _MAIN_COHERE_ANSWERS[old]
        assert reached is not None
        assert old not in _INTENDED_DIFFERENCES
        assert selectors.resolve_catalog_selector(old) == reached
        assert selectors.resolve_catalog_offerings(old) == (reached,)
        assert selectors.resolve_catalog_selector(f"{reached.partition(':')[0]}:{old}") == reached


def test_a_provider_id_spelled_with_a_dash_reaches_the_plus_model() -> None:
    """A client that sends the provider's own ``command-r-plus`` unprefixed reaches Command R+."""
    rows = [
        selectors.OfferingRow("openrouter:cohere/command-r-08-2024", "openrouter", "openrouter", 0.15),
        selectors.OfferingRow("openrouter:cohere/command-r-plus-08-2024", "openrouter", "openrouter", 2.5),
    ]
    identities = {
        "cohere/command-r": ("commandr", ("openrouter:cohere/command-r-08-2024",)),
        "cohere/command-r+": ("commandr+", ("openrouter:cohere/command-r-plus-08-2024",)),
    }
    selectors.set_selector_index(selectors.build_selector_index(rows, identities))
    try:
        assert selectors.resolve_catalog_selector("command-r-plus") == "openrouter:cohere/command-r-plus-08-2024"
        # The bare name still reaches each model by its own id, and the dash never stands for a ``+`` here.
        assert selectors.resolve_catalog_selector("command-r") == "openrouter:cohere/command-r-08-2024"
    finally:
        selectors.reset_selector_index()


def test_a_bare_old_id_reaches_its_plus_tier_under_the_same_rule_as_the_id() -> None:
    """A plus model's old id also reads as a bare name, and reaches the same tier.

    ``cohere-command-a`` is kilo's A+ named for the vendor, so dropping the vendor
    reaches it as the full id does. ``command-a-plus`` is a model's own name, so it
    reaches that model's id and never the alias that stands for another.
    """
    rows = [
        selectors.OfferingRow("cohere:command-a-03-2025", "cohere", "cohere", 2.5),
        selectors.OfferingRow("cohere:command-a-plus-05-2026", "cohere", "cohere", 2.5),
        selectors.OfferingRow("kilo:cohere/command-a-plus", "kilo", "kilo", 10.0),
        selectors.OfferingRow("nano-gpt:cohere/command-r-plus-08-2024", "nano-gpt", "nano-gpt", 2.5),
    ]
    identities = {
        "cohere/command-a": ("commanda", ("cohere:command-a-03-2025",)),
        "cohere/command-a-plus": ("commandaplus", ("cohere:command-a-plus-05-2026",)),
        "cohere/cohere-command-a+": ("coherecommanda+", ("kilo:cohere/command-a-plus",)),
        "cohere/cohere-command-r+": ("coherecommandr+", ("nano-gpt:cohere/command-r-plus-08-2024",)),
    }
    selectors.set_selector_index(selectors.build_selector_index(rows, identities))
    try:
        assert selectors.resolve_catalog_selector("cohere-command-a") == "kilo:cohere/command-a-plus"
        assert selectors.resolve_catalog_selector("cohere/cohere-command-a") == "kilo:cohere/command-a-plus"
        assert selectors.resolve_catalog_selector("cohere-command-r") == "nano-gpt:cohere/command-r-plus-08-2024"
        assert selectors.resolve_catalog_selector("command-a-plus") == "cohere:command-a-plus-05-2026"
        # A base id still reaches the base model, never the tier that costs more.
        assert selectors.resolve_catalog_selector("cohere/command-a") == "cohere:command-a-03-2025"
    finally:
        selectors.reset_selector_index()


def test_a_dashed_version_answers_like_the_dotted_one_for_an_organization() -> None:
    deployment = [selectors.OfferingRow("groq:foo-1.5", "groq", "groq", 0.1)]
    own = [selectors.OfferingRow("together:foo-1.5", "together", "together", 0.2)]
    union: dict[str, tuple[str, tuple[str, ...]]] = {
        "other/foo-1.5": ("foo-1.5", ("groq:foo-1.5",)),
        "acme/foo-1.5": ("foo-1.5", ("together:foo-1.5",)),
    }
    view = selectors.build_organization_selectors(deployment, own, union)
    selectors.set_selector_index(
        selectors.build_selector_index(
            deployment,
            {"other/foo-1.5": ("foo-1.5", ("groq:foo-1.5",))},
            organizations={_ORG_A: view},
            workspace_organization={_WORKSPACE_A: _ORG_A},
        )
    )
    try:
        dotted = selectors.resolve_catalog_selector("foo-1.5", workspace_id=_WORKSPACE_A)
        assert selectors.resolve_catalog_selector("foo-1-5", workspace_id=_WORKSPACE_A) == dotted
    finally:
        selectors.reset_selector_index()
