"""The spellings a request may use for a model, and where they resolve."""

import uuid
from collections.abc import Iterator

import pytest

from gateway.core.config import GatewayConfig
from gateway.services import catalog as selectors
from gateway.services.model_identity import OfferingSeed, group_offerings
from gateway.services.provider_kwargs import resolve_provider_selector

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


def test_a_plus_tier_catalog_id_reaches_only_its_own_offerings() -> None:
    """Command R and Command R+ are priced apart, so one id never lists the other's offering."""
    rows = [
        selectors.OfferingRow("openrouter:cohere/command-r-08-2024", "openrouter", "openrouter", 0.15),
        selectors.OfferingRow("openrouter:cohere/command-r-plus-08-2024", "openrouter", "openrouter", 2.5),
    ]
    identities: dict[str, tuple[str, tuple[str, ...]]] = {
        "cohere/command-r": ("commandr", ("openrouter:cohere/command-r-08-2024",)),
        "cohere/command-r+": ("commandr+", ("openrouter:cohere/command-r-plus-08-2024",)),
    }
    selectors.set_selector_index(selectors.build_selector_index(rows, identities))
    try:
        assert selectors.resolve_catalog_selector("cohere/command-r") == "openrouter:cohere/command-r-08-2024"
        assert selectors.resolve_catalog_selector("cohere/command-r+") == "openrouter:cohere/command-r-plus-08-2024"
        assert selectors.resolve_catalog_offerings("cohere/command-r") == ("openrouter:cohere/command-r-08-2024",)
        assert selectors.resolve_catalog_offerings("cohere/command-r+") == ("openrouter:cohere/command-r-plus-08-2024",)
        # A dash standing for a dot never reads a plus tier as a base one.
        assert selectors.resolve_catalog_selector("command-r-plus") is None
    finally:
        selectors.reset_selector_index()


def test_an_id_a_plus_tier_took_over_still_reaches_that_tier() -> None:
    """``cohere/cohere-command-r`` named Command R+ before the plus tier had an id of its own.

    It lost only its ``+``, so it still reaches the same offering, as does its
    pinned form; neither reads the base model, which has its own id.
    """
    rows = [
        selectors.OfferingRow("openrouter:cohere/command-r-08-2024", "openrouter", "openrouter", 0.15),
        selectors.OfferingRow("nano-gpt:cohere/command-r-plus", "nano-gpt", "nano-gpt", 2.5),
    ]
    identities = {
        "cohere/command-r": ("commandr", ("openrouter:cohere/command-r-08-2024",)),
        "cohere/cohere-command-r+": ("commandr+", ("nano-gpt:cohere/command-r-plus",)),
    }
    selectors.set_selector_index(selectors.build_selector_index(rows, identities))
    try:
        assert selectors.resolve_catalog_selector("cohere/cohere-command-r") == "nano-gpt:cohere/command-r-plus"
        assert selectors.resolve_catalog_offerings("cohere/cohere-command-r") == ("nano-gpt:cohere/command-r-plus",)
        assert (
            selectors.resolve_catalog_selector("nano-gpt:cohere/cohere-command-r") == "nano-gpt:cohere/command-r-plus"
        )
        # The model the old id named has an id of its own now, and it still resolves.
        assert selectors.resolve_catalog_selector("cohere/cohere-command-r+") == "nano-gpt:cohere/command-r-plus"
    finally:
        selectors.reset_selector_index()


def test_the_plus_tiers_the_snapshot_really_names_keep_their_old_ids_reachable() -> None:
    """Group real seeds, so the ids come from the rule rather than from a hand-written table."""
    seeds = [
        OfferingSeed("openrouter:cohere/command-r-08-2024", "openrouter", "cohere/command-r-08-2024", "Command R"),
        OfferingSeed("nano-gpt:cohere/command-r-plus", "nano-gpt", "cohere/command-r-plus", "Command R+"),
        OfferingSeed("kilo:cohere/command-a-plus", "kilo", "cohere/command-a-plus", "Command A+"),
    ]
    identities = {identity.id: (identity.key, identity.selectors) for identity in group_offerings(seeds).values()}
    rows = [selectors.OfferingRow(seed.selector, seed.provider_type, seed.provider_type, None) for seed in seeds]
    selectors.set_selector_index(selectors.build_selector_index(rows, identities))
    try:
        for old, new in (
            ("cohere/cohere-command-r", "nano-gpt:cohere/command-r-plus"),
            ("cohere/cohere-command-a", "kilo:cohere/command-a-plus"),
        ):
            assert selectors.resolve_catalog_selector(old) == new
            assert selectors.resolve_catalog_offerings(old) == (new,)
    finally:
        selectors.reset_selector_index()
