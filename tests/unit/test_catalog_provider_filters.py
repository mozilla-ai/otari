from dataclasses import dataclass, replace

import pytest
from pydantic import ValidationError

from gateway.schemas.catalog import CatalogCredential, ProviderFilterPreviewRequest
from gateway.schemas.providers import MAX_FILTER_NAME_LENGTH, OrganizationProviderFiltersRequest
from gateway.services.model_identity import ModelIdentity
from gateway.services.providers import catalog_identity, preview_filters, split_by_filters


@dataclass
class Offering:
    provider: str
    provider_type: str
    credential: CatalogCredential


SHARED = ModelIdentity("shared", "chat", "Chat", "Maker", ("host:chat", "team:chat", "sandbox:chat"))
LOCAL = ModelIdentity("local", "local", "Local", None, ("local:local",))


def test_a_model_keeps_its_page_when_filters_change_its_group_name() -> None:
    narrowed = replace(SHARED, slug="chat-v1", selectors=("team:chat",))
    kept, hidden = split_by_filters(narrowed.selectors, [LOCAL, SHARED])
    assert kept == [SHARED]
    assert hidden == [LOCAL]
    assert catalog_identity(narrowed.id, [narrowed], [LOCAL, SHARED]) == SHARED
    assert catalog_identity(narrowed.id, [narrowed], [LOCAL]) is None
    assert catalog_identity(narrowed.id, [narrowed], None) == narrowed
    assert catalog_identity(LOCAL.id, [narrowed], [LOCAL, SHARED]) == LOCAL
    assert catalog_identity("absent", [narrowed], [LOCAL, SHARED]) is None


@pytest.mark.parametrize(
    ("request_fields", "expected"),
    [
        ({}, 2),
        ({"allowed_providers": [" TEAM ", "team", ""]}, 1),
        ({"blocked_providers": ["host", "team"]}, 2),
        ({"blocked_providers": ["host", "deepseek"]}, 1),
        ({"allowed_providers": ["deepseek"], "blocked_vendors": ["maker"]}, 0),
        ({"allowed_vendors": ["Other"]}, 1),
    ],
)
def test_preview_counts_models_once_and_matches_keys_by_slug_or_type(
    request_fields: dict[str, list[str]], expected: int
) -> None:
    offerings = {
        "host:chat": Offering("host", "openai", CatalogCredential.HOSTED),
        "team:chat": Offering("team", "deepseek", CatalogCredential.ORGANIZATION),
        "sandbox:chat": Offering("sandbox", "deepseek", CatalogCredential.ORGANIZATION),
        "local:local": Offering("local", "ollama", CatalogCredential.DEPLOYMENT),
    }
    preview = preview_filters(
        ProviderFilterPreviewRequest.model_validate(request_fields),
        [SHARED, LOCAL],
        {"team": "Team", "sandbox": "Sandbox"},
        {"team": "deepseek", "sandbox": "deepseek"},
        offerings.__getitem__,
        lambda name, _: name.title(),
        lambda selector: "Maker" if selector.endswith(":chat") else "Other",
    )
    assert (preview.total_models, preview.kept_models) == (2, expected)
    assert [(p.display_name, p.model_count) for p in preview.providers] == [
        ("Host", 1),
        ("Local", 1),
        ("Sandbox", 1),
        ("Team", 1),
    ]
    assert [(v.name, v.model_count) for v in preview.vendors] == [("Maker", 1), ("Other", 1)]


@pytest.mark.parametrize("schema", [OrganizationProviderFiltersRequest, ProviderFilterPreviewRequest])
def test_preview_and_save_normalize_names_and_reject_oversized_entries(
    schema: type[OrganizationProviderFiltersRequest] | type[ProviderFilterPreviewRequest],
) -> None:
    request = schema(allowed_providers=[" Team ", "team", " ", "Host"], blocked_vendors=[" "])
    assert request.allowed_providers == ["team", "host"]
    assert request.blocked_vendors == []
    assert "blocked_vendors" in request.model_fields_set
    assert "allowed_vendors" not in request.model_fields_set
    with pytest.raises(ValidationError):
        schema(allowed_vendors=["x" * (MAX_FILTER_NAME_LENGTH + 1)])


def test_a_price_without_a_live_key_cannot_keep_a_blocked_model_available() -> None:
    model = replace(SHARED, selectors=("team:chat", "deepseek:chat"))
    preview = preview_filters(
        ProviderFilterPreviewRequest(blocked_providers=["team"]),
        [model],
        {"team": "Team"},
        {"team": "deepseek"},
        lambda selector: Offering(selector.split(":")[0], "deepseek", CatalogCredential.ORGANIZATION),
        lambda name, _: name,
        lambda _: "Maker",
    )
    assert [option.name for option in preview.providers] == ["team"]
    assert preview.kept_models == 0


def test_the_preview_judges_each_offering_by_its_own_maker() -> None:
    model = replace(SHARED, selectors=("host:chat", "local:chat"))
    offerings = {
        "host:chat": Offering("host", "openai", CatalogCredential.HOSTED),
        "local:chat": Offering("local", "ollama", CatalogCredential.DEPLOYMENT),
    }
    preview = preview_filters(
        ProviderFilterPreviewRequest(blocked_vendors=["Maker"]),
        [model],
        {},
        {},
        offerings.__getitem__,
        lambda name, _: name,
        lambda selector: "Maker" if selector == "host:chat" else "Other",
    )
    assert (preview.total_models, preview.kept_models) == (1, 1)
    assert [(v.name, v.model_count) for v in preview.vendors] == [("Maker", 1), ("Other", 1)]


def test_price_only_model_does_not_count_as_an_available_maker() -> None:
    preview = preview_filters(
        ProviderFilterPreviewRequest(),
        [SHARED],
        {},
        {},
        lambda selector: Offering("none", "openai", CatalogCredential.ORGANIZATION),
        lambda name, _: name,
        lambda _: "Maker",
    )
    assert preview.total_models == preview.kept_models == 0
    assert preview.vendors == []
