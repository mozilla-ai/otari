"""An organization's view is consulted only for its own callers, so a tenant's key never decides
where another tenant's selector lands.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from gateway.core.private_inference import is_private_provider
from gateway.services.catalog._dated import undated_spellings
from gateway.services.model_identity import own_providers_for_vendor_slug


@dataclass(frozen=True)
class OfferingRow:
    selector: str
    instance: str
    """The ``providers:`` name, or the provider of an organization's key, which is what a selector is addressed by."""
    provider_type: str
    """The any-llm provider the instance dispatches to."""
    input_rate: float | None
    private: bool = False
    """Whether it is served only through a private provider's relay, as the listing decides it."""


Identities = Mapping[str, tuple[str, tuple[str, ...]]]
"""Catalog id to the grouping key and the selectors of one model, as ``group_offerings`` folds them."""


@dataclass(frozen=True)
class _Maps:
    full: frozenset[str]
    pinned: dict[str, str]
    models: dict[str, str]
    offerings: dict[str, tuple[str, ...]]
    model_selectors: dict[str, str]
    rates: dict[str, float | None]
    bare: dict[str, tuple[str, ...]]
    dashed: dict[str, tuple[str, ...]]
    plus: dict[str, str]


@dataclass(frozen=True)
class OrganizationSelectors:
    """An entry here is authoritative for that organization's callers; anything absent falls through
    to the deployment's view.
    """

    full: frozenset[str] = frozenset()
    """The organization's own selectors, verbatim."""

    pinned: dict[str, str] = field(default_factory=dict)
    models: dict[str, str] = field(default_factory=dict)
    offerings: dict[str, tuple[str, ...]] = field(default_factory=dict)
    model_selectors: dict[str, str] = field(default_factory=dict)

    rates: dict[str, float | None] = field(default_factory=dict)
    """Full selector to the input rate per million tokens the organization pays, None where unpriced."""

    undated: dict[str, str] = field(default_factory=dict)
    """``instance:<name>`` to the one dated build of it the organization serves, matched case-sensitively."""

    names: dict[str, str] = field(default_factory=dict)

    plus: dict[str, str] = field(default_factory=dict)
    """The deployment's ``plus`` aliases its own models win, keyed as :class:`SelectorIndex` keys them."""

    bare: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """A bare name to every catalog ID in the union that ends in it, kept where one of them is the organization's.

    Kept whole so that a name the organization's own model makes ambiguous stays
    unresolved for its callers rather than falling through to the deployment's one ID.
    """

    dashed: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """``bare`` keyed with every dot written as a dash, kept the same way."""

    addressed: frozenset[str] = frozenset()
    """The names, lowercased, of the organization's keys."""


@dataclass(frozen=True)
class SelectorIndex:
    full: frozenset[str] = frozenset()
    """Every selector the deployment serves, verbatim."""

    pinned: dict[str, str] = field(default_factory=dict)
    """``instance:<catalog id>``, lowercased, to the model's best offering on that instance."""

    models: dict[str, str] = field(default_factory=dict)
    """Catalog id, lowercased, to the offering it resolves to."""

    offerings: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """Catalog ID, lowercased, to every offering of the model, best first, led by the one it resolves to."""

    model_selectors: dict[str, str] = field(default_factory=dict)
    """Full selector to the pinned spelling the catalog shows for it, where it is the offering that spelling reaches."""

    rates: dict[str, float | None] = field(default_factory=dict)
    """Full selector to its input rate per million tokens, None where unpriced."""

    names: dict[str, str] = field(default_factory=dict)
    """Catalog ID, lowercased, to the model's display name."""

    bare: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """A bare name, lowercased, to every ``vendor/<name>`` catalog ID that ends in it; it resolves only to one."""

    dashed: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """``bare`` keyed with every dot written as a dash, for a provider's own id (``claude-opus-5-5``) of a catalog
    name that writes its version with a dot (``claude-opus-5.5``). Asked only when ``bare`` knows no such name."""

    plus: dict[str, str] = field(default_factory=dict)
    """A catalog ID a ``+`` tier's ID was known by before the ``+`` reached the slug
    (``cohere/cohere-command-r``), lowercased, to that tier's ID (:func:`_plus_aliases`)."""

    addressed: frozenset[str] = frozenset()
    """The vendors, lowercased, whose slug also names a provider or instance a selector can be sent to."""

    organizations: dict[uuid.UUID, OrganizationSelectors] = field(default_factory=dict)
    """Each organization's own view, keyed by organization."""

    workspace_organization: dict[uuid.UUID, uuid.UUID] = field(default_factory=dict)
    """Which organization a workspace belongs to, for a caller that knows only its workspace."""


_lock = threading.Lock()
_index = SelectorIndex()


def set_selector_index(index: SelectorIndex) -> None:
    global _index
    with _lock:
        _index = index


def current_selector_index() -> SelectorIndex:
    return _index


def reset_selector_index() -> None:
    set_selector_index(SelectorIndex())


def _organization_view(
    index: SelectorIndex, workspace_id: uuid.UUID | None, organization_id: uuid.UUID | None
) -> OrganizationSelectors | None:
    if organization_id is None and workspace_id is not None:
        organization_id = index.workspace_organization.get(workspace_id)
    if organization_id is None:
        return None
    return index.organizations.get(organization_id)


def resolve_catalog_selector(
    model_selector: str,
    *,
    workspace_id: uuid.UUID | None = None,
    organization_id: uuid.UUID | None = None,
) -> str | None:
    """A ``+`` tier's ID known before ``+`` reached the slug still resolves to that tier, as an ID,
    bare name or pinned.
    """
    index = _index
    view = _organization_view(index, workspace_id, organization_id)
    if _names_an_offering(index, view, model_selector):
        return None
    # Spellings are the catalog's, not the provider's, so they match case-insensitively.
    spelling = model_selector.lower()
    for attr, key in (("pinned", spelling), ("models", _catalog_id(index, view, spelling))):
        if view is not None and (hit := getattr(view, attr).get(key)) is not None:
            return str(hit)
        if (hit := getattr(index, attr).get(key)) is not None:
            return str(hit)
    for attr, spelled in (
        ("pinned", _pinned_plus_spelling(index, view, spelling)),
        ("models", _plus_model_spelling(index, view, spelling)),
    ):
        if spelled is None:
            continue
        if view is not None and (hit := getattr(view, attr).get(spelled)) is not None:
            return str(hit)
        if (hit := getattr(index, attr).get(spelled)) is not None:
            return str(hit)
    return None


def _plus_alias(index: SelectorIndex, view: OrganizationSelectors | None, catalog_id: str) -> str | None:
    if view is not None and (alias := view.plus.get(catalog_id)) is not None:
        return alias
    return index.plus.get(catalog_id)


def _plus_model_spelling(index: SelectorIndex, view: OrganizationSelectors | None, spelling: str) -> str | None:
    """Only a ``+`` model takes an old ID's spelling, so a base model's id never lands on the tier
    that costs more.
    """
    name = _catalog_id(index, view, spelling)
    alias = _plus_alias(index, view, name)
    if alias is not None:
        return alias
    for claimed, tier in (view.plus if view is not None else {}).items():
        if _unvendor(claimed) == name:
            return tier
    for claimed, tier in index.plus.items():
        if _unvendor(claimed) == name:
            return tier
    return None


def _pinned_plus_spelling(index: SelectorIndex, view: OrganizationSelectors | None, spelling: str) -> str | None:
    instance, colon, rest = spelling.partition(":")
    if not colon:
        return None
    alias = _plus_alias(index, view, rest)
    return None if alias is None else f"{instance}:{alias}"


def _catalog_id(index: SelectorIndex, view: OrganizationSelectors | None, spelling: str) -> str:
    if ":" in spelling or spelling in index.models or (view is not None and spelling in view.models):
        return spelling
    if "/" in spelling:
        return _dashed_catalog_id(index, view, spelling) or spelling
    return _bare_catalog_id(index, view, spelling) or _bare_plus_catalog_id(index, view, spelling) or spelling


def _bare_catalog_id(index: SelectorIndex, view: OrganizationSelectors | None, spelling: str) -> str | None:
    deployment = view.bare if view is not None else None
    candidates = _bare_candidates(index.bare, deployment, spelling)
    if not candidates:
        dashed = spelling.replace(".", "-")
        organization = view.dashed if view is not None else None
        candidates = _bare_candidates(index.dashed, organization, dashed)
    return candidates[0] if len(candidates) == 1 else None


def _dashed_catalog_id(index: SelectorIndex, view: OrganizationSelectors | None, spelling: str) -> str | None:
    """A vendor whose slug also names a provider is left alone: ``anthropic/claude-opus-5-5`` is that
    provider's own id, and another provider's offering may cost the caller more.
    """
    vendor, _slash, name = spelling.partition("/")
    if vendor in index.addressed or (view is not None and vendor in view.addressed):
        return None
    organization = view.dashed if view is not None else None
    candidates = [
        catalog_id
        for catalog_id in _bare_candidates(index.dashed, organization, name.replace(".", "-"))
        if _reads_with_dashes(spelling, catalog_id)
    ]
    return candidates[0] if len(candidates) == 1 else None


def _reads_with_dashes(spelling: str, catalog_id: str) -> bool:
    """A dash may stand for a dot but not the reverse, since ``qwen3-1.7b`` is not ``qwen3.1-7b``."""
    return len(spelling) == len(catalog_id) and all(
        written == listed or (written == "-" and listed == ".")
        for written, listed in zip(spelling, catalog_id.lower(), strict=True)
    )


def _bare_plus_catalog_id(index: SelectorIndex, view: OrganizationSelectors | None, spelling: str) -> str | None:
    """A provider lists ``command-r-plus`` for Command R+, so a client sending its own id unprefixed
    still reaches the model.
    """
    if "/" in spelling or ":" in spelling or "+" in spelling or not spelling.endswith("-plus"):
        return None
    spelled = f"{spelling.removesuffix('-plus')}+"
    candidates = _bare_candidates(index.bare, view.bare if view is not None else None, spelled)
    return candidates[0] if len(candidates) == 1 else None


def _bare_candidates(
    deployment: dict[str, tuple[str, ...]], organization: dict[str, tuple[str, ...]] | None, name: str
) -> tuple[str, ...]:
    candidates = organization.get(name) if organization is not None else None
    return deployment.get(name, ()) if candidates is None else candidates


def resolve_undated_selector(model_selector: str, *, workspace_id: uuid.UUID | None = None) -> str | None:
    """Matched case-sensitively, because it is a provider's own id."""
    index = _index
    view = _organization_view(index, workspace_id, None)
    if view is None or _names_an_offering(index, view, model_selector):
        return None
    return view.undated.get(model_selector)


@dataclass(frozen=True)
class CatalogModel:
    id: str
    name: str
    offerings: tuple[str, ...]


def catalog_models(*, organization_id: uuid.UUID | None = None) -> list[CatalogModel]:
    index = _index
    view = _organization_view(index, None, organization_id)
    slugs = set(index.offerings) | (set(view.offerings) if view is not None else set())
    models: list[CatalogModel] = []
    for slug in sorted(slugs):
        offerings = resolve_catalog_offerings(slug, organization_id=organization_id)
        if not offerings:
            continue
        name = (view.names.get(slug) if view is not None else None) or index.names.get(slug) or slug
        models.append(CatalogModel(id=slug, name=name, offerings=offerings))
    return models


def organization_offerings(
    *, workspace_id: uuid.UUID | None = None, organization_id: uuid.UUID | None = None
) -> frozenset[str]:
    view = _organization_view(_index, workspace_id, organization_id)
    return view.full if view is not None else frozenset()


def resolve_catalog_offerings(
    model_selector: str,
    *,
    workspace_id: uuid.UUID | None = None,
    organization_id: uuid.UUID | None = None,
) -> tuple[str, ...]:
    """Empty for a pinned spelling, a full selector, a legacy spelling of another model's offering,
    and a selector the index does not know.
    """
    index = _index
    view = _organization_view(index, workspace_id, organization_id)
    if _names_verbatim(index, view, model_selector):
        return ()
    spelling = _catalog_id(index, view, model_selector.lower())
    if spelling not in index.offerings and (view is None or spelling not in view.offerings):
        spelling = _plus_model_spelling(index, view, model_selector.lower()) or spelling
    offerings = view.offerings.get(spelling) if view is not None else None
    if offerings is None:
        offerings = index.offerings.get(spelling, ())
    named = _legacy_offering(index, view, model_selector)
    if named is None:
        return offerings
    if named not in offerings:
        return ()
    return (named, *(offering for offering in offerings if offering != named))


def _names_verbatim(index: SelectorIndex, view: OrganizationSelectors | None, model_selector: str) -> bool:
    return model_selector in index.full or (view is not None and model_selector in view.full)


def _legacy_offering(index: SelectorIndex, view: OrganizationSelectors | None, model_selector: str) -> str | None:
    prefix, slash, rest = model_selector.partition("/")
    if not slash:
        return None
    named = f"{prefix}:{rest}"
    return named if _names_verbatim(index, view, named) else None


def _names_an_offering(index: SelectorIndex, view: OrganizationSelectors | None, model_selector: str) -> bool:
    """Where the instance serves ``openai/gpt-4o``, the name resolves to the offering; only a
    failover plan reaches the model's other offerings.
    """
    return _names_verbatim(index, view, model_selector) or _legacy_offering(index, view, model_selector) is not None


def offering_input_rate(full_selector: str, *, organization_id: uuid.UUID | None = None) -> float | None:
    view = _organization_view(_index, None, organization_id)
    if view is not None and full_selector in view.rates:
        return view.rates[full_selector]
    return _index.rates.get(full_selector)


def short_selector_for(full_selector: str, *, organization_id: uuid.UUID | None = None) -> str | None:
    view = _organization_view(_index, None, organization_id)
    if view is not None and (spelling := view.model_selectors.get(full_selector)) is not None:
        return spelling
    return _index.model_selectors.get(full_selector)


def model_selector_for_slug(slug: str, *, organization_id: uuid.UUID | None = None) -> str | None:
    view = _organization_view(_index, None, organization_id)
    if view is not None and (target := view.models.get(slug)) is not None:
        return target
    return _index.models.get(slug)


def _ranked(
    selectors: Sequence[str], rates: Mapping[str, float | None], preferred: tuple[frozenset[str], ...]
) -> tuple[str, ...]:
    """An unpriced offering sorts after every priced one, because a request it serves settles at no
    cost.
    """

    def key(selector: str) -> tuple[bool | float | str, ...]:
        rate = rates.get(selector)
        return (
            rate is None,
            *(selector not in chosen for chosen in preferred),
            0.0 if rate is None else rate,
            selector,
        )

    return tuple(sorted(selectors, key=key))


def _plus_aliases(ids: Sequence[str]) -> dict[str, str]:
    """The ID is aliased only where exactly one ``+`` model reads as it; where two may, nothing says
    which it named, so it is left unaliased.
    """
    known = {catalog_id.lower() for catalog_id in ids}
    claims: dict[str, set[str]] = {}
    for catalog_id in ids:
        if "+" in _plus_segment(catalog_id):
            claims.setdefault(_unplus(catalog_id), set()).add(catalog_id)
    aliases: dict[str, str] = {}
    for spelling, claimants in claims.items():
        if spelling not in known and len(claimants) == 1:
            aliases[spelling] = next(iter(claimants))
    return aliases


def _unvendor(catalog_id: str) -> str:
    return catalog_id.partition("/")[2] if "/" in catalog_id else catalog_id


def _plus_segment(catalog_id: str) -> str:
    _vendor, slash, name = catalog_id.partition("/")
    return name if slash else catalog_id


def _unplus(catalog_id: str) -> str:
    """``slugify`` writes a space as a dash and a ``+`` ends a word like a space, so ``Command A+``
    was ``cohere-command-a``.
    """
    vendor, slash, name = catalog_id.partition("/")
    name = name.replace("+", "")
    return f"{vendor}/{name}" if slash else name


def _build_maps(
    offerings: Sequence[OfferingRow], identities: Identities, *, own: frozenset[str] = frozenset()
) -> _Maps:
    # A private provider serves only through its relay, to a client that encrypts, so no catalog ID reaches it.
    offerings = [row for row in offerings if not row.private and not is_private_provider(row.provider_type)]
    full = frozenset(row.selector for row in offerings)
    rates = {row.selector: row.input_rate for row in offerings}
    serves = {row.selector: {row.instance.lower(), row.provider_type.lower()} for row in offerings}
    instance_of = {row.selector: row.instance for row in offerings}
    pinned: dict[str, str] = {}
    ranked: dict[str, tuple[str, ...]] = {}
    for slug, (_key, members) in identities.items():
        selectors = tuple(selector for selector in members if selector in full)
        if not selectors:
            continue
        vendor, slash, _rest = slug.partition("/")
        vendor_providers = ({vendor.lower()} | own_providers_for_vendor_slug(vendor)) if slash else set()
        by_vendor = frozenset(selector for selector in selectors if vendor_providers & serves[selector])
        ranked[slug] = _ranked(selectors, rates, (own, by_vendor))
        by_instance: dict[str, list[str]] = {}
        for selector in selectors:
            by_instance.setdefault(instance_of[selector], []).append(selector)
        for instance, siblings in by_instance.items():
            pinned[f"{instance}:{slug}".lower()] = _ranked(siblings, rates, (own,))[0]
    model_selectors = {target: spelling for spelling, target in pinned.items()}
    by_name: dict[str, list[str]] = {}
    by_dashed: dict[str, list[str]] = {}
    for slug in ranked:
        _vendor, slash, name = slug.partition("/")
        if slash:
            by_name.setdefault(name, []).append(slug)
            by_dashed.setdefault(name.replace(".", "-"), []).append(slug)
    return _Maps(
        full=full,
        pinned=pinned,
        models={slug: ranked_selectors[0] for slug, ranked_selectors in ranked.items()},
        offerings=ranked,
        model_selectors=model_selectors,
        rates=rates,
        bare={name: tuple(slugs) for name, slugs in by_name.items()},
        dashed={name: tuple(slugs) for name, slugs in by_dashed.items()},
        plus=_plus_aliases(list(ranked)),
    )


def build_selector_index(
    offerings: Sequence[OfferingRow],
    identities: Identities,
    *,
    organizations: Mapping[uuid.UUID, OrganizationSelectors] | None = None,
    workspace_organization: Mapping[uuid.UUID, uuid.UUID] | None = None,
    names: Mapping[str, str] | None = None,
    addressed: Iterable[str] = (),
) -> SelectorIndex:
    """A catalog ID whose vendor is also a provider lists that provider's priced offerings first,
    since the caller means that price.
    """
    maps = _build_maps(offerings, identities)
    return SelectorIndex(
        full=maps.full,
        pinned=maps.pinned,
        models=maps.models,
        offerings=maps.offerings,
        model_selectors=maps.model_selectors,
        rates=maps.rates,
        names={slug: name for slug, name in (names or {}).items() if slug in maps.offerings},
        bare=maps.bare,
        dashed=maps.dashed,
        plus=maps.plus,
        addressed=frozenset(name.lower() for name in (*addressed, *(row.instance for row in offerings))),
        organizations=dict(organizations or {}),
        workspace_organization=dict(workspace_organization or {}),
    )


def build_organization_selectors(
    deployment: Sequence[OfferingRow],
    organization: Sequence[OfferingRow],
    identities: Identities,
    names: Mapping[str, str] | None = None,
    addressed: Iterable[str] = (),
) -> OrganizationSelectors:
    """A catalog ID the organization offers at a price resolves to its own key first, even where
    another offering is cheaper.
    """
    own = frozenset(row.selector for row in organization)
    maps = _build_maps([*deployment, *organization], identities, own=own)
    instances = {row.instance.lower() for row in organization}
    touched = {slug for slug, (_key, members) in identities.items() if own.intersection(members)}
    touched_selectors = {selector for slug in touched for selector in identities[slug][1]} | own
    return OrganizationSelectors(
        full=own,
        pinned={
            spelling: target for spelling, target in maps.pinned.items() if spelling.partition(":")[0] in instances
        },
        models={slug: target for slug, target in maps.models.items() if slug in touched},
        offerings={slug: offerings for slug, offerings in maps.offerings.items() if slug in touched},
        model_selectors={
            selector: spelling for selector, spelling in maps.model_selectors.items() if selector in touched_selectors
        },
        rates={selector: rate for selector, rate in maps.rates.items() if selector in touched_selectors},
        undated=undated_spellings(own),
        names={slug: name for slug, name in (names or {}).items() if slug in touched},
        bare={name: slugs for name, slugs in maps.bare.items() if touched.intersection(slugs)},
        dashed={name: slugs for name, slugs in maps.dashed.items() if touched.intersection(slugs)},
        plus={spelling: slug for spelling, slug in maps.plus.items() if slug in touched},
        addressed=frozenset(name.lower() for name in (*addressed, *instances)),
    )
