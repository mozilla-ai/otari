"""The spellings a request may use for a model, and what they resolve to.

A selector is ``instance:model``, with ``model`` the provider's own id, and a
provider's id can be as long as ``accounts/fireworks/models/gpt-oss-120b``.
The catalog groups such ids by the model they name, and this index lets a
caller send what the catalog shows:

- a **model selector**, the catalog's id (``deepseek/deepseek-v4.1-flash``, or
  the bare slug where the vendor is unknown), which resolves to the best
  offering of that model the caller can reach.
  Priced offerings come first, and among them the caller's organization's own key,
  then the vendor's own provider, then the cheapest.
  The other offerings follow in the same order. A model's bare name
  (``claude-opus-5-5``) stands for its catalog id where exactly one id ends in
  it, which is how a client that sends a provider's own id unprefixed (Claude
  Code) reaches the model with no alias;
- a **pinned selector**, ``instance:<catalog id>``
  (``nebius:deepseek/deepseek-v4.1-flash``), which resolves to that model's
  best offering on that instance by the same order and never leaves it;
- an **undated selector** on an organization's own key,
  ``anthropic:claude-haiku-4-5``, which resolves to the one dated build the
  key serves under that name (``anthropic:claude-haiku-4-5-20251001``). Only an
  organization's key needs it: a ``providers:`` instance sends any id to the
  provider as written, while a key that offers models serves those alone;
- a **router's own id**, OpenRouter's ``anthropic/claude-sonnet-4.5``, which
  reaches the model on that router where the id is no catalog ID, so an app
  moving off OpenRouter keeps its model names.

The index is process-wide and rebuilt at startup and on a schedule from the
deployment's own catalog view (the configured instances, priced from the
deployment's list and the defaults) plus one view per organization for the
models it offers on its own provider keys, priced at that organization's rates.
An organization's view is consulted only for its own callers, so a model one
tenant reaches through its key is never where another tenant's selector lands.
The index is consulted after aliases and static policies and before the
ordinary split, and only for a selector that names no offering already, so a
real selector is never rewritten.

Resolution is synchronous because :func:`provider_kwargs.resolve_provider_selector`
is, which is why the index is a snapshot rather than a lookup.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from gateway.core.private_inference import is_private_provider
from gateway.services.catalog._dated import undated_spellings
from gateway.services.model_identity import own_providers_for_vendor_slug


@dataclass(frozen=True)
class OfferingRow:
    """One selector the deployment serves, as the index needs to see it."""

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
    routed: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class OrganizationSelectors:
    """What one organization's own offerings add to the deployment's spellings.

    Built over the union of the deployment's offerings and the organization's,
    at the organization's rates, and narrowed to the instances and models the
    organization's offerings touch: an entry here is authoritative for that
    organization's callers, and anything absent falls through to the
    deployment's view.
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

    routed: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """The deployment's ``routed`` spellings, kept where the organization's own key leads them."""


@dataclass(frozen=True)
class SelectorIndex:
    """One snapshot of the spellings in force."""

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

    routed: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """A router's own ``vendor/model`` id (OpenRouter's ``anthropic/claude-sonnet-4.5``), lowercased, to the
    model's offerings led by the router's, where that id is no catalog ID (:func:`_routed_spellings`)."""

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
    """The full selector a pinned or model selector stands for, or None.

    None for a selector that already names an offering (nothing to rewrite),
    for one the index does not know, and while the index is empty. The caller's
    organization, named directly or through its workspace, is answered from its
    own view first and the deployment's second. An ID a ``+`` tier's ID was
    known by before ``+`` reached the slug reaches that tier, as an ID, as a
    bare name, or pinned (:func:`_plus_aliases`).
    """
    index = _index
    view = _organization_view(index, workspace_id, organization_id)
    if _names_an_offering(index, view, model_selector):
        return None
    # Spellings are case-insensitive: they are the catalog's, not the
    # provider's, and a provider's own casing is the thing they leave behind.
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
    routed = _routed(index, view, spelling)
    return routed[0] if routed else None


def _routed(index: SelectorIndex, view: OrganizationSelectors | None, spelling: str) -> tuple[str, ...]:
    """The offerings a router's own id stands for, the caller's organization's first, or an empty tuple."""
    if view is not None and (routed := view.routed.get(spelling)) is not None:
        return routed
    return index.routed.get(spelling, ())


def _plus_alias(index: SelectorIndex, view: OrganizationSelectors | None, catalog_id: str) -> str | None:
    """The ``+`` tier's ID ``catalog_id`` was known by before ``+`` reached the slug, or None.

    The organization's own models decide first, as they do for a bare name, and
    an alias it does not keep falls through to the deployment's.
    """
    if view is not None and (alias := view.plus.get(catalog_id)) is not None:
        return alias
    return index.plus.get(catalog_id)


def _plus_model_spelling(index: SelectorIndex, view: OrganizationSelectors | None, spelling: str) -> str | None:
    """The ``+`` tier's ID ``spelling`` stands for, as an old ID of it or as a bare name one is named by.

    An old ID is what a pin or a client saved before ``+`` reached the slug, and
    the bare name of one reaches the same tier: the tier itself or, where a
    provider names it in a vendor-qualified id (``cohere/cohere-command-a+``), the
    tier that id belongs to. Only a ``+`` model takes either spelling, so a base
    model's id never lands on the tier that costs more.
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
    """``instance:<id>`` with that instance's ``+`` tier's ID, where ``<id>`` is one the tier was known by."""
    instance, colon, rest = spelling.partition(":")
    if not colon:
        return None
    alias = _plus_alias(index, view, rest)
    return None if alias is None else f"{instance}:{alias}"


def _catalog_id(index: SelectorIndex, view: OrganizationSelectors | None, spelling: str) -> str:
    """The catalog ID a lowercased spelling names: itself, or the one ID its bare model name stands for."""
    if "/" in spelling or ":" in spelling or spelling in index.models or (view is not None and spelling in view.models):
        return spelling
    return _bare_catalog_id(index, view, spelling) or _bare_plus_catalog_id(index, view, spelling) or spelling


def _bare_catalog_id(index: SelectorIndex, view: OrganizationSelectors | None, spelling: str) -> str | None:
    """The one catalog ID whose bare model name is ``spelling``, or ``spelling`` with its dots written as dashes."""
    deployment = view.bare if view is not None else None
    candidates = _bare_candidates(index.bare, deployment, spelling)
    if not candidates:
        dashed = spelling.replace(".", "-")
        candidates = _bare_candidates(index.dashed, deployment, dashed)
    return candidates[0] if len(candidates) == 1 else None


def _bare_plus_catalog_id(index: SelectorIndex, view: OrganizationSelectors | None, spelling: str) -> str | None:
    """The one catalog ID a ``+`` tier is named by where ``spelling`` is its name with a dash for the ``+``.

    A provider lists ``command-r-plus`` for Command R+, so a client that sends
    its own id unprefixed still reaches the model, as it did before its slug
    kept the ``+``. The ``+`` closes the tier's name, so only the dash that
    ends the name stands for one.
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
    """The dated build an undated ``instance:<name>`` stands for on the caller's organization's key, or None.

    Separate from :func:`resolve_catalog_selector` because it applies only to
    a selector that reaches an organization's key: the caller asks it only
    when the selector names no ``providers:`` instance, which sends any id as
    written. Matched case-sensitively, because it is a provider's own id.
    """
    index = _index
    view = _organization_view(index, workspace_id, None)
    if view is None or _names_an_offering(index, view, model_selector):
        return None
    return view.undated.get(model_selector)


@dataclass(frozen=True)
class CatalogModel:
    """One model a catalog ID reaches, with its offerings in the order a request tries them."""

    id: str
    name: str
    offerings: tuple[str, ...]


def catalog_models(*, organization_id: uuid.UUID | None = None) -> list[CatalogModel]:
    """Every model a catalog ID reaches for this organization's callers, by ID.

    Its offerings are :func:`resolve_catalog_offerings`'s answer for the ID, so
    they are the order a request sent by catalog ID tries them in.
    """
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
    """The selectors the caller's organization serves on its own provider keys, or none."""
    view = _organization_view(_index, workspace_id, organization_id)
    return view.full if view is not None else frozenset()


def resolve_catalog_offerings(
    model_selector: str,
    *,
    workspace_id: uuid.UUID | None = None,
    organization_id: uuid.UUID | None = None,
) -> tuple[str, ...]:
    """Every offering a catalog ID stands for, best first, or an empty tuple.

    A catalog ID spelled like the legacy ``provider/model`` of one of its own offerings
    (``openai/gpt-4o`` while ``openai:gpt-4o`` is served) lists that offering first,
    then the others in their usual order. An ID a ``+`` tier was known by before
    ``+`` reached the slug, or the bare name of one, lists that tier's offerings
    (:func:`_plus_aliases`).
    Empty for a pinned spelling, for a full selector, for a legacy spelling of an offering of another model,
    and for a selector the index does not know.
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
        offerings = index.offerings.get(spelling, ()) or _routed(index, view, spelling)
    named = _legacy_offering(index, view, model_selector)
    if named is None:
        return offerings
    if named not in offerings:
        return ()
    return (named, *(offering for offering in offerings if offering != named))


# Routers whose own model ids are ``vendor/model``, which an app moving off one keeps sending.
_ROUTER_PROVIDERS = frozenset({"openrouter"})


def _routed_spellings(
    offerings: Sequence[OfferingRow],
    ranked: Mapping[str, tuple[str, ...]],
    slug_of: Mapping[str, str],
    rates: Mapping[str, float | None],
    own: frozenset[str],
) -> dict[str, tuple[str, ...]]:
    """A router's own id of each model it serves, to that model's offerings led by the router's.

    Only where the id is no catalog ID already, so a model the catalog names by that id keeps resolving as it did.
    """
    by_spelling: dict[str, list[str]] = {}
    for row in offerings:
        if row.provider_type.lower() not in _ROUTER_PROVIDERS or row.selector not in slug_of:
            continue
        spelling = row.selector.partition(":")[2].lower()
        if "/" in spelling and spelling not in ranked:
            by_spelling.setdefault(spelling, []).append(row.selector)
    routed: dict[str, tuple[str, ...]] = {}
    for spelling, selectors in by_spelling.items():
        lead = _ranked(selectors, rates, (own,))[0]
        routed[spelling] = (lead, *(other for other in ranked[slug_of[lead]] if other != lead))
    return routed


def _names_verbatim(index: SelectorIndex, view: OrganizationSelectors | None, model_selector: str) -> bool:
    return model_selector in index.full or (view is not None and model_selector in view.full)


def _legacy_offering(index: SelectorIndex, view: OrganizationSelectors | None, model_selector: str) -> str | None:
    """The offering ``prefix/rest`` names in the legacy spelling, ``prefix:rest``, where it is served."""
    prefix, slash, rest = model_selector.partition("/")
    if not slash:
        return None
    named = f"{prefix}:{rest}"
    return named if _names_verbatim(index, view, named) else None


def _names_an_offering(index: SelectorIndex, view: OrganizationSelectors | None, model_selector: str) -> bool:
    """Whether ``model_selector`` already names an offering, so no catalog spelling rewrites it.

    ``openai/gpt-4o`` is both the legacy spelling of an offering on the ``openai`` instance and,
    read as vendor/model, a catalog id. Where the instance serves that id, the name resolves to the offering,
    and only a failover plan (:func:`resolve_catalog_offerings`) reaches the model's other offerings.
    """
    return _names_verbatim(index, view, model_selector) or _legacy_offering(index, view, model_selector) is not None


def offering_input_rate(full_selector: str, *, organization_id: uuid.UUID | None = None) -> float | None:
    """The input rate per million tokens an offering costs this organization, None where it is unpriced."""
    view = _organization_view(_index, None, organization_id)
    if view is not None and full_selector in view.rates:
        return view.rates[full_selector]
    return _index.rates.get(full_selector)


def short_selector_for(full_selector: str, *, organization_id: uuid.UUID | None = None) -> str | None:
    """The spelling the catalog shows for an offering, when it has one."""
    view = _organization_view(_index, None, organization_id)
    if view is not None and (spelling := view.model_selectors.get(full_selector)) is not None:
        return spelling
    return _index.model_selectors.get(full_selector)


def model_selector_for_slug(slug: str, *, organization_id: uuid.UUID | None = None) -> str | None:
    """The offering a catalog id resolves to, when the index knows it."""
    view = _organization_view(_index, None, organization_id)
    if view is not None and (target := view.models.get(slug)) is not None:
        return target
    return _index.models.get(slug)


def _ranked(
    selectors: Sequence[str], rates: Mapping[str, float | None], preferred: tuple[frozenset[str], ...]
) -> tuple[str, ...]:
    """Sort ``selectors`` best first: priced before unpriced, each ``preferred`` set in turn, cheapest, then A-Z.

    An unpriced offering comes after every priced one, because a request it serves settles at no cost.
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
    """The catalog ID a ``+`` tier's ID was known by before the ``+`` reached the slug, to that tier's ID.

    A model's slug carries its ``+``, so the ID of Command R on a reseller that
    names it for the vendor (``cohere/cohere-command-r+``) reads as the ID of
    Command R does with a dash for a space. Before the ``+`` reached the slug a
    reader of these spellings dropped it, so that ID named the same offering,
    and it is kept for it: what a pin or a client saved on it means.

    The ID is aliased only where no model carries it, which is the one serving the
    tier under the vendor's own name, and where exactly one ``+`` model reads as
    it: two may (``Command A+`` as OpenRouter and as the deployment's own model),
    and nothing says which of them it named, so it is left to them rather than
    decided by build order.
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
    """``catalog_id`` without its vendor: ``cohere/cohere-command-a`` is ``cohere-command-a``."""
    return catalog_id.partition("/")[2] if "/" in catalog_id else catalog_id


def _plus_segment(catalog_id: str) -> str:
    """The model's own segment of a catalog ID: ``cohere/cohere-command-r+`` is ``cohere-command-r+``."""
    _vendor, slash, name = catalog_id.partition("/")
    return name if slash else catalog_id


def _unplus(catalog_id: str) -> str:
    """``catalog_id`` as a reader that drops the ``+`` reaches it.

    A ``+`` ends a word the way a space does, and ``slugify`` writes a space
    as a dash, so ``Command A+`` was ``cohere-command-a`` and now reads as one.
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
    slug_of: dict[str, str] = {}
    for slug, (_key, members) in identities.items():
        selectors = tuple(selector for selector in members if selector in full)
        if not selectors:
            continue
        slug_of.update(dict.fromkeys(selectors, slug))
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
        routed=_routed_spellings(offerings, ranked, slug_of, rates, own),
    )


def build_selector_index(
    offerings: Sequence[OfferingRow],
    identities: Identities,
    *,
    organizations: Mapping[uuid.UUID, OrganizationSelectors] | None = None,
    workspace_organization: Mapping[uuid.UUID, uuid.UUID] | None = None,
    names: Mapping[str, str] | None = None,
) -> SelectorIndex:
    """Fold the deployment's offerings and the grouped identities into an index.

    A catalog ID lists its priced offerings cheapest first, then its unpriced ones, and A-Z where they tie.
    A pinned spelling resolves to the first of one instance's offerings of the model by the same rule
    (two builds of a model on one provider are one model by the catalog's grouping),
    and is what the catalog advertises for the offering it lands on.

    A catalog ID whose vendor is also a provider (``openai/gpt-4o``) lists that provider's priced offerings first,
    because the caller who names OpenAI's model while OpenAI serves it means OpenAI's price.
    ``names`` gives each catalog ID its display name.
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
        routed=maps.routed,
        organizations=dict(organizations or {}),
        workspace_organization=dict(workspace_organization or {}),
    )


def build_organization_selectors(
    deployment: Sequence[OfferingRow],
    organization: Sequence[OfferingRow],
    identities: Identities,
    names: Mapping[str, str] | None = None,
) -> OrganizationSelectors:
    """One organization's view: the union of both offering sets, kept where the organization's touch it.

    ``identities`` groups the union, and every row carries the rate this organization pays.
    A catalog ID the organization offers at a price resolves to its own key first,
    even where another offering is cheaper.
    One it offers nothing of is left to the deployment's view.
    An undated name resolves to the one dated build of it the organization serves.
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
        routed={spelling: routed for spelling, routed in maps.routed.items() if routed[0] in own},
    )
