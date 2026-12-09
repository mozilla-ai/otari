"""Which recorded model ids are one model, that model's name, and who made it.

Providers spell one model differently (``accounts/fireworks/models/deepseek-v4p1-flash-1017``,
``deepseek-ai/DeepSeek-V4.1-Flash-1017``) and usage and traces record the spelling
a request was sent as. This names each id by the model it belongs to, so a reader
can show one model where the records hold several spellings.

Grouping errs toward a model too many: two models under one name would put one
model's spend on another, while a model split in two only costs a row.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable
from dataclasses import dataclass

from gateway.services.catalog._selectors import SelectorIndex, current_selector_index
from gateway.services.model_identity import identity_key, infer_vendor, name_from_id, org_vendor, vendor_slug

# A path that names where a public model is served rather than whose it is:
# Fireworks' own catalog, and nano-gpt's confidential-compute variants. Another
# Fireworks account's path is that customer's own model, a fine-tune say. Case
# folds here as it does in every lookup below.
_PUBLIC_PATH = re.compile(r"^(?:accounts/fireworks/(?:models|routers)/|TEE/)", re.IGNORECASE)

_Model = tuple[str, str]
"""A catalog ID and its display name."""


@dataclass(frozen=True)
class ModelName:
    """The model one recorded id belongs to."""

    group: str
    """Shared by every spelling of one model: its catalog ID, or ``id:<key>`` for a model the catalog does not serve."""
    name: str
    maker: str | None
    """The vendor slug of the model's maker, as a catalog ID's prefix spells it, or None where nobody can say."""


def _names_an_owner(model_id: str) -> bool:
    """Whether an id names whose deployment, profile or account it is, beyond the model it serves.

    ``…#accounts/acme/deployments/k3x9a1``,
    ``arn:aws:bedrock:…:application-inference-profile/k8x2`` and another
    account's ``accounts/acme/models/glm-5p3`` say whose they are, and the
    catalog's id rung would keep only their last segment.
    """
    plain = _PUBLIC_PATH.sub("", model_id)
    return "#" in plain or plain.startswith("arn:") or plain.count("/") > 1


def _own_identity(model_id: str) -> tuple[str, str]:
    """The group key and name an id carries on its own, for an id the catalog does not serve.

    The catalog's id rung reads ``vendor/model`` and a public path in front of it,
    keeping the model and dropping the rest. An id that names an owner
    (:func:`_names_an_owner`), or whose org segment is no vendor the tables know
    (``acme/Llama-3.1-8B-Instruct``), may be someone's own model, so it is its
    own group, named as written. Case still folds, as it does for every key.
    """
    plain = _PUBLIC_PATH.sub("", model_id)
    org, slash, _ = plain.rpartition("/")
    if _names_an_owner(model_id) or (slash and org_vendor(org) is None):
        return f"raw:{model_id.lower()}", model_id
    # Read without the public path, which this module matches in any case.
    return identity_key("", plain, None), name_from_id(plain)


def _catalog_maker(catalog_id: str) -> str | None:
    vendor, slash, _ = catalog_id.partition("/")
    return vendor if slash else None


def _own_maker(model_id: str, key: str) -> str | None:
    """The maker an id the catalog does not serve names, from its org segment or its family, else None.

    An id that is its own group (:func:`_own_identity`) may be someone's own
    model, so a lab's name inside it credits nobody.
    """
    if key.startswith("raw:"):
        return None
    vendor = infer_vendor(_PUBLIC_PATH.sub("", model_id), key)
    return vendor_slug(vendor) if vendor else None


def _named_by_org(model_id: str) -> bool:
    """Whether an id's org segment names its maker, which outranks reading one off the model's family."""
    org, slash, _ = _PUBLIC_PATH.sub("", model_id).rpartition("/")
    return bool(slash) and org_vendor(org) is not None


class ModelNames:
    """The deployment's catalog read two ways: by the id an offering serves, and by that id's own key.

    An id is looked up across every offering the deployment serves, since a
    record keeps it without the instance it went to, and case-insensitively,
    since providers and clients disagree on case for one id. An id two catalog
    models share answers neither. Organizations' own offerings are not read: an
    id only an organization's key serves is named from the id alone.
    """

    _lock = threading.Lock()
    _current: tuple[SelectorIndex, ModelNames] | None = None

    def __init__(self, index: SelectorIndex) -> None:
        self._by_id: dict[str, _Model | None] = {}
        self._by_key: dict[str, set[_Model]] = {}
        for slug, offerings in index.offerings.items():
            model = (slug, index.names.get(slug) or slug)
            for selector in offerings:
                served = selector.partition(":")[2]
                found = self._by_id.get(served.lower(), model)
                self._by_id[served.lower()] = model if found == model else None
                if not _names_an_owner(served):
                    self._by_key.setdefault(_own_identity(served)[0], set()).add(model)

    @classmethod
    def current(cls) -> ModelNames:
        """The names for the index in force, rebuilt when the index is."""
        index = current_selector_index()
        with cls._lock:
            if cls._current is None or cls._current[0] is not index:
                cls._current = (index, cls(index))
            return cls._current[1]

    def of(self, model_ids: Iterable[str]) -> dict[str, ModelName]:
        """Each id's model.

        An id the catalog serves belongs to its catalog model and takes its name,
        unless the id names an owner (:func:`_names_an_owner`). An id it does not
        serve joins the one catalog model whose ids carry the same key
        (:func:`_own_identity`), which is how a spelling the deployment no longer
        serves stays with the model; where two catalog models' ids carry that
        key, it joins neither. The rest group by that key alone, under the least
        of their names, so a model's name does not change with which spelling
        was busiest.
        """
        ids = list(dict.fromkeys(model_ids))
        own = {model_id: _own_identity(model_id) for model_id in ids}
        # An id that names an owner is kept out of the catalog too, which may file
        # another account's model under the public one it was tuned from.
        known = {
            model_id: model
            for model_id in ids
            if not _names_an_owner(model_id) and (model := self._by_id.get(model_id.lower())) is not None
        }

        names: dict[str, ModelName] = {}
        names_by_key: dict[str, list[str]] = {}
        makers_by_key: dict[str, list[tuple[bool, str]]] = {}
        for model_id in ids:
            key, name = own[model_id]
            # Whether a key is one model's is the whole catalog's answer, not this read's.
            candidates = self._by_key.get(key, set())
            model = known.get(model_id) or (next(iter(candidates)) if len(candidates) == 1 else None)
            if model is not None:
                names[model_id] = ModelName(group=model[0], name=model[1], maker=_catalog_maker(model[0]))
            else:
                names_by_key.setdefault(key, []).append(name)
                if (maker := _own_maker(model_id, key)) is not None:
                    makers_by_key.setdefault(key, []).append((_named_by_org(model_id), maker))
        # One maker per group, whatever order its spellings arrive in: an org
        # segment's word over a family guess, then the least slug.
        uncatalogued = {
            key: ModelName(
                group=f"id:{key}",
                name=min(spellings),
                maker=min(
                    makers_by_key.get(key, ()), key=lambda found: (not found[0], found[1]), default=(False, None)
                )[1],
            )
            for key, spellings in names_by_key.items()
        }
        for model_id in ids:
            if model_id not in names:
                names[model_id] = uncatalogued[own[model_id][0]]
        return names


__all__ = ["ModelName", "ModelNames"]
