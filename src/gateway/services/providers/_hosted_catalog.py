from collections.abc import Sequence
from typing import Literal, NamedTuple

from gateway.schemas.providers import HostedCatalogKeptGroupPublic
from gateway.services.pricing_service import GATEWAY_TOOL_PRICING_PROVIDER
from gateway.services.provider_kwargs import split_selector

# Sent to the operator verbatim: this surface has no translation layer.
KEEP_GATEWAY_TOOL = "prices a gateway-run tool, not a model"
KEEP_SEARCH_TOOL = "prices a configured search tool under its old key, not a model"
KEEP_FETCH_TOOL = "prices a configured fetch tool under its old key, not a model"
KEEP_DEPLOYMENT_INSTANCE = "served by a provider instance configured on this deployment"
KEEP_OWNED_ENDPOINT = "served by a provider endpoint a workspace or user owns"
KEEP_UNLISTED = "served by a hosted provider that serves models not on its roster"
KEEP_UNATTRIBUTABLE = "no provider prefix to attribute it to"

CATALOG_SAMPLE = 50

Verdict = Literal["offered", "kept", "removed"]


class CatalogVerdict(NamedTuple):
    model_key: str
    versions: int
    verdict: Verdict
    reason: str | None = None
    canonical_key: str = ""
    """``model_key`` with the legacy ``provider/model`` spelling folded onto ``provider:model``.

    Carried because the two pricing tables are keyed differently: ``model_pricing``
    holds whatever spelling was written, while an override goes through
    ``normalize_pricing_key`` before it is stored, so deleting a slash-spelled
    price by its own key would leave its colon-spelled override orphaned.
    """


def _keep_reason(
    prefix: str | None,
    canonical: str,
    *,
    deployment_instances: frozenset[str],
    legacy_search_tool_keys: frozenset[str],
    legacy_fetch_tool_keys: frozenset[str],
    owned_endpoints: frozenset[str],
    unlisted_providers: frozenset[str],
) -> str | None:
    if prefix is None:
        return KEEP_UNATTRIBUTABLE
    if prefix == GATEWAY_TOOL_PRICING_PROVIDER:
        return KEEP_GATEWAY_TOOL
    if canonical in legacy_search_tool_keys:
        return KEEP_SEARCH_TOOL
    if canonical in legacy_fetch_tool_keys:
        return KEEP_FETCH_TOOL
    if prefix in deployment_instances:
        return KEEP_DEPLOYMENT_INSTANCE
    if prefix in owned_endpoints:
        return KEEP_OWNED_ENDPOINT
    if prefix in unlisted_providers:
        return KEEP_UNLISTED
    return None


def classify_priced_keys(
    priced: Sequence[tuple[str, int]],
    *,
    offered: frozenset[str],
    deployment_instances: frozenset[str],
    legacy_search_tool_keys: frozenset[str] = frozenset(),
    legacy_fetch_tool_keys: frozenset[str] = frozenset(),
    owned_endpoints: frozenset[str] = frozenset(),
    unlisted_providers: frozenset[str] = frozenset(),
) -> list[CatalogVerdict]:
    """Legacy tool keys must be passed, or the sweep deletes a rate a search or fetch tool still
    bills at.
    """
    verdicts: list[CatalogVerdict] = []
    for model_key, versions in priced:
        # The legacy ``provider/model`` spelling names the same model as ``provider:model``, so it
        # is folded before the roster is consulted.
        split = split_selector(model_key)
        prefix = None if split is None else split[0]
        canonical = model_key if split is None else f"{split[0]}:{split[1]}"
        if canonical in offered:
            verdicts.append(CatalogVerdict(model_key, versions, "offered", None, canonical))
            continue
        reason = _keep_reason(
            prefix,
            canonical,
            deployment_instances=deployment_instances,
            legacy_search_tool_keys=legacy_search_tool_keys,
            legacy_fetch_tool_keys=legacy_fetch_tool_keys,
            owned_endpoints=owned_endpoints,
            unlisted_providers=unlisted_providers,
        )
        verdict: Verdict = "removed" if reason is None else "kept"
        verdicts.append(CatalogVerdict(model_key, versions, verdict, reason, canonical))
    return verdicts


def kept_groups(verdicts: Sequence[CatalogVerdict]) -> list[HostedCatalogKeptGroupPublic]:
    by_reason: dict[str, list[str]] = {}
    for verdict in verdicts:
        if verdict.verdict == "kept" and verdict.reason is not None:
            by_reason.setdefault(verdict.reason, []).append(verdict.model_key)
    return [
        HostedCatalogKeptGroupPublic(reason=reason, count=len(keys), models=sorted(keys)[:CATALOG_SAMPLE])
        for reason, keys in sorted(by_reason.items(), key=lambda item: (-len(item[1]), item[0]))
    ]


__all__ = [
    "CATALOG_SAMPLE",
    "KEEP_DEPLOYMENT_INSTANCE",
    "KEEP_FETCH_TOOL",
    "KEEP_GATEWAY_TOOL",
    "KEEP_OWNED_ENDPOINT",
    "KEEP_SEARCH_TOOL",
    "KEEP_UNATTRIBUTABLE",
    "KEEP_UNLISTED",
    "CatalogVerdict",
    "classify_priced_keys",
    "kept_groups",
]
