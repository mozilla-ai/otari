"""A policy may veto and narrow, never grant. ``provider_options`` is opaque, so it is merged per
key with the request winning and no narrowing applies.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from gateway.exceptions.tools_exceptions import (
    WebAccessNotEnabledError,
    WebAccessRefusedError,
    WebAccessToolNotAuthorizedError,
    WebSearchNotEnabledError,
    WorkspaceWebSearchDomainsExcludedError,
)
from gateway.models.tools import WebTool
from gateway.services.tools._web_search_results import web_search_max_results_baseline
from gateway.services.web_retrieval_policy import (
    CanonicalHost,
    DisjointDomainAllowListsError,
    DomainPolicy,
    DomainRuleValidationError,
    canonicalize_domain_rule,
    canonicalize_domain_rules,
    intersect_domain_allow_lists,
    narrower_allow_rule,
    union_domain_block_lists,
)

if TYPE_CHECKING:
    from gateway.core.config import GatewayConfig
    from gateway.models.tools import ResolvedWebSearchConfig, WebSearchCredential


@dataclass(frozen=True)
class WebAccessGrant:
    search_tool_entry: dict[str, Any] | None
    fetch_policy: DomainPolicy
    search_credential: WebSearchCredential | None = None


def apply_web_access_policy(
    policy: ResolvedWebSearchConfig | None,
    *,
    requested_tools: Sequence[WebTool],
    search_tool_entry: dict[str, Any] | None,
    fetch_tool_entry: dict[str, Any] | None = None,
    config: GatewayConfig,
) -> WebAccessGrant:
    fetch_requested = WebTool.FETCH in requested_tools
    workspace_domains = workspace_domain_policy(policy)
    if policy is not None:
        if not policy.enabled:
            raise web_access_disabled_refusal(requested_tools)
        if (
            policy.authorized_tools is not None
            and not {tool.value for tool in requested_tools} <= policy.authorized_tools
        ):
            raise WebAccessToolNotAuthorizedError()
    try:
        fetch_policy = _fetch_policy(
            workspace_domains, search_tool_entry if fetch_requested else None, fetch_tool_entry
        )
    except DisjointDomainAllowListsError as exc:
        raise WorkspaceWebSearchDomainsExcludedError() from exc
    if policy is not None and search_tool_entry is not None:
        search_tool_entry = narrow_web_search_tool_entry(
            search_tool_entry,
            policy,
            baseline_max_results=web_search_max_results_baseline(config),
        )
    return WebAccessGrant(
        search_tool_entry=search_tool_entry,
        fetch_policy=fetch_policy,
        search_credential=policy.credential if policy is not None and search_tool_entry is not None else None,
    )


def workspace_domain_policy(policy: ResolvedWebSearchConfig | None) -> DomainPolicy:
    if policy is None:
        return DomainPolicy()
    return DomainPolicy(
        allowed=canonicalize_domain_rules(policy.allowed_domains or ()),
        blocked=canonicalize_domain_rules(policy.blocked_domains or ()),
    )


def web_access_disabled_refusal(requested_tools: Sequence[WebTool]) -> WebAccessRefusedError:
    return WebAccessNotEnabledError() if WebTool.FETCH in requested_tools else WebSearchNotEnabledError()


def _declared_rules(tool_entry: dict[str, Any] | None, field: str) -> tuple[CanonicalHost, ...] | None:
    values = (tool_entry or {}).get(field)
    return canonicalize_domain_rules(values) if values else None


def _fetch_policy(
    workspace_domains: DomainPolicy,
    search_tool_entry: dict[str, Any] | None,
    fetch_tool_entry: dict[str, Any] | None,
) -> DomainPolicy:
    request_allowed = _declared_rules(fetch_tool_entry, "allowed_domains") or _declared_rules(
        search_tool_entry, "allowed_domains"
    )
    request_blocked = union_domain_block_lists(
        _declared_rules(search_tool_entry, "blocked_domains"), _declared_rules(fetch_tool_entry, "blocked_domains")
    )
    allowed = intersect_domain_allow_lists(workspace_domains.allowed or None, request_allowed) or ()
    blocked = union_domain_block_lists(workspace_domains.blocked or None, request_blocked)
    return DomainPolicy(allowed=allowed, blocked=blocked)


def narrow_web_search_tool_entry(
    tool_entry: dict[str, Any],
    config: ResolvedWebSearchConfig,
    *,
    baseline_max_results: int,
) -> dict[str, Any]:
    """``baseline_max_results`` is floored against, not written in, so a workspace ceiling above the
    operator's cannot raise it.
    """
    narrowed = dict(tool_entry)

    if config.max_results is not None:
        requested_max = narrowed.get("max_results")
        # ``bool`` is an ``int`` subclass, so exclude it: a JSON ``true`` must
        # not be read as a one-result ceiling.
        if not isinstance(requested_max, int) or isinstance(requested_max, bool) or requested_max <= 0:
            requested_max = baseline_max_results
        narrowed["max_results"] = min(requested_max, config.max_results)

    if config.blocked_domains:
        # Union: a workspace block a request could drop by sending a block-list
        # of its own would be a guardrail that fails open.
        narrowed["blocked_domains"] = _union(_entry_domains(narrowed.get("blocked_domains")), config.blocked_domains)

    if config.allowed_domains:
        requested_allowed = _entry_domains(narrowed.get("allowed_domains"))
        if requested_allowed is None:
            narrowed["allowed_domains"] = list(config.allowed_domains)
        else:
            both = _intersect(requested_allowed, config.allowed_domains)
            if not both:
                raise WorkspaceWebSearchDomainsExcludedError()
            narrowed["allowed_domains"] = both

    # A hint informs the model, it does not permit anything, so the request's
    # own wins and the workspace's fills a gap.
    if not narrowed.get("purpose_hint") and config.purpose_hint:
        narrowed["purpose_hint"] = config.purpose_hint

    if config.provider_options:
        request_options = narrowed.get("provider_options")
        narrowed["provider_options"] = (
            {**config.provider_options, **request_options}
            if isinstance(request_options, dict)
            else dict(config.provider_options)
        )

    return narrowed


def _entry_domains(value: Any) -> list[str] | None:
    if not isinstance(value, list):
        return None
    hosts = [str(host).strip().lower() for host in value if str(host).strip()]
    return hosts or None


def _union(requested: list[str] | None, workspace: tuple[str, ...]) -> list[str]:
    merged: dict[str, None] = {}
    for host in (*(requested or ()), *workspace):
        merged.setdefault(host, None)
    return list(merged)


def _canonical_rules(values: list[str] | tuple[str, ...]) -> list[tuple[str, CanonicalHost]]:
    rules: list[tuple[str, CanonicalHost]] = []
    for value in dict.fromkeys(values):
        try:
            rules.append((value, canonicalize_domain_rule(value)))
        except DomainRuleValidationError:
            continue
    return rules


def _intersect(requested: list[str], workspace: tuple[str, ...]) -> list[str]:
    """Not a set intersection: an entry is a suffix, kept when the hostname equals it or ends in
    ``"." + entry``, so ``example.com`` covers ``docs.example.com``.
    """
    requested_rules = _canonical_rules(requested)
    workspace_rules = _canonical_rules(workspace)
    kept: dict[str, None] = {}
    for host, candidate in requested_rules:
        for allowed, rule in workspace_rules:
            narrower = narrower_allow_rule(candidate, rule)
            if narrower is candidate:
                kept.setdefault(host, None)
            elif narrower is rule:
                kept.setdefault(allowed, None)
            elif narrower is not None:
                kept.setdefault(narrower.value, None)
    return list(kept)
