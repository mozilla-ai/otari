"""Offerings a workspace reserves for the routing policies granted them.

A rule names one resolved offering (``instance:model``, the spelling the
compiler dispatches to) in one workspace. While it stands, the offering is
reachable only as a candidate of a granted policy: a direct call, an alias, a
catalog ID and any other policy are refused. A grant binds a policy's stable id,
never its name, so a rename keeps it and a policy created later under a deleted
one's name inherits nothing. Deleting the last granted policy leaves the
offering reachable through no policy at all; only removing the rule makes it
directly callable again.

Only workspace-wide stored policies are granted. A config-file policy has no
stable id, and a user-scoped policy shadowing a granted name receives nothing.

:class:`PolicyModelAccess` is what admission reads: one workspace's rules,
grants and the granted policies' current specs, read in one statement so they
agree with each other. A failed read raises; it never becomes an empty set.
"""

import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from any_llm.exceptions import AnyLLMError
from pydantic import ValidationError

from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.routing_exceptions import (
    DuplicateModelAccessChangeError,
    NotPolicyCandidateError,
    UnreadablePolicyError,
    WorkspacePolicyNotFoundError,
)
from gateway.log_config import logger
from gateway.models.routing import PolicySpec
from gateway.repositories.routing import GrantedPolicyRow, PolicyModelAccessRepository, RoutingPolicyRepository
from gateway.services.catalog import resolve_catalog_selector
from gateway.services.provider_kwargs import resolve_provider_selector
from gateway.services.providers import HostedRegionIndex

ModelAccessMode = Literal["direct", "policy_only"]

_Canonical = Callable[[str], str | None]


def _canonical_offering(config: GatewayConfig, selector: str, workspace_id: uuid.UUID) -> str | None:
    """The ``instance:model`` a selector resolves to in the workspace, as the compiler resolves a candidate."""
    target = resolve_catalog_selector(selector, workspace_id=workspace_id) or selector
    try:
        resolved = resolve_provider_selector(config, target, workspace_id=workspace_id, tinfoil_relay=True)
    except (ValueError, AnyLLMError):
        return None
    return f"{resolved.instance}:{resolved.model}"


def _canonical_candidates(spec: PolicySpec, canonical: _Canonical) -> list[str]:
    """The offerings a policy declares, in plan order, each once. A candidate that resolves nowhere is left out."""
    ordered: list[str] = []
    for selector in spec.static_selectors():
        offering = canonical(selector)
        if offering is not None and offering not in ordered:
            ordered.append(offering)
    return ordered


@dataclass(frozen=True)
class GrantedPolicy:
    """A live workspace-wide policy granted a reserved offering, as it reads now."""

    policy_id: str
    name: str
    spec: PolicySpec
    candidates: frozenset[str]


@dataclass(frozen=True)
class PolicyModelAccess:
    """One workspace's reserved offerings, read at one moment. Immutable."""

    workspace_id: uuid.UUID
    rules: Mapping[str, tuple[GrantedPolicy, ...]]
    """Reserved ``instance:model`` -> the policies granted it, empty when none is."""
    canonical: _Canonical

    @property
    def has_rules(self) -> bool:
        """Whether the workspace reserves any offering, so a caller can skip the rest."""
        return bool(self.rules)

    def _keys(self, selector: str) -> set[str]:
        keys = {selector}
        if self.rules and (offering := self.canonical(selector)) is not None:
            keys.add(offering)
        return keys

    def _grant_sets(self, selector: str) -> list[tuple[GrantedPolicy, ...]]:
        return [self.rules[key] for key in self._keys(selector) if key in self.rules]

    def is_restricted(self, selector: str) -> bool:
        """Whether the offering is reachable only through a granted policy."""
        return bool(self._grant_sets(selector))

    def allowed_policy_names(self, selector: str) -> tuple[str, ...]:
        """The current names of the policies that may reach the offering, empty when it is unrestricted or none may."""
        names = {
            granted.name
            for grants in self._grant_sets(selector)
            for granted in grants
            if self.allows(selector, policy_name=granted.name, policy_spec=granted.spec)
        }
        return tuple(sorted(names))

    def allows(
        self,
        selector: str,
        *,
        policy_name: str | None = None,
        policy_spec: PolicySpec | None = None,
        user_scoped: bool = False,
    ) -> bool:
        """Whether a request may reach the offering ``selector`` names.

        An offering no rule reserves is always allowed. A reserved one is allowed
        only as a candidate of a granted policy: ``policy_name`` must be the name
        a granted workspace-wide policy has now, ``policy_spec`` the spec the
        request compiled, equal to that policy's stored one, and the offering one
        of that spec's candidates. A direct call passes no policy, and a
        user-scoped or spec-less policy call is refused, since neither can be
        matched to the granted policy.
        """
        grant_sets = self._grant_sets(selector)
        if not grant_sets:
            return True
        if policy_name is None or policy_spec is None or user_scoped:
            return False
        keys = self._keys(selector)
        return all(
            any(
                granted.name == policy_name and granted.spec == policy_spec and not keys.isdisjoint(granted.candidates)
                for granted in grants
            )
            for grants in grant_sets
        )


@dataclass(frozen=True)
class PolicyModelAccessEntry:
    """How one candidate of a policy may be reached."""

    selector: str
    access: ModelAccessMode
    allowed_policies: tuple[str, ...]
    canonical_selector: str | None = None
    inherited_from: str | None = None


@dataclass(frozen=True)
class PolicyModelAccessChange:
    """Set one candidate of a policy to ``access``."""

    selector: str
    access: ModelAccessMode


class PolicyModelAccessService:
    """Read and administer the offerings a workspace reserves for its routing policies."""

    def __init__(
        self,
        uow: UnitOfWork,
        config: GatewayConfig,
        *,
        rules: PolicyModelAccessRepository,
        policies: RoutingPolicyRepository,
    ) -> None:
        self._uow = uow
        self._config = config
        self._rules = rules
        self._policies = policies

    def _canonical_for(self, workspace_id: uuid.UUID) -> _Canonical:
        config = self._config

        def canonical(selector: str) -> str | None:
            return _canonical_offering(config, selector, workspace_id)

        return canonical

    async def load(self, workspace_id: uuid.UUID) -> PolicyModelAccess:
        """Read the workspace's reserved offerings and the policies granted each.

        Raises whatever the read raised: a caller must refuse rather than admit on a failed read.
        """
        async with self._uow:
            rows = await self._rules.list_granted_policies(workspace_id)
        return self._snapshot(workspace_id, rows)

    def _snapshot(self, workspace_id: uuid.UUID, rows: Iterable[GrantedPolicyRow]) -> PolicyModelAccess:
        canonical = self._canonical_for(workspace_id)
        rules: dict[str, list[GrantedPolicy]] = {}
        parsed: dict[str, GrantedPolicy | None] = {}
        for row in rows:
            grants = rules.setdefault(row.selector, [])
            if row.policy_id is None or row.policy_name is None or row.policy_spec is None:
                continue
            if row.policy_id not in parsed:
                try:
                    spec = PolicySpec.model_validate(row.policy_spec)
                except ValidationError:
                    logger.warning(
                        "Granted routing policy %s does not validate; it reaches no reserved model", row.policy_id
                    )
                    parsed[row.policy_id] = None
                else:
                    parsed[row.policy_id] = GrantedPolicy(
                        policy_id=row.policy_id,
                        name=row.policy_name,
                        spec=spec,
                        candidates=frozenset(_canonical_candidates(spec, canonical)),
                    )
            if (grant := parsed[row.policy_id]) is not None:
                grants.append(grant)
        return PolicyModelAccess(
            workspace_id=workspace_id,
            rules=MappingProxyType({selector: tuple(grants) for selector, grants in rules.items()}),
            canonical=canonical,
        )

    async def _workspace_policy(self, workspace_id: uuid.UUID, name: str) -> tuple[str, PolicySpec]:
        policy = await self._policies.get_workspace_policy(workspace_id, name)
        if policy is None:
            raise WorkspacePolicyNotFoundError(name)
        try:
            return policy.id, PolicySpec.model_validate(policy.spec)
        except ValidationError:
            raise UnreadablePolicyError(name) from None

    async def get_policy_model_access(self, workspace_id: uuid.UUID, name: str) -> list[PolicyModelAccessEntry]:
        """How each candidate of the workspace-wide policy ``name`` may be reached.

        One entry per declared candidate, spelled as the policy declares it, then
        one per reserved offering granted to the policy that is no longer one of
        its candidates, so the reservation can still be released from here.

        Raises:
            WorkspacePolicyNotFoundError: the workspace stores no workspace-wide policy of that name.
            UnreadablePolicyError: the stored policy does not validate.

        """
        async with self._uow:
            policy_id, spec = await self._workspace_policy(workspace_id, name)
            rows = await self._rules.list_granted_policies(workspace_id)
        return _entries(policy_id, spec, self._snapshot(workspace_id, rows))

    async def set_policy_model_access(
        self,
        workspace_id: uuid.UUID,
        name: str,
        changes: Sequence[PolicyModelAccessChange],
        *,
        actor: str,
    ) -> list[PolicyModelAccessEntry]:
        """Apply ``changes`` to the workspace-wide policy ``name``, all or none.

        ``policy_only`` reserves a candidate's offering and grants this policy,
        keeping any other policy's grant, so an offering already reserved for
        another policy stays closed to direct calls. ``direct`` removes the
        reservation, every policy's grant with it, which is the one way an
        offering becomes directly callable again; it also accepts a reserved
        offering granted to this policy that is no longer one of its candidates.
        An offering the changes leave out keeps its access.

        Raises:
            WorkspacePolicyNotFoundError: the workspace stores no workspace-wide policy of that name.
            UnreadablePolicyError: the stored policy does not validate.
            NotPolicyCandidateError: a change names an offering it may not set from this policy.
            DuplicateModelAccessChangeError: two changes name the same offering.
            PolicyModelAccessConflictError: a concurrent write touched the same rows.

        """
        canonical = self._canonical_for(workspace_id)
        async with self._uow:
            policy_id, spec = await self._workspace_policy(workspace_id, name)
            before = self._snapshot(workspace_id, await self._rules.list_granted_policies(workspace_id))
            candidates = set(_canonical_candidates(spec, canonical))
            releasable = _granted_to(before, policy_id) - candidates
            wanted: dict[str, ModelAccessMode] = {}
            strangers: list[str] = []
            repeated: list[str] = []
            for change in changes:
                offering = change.selector if change.selector in releasable else canonical(change.selector)
                settable = offering in candidates or (change.access == "direct" and offering in releasable)
                if offering is None or not settable:
                    strangers.append(change.selector)
                elif offering in wanted:
                    repeated.append(change.selector)
                else:
                    wanted[offering] = change.access
            if strangers:
                raise NotPolicyCandidateError(name, strangers)
            if repeated:
                raise DuplicateModelAccessChangeError(repeated)

            existing = await self._rules.list_rules(workspace_id, wanted)
            granted = await self._rules.list_granted_rule_ids([rule.id for rule in existing.values()], policy_id)
            changed: list[str] = []
            for offering, access in wanted.items():
                rule = existing.get(offering)
                if access == "direct":
                    if rule is not None:
                        await self._rules.delete_rule(rule)
                        changed.append(f"{offering}=direct")
                    continue
                if rule is None:
                    rule = await self._rules.add_rule(workspace_id, offering)
                if rule.id not in granted:
                    await self._rules.add_grant(rule.id, policy_id)
                    changed.append(f"{offering}=policy_only")
            rows = await self._rules.list_granted_policies(workspace_id)
        if changed:
            logger.info(
                "Policy model access written workspace=%s policy=%s actor=%s changed=%s",
                workspace_id,
                policy_id,
                actor,
                ",".join(changed),
            )
        return _entries(policy_id, spec, self._snapshot(workspace_id, rows))


def _granted_to(access: PolicyModelAccess, policy_id: str) -> set[str]:
    """The reserved offerings a grant to this policy names, whether or not it may still reach them."""
    return {
        selector
        for selector, grants in access.rules.items()
        if any(granted.policy_id == policy_id for granted in grants)
    }


def _entry(selector: str, offering: str | None, access: PolicyModelAccess) -> PolicyModelAccessEntry:
    if offering is None:
        return PolicyModelAccessEntry(selector=selector, access="direct", allowed_policies=())
    instance, _, model = offering.partition(":")
    parent = HostedRegionIndex.parent_of(instance)
    parent_selector = f"{parent}:{model}" if parent is not None else None
    own_rule = access.is_restricted(offering)
    inherited_from = parent_selector if parent_selector is not None and access.is_restricted(parent_selector) else None
    allowed = set(access.allowed_policy_names(offering))
    if inherited_from is not None:
        inherited = set(access.allowed_policy_names(inherited_from))
        allowed = allowed & inherited if own_rule else inherited
    return PolicyModelAccessEntry(
        selector=selector,
        access="policy_only" if own_rule or inherited_from is not None else "direct",
        allowed_policies=tuple(sorted(allowed)),
        canonical_selector=offering,
        inherited_from=inherited_from,
    )


def _entries(policy_id: str, spec: PolicySpec, access: PolicyModelAccess) -> list[PolicyModelAccessEntry]:
    """One entry per declared candidate as spelled, then per reservation granted the policy and no longer declared.

    A candidate that resolves nowhere reads as ``direct``: no reservation can name it.
    """
    entries: list[PolicyModelAccessEntry] = []
    declared: set[str] = set()
    for selector in spec.static_selectors():
        offering = access.canonical(selector)
        if offering is not None:
            declared.add(offering)
        entries.append(_entry(selector, offering, access))
    entries.extend(_entry(offering, offering, access) for offering in sorted(_granted_to(access, policy_id) - declared))
    return entries
