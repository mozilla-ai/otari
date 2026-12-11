"""Hold the two membership columns to their vocabularies at every site that writes them.

A table model skips validation, so neither column can be checked where it is
assigned. These tests read the call sites instead: each one is classified by the
value it writes, an unclassified site fails, and a classification whose site is
gone fails too, so neither list can sit here pre-approving a site nobody wrote.

The architecture check holds the other half, which modules may write the columns
at all (``COLUMN_WRITERS`` in ``scripts/check_architecture.py``). It cannot reach
the value, and these tests cannot reach a module it does not know about, so both
are needed.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import get_args

from gateway.models.tenancy import ORGANIZATION_MEMBER_STATUSES, MembershipEndedReason, MembershipGrant
from gateway.repositories.tenancy.organization_member_repository import (
    ENDED_STATUSES,
    LISTABLE_STATUSES,
)

_SRC = Path(__file__).resolve().parents[2] / "src"
_GATEWAY = _SRC / "gateway"

# Every status a membership write may set, against the method that must carry it.
# ``_suspend_membership`` is the only way to reach "suspended", because it is the
# only one that names a reason, so a plain update writing it is the failure these
# tests exist to catch.
_SUSPENDED = "suspended"

# Each ``_update_membership`` site, by the status it writes. A site whose status
# is computed rather than literal names the function that computes it.
_UPDATE_SITES: dict[str, str] = {
    "services/tenancy/organization_service.py:_restore_membership": "active",
    "services/tenancy/organization_service.py:_resolve_invitation_to_active_membership": "active",
    "services/tenancy/organization_service.py:_stage_invitation": "invited",
    "services/tenancy/organization_service.py:_suspend_membership": _SUSPENDED,
    "services/tenancy/organization_service.py:_update_or_suspend_membership": "from the request",
    "services/tenancy/organization_service.py:admit": "active",
}

# Each ``_suspend_membership`` site, by the reason it names.
_SUSPEND_SITES: dict[str, str] = {
    "services/tenancy/organization_service.py:_update_or_suspend_membership": "_admin_ended_reason",
    "services/tenancy/organization_service.py:decline_pending_membership_for_user": "MEMBERSHIP_INVITATION_DECLINED",
    "services/tenancy/organization_service.py:remove_active_organization_member_for_user": "_admin_ended_reason",
    "services/tenancy/organization_service.py:revoke_organization_member_invitation_for_user": (
        "MEMBERSHIP_INVITATION_REVOKED"
    ),
}

# Each site that creates a membership, by the grant it names. A site that names
# none is recorded with the reason, and gets the value that claims nothing.
_GRANT_SITES: dict[str, str] = {
    "repositories/tenancy/organization_member_repository.py:add_if_absent": "passes its caller's through",
    "services/tenancy/organization_domain_service.py:join": "MEMBERSHIP_GRANTED_BY_DOMAIN",
    "services/tenancy/organization_service.py:_found_own_tenancy": "MEMBERSHIP_GRANTED_BY_FOUNDING",
    "services/tenancy/organization_service.py:_stage_invitation": "MEMBERSHIP_GRANTED_BY_INVITATION",
    "services/tenancy/organization_service.py:admit": "MEMBERSHIP_GRANTED_BY_INVITATION",
    "services/tenancy/organization_service.py:create_organization_for_user": "MEMBERSHIP_GRANTED_BY_FOUNDING",
    "services/tenancy/organization_service.py:provision_sso_tenancy": "MEMBERSHIP_GRANTED_BY_CONNECTION",
    "services/tenancy/provisioning_service.py:_provision": "MEMBERSHIP_GRANTED_BY_PROVISIONING",
}

_MEMBERSHIP_CREATORS = ("create_membership", "add_if_absent")

# Each site that validates a membership update, by what releases the organization
# lock the validation takes. The lock is held until the transaction ends, so a
# site that returns without reaching one holds it across the rest of the request
# and blocks every other membership write in that organization.
_LOCK_RELEASE = "_require_unit_of_work"
_EXPLICIT_COMMIT = "commit"
_CALLER_COMMITS = "caller: a private helper, called inside its caller's block"
_VALIDATION_SITES: dict[str, str] = {
    "services/tenancy/organization_service.py:_stage_invitation": _CALLER_COMMITS,
    "services/tenancy/organization_service.py:restore_active_organization_member_for_user": _LOCK_RELEASE,
    "services/tenancy/organization_service.py:reissue_organization_member_invitation_for_user": _LOCK_RELEASE,
    "services/tenancy/organization_service.py:remove_active_organization_member_for_user": _LOCK_RELEASE,
    "services/tenancy/organization_service.py:revoke_organization_member_invitation_for_user": _EXPLICIT_COMMIT,
    "services/tenancy/organization_service.py:update_active_organization_member_for_user": _LOCK_RELEASE,
}


def _enclosing_functions(tree: ast.Module) -> dict[int, str]:
    """Map each line of a module to the innermost function whose body holds it."""
    scopes: dict[int, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for line in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                scopes[line] = node.name
    return scopes


def _calls_to(method: str) -> list[tuple[str, ast.Call]]:
    """Every call of one method under the gateway, with the site that makes it."""
    found: list[tuple[str, ast.Call]] = []
    for path in sorted(_GATEWAY.rglob("*.py")):
        tree = ast.parse(path.read_text())
        scopes = _enclosing_functions(tree)
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            if node.func.attr != method:
                continue
            relative = path.relative_to(_GATEWAY).as_posix()
            found.append((f"{relative}:{scopes.get(node.lineno, '<module>')}", node))
    return found


def _membership_creation_calls() -> list[tuple[str, ast.Call]]:
    """Every call that creates a membership row.

    ``add_if_absent`` is also a method of the budgets repository, so a call is
    one of these only where it passes the arguments a membership needs.
    """
    calls: list[tuple[str, ast.Call]] = []
    for method in _MEMBERSHIP_CREATORS:
        for site, node in _calls_to(method):
            named = {keyword.arg for keyword in node.keywords}
            if {"organization_id", "user_id"} <= named:
                calls.append((site, node))
    return calls


def _names_in(node: ast.Call) -> set[str]:
    """Every identifier the call's arguments mention."""
    return {
        inner.id if isinstance(inner, ast.Name) else inner.attr
        for inner in ast.walk(node)
        if isinstance(inner, (ast.Name, ast.Attribute))
    }


def test_every_membership_status_write_is_classified_by_the_status_it_writes() -> None:
    sites = {site for site, _ in _calls_to("_update_membership")}
    assert sites == set(_UPDATE_SITES), (
        "Each site that writes a membership status is classified in _UPDATE_SITES. "
        f"Unclassified: {sorted(sites - set(_UPDATE_SITES))}. "
        f"Classified but gone: {sorted(set(_UPDATE_SITES) - sites)}."
    )


def test_only_the_suspending_helper_writes_a_suspended_status() -> None:
    """A plain update may not write ``suspended``, because it names no reason."""
    offenders = []
    for site, node in _calls_to("_update_membership"):
        if site.endswith(":_suspend_membership"):
            continue
        written = {
            value.value
            for argument in node.args
            if isinstance(argument, ast.Dict)
            for value in argument.values
            if isinstance(value, ast.Constant)
        }
        if _SUSPENDED in written:
            offenders.append(site)
    assert offenders == [], (
        f"These sites write a suspended status without naming a reason: {offenders}. "
        "Call _suspend_membership instead, which requires one."
    )


def test_every_suspension_names_a_reason_from_the_vocabulary() -> None:
    sites = {site for site, _ in _calls_to("_suspend_membership")}
    assert sites == set(_SUSPEND_SITES), (
        "Each site that suspends a membership is classified in _SUSPEND_SITES. "
        f"Unclassified: {sorted(sites - set(_SUSPEND_SITES))}. "
        f"Classified but gone: {sorted(set(_SUSPEND_SITES) - sites)}."
    )
    for site, node in _calls_to("_suspend_membership"):
        if site.endswith(":_suspend_membership"):
            continue
        assert _SUSPEND_SITES[site] in _names_in(node), (
            f"{site} is classified as naming {_SUSPEND_SITES[site]}, which it does not name."
        )


def test_every_membership_creation_is_classified_by_the_grant_it_names() -> None:
    sites = {site for site, _ in _membership_creation_calls()}
    assert sites == set(_GRANT_SITES), (
        "Each site that creates a membership is classified in _GRANT_SITES. "
        f"Unclassified: {sorted(sites - set(_GRANT_SITES))}. "
        f"Classified but gone: {sorted(set(_GRANT_SITES) - sites)}."
    )
    for site, node in _membership_creation_calls():
        expected = _GRANT_SITES[site]
        if not expected.startswith("MEMBERSHIP_"):
            continue
        assert expected in _names_in(node), f"{site} is classified as granting {expected}, which it does not name."


def test_every_classified_value_belongs_to_its_vocabulary() -> None:
    """A classification cannot name a value the column would refuse."""
    import gateway.models.tenancy as tenancy

    for site, name in _SUSPEND_SITES.items():
        if name.startswith("MEMBERSHIP_"):
            assert getattr(tenancy, name) in get_args(MembershipEndedReason), site
    for site, name in _GRANT_SITES.items():
        if name.startswith("MEMBERSHIP_"):
            assert getattr(tenancy, name) in get_args(MembershipGrant), site


def test_the_repository_update_is_reached_only_through_the_service_helper() -> None:
    """The helper's claim to be the one writer of a status rests on this.

    A call straight to the repository would write ``suspended`` without naming a
    reason, and the classifications above never look at it.
    """
    callers = {site for site, _ in _calls_to("update_membership")}
    assert callers == {"services/tenancy/organization_service.py:_update_membership"}, (
        "Only _update_membership may call the repository's update_membership. "
        f"Other callers: {sorted(callers - {'services/tenancy/organization_service.py:_update_membership'})}."
    )


def test_every_membership_validation_site_is_classified_by_what_releases_the_lock() -> None:
    sites = {site for site, _ in _calls_to("_validate_membership_update")}
    assert sites == set(_VALIDATION_SITES), (
        "Each site that validates a membership update is classified in _VALIDATION_SITES. "
        f"Unclassified: {sorted(sites - set(_VALIDATION_SITES))}. "
        f"Classified but gone: {sorted(set(_VALIDATION_SITES) - sites)}."
    )


def test_every_membership_validation_site_reaches_what_releases_the_lock() -> None:
    """A site classified as releasing the lock itself has to contain the call that does it."""
    offenders = []
    for site, release in _VALIDATION_SITES.items():
        if release == _CALLER_COMMITS:
            continue
        module, _, function = site.partition(":")
        tree = ast.parse((_GATEWAY / module).read_text())
        body = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function
        )
        reached = {
            inner.func.attr
            for inner in ast.walk(body)
            if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute)
        }
        if release not in reached:
            offenders.append(f"{site} (classified {release!r})")
    assert offenders == [], (
        f"A site that takes the organization lock must reach what ends its transaction. Reaching nothing: {offenders}."
    )


def test_the_two_member_views_partition_the_status_vocabulary() -> None:
    """Every status falls in exactly one view, so no membership is listed by neither.

    The member list is read as two views, one of the memberships in force and one of those
    that are not. A status in both views would list a membership twice and count it twice.
    A status in neither would hide it from both.
    """
    listable = set(LISTABLE_STATUSES)
    ended = set(ENDED_STATUSES)
    assert listable & ended == set(), f"A status in both views: {sorted(listable & ended)}."
    assert listable | ended == ORGANIZATION_MEMBER_STATUSES, (
        "The two views cover every status a membership can hold. "
        f"In no view: {sorted(ORGANIZATION_MEMBER_STATUSES - listable - ended)}. "
        f"In a view but not a status: {sorted(listable | ended - ORGANIZATION_MEMBER_STATUSES)}."
    )
