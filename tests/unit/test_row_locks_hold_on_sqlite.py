"""Gate on the SQLite half of every row lock under ``src/gateway``.

SQLite has no row locks, and its driver opens no transaction for a bare ``SELECT``, so
``FOR UPDATE`` and ``FOR NO KEY UPDATE`` compile to nothing there. The engine's one write lock
serializes the write halves of two transactions and arrives after each caller has already
decided from a stale read. A lock whose write comes after its own locking read therefore
leaves the decision between them unguarded on the engine a deployment gets by default,
whatever its docstring says.

Nothing else reaches this. The locks were swept once by reading the docstrings that mention
SQLite, and that method has a ceiling: most of the locks that hold nothing name neither
engine, so no amount of reading finds them. Three shipped as no-ops while their docstrings
said the single writer made them unnecessary.

``HOLDS_NOTHING_ON_SQLITE`` classifies every one that remains. It only shrinks. An unlisted
lock that holds nothing fails, so another cannot arrive unnoticed, and a listed lock that
starts holding fails until its entry goes, so what is left is recorded rather than assumed.
Growing the list is one visible line in a diff, which is where a reviewer decides whether
another one is acceptable.

The rule is whether a body takes SQLite's write lock before its first read and holds it
throughout. The burden of proof is on the lock, and it falls the same way on every question the
rule asks. A read counts unless it is proved skipped. A write counts only where it is proved to
run. Anything the scan cannot read, such as a statement in raw SQL, counts as a read.

One principle, applied the same way each time, is what the earlier readings of this rule each
missed in a different place. A write somewhere in the body proves nothing, because
``BatchRepository.take_hold`` selects a hold for update, returns early when it is already
cleared, and only then clears it, so on SQLite both callers read the same live hold and both
clear it. A statement is not a write where it is built, because ``delete(Model)`` is an
expression until a session executes it and ``add`` stages an object until a session flushes it.
A dialect test says which branch each engine takes, so the branch SQLite never runs is left out
whole; every other condition is opaque, and under one a read still counts while a write proves
nothing. An expression decides the same way: a boolean operator past its first value, either
branch of a conditional expression, a comprehension and a lambda each choose whether their part
runs, so a write under one proves nothing either. A call's own arguments run before the call
does, so a write whose arguments reach the database is read as the read inside them. An
expression builds what the base of its call chain builds, not what it mentions, so a locking
select whose subquery a DML constructor built is still a read. A name carries a statement only
where this body binds it once by any form that binds a name, because a second binding decides
what the name holds on the path that ran. A transaction boundary refuses
the body, because what a hold still covers after one is not a question this can answer.
``test_the_rule_is_not_fooled`` holds a case against each weaker reading, because every one of
them credits a lock that holds nothing.

Over-reporting a hole costs one manifest line that review can settle, and under-reporting one
is the defect this gate exists to catch.

The scope is every function, not the methods of a class. Three row locks are module-level
helpers, and one of those says in its own docstring that it is "what serializes a user's
deletion against anything granting that user access".

NOTE: A listed entry says the lock holds nothing on SQLite. It does not say the race it leaves
is reachable. That needs a measurement per site, on an engine configured as the deployment's
own is.

NOTE: An entry can be a false hole, because the burden of proof is on the lock and this reads
one function at a time. A body whose write goes through a helper of its own is listed although
it holds. Read the body before an entry is believed, and remove one that is wrong rather than
recording it.

NOTE: A missing entry is the costlier mistake, because it says a lock holds when it does not,
so every statement a write can hide inside must be read as one. That list belongs to Python
rather than to this file, and a test takes it from the AST so a release that adds a statement
fails here instead.
"""

from __future__ import annotations

import ast
import textwrap
from collections import Counter
from pathlib import Path

GATEWAY = Path(__file__).resolve().parents[2] / "src" / "gateway"

# SQLAlchemy's DML constructors, as the bare names a statement is built from.
DML_CONSTRUCTORS = frozenset({"delete", "insert", "update"})

# The dialect-specific insert constructors, which an upsert picks between and binds to a name.
# They count as a bare reference as well as a call, so the answer does not turn on what that
# name is.
DML_CONSTRUCTOR_ALIASES = frozenset({"postgresql_insert", "sqlite_insert"})

# The session calls that read. ``execute`` is both, and its argument says which.
SESSION_READS = frozenset({"get", "refresh", "scalar", "scalars", "stream", "stream_scalars"})

# The session calls that move the transaction boundary. Each one changes what a hold still
# covers, so any of them refuses the body rather than being read for what it does.
SESSION_BOUNDARIES = frozenset({"begin", "begin_nested", "close", "commit", "rollback"})

# Each entry says why the lock holds nothing on SQLite and what therefore decides from a read
# no hold covers. A bare list cannot be ranked, so it cannot say which entry matters most.
HOLDS_NOTHING_ON_SQLITE = {
    "core/change_audit.py::_bulk": (
        "Locks on PostgreSQL alone inside a synchronous SQLAlchemy hook before the bulk write runs, so on SQLite "
        "the pre-read is not covered by a write lock."
    ),
    "core/change_audit.py::_snapshot_before_flush": (
        "Locks on PostgreSQL alone inside a synchronous SQLAlchemy before_flush hook, so on SQLite the pre-read is "
        "not covered by a write lock."
    ),
    "repositories/api_keys/api_key_repository.py::ApiKeyRepository.reload_locked": (
        "Re-reads the key and hands the hold to a caller that writes it. Asks for the lock by keyword on "
        "refresh, so a scan for the method call alone misses it."
    ),
    "repositories/pricing/organization_model_pricing_repository.py"
    "::OrganizationModelPricingRepository.applicable_rows": (
        "Locks only when asked. The caller that asks already holds SQLite's write lock through "
        "OrgProviderKeyRepository.lock, which this body cannot show."
    ),
    "repositories/budgets/reservation_repository.py::ReservationRepository.lock_active": (
        "Reads the reservation and reports whether it is active, leaving the settlement to its caller, so two "
        "callers can both read one active."
    ),
    "repositories/budgets/scoped_budget_repository.py::ScopedBudgetRepository.lock": (
        "Reads the ceilings in id order for a caller that spends against them. On the budget enforcement "
        "path, and its docstring names neither engine."
    ),
    "repositories/identity/personal_access_token_repository.py"
    "::PersonalAccessTokenRepository.find_by_refresh_hash_locked": (
        "Locks on PostgreSQL alone, which its own name and docstring already say, so one renewal winning is "
        "not decided here on SQLite."
    ),
    "repositories/inference/batch_repository.py::BatchRepository.take_hold": (
        "Reads the hold for update, returns early where it is already cleared, and only then clears it, so "
        "two callers can read the same live hold and both clear it."
    ),
    "repositories/inference/video_job_repository.py::VideoJobRepository.take_hold": (
        "Reads the hold for update, returns early where it is already cleared, and only then clears it, so "
        "two callers can read the same live hold and both clear it."
    ),
    "repositories/organizations/bootstrap_marker_repository.py::BootstrapMarkerRepository.move": (
        "Reads the marker for update, returns early where it names anybody else, and only then points it at "
        "the new owner, so two handovers from the same identity can read the same owner and both land."
    ),
    "repositories/organizations/organization_invitation_repository.py"
    "::OrganizationInvitationRepository.delete_expired_before": (
        "Reads the candidates for update and then deletes them. Its delete restates the expiry predicate "
        "rather than trusting the ids, which is what keeps it correct without the hold."
    ),
    "repositories/organizations/organization_invitation_repository.py"
    "::OrganizationInvitationRepository.lock_live_addressed_to": (
        "Reads whether an invitation to the address can still be accepted and hands the hold to a caller "
        "that claims an account on the answer, so on SQLite a cancellation can commit between the two."
    ),
    "repositories/organizations/organization_invitation_repository.py"
    "::OrganizationInvitationRepository.get_by_token_hash": (
        "Reads the invitation as committed and hands the hold to a caller that accepts or deletes it."
    ),
    "repositories/providers/hosted_provider_repository.py::HostedProviderModelRepository.list_all_for_provider": (
        "Reads a provider's offered rows for the repricing pass, which writes them afterwards."
    ),
    "repositories/routing/subagent_decision_repository.py::SubagentDecisionRepository.get_for_caller": (
        "Reads one decision for its caller, which is the module that writes it."
    ),
    "repositories/tenancy/organization_guardrail_definition_repository.py"
    "::OrganizationGuardrailDefinitionRepository.get_in_organization": (
        "Reads one definition for a caller that updates or deletes it."
    ),
    "repositories/tenancy/organization_member_repository.py::OrganizationMemberRepository.active_role": (
        "Reads a membership's role for a caller that authorizes from it, so a role change committing after "
        "the read is not seen."
    ),
    "repositories/tenancy/organization_member_repository.py::OrganizationMemberRepository.active_with_roles": (
        "Reads which users hold one of these roles, for a caller that authorizes from the answer."
    ),
    "repositories/tenancy/organization_member_repository.py::OrganizationMemberRepository.get_first_active_for_user": (
        "Reads the oldest active membership for a caller that moves the identity into it."
    ),
    "repositories/tenancy/organization_member_repository.py::OrganizationMemberRepository.lock_for_users": (
        "Reads these memberships whatever their status, for a caller that changes them."
    ),
    "repositories/tenancy/organization_repository.py::OrganizationRepository.lock": (
        "Reads the organization row to serialize its invariant checks, and the checks and their write are the caller's."
    ),
    "repositories/tenancy/user_repository.py::UserRepository.get_locked": (
        "Reads the identity fresh and hands the hold to a caller that decides from is_active. A deactivation "
        "committing after the read is not seen, which is what _hold_issuance's own NOTE records. Fifteen call "
        "sites, so closing it is the ownership question rather than this sweep."
    ),
    "repositories/tenancy/workspace_repository.py::WorkspaceMemberRepository.get_active_pairs": (
        "Reads which pairs an active membership joins, for a caller that authorizes from the answer."
    ),
    "repositories/tenancy/workspace_repository.py::WorkspaceRepository.lock": (
        "Reads the workspace row to serialize what is read and written against it, both of which are the caller's."
    ),
    "repositories/tenancy/workspace_repository.py::WorkspaceRepository.lock_in_organization": (
        "Reads every workspace of an organization in id order, for a caller that writes them."
    ),
    "repositories/tenancy/workspace_repository.py::WorkspaceRepository.lock_in_organizations_for_no_key_update": (
        "Reads every workspace of these organizations in id order, for a caller that writes them."
    ),
    "repositories/tools/mcp_server_request_repository.py::McpServerRequestRepository.find": (
        "Reads one request of a workspace for a caller that approves or refuses it."
    ),
    "repositories/tools/mcp_server_request_repository.py::McpServerRequestRepository.pending_at_url": (
        "Reads these workspaces' pending requests for a caller that resolves them."
    ),
    "repositories/tools/mcp_server_request_repository.py::McpServerRequestRepository.pending_for_server": (
        "Reads a workspace's pending requests for a caller that resolves them."
    ),
    "repositories/tools/mcp_user_connection_repository.py::McpUserConnectionRepository.every_for_server": (
        "Reads every connection to a server for a caller that rewrites or deletes them."
    ),
    "repositories/tools/mcp_user_connection_repository.py::McpUserConnectionRepository.find": (
        "Reads one user's connection for a caller that writes it."
    ),
    "repositories/tools/mcp_user_connection_repository.py::McpUserConnectionRepository.find_shared": (
        "Reads a shared server's account for a caller that writes it."
    ),
    "repositories/tools/search_tool_repository.py::SearchToolRepository.get_for_update": (
        "Reads the named row for a caller that writes it."
    ),
    "repositories/tools/workspace_mcp_server_repository.py::WorkspaceMcpServerRepository.copies_in_organization": (
        "Reads the organization's copies through a helper of its own and writes nothing, so the hold is the "
        "caller's to use."
    ),
    "repositories/tools/workspace_mcp_server_repository.py::WorkspaceMcpServerRepository.find": (
        "Reads one stored server for a caller that writes it."
    ),
    "repositories/traces/barrier_repository.py::UserBarrierRepository.forget_erased_before": (
        "Reads the candidates for update and then deletes them. Its delete restates the erasure predicate "
        "rather than trusting the ids, which is what keeps it correct without the hold."
    ),
    "repositories/users_repository.py::UserAccessRepository.ensure_app_key_owner": (
        "Reads the owner, or stages one, and holds it through an issuance its caller performs. Staging an "
        "object issues no statement until a flush."
    ),
    "repositories/users_repository.py::UserAccessRepository.lock_with_end_users": (
        "Reads an owner and its end users for a caller that writes them."
    ),
    "repositories/users_repository.py::get_active_user": (
        "Reads a non-deleted user for a caller that writes it. A module-level function rather than a method, "
        "which a scan over class bodies alone misses."
    ),
    "repositories/users_repository.py::lock_live_users": (
        "Reads which request-plane rows are live, and its own docstring calls this what serializes a user's "
        "deletion against anything granting that user access. That serialization does not happen on SQLite."
    ),
    "services/pricing_refresh_service.py::_lock_pending": (
        "Reads the pending row and says so in its own docstring, locked where the database supports it."
    ),
    "services/tenancy/organization_guardrail_service.py::OrganizationGuardrailService.update_guardrail": (
        "Reads the guardrail and applies the request's fields, so two requests can both read the same row and "
        "each write their own fields over it."
    ),
    "services/tenancy/workspace_activation_service.py::WorkspaceActivationService._key_for": (
        "Reads the key the row names, by keyword on refresh, to decide between rotating it and minting one. "
        "Each caller holds a row of its own across that decision, the workspace's activation state or the "
        "member's, so this read is not what serializes it."
    ),
    "services/tenancy/workspace_mcp_server_service.py::WorkspaceMcpServerService.add_grants": (
        "Commits before its last database call, so no hold covers what follows that commit."
    ),
    "services/tenancy/workspace_mcp_server_service.py::WorkspaceMcpServerService.delete_server": (
        "Commits before its last database call, so no hold covers what follows that commit."
    ),
    "services/tenancy/workspace_mcp_server_service.py::WorkspaceMcpServerService.promote": (
        "Commits before its last database call, so no hold covers the read that follows that commit."
    ),
    "services/tenancy/workspace_mcp_server_service.py::WorkspaceMcpServerService.update_server": (
        "Commits before its last database call, so no hold covers the read that follows that commit."
    ),
}


def _dialect_branches(node: ast.If) -> tuple[list[ast.stmt], list[ast.stmt]] | None:
    """The statements SQLite runs and the ones it does not, where one dialect test is the whole condition.

    None for any other condition, because then which branch SQLite takes is decided elsewhere.
    Read as the comparison it is rather than as text, and read whole: a condition that merely
    mentions the engine does not say which branch an engine takes.
    """
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return None
    asked, answer, operator = test.left, test.comparators[0], test.ops[0]
    if not isinstance(asked, ast.Call) or not isinstance(asked.func, ast.Name) or asked.func.id != "dialect_name":
        return None
    if not isinstance(answer, ast.Constant) or answer.value not in {"postgresql", "sqlite"}:
        return None
    if not isinstance(operator, ast.Eq | ast.NotEq):
        return None
    asks_for_sqlite = (answer.value == "sqlite") == isinstance(operator, ast.Eq)
    return (node.body, node.orelse) if asks_for_sqlite else (node.orelse, node.body)


def _reached_on_sqlite(
    fn: ast.FunctionDef | ast.AsyncFunctionDef, carriers: set[str]
) -> list[tuple[int, int, str, bool]]:
    """Every database call SQLite can reach, in source order, each with whether it is certain to run.

    A dialect test says which branch each engine takes, so the branch SQLite never runs is left
    out whole. A ``with`` block runs where it stands, so its body is as certain as the block is.
    Every other statement that holds statements of its own is read whole and counted as reached
    without being certain, which is the safe reading both ways: a read under it still refuses the
    body, and a write under it still proves nothing, because neither a loop, a handler, a match
    case nor a nested definition is certain to run where it stands. Naming each of those instead
    would mean naming every expression it evaluates as well, and one left out is a read lost.

    A write nobody awaits is read as a read, because it builds a coroutine and runs nothing, so
    it cannot be the write that takes the lock.
    """
    found: list[tuple[int, int, str, bool]] = []
    awaited = {id(node.value) for node in ast.walk(fn) if isinstance(node, ast.Await)}

    def expression(node: ast.AST, certain: bool) -> None:
        chosen = _chosen_calls(node)
        for inner in ast.walk(node):
            if not isinstance(inner, ast.Call):
                continue
            kind = _reaches_the_database(inner, carriers)
            if kind is None:
                # An awaited helper may read, and the scan cannot look inside it.
                if id(inner) not in awaited:
                    continue
                kind = "read"
            elif kind == "write" and id(inner) not in awaited:
                kind = "read"
            found.append((inner.lineno, inner.col_offset, kind, certain and id(inner) not in chosen))

    def statements(body: list[ast.stmt], certain: bool) -> None:
        for statement in body:
            if isinstance(statement, ast.If):
                expression(statement.test, certain)
                branches = _dialect_branches(statement)
                if branches is None:
                    statements(statement.body, False)
                    statements(statement.orelse, False)
                else:
                    statements(branches[0], certain)
            elif isinstance(statement, ast.With | ast.AsyncWith):
                for item in statement.items:
                    expression(item.context_expr, certain)
                statements(statement.body, certain)
            elif _carries_statements(type(statement)):
                expression(statement, False)
            else:
                expression(statement, certain)

    statements(fn.body, True)
    return sorted(found)


def _carries_statements(statement: type[ast.stmt]) -> bool:
    """Whether this kind of statement holds statements of its own, which it may or may not reach."""
    return issubclass(statement, ast.Match) or "body" in statement._fields


def _is_a_locking_read(node: ast.Call) -> bool:
    """Whether this call asks for a row lock, by either spelling SQLAlchemy offers for it."""
    if isinstance(node.func, ast.Attribute) and node.func.attr == "with_for_update":
        return True
    return any(keyword.arg == "with_for_update" for keyword in node.keywords)


def _dml_carriers(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Each local name proved to carry a DML statement, which an execute below reads as a write.

    A statement is often built into a name and executed on a later line, so the name has to be
    followed to read that execute as a write. Only a name this body binds exactly once is
    proved. One bound twice carries whatever the path that ran bound to it, which this cannot
    tell, so it is left out and its execute reads as a read. That one rule covers a name bound
    once per branch of a dialect check and a name rebound after it is executed, because binding
    a name on only one branch, or below the line that reads it, raises rather than runs.

    A binding is counted by every form that binds a name, not by the plain assignments a
    statement is built in. A parameter, an unpacking target, a loop variable, a ``with`` clause,
    a caught exception and a walrus each bind a name as surely as an assignment does, so a
    carrier this counted once would otherwise be whatever the last of them left there. A
    parameter matters most, because the caller chooses what it holds.

    A binding is often a link in a chain, because an upsert binds the dialect's constructor to
    one name and the statement it builds to another, so this reads to a fixed point rather than
    once.
    """
    assignments: list[tuple[list[str], ast.expr]] = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        assignments.append(([t.id for t in targets if isinstance(t, ast.Name)], value))

    bound = Counter(node.id for node in ast.walk(fn) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
    bound.update(handler.name for handler in ast.walk(fn) if isinstance(handler, ast.ExceptHandler) and handler.name)
    bound.update(
        argument.arg
        for arguments in [fn.args]
        for argument in [
            *arguments.posonlyargs,
            *arguments.args,
            *arguments.kwonlyargs,
            *([arguments.vararg] if arguments.vararg else []),
            *([arguments.kwarg] if arguments.kwarg else []),
        ]
    )
    bound_once = {name for name, count in bound.items() if count == 1}
    carriers: set[str] = set()
    while True:
        found = {
            name
            for names, value in assignments
            for name in names
            if name in bound_once and _builds_dml(value, carriers)
        }
        if found <= carriers:
            return carriers
        carriers |= found


def _builds_dml(argument: ast.expr, carriers: set[str]) -> bool:
    """Whether this expression builds a DML statement on every path through it.

    Every path, because a path that builds a read is a read on whichever engine takes it. An
    upsert that picks between the dialects' own insert constructors builds one either way, and a
    conditional that builds a statement on one branch and a locking read on the other does not.
    """
    if isinstance(argument, ast.IfExp):
        return _builds_dml(argument.body, carriers) and _builds_dml(argument.orelse, carriers)
    if isinstance(argument, ast.BoolOp):
        return all(_builds_dml(value, carriers) for value in argument.values)
    built = _base_constructor(argument)
    return built is not None and (built in DML_CONSTRUCTORS or built in DML_CONSTRUCTOR_ALIASES or built in carriers)


def _base_constructor(argument: ast.expr) -> str | None:
    """The name at the base of this expression's call chain, which says what it builds.

    A statement is built by one constructor and refined by the calls chained onto it, so the base
    of that chain is what the expression is. A constructor named anywhere else is building
    something this expression only refers to, such as a subquery, and reading the whole
    expression instead would make a locking select that mentions one into a write.

    None where the base is not a plain name, because then what is built is decided somewhere this
    cannot read.
    """
    node: ast.expr = argument
    while True:
        if isinstance(node, ast.Await):
            node = node.value
        elif isinstance(node, ast.Call):
            node = node.func
        elif isinstance(node, ast.Attribute):
            node = node.value
        elif isinstance(node, ast.Name):
            return node.id
        else:
            return None


def _reaches_the_database(node: ast.Call, carriers: set[str]) -> str | None:
    """Whether this call reaches the database, and as a write, a read or a transaction boundary.

    Only an executed DML statement is a write. ``delete(Model)`` is an expression until a
    session executes it, ``add`` stages an object until a session flushes it, and a ``flush``
    sends whatever is pending, which may be nothing. A boundary call is neither, and is reported
    as itself, because what a hold covers after one is not a question this can answer.

    A write whose own arguments reach the database is reported as a read, because an argument is
    evaluated before the call it belongs to, so the read inside it is the first of the two to
    run.
    """
    if not isinstance(node.func, ast.Attribute):
        return None
    if node.func.attr in SESSION_BOUNDARIES:
        return "boundary"
    if node.func.attr == "execute":
        if not node.args or not _builds_dml(node.args[0], carriers):
            return "read"
        return "read" if _arguments_reach_the_database(node, carriers) else "write"
    return "read" if node.func.attr in SESSION_READS else None


def _arguments_reach_the_database(node: ast.Call, carriers: set[str]) -> bool:
    """Whether this call's own arguments reach the database, which they do before the call does."""
    return any(
        isinstance(inner, ast.Await) or (isinstance(inner, ast.Call) and _reaches_the_database(inner, carriers))
        for argument in [*node.args, *(keyword.value for keyword in node.keywords)]
        for inner in ast.walk(argument)
    )


def _chosen_calls(node: ast.AST) -> set[int]:
    """The calls an expression decides whether to run, by ``id``.

    An argument is not one of them, because an argument runs whenever the call it belongs to
    does. What decides is a boolean operator past its first value, either branch of a
    conditional expression, a comprehension past its first iterable, and a lambda body. These
    are to an expression what an unreadable condition is to a statement, so a call under one is
    reached without being certain to run.
    """
    chosen: set[int] = set()
    for inner in ast.walk(node):
        parts: list[ast.AST] = []
        if isinstance(inner, ast.BoolOp):
            parts = list(inner.values[1:])
        elif isinstance(inner, ast.IfExp):
            parts = [inner.body, inner.orelse]
        elif isinstance(inner, ast.Lambda):
            parts = [inner.body]
        elif isinstance(inner, ast.DictComp | ast.GeneratorExp | ast.ListComp | ast.SetComp):
            element = [inner.key, inner.value] if isinstance(inner, ast.DictComp) else [inner.elt]
            parts = [
                *element,
                *(generator.iter for generator in inner.generators[1:]),
                *(test for generator in inner.generators for test in generator.ifs),
            ]
        for part in parts:
            chosen.update(id(call) for call in ast.walk(part) if isinstance(call, ast.Call))
    return chosen


def _holds_on_sqlite(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Whether this body takes SQLite's write lock before its first read and holds it throughout.

    The burden of proof is on the lock, and it falls the same way on what runs as on what a
    statement is: a read counts unless it is proved skipped, and a write counts only where it is
    proved to run. So a write under a condition this cannot read proves nothing, while a read
    under one still counts, and anything this cannot read at all, such as a statement in raw
    SQL, counts as a read.

    A transaction boundary anywhere SQLite reaches refuses the body, because it moves what a
    hold covers, and this cannot know whether a caller was still to use what it covered.

    Over-reporting a hole costs one manifest line, and under-reporting one is the defect this
    gate exists to catch.
    """
    reached = _reached_on_sqlite(fn, _dml_carriers(fn))
    if any(kind == "boundary" for _line, _column, kind, _certain in reached):
        return False
    counted = [kind for _line, _column, kind, certain in reached if kind == "read" or certain]
    return bool(counted) and counted[0] == "write"


def _row_locks() -> dict[str, bool]:
    """Every row lock under the gateway, against whether it holds anything on SQLite."""
    found: dict[str, bool] = {}
    for path in sorted(GATEWAY.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        holders = {
            id(fn): holder.name for holder in ast.walk(tree) if isinstance(holder, ast.ClassDef) for fn in holder.body
        }
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            if not any(isinstance(node, ast.Call) and _is_a_locking_read(node) for node in ast.walk(fn)):
                continue
            holder = holders.get(id(fn))
            name = f"{holder}.{fn.name}" if holder else fn.name
            found[f"{path.relative_to(GATEWAY)}::{name}"] = _holds_on_sqlite(fn)
    return found


# One body per weaker reading of the rule, against the shape that reading would credit. Each
# takes a row lock and holds nothing on SQLite, so a rule that credits any of them understates
# the count by however many real locks share that shape.
FOOLS_A_WEAKER_RULE = {
    "a statement built before the read and executed after it": """
        async def lock(self, key):
            statement = delete(Model).where(false())
            row = (await self.db.execute(select(Model).with_for_update())).scalar_one()
            await self.db.execute(statement)
            return row
    """,
    "an object staged before the read and never flushed": """
        async def lock(self, key):
            self.db.add(Model(id=key))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a read a helper makes before the write": """
        async def lock(self, key):
            row = await self._load(key)
            await self.db.execute(delete(Model).where(false()))
            await self.db.execute(select(Model).with_for_update())
            return row
    """,
    "a helper read inside the write's own arguments": """
        async def lock(self, key):
            await self.db.execute(delete(Model).where(Model.id == await self._load(key)))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a write that only the PostgreSQL branch issues": """
        async def lock(self, key):
            if dialect_name(self.db) == "postgresql":
                await self.db.execute(update(Model).values(id=Model.id))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a plain read the caller decides from, with the write last": """
        async def take_hold(self, key):
            if dialect_name(self.db) == "postgresql":
                await self.db.execute(select(Model).with_for_update())
            row = (await self.db.execute(select(Model))).scalar_one()
            if row.held is None:
                return None
            await self.db.execute(update(Model).values(held=None))
            return row
    """,
    "a name executed as a read and bound to a statement afterwards": """
        async def lock(self, key):
            statement = select(Model).with_for_update()
            row = (await self.db.execute(statement)).scalar_one()
            statement = update(Model).values(held=None)
            await self.db.execute(statement)
            return row
    """,
    "a name bound to a statement on one branch and to a read on the other": """
        async def lock(self, key):
            if dialect_name(self.db) == "postgresql":
                statement = delete(Model).where(false())
            else:
                statement = select(Model).with_for_update()
            return (await self.db.execute(statement)).scalar_one()
    """,
    "a dialect check written the other way round, with the write in the else": """
        async def lock(self, key):
            if dialect_name(self.db) != "postgresql":
                pass
            else:
                await self.db.execute(update(Model).values(id=Model.id))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a flush with nothing staged for it to send": """
        async def lock(self, key):
            await self.db.flush()
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a commit, which ends the transaction and gives the lock back": """
        async def lock(self, key):
            await self.db.commit()
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a dialect test compounded with another condition, which SQLite can still satisfy": """
        async def lock(self, key, force):
            if dialect_name(self.db) == "postgresql" or force:
                row = (await self.db.execute(select(Model).with_for_update())).scalar_one()
                if row.held is None:
                    return None
            await self.db.execute(delete(Model).where(false()))
            return row
    """,
    "one name bound to a statement on the PostgreSQL branch and to a locking read on the other": """
        async def lock(self, key):
            statement = (
                delete(Model).where(false())
                if dialect_name(self.db) == "postgresql"
                else select(Model).with_for_update()
            )
            await self.db.execute(statement)
            return (await self.db.execute(select(Model))).scalar_one()
    """,
    "a write under a condition this cannot read, which can therefore skip it": """
        async def lock(self, key, force):
            if force:
                await self.db.execute(delete(Model).where(false()))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a write in a loop body, which runs no times on an empty collection": """
        async def lock(self, keys):
            for key in keys:
                await self.db.execute(delete(Model).where(false()))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a hold taken, then handed back by a commit the body ends on": """
        async def lock(self, key):
            await self.db.execute(delete(Model).where(false()))
            row = (await self.db.execute(select(Model).with_for_update())).scalar_one()
            await self.db.commit()
            return row
    """,
    "a hold taken first, then given back by a commit, then decided from": """
        async def take_hold(self, key):
            await self.db.execute(delete(Model).where(false()))
            row = (await self.db.execute(select(Model).with_for_update())).scalar_one()
            await self.db.commit()
            again = (await self.db.execute(select(Model))).scalar_one()
            if again.held is None:
                return None
            await self.db.execute(update(Model).values(held=None))
            return again
    """,
    "a read inside the write's own arguments, which runs before the write does": """
        async def lock(self, key):
            await self.db.execute(
                delete(Model).where(Model.id == await self.db.scalar(select(Model.id)))
            )
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a name bound to DML, then rebound by an unpacking target": """
        async def lock(self, key):
            statement = delete(Model).where(false())
            statement, = (select(Model).with_for_update(),)
            return (await self.db.execute(statement)).scalar_one()
    """,
    "a hold taken, then handed back by a rollback before the read it covers": """
        async def lock(self, key):
            await self.db.execute(delete(Model).where(false()))
            await self.db.rollback()
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "the write as the second value of an 'and', which a false first value skips": """
        async def lock(self, key):
            force and await self.db.execute(delete(Model).where(false()))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "the write on one branch of a conditional expression, which the other skips": """
        async def lock(self, key):
            await (self.db.execute(delete(Model).where(false())) if force else self.db.rollback())
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "the dialect asked for by name, with the write on the branch SQLite does not take": """
        async def lock(self, key):
            if dialect_name(self.db) == "sqlite":
                row = (await self.db.execute(select(Model).with_for_update())).scalar_one()
            else:
                await self.db.execute(delete(Model).where(false()))
            return row
    """,
    "the dialect asked for by name and negated, so SQLite skips the write": """
        async def lock(self, key):
            if dialect_name(self.db) != "sqlite":
                await self.db.execute(delete(Model).where(false()))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a locking select whose subquery is built with a DML constructor": """
        async def lock(self, key):
            await self.db.execute(
                select(Model).where(Model.id.in_(delete(Other).returning(Other.id))).with_for_update()
            )
            return (await self.db.execute(select(Model))).scalar_one()
    """,
    "the same locking select, bound to a name before it is executed": """
        async def lock(self, key):
            statement = select(Model).where(Model.id.in_(delete(Other).returning(Other.id))).with_for_update()
            await self.db.execute(statement)
            return (await self.db.execute(select(Model))).scalar_one()
    """,
    "a locking select joined to a common table expression a DML constructor built": """
        async def lock(self, key):
            removed = delete(Other).where(false()).cte("removed")
            await self.db.execute(select(Model).join(removed).with_for_update())
            return (await self.db.execute(select(Model))).scalar_one()
    """,
    "a write nobody awaits, which builds a coroutine and runs nothing": """
        async def lock(self, key):
            self.db.execute(delete(Model).where(false()))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a write in one case of a match, which the subject can send elsewhere": """
        async def lock(self, key, mode):
            match mode:
                case "claim":
                    await self.db.execute(delete(Model).where(false()))
                case _:
                    pass
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a read in a match guard, which runs before the write in its case": """
        async def lock(self, key, mode):
            match mode:
                case _ if await self.db.scalar(select(Model.id)):
                    pass
            await self.db.execute(delete(Model).where(false()))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a read in the header of a class defined before the write": """
        async def lock(self, key):
            class Marker(object if await self.db.scalar(select(Model.id)) else object):
                pass
            await self.db.execute(delete(Model).where(false()))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a read in the decorator of a function defined before the write": """
        async def lock(self, key):
            @register(await self.db.scalar(select(Model.id)))
            def helper():
                pass
            await self.db.execute(delete(Model).where(false()))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a parameter executed before the read and bound to a statement after it": """
        async def lock(self, key, statement):
            await self.db.execute(statement)
            row = (await self.db.execute(select(Model).with_for_update())).scalar_one()
            statement = delete(Model).where(false())
            return row
    """,
}

# The shapes the sweep ships, so a rule strict enough to refuse everything above is not
# credited for refusing these too. The second is the one that needs a name followed.
HOLDS_ON_SQLITE = {
    "a write inside a with block, which runs where the block stands": """
        async def lock(self, key):
            if dialect_name(self.db) == "sqlite":
                async with timed("lock"):
                    await self.db.execute(delete(Model).where(false()))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "the write in the branch SQLite takes": """
        async def lock(self, key):
            if dialect_name(self.db) == "postgresql":
                await self.db.execute(select(Model).where(Model.id == key).with_for_update())
            else:
                await self.db.execute(delete(Model).where(false()))
    """,
    "an upsert built into a name once, executed before the locking read": """
        async def lock(self, keys):
            insert = postgresql_insert if dialect_name(self.db) == "postgresql" else sqlite_insert
            statement = insert(Model).values([{"k": k} for k in keys])
            await self.db.execute(statement.on_conflict_do_nothing(index_elements=[Model.k]))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "the same upsert, under a local named anything else": """
        async def lock(self, keys):
            upsert = postgresql_insert if dialect_name(self.db) == "postgresql" else sqlite_insert
            statement = upsert(Model).values([{"k": k} for k in keys])
            await self.db.execute(statement.on_conflict_do_nothing(index_elements=[Model.k]))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "the dialect asked for by name, with the write on the branch SQLite takes": """
        async def lock(self, key):
            if dialect_name(self.db) == "sqlite":
                touched = cast(
                    "CursorResult[Any]",
                    await self.db.execute(update(Model).where(Model.id == key).values(id=Model.id)),
                )
                return touched.rowcount == 1
            locked = await self.db.execute(select(Model.id).where(Model.id == key).with_for_update())
            return locked.scalar_one_or_none() is not None
    """,
    "a delete that carries its own locking read as a subquery": """
        async def delete_expired(self, now, *, limit):
            expired = select(Model.a, Model.b).where(Model.x <= now).limit(limit).with_for_update(skip_locked=True)
            result = cast(
                "CursorResult[Any]",
                await self.db.execute(delete(Model).where(tuple_(Model.a, Model.b).in_(expired))),
            )
            return result.rowcount
    """,
}


def _classify(body: str) -> bool:
    """Read one synthetic body the way the scan reads a real one."""
    defined = ast.parse(textwrap.dedent(body)).body[0]
    assert isinstance(defined, ast.FunctionDef | ast.AsyncFunctionDef)
    return _holds_on_sqlite(defined)


def test_the_rule_is_not_fooled() -> None:
    """Each of these holds nothing on SQLite, and each is what one weaker rule would credit."""
    credited = sorted(shape for shape, body in FOOLS_A_WEAKER_RULE.items() if _classify(body))
    assert credited == [], (
        "The rule credited a lock that holds nothing on SQLite. Every real lock of the same "
        f"shape is now missing from the manifest and nothing fails: {credited}"
    )


def test_the_rule_still_credits_the_shapes_that_hold() -> None:
    """A rule that refused everything would pass the test above while reporting every lock a hole."""
    refused = sorted(shape for shape, body in HOLDS_ON_SQLITE.items() if not _classify(body))
    assert refused == [], f"these shapes take SQLite's write lock first and must be credited: {refused}"


def test_the_scan_reads_both_answers_out_of_the_source() -> None:
    """A scan that found nothing would pass every other test here without reading anything."""
    locks = _row_locks()
    assert len(locks) >= 50, f"the scan found {len(locks)} row locks, so it is not reading the source"
    # A lock whose write is in the branch SQLite takes, so the lock holds there.
    assert locks["repositories/tenancy/user_repository.py::UserRepository.lock"] is True
    # A lock that writes only after deciding from its own locking read, so it holds nothing.
    assert locks["repositories/inference/batch_repository.py::BatchRepository.take_hold"] is False
    # A lock that is a module-level helper rather than a method, which a narrower scan misses.
    assert locks["repositories/users_repository.py::lock_live_users"] is False


def test_every_statement_that_holds_statements_is_known_to_hold_them() -> None:
    """A statement holding statements of its own must be recognized as one, or its write proves a hold.

    The walk reads such a statement whole and counts nothing under it as certain, so the one
    thing it has to get right is which statements those are. Python owns that list, so it is
    taken from the AST rather than written out, and a release that adds a statement fails here
    instead of crediting a lock that holds nothing.
    """
    holding_statements = {
        name
        for name in dir(ast)
        if isinstance(member := getattr(ast, name), type) and issubclass(member, ast.stmt) and "body" in member._fields
    }
    # A match holds its statements on its cases rather than on itself, so the AST does not list it.
    holding_statements.add("Match")
    unknown = sorted(name for name in holding_statements if not _carries_statements(getattr(ast, name)))
    assert not unknown, f"a write inside one of these would prove a hold: {unknown}"


def test_no_row_lock_that_holds_nothing_on_sqlite_is_unclassified() -> None:
    """A new lock that holds nothing arrives with its own race, so it is classified or it fails."""
    unlisted = sorted(name for name, holds in _row_locks().items() if not holds and name not in HOLDS_NOTHING_ON_SQLITE)
    assert unlisted == [], (
        "These row locks hold nothing on SQLite, because no write of theirs comes before their "
        "own locking read. Issue the write first, or give each an entry in HOLDS_NOTHING_ON_SQLITE "
        f"whose reason says what decides from a read no hold covers: {unlisted}"
    )


def test_no_entry_outlives_the_lock_it_names() -> None:
    """An entry whose lock now holds, or which names nothing, would otherwise excuse a future one."""
    locks = _row_locks()
    settled = sorted(name for name in HOLDS_NOTHING_ON_SQLITE if locks.get(name, True))
    assert settled == [], (
        "These entries name a row lock that now holds on SQLite, or that no longer exists. "
        "Remove each one, so the list records what is left rather than what was: "
        + "; ".join(f"{name} ({HOLDS_NOTHING_ON_SQLITE[name]})" for name in settled)
    )


def test_every_entry_says_why_it_waits() -> None:
    """An empty reason is a bare list again, and a bare list is what nobody can rank."""
    silent = sorted(name for name, reason in HOLDS_NOTHING_ON_SQLITE.items() if len(reason.split()) < 8)
    assert silent == [], f"These entries carry no reason a reader could act on: {silent}"
