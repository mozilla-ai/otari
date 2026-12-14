#!/usr/bin/env python3
"""Check gateway architectural boundaries.

Enforces:
1. Service layer boundaries: services must not import the API layer.
2. API route purity: routes must not use the sync ORM layer (sqlalchemy.orm).
3. Repository boundaries: repositories must not import services or the API layer.
4. Naming conventions: repository modules end in _repository.py.
5. OSS/enterprise boundary: OSS code must not import the enterprise overlay.
6. Port boundaries: a port may describe the domain but not import a caller or an adapter.
7. Composition root: only gateway/container.py may name a concrete adapter.
8. Entrypoint purity: gateway/main.py may not import a route module.
9. Registry: only the app wiring reads gateway/features.py, so a service or a
   route may not import it; and nothing under gateway/ imports
   importlib.metadata, importlib_metadata or pkg_resources, so nothing is
   discovered. The same ban holds under otari_agent/ and the two libraries.
10. Top-level packages: src/ holds only the packages on an explicit list, so a
    feature cannot sit beside gateway/, outside every rule above.
11. Service database access: nothing under services/ imports sqlalchemy or
    sqlmodel, so a service can neither build a query nor name the session type.
12. Route database access: nothing under api/routes/ imports sqlalchemy or
    sqlmodel, so a route reaches the database through a service. Rules 11 and
    12 each name the modules that still import one on a baseline, and each
    baseline only shrinks.
13. Domain packages: services/ and repositories/ gain no top-level module, so
    new code goes in its domain's package, and every directory of modules in
    either layer has an __init__.py. The flat modules that exist are named on
    a baseline, and the baseline only shrinks.
14. Transaction control: only the Unit of Work calls commit or rollback, so a
    transaction ends where its block does. Modules that still call either are
    named on a baseline, and the baseline only shrinks.
15. Session accessor: only a repository imports session_for, so every query
    stays in the repository layer.
16. Schema boundaries: a schema does not import the API, service, repository or
    exception layer, or the composition root, so a request or response model
    carries no behavior from another layer.
17. Unit of Work construction: only the request's factory builds one, outside
    the module that defines it and holds the worker factories, so a scope has
    exactly one and an inner block still joins the outer one.
18. Light CLI: nothing under cli/src/otari_agent imports the gateway or the
    server stack it drags in (uvicorn, any-llm, SQLAlchemy, pydantic,
    FastAPI), so the `otari` command ships alone with a handful of pure-Python
    dependencies. The one exemption is otari_agent/cli.py, which names
    gateway.cli inside a find_spec guard to attach the server commands when
    the gateway is installed too. The member lives outside src/ on purpose:
    rule 10 keeps src/ to the gateway, and this one keeps the CLI out of it.
19. Domain names: a package in services/ or repositories/, a module in
    schemas/ and a module in exceptions/ take their domain from their name, so
    each name is a domain that DOMAINS.md gives a section. An exceptions
    module is named <domain>_exceptions.py. The names that do not match yet are
    on a baseline, and the baseline only shrinks.
    A package on it holds only the modules the baseline lists, so new code goes in its domain's package.
20. Repository imports: only a domain's own service package, its own
    repository package and the builders in gateway/api/deps/ import a
    domain's repository package, so a domain's queries stay behind its
    service. A domain is one that DOMAINS.md gives a section. Service code
    outside every domain package is not checked, because its path does not
    say which domain owns it.
21. Service package imports: code outside a domain's service package
    imports only its root, so the root's exports are the domain's whole
    public API.
22. Model access: each ORM model has one repository module that may construct or query it,
    so a table has one writer and its queries stay in one place.
    A model has none until a repository holds its queries.
    The other modules that use a model are named on its baseline, and the baseline only shrinks.
    A class in models/ is an ORM model when it passes table=True or assigns __tablename__ or __table__.
23. Listener defaults: no parameter or class field typed as a listener has a default,
    so a caller cannot skip a listener by leaving it out.
    A listener type is one whose name contains Listener.
    Containing it, rather than ending in it, also catches an alias such as MembershipListenerDep.
    A name in a Callable's parameter list or in Annotated's metadata is not the parameter's type, so it is skipped.
    A FastAPI dependency declares a listener as Annotated[Listener, Depends(...)], since a Depends(...) default counts.
    A field kept out of the constructor, such as field(init=False), is not a parameter, so the rule skips it.
    The parameters and fields that still have one are named on a baseline, and the baseline only shrinks.
24. Libraries: nothing under any-search/, any-fetch/ or any-vector/, tests
    and scripts included, imports the gateway, SQLAlchemy, SQLModel, FastAPI,
    uvicorn or another of the libraries, so each runs on its own with httpx
    and pydantic. A
    library keeps its tests and scripts inside its directory rather than
    under tests/ or src/, so each directory is a root of its own, mapped to
    its rule. Entry-point discovery is banned there as under gateway/.
25. Import cycles: no cycle runs between modules under gateway/, so a module
    always finishes loading before another needs a name from it. A package
    reaching its own member is the one edge a package body orders, so it is not
    read as a dependency. Importing a.b.c runs every package above it, which is,
    so a cycle through a package initializer is found. Only imports at module
    scope are read, since an import inside a function or under if TYPE_CHECKING
    does not run when the module loads.
26. Composition root behavior: no class under api/deps/ defines a method, so the
    composition root builds things and threads the request's session into them
    rather than growing an implementation of its own. A class that carries data
    and no methods is unaffected, so the parameter objects it legitimately holds
    stay. A class nested in a function counts, since nesting would otherwise be
    the way around the rule.
27. Non-domain service imports: each service package whose name is not a domain
    DOMAINS.md gives a section carries a ceiling on how many times code outside
    it reaches below its root, and the count must equal that ceiling. Rule 21
    covers the packages named for a domain, where reaching below the root is
    refused outright; this covers the ones that are not domains yet, where the
    debt is counted instead so it cannot grow. The count rising fails, and the
    count falling fails until the ceiling is lowered, so every removal is
    recorded and a package's dissolution is proved by its ceiling reaching zero.
28. Composition root size: the package root of api/deps/ carries a count of the
    definitions it holds, and that count may only fall. The root is where a
    builder lands when nothing says otherwise, so it refills as fast as it is
    emptied. The count rising fails, and the count falling fails until the
    baseline is lowered, so the room a split makes cannot be spent again. A
    definition under a module-level if or try counts, a type alias statement
    counts, and an unpacking assignment counts each name it binds; one nested in
    a function or a class body does not, because it binds no name the root
    exports. Raising the baseline itself is caught by check_no_baseline_regression.py
    rather than here: every baseline in this file is read from the tree being
    checked, so a change that adds a builder and raises the baseline to match
    passes this check and fails that one. This says nothing about which module a
    builder belongs in, which is a judgment no check can make; it says only that
    the root is full, so the next builder goes where a reader of that domain
    will look.

Usage:
    uv run python scripts/check_architecture.py

Exit codes:
    0 - No violations
    1 - Violations found
"""

import ast
import functools
import re
import sys
from collections.abc import Callable, Container, Iterable, Iterator
from pathlib import Path
from typing import NamedTuple, TypedDict

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
GATEWAY_ROOT = SRC_ROOT / "gateway"
TESTS_ROOT = REPO_ROOT / "tests"
# The otari-cli workspace member (cli/pyproject.toml); its files are checked
# relative to this root so the "otari_agent" rule key matches them.
CLI_ROOT = REPO_ROOT / "cli" / "src"
# The library workspace members, each checked whole against the rule it maps to.
LIBRARY_ROOTS: dict[str, Path] = {
    "any_search": REPO_ROOT / "any-search",
    "any_fetch": REPO_ROOT / "any-fetch",
    "any_vector": REPO_ROOT / "any-vector",
}


# session_for hands out the Unit of Work's session, so the repositories package is
# the one place that may import it. The rule sits on the gateway root so that
# every layer answers to it; see check_file for the exemption.
SESSION_ACCESSOR_IMPORT = "gateway.core.unit_of_work.session_for"
SESSION_ACCESSOR_PACKAGE = "gateway/repositories/"
SESSION_ACCESSOR_RULE = "Repositories only (a query, and the session it runs on, stays in the repository layer)"


class LayerRule(TypedDict):
    """Import rules for one gateway layer."""

    allowed: list[str]
    forbidden: list[str]
    description: str


# Rules are keyed by the layer's path below src/. Only "forbidden" is enforced;
# "allowed" documents the layer contract for reviewers. Cross-cutting top-level
# modules (gateway.log_config, gateway.metrics, ...) are always importable and
# are not listed. Restrictions accumulate down the tree, so a file under
# gateway/api/routes answers to a gateway/api entry as well as its own; a nested
# layer can add restrictions but cannot opt out of an enclosing layer's.
RULES: dict[str, LayerRule] = {
    # OSS -> enterprise boundary. Keyed at the gateway root so it covers every
    # layer, ports and adapters included; nothing legitimately in this tree
    # matches. The overlay (e.g. otari.ai's enterprise adapters) is imported
    # as "overlay.*" today; a build that composes it into the gateway
    # namespace instead would spell it "gateway.overlay.*". Both are
    # forbidden, so an OSS file that reaches for an enterprise concept fails
    # the build rather than waiting on review, whichever way the overlay is
    # composed.
    "gateway": {
        "allowed": [],
        # gateway.adapters is banned at the root, not only in the layers below,
        # because rule 7 is "only the composition root may name a concrete
        # adapter" and a layer-by-layer ban leaves every unlayered module
        # (gateway/main.py, gateway/cli.py, gateway/core, gateway/auth, ...)
        # free to shortcut past the seam. COMPOSITION_ROOT and the adapters
        # package itself are the two exemptions; see check_file.
        "forbidden": ["gateway.overlay", "overlay", "gateway.adapters", SESSION_ACCESSOR_IMPORT],
        "description": "OSS base",
    },
    # The OSS test suite answers to the same boundary: a test of overlay
    # behavior belongs in the overlay's own suite, not here.
    "tests": {
        "allowed": [],
        "forbidden": ["gateway.overlay", "overlay"],
        "description": "OSS test suite",
    },
    # The laptop CLI ships on its own (Homebrew) with a dozen pure-Python
    # dependencies, so it may not reach the server stack. gateway is the whole
    # reason the split exists; the rest are what gateway.core.config drags in.
    "otari_agent": {
        "allowed": [],
        "forbidden": [
            "gateway",
            "uvicorn",
            "any_llm",
            "sqlalchemy",
            "sqlmodel",
            "pydantic",
            "pydantic_settings",
            "fastapi",
        ],
        "description": "Light CLI (otari-cli)",
    },
    # The web search, web fetch and vector database libraries are built to run
    # without otari: import one, give it a key, call it. None imports another
    # either, so each stays self-contained. These keys match through
    # LIBRARY_ROOTS, not a path.
    "any_search": {
        "allowed": [],
        "forbidden": ["gateway", "sqlalchemy", "sqlmodel", "fastapi", "uvicorn", "any_fetch", "any_vector"],
        "description": "Library (any-search)",
    },
    "any_fetch": {
        "allowed": [],
        "forbidden": ["gateway", "sqlalchemy", "sqlmodel", "fastapi", "uvicorn", "any_search", "any_vector"],
        "description": "Library (any-fetch)",
    },
    "any_vector": {
        "allowed": [],
        "forbidden": ["gateway", "sqlalchemy", "sqlmodel", "fastapi", "uvicorn", "any_search", "any_fetch"],
        "description": "Library (any-vector)",
    },
    "gateway/services": {
        "allowed": ["gateway.repositories", "gateway.models", "gateway.core", "gateway.auth", "gateway.ports"],
        # A service depends on the port and gets its adapter from the container;
        # naming a concrete adapter would pin the capability to one
        # implementation and defeat the seam (ARCHITECTURE.md, rule 5).
        # gateway.features is the registry the app wiring reads; a service
        # that imported it could register itself, which is discovery by
        # another name.
        "forbidden": ["gateway.api", "gateway.adapters", "gateway.features"],
        "description": "Services",
    },
    # The API layer resolves a port through the container in deps.py; only the
    # composition root (gateway/container.py) may name a concrete adapter.
    "gateway/api": {
        "allowed": [
            "gateway.api",
            "gateway.container",
            "gateway.ports",
            "gateway.services",
            "gateway.repositories",
            "gateway.models",
            "gateway.core",
            "gateway.auth",
        ],
        "forbidden": ["gateway.adapters"],
        "description": "API layer",
    },
    "gateway/api/routes": {
        # Allowed only for the routes still in the old shape, which import
        # repository helpers such as get_active_user. A route in the target
        # shape calls its domain's service and imports no repository.
        "allowed": [
            "gateway.api",
            "gateway.services",
            "gateway.repositories",
            "gateway.models",
            "gateway.core",
            "gateway.auth",
        ],
        # gateway.features for the reason services forbid it.
        "forbidden": ["sqlalchemy.orm", "gateway.features"],
        "description": "API routes",
    },
    "gateway/repositories": {
        "allowed": ["gateway.models"],
        "forbidden": ["gateway.services", "gateway.api", "gateway.adapters"],
        "description": "Repositories",
    },
    "gateway/schemas": {
        "allowed": ["gateway.models"],
        "forbidden": [
            "gateway.api",
            "gateway.services",
            "gateway.repositories",
            "gateway.exceptions",
            "gateway.container",
        ],
        "description": "Schemas",
    },
    # Leaf data types shared across layers (e.g. the routing Attempt, which
    # services build and the API layer executes). They sit below everything, so
    # they may not import any other gateway layer: a type that reaches back into
    # services or the API would smuggle a dependency edge into every module that
    # merely wants the shape.
    "gateway/types": {
        "allowed": [],
        "forbidden": ["gateway.api", "gateway.services", "gateway.repositories", "gateway.core", "gateway.adapters"],
        "description": "Shared types",
    },
    # Open-core boundary. A port is a domain-named interface the core depends
    # on, so it sits below every layer that resolves one: it may describe the
    # domain (models, exceptions, core) and nothing else. Reaching into services
    # or the API would make the interface depend on one of its own callers, and
    # reaching for an adapter would name the implementation the port exists to
    # keep unnamed.
    "gateway/ports": {
        "allowed": ["gateway.models", "gateway.exceptions", "gateway.core"],
        "forbidden": ["gateway.api", "gateway.services", "gateway.repositories", "gateway.adapters"],
        "description": "Ports",
    },
    # An adapter implements a port and may use the layers below it to do so, but
    # it is driven, never driving: the API layer reaches it through the
    # container, not the other way round.
    "gateway/adapters": {
        "allowed": ["gateway.ports", "gateway.services", "gateway.repositories", "gateway.models", "gateway.core"],
        "forbidden": ["gateway.api"],
        "description": "Adapters",
    },
}


# Rules for one file rather than a layer. ``gateway/main.py`` is the process
# entrypoint and composes the app, so no directory rule covers it, yet a
# background task or a piece of domain logic it reaches for belongs in
# ``services/`` exactly as it does everywhere else. Without this, a route
# module imported by the lifespan (the selector index refresher, otari#1015)
# passes every other check.
FILE_RULES: dict[str, LayerRule] = {
    "gateway/main.py": {
        "allowed": ["gateway.api.main", "gateway.api.deps", "gateway.services", "gateway.core"],
        "forbidden": ["gateway.api.routes"],
        "description": "Application entrypoint",
    },
}


# The one file allowed to name a concrete adapter, and the package the adapters
# themselves live in (an adapter may of course refer to its siblings). Everything
# else under gateway/ answers to the root rule's ban above.
COMPOSITION_ROOT = "gateway/container.py"
ADAPTERS_PACKAGE = "gateway/adapters/"
ADAPTER_IMPORT = "gateway.adapters"

# The one light-CLI module that may name gateway.cli, and nothing else of the
# gateway: it attaches the server commands when
# `importlib.util.find_spec("gateway")` finds one installed.
LIGHT_CLI_ATTACH_POINT = "otari_agent/cli.py"
LIGHT_CLI_ATTACH_IMPORT = "gateway.cli"

# Entry-point discovery is banned everywhere under gateway/, otari_agent/ and
# the libraries, with a message of its own because "OSS base" would not say
# why: the feature registry in gateway/features.py is a literal tuple on purpose
# (ARCHITECTURE.md), as is each library's provider table, and these are the
# modules discovery is written with.
DISCOVERY_SCOPE = ("gateway/", "otari_agent/", "any_search/", "any_fetch/", "any_vector/")
DISCOVERY_IMPORTS = ("importlib.metadata", "importlib_metadata", "pkg_resources")
DISCOVERY_RULE = "OSS base (no entry-point discovery; the feature registry is a literal tuple)"

ALLOWED_TOP_LEVEL_PACKAGES = ("gateway",)


def _matches(module: str, prefix: str) -> bool:
    """Return whether a module path is the prefix module itself or lives inside it."""
    return module == prefix or module.startswith(prefix + ".")


def _resolve_relative(node: ast.ImportFrom, file_path: Path, src_root: Path) -> str | None:
    """Resolve a relative import to an absolute module path, or None if it escapes src_root.

    A library's root is its directory (LIBRARY_ROOTS), so a relative import inside it resolves
    with that directory's layout in front, ``src.any_search.x`` rather than ``any_search.x``. No
    rule names a library's own modules, and a relative import cannot reach the modules the
    libraries' rule forbids, so the check is unaffected; a rule that names them would have to
    resolve against the package's own root instead.
    """
    package_parts = file_path.parent.relative_to(src_root).parts
    drop = node.level - 1
    if drop >= len(package_parts):
        return None
    base = ".".join(package_parts[: len(package_parts) - drop])
    if node.module:
        return f"{base}.{node.module}"
    return base


def _imported_modules(node: ast.Import | ast.ImportFrom, file_path: Path, src_root: Path) -> list[str]:
    """Return the absolute module paths an import statement pulls in."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    base = node.module if node.level == 0 else _resolve_relative(node, file_path, src_root)
    if base is None:
        return []
    # `from pkg import name` may bind the submodule pkg.name, so check it too.
    return [base] + [f"{base}.{alias.name}" for alias in node.names]


def check_file(file_path: Path, src_root: Path, rule_key: str | None = None) -> list[tuple[int, str, str]]:
    """Check one Python file below src_root against the layer rules for its location.

    A library's files pass the rule key their root maps to (LIBRARY_ROOTS), and
    are checked as if their path below the root started with it.

    Returns:
        One (line number, module, message) tuple per offending import statement.

    """
    relative_path = file_path.relative_to(src_root).as_posix()
    if rule_key is not None:
        relative_path = f"{rule_key}/{relative_path}"
    # Restrictions accumulate: a file answers to its own layer's rules and to
    # every enclosing layer's, so declaration order cannot silently shadow
    # either a nested rule or a broader one. Most specific first, so a violation
    # is attributed to the closest layer that forbids it.
    matches = sorted(
        ((fragment, layer_rule) for fragment, layer_rule in RULES.items() if relative_path.startswith(fragment + "/")),
        key=lambda match: len(match[0]),
        reverse=True,
    )
    forbidden = [(prefix, layer_rule["description"]) for _, layer_rule in matches for prefix in layer_rule["forbidden"]]
    file_rule = FILE_RULES.get(relative_path)
    if file_rule is not None:
        forbidden = [(prefix, file_rule["description"]) for prefix in file_rule["forbidden"]] + forbidden
    if relative_path == COMPOSITION_ROOT or relative_path.startswith(ADAPTERS_PACKAGE):
        forbidden = [entry for entry in forbidden if entry[0] != ADAPTER_IMPORT]
    forbidden = [
        (prefix, SESSION_ACCESSOR_RULE if prefix == SESSION_ACCESSOR_IMPORT else description)
        for prefix, description in forbidden
        if not (prefix == SESSION_ACCESSOR_IMPORT and relative_path.startswith(SESSION_ACCESSOR_PACKAGE))
    ]
    if relative_path.startswith(DISCOVERY_SCOPE):
        forbidden += [(prefix, DISCOVERY_RULE) for prefix in DISCOVERY_IMPORTS]
    if not forbidden:
        return []

    try:
        tree = _parsed(file_path.read_text(encoding="utf-8"), str(file_path))
    except SyntaxError as exc:
        # Unparseable files cannot be checked; ruff fails the same lint run on
        # them, so warn here rather than duplicating the failure.
        print(f"  ⚠ Syntax error in {file_path}: {exc}")
        return []

    violations: list[tuple[int, str, str]] = []
    for node in _walk(tree):
        if not isinstance(node, ast.Import | ast.ImportFrom):
            continue
        for module in _imported_modules(node, file_path, src_root):
            if relative_path == LIGHT_CLI_ATTACH_POINT and _matches(module, LIGHT_CLI_ATTACH_IMPORT):
                continue
            offended = next((description for prefix, description in forbidden if _matches(module, prefix)), None)
            if offended is not None:
                violations.append((node.lineno, module, f"Forbidden import in {offended}"))
                break
    return violations


DATABASE_LIBRARIES = ("sqlalchemy", "sqlmodel")
SERVICE_SCOPE = "gateway/services"
ROUTE_SCOPE = "gateway/api/routes"
# Modules that imported a database library when rules 11 and 12 landed. An
# entry that stops importing one fails the check until it is removed, so each
# list only shrinks.
SERVICE_DATABASE_IMPORT_BASELINE = (
    "gateway/services/agent_telemetry_service.py",
    "gateway/services/alias_service.py",
    "gateway/services/batch_service.py",
    "gateway/services/bootstrap_service.py",
    "gateway/services/budgets/_ledger.py",
    "gateway/services/budgets/_reservations.py",
    "gateway/services/budgets/_retiming.py",
    "gateway/services/budgets/_scoped_enforcement.py",
    "gateway/services/dashboard_session_service.py",
    "gateway/services/external_usage_service.py",
    "gateway/services/maintenance_mode_service.py",
    "gateway/services/master_key_service.py",
    "gateway/services/merged_catalog_service.py",
    "gateway/services/model_access.py",
    "gateway/services/oauth_service.py",
    "gateway/services/organization_pricing_service.py",
    "gateway/services/playground_service.py",
    "gateway/services/policy_store.py",
    "gateway/services/pricing_init_service.py",
    "gateway/services/pricing_refresh_service.py",
    "gateway/services/pricing_service.py",
    "gateway/services/runtime_settings_service.py",
    "gateway/services/selector_index_service.py",
    "gateway/services/tenancy/authorization.py",
    "gateway/services/tenancy/org_provider_key_service.py",
    "gateway/services/tenancy/organization_domain_service.py",
    "gateway/services/tenancy/organization_guardrail_service.py",
    "gateway/services/tenancy/organization_model_access.py",
    "gateway/services/tenancy/organization_service.py",
    "gateway/services/tenancy/provisioning_service.py",
    "gateway/services/tenancy/user_service.py",
    "gateway/services/tenancy/webauthn_service.py",
    "gateway/services/tenancy/workspace_activation_service.py",
    "gateway/services/tenancy/workspace_mcp_server_service.py",
    "gateway/services/tenancy/workspace_service.py",
    "gateway/services/tenancy/workspace_web_search_service.py",
    "gateway/services/tool_settings_service.py",
    "gateway/services/usage_admin_service.py",
    "gateway/services/workspace_scope.py",
)
ROUTE_DATABASE_IMPORT_BASELINE = (
    "gateway/api/routes/_helpers.py",
    "gateway/api/routes/_passthrough.py",
    "gateway/api/routes/_pipeline.py",
    "gateway/api/routes/agent_telemetry.py",
    "gateway/api/routes/aliases.py",
    "gateway/api/routes/audio.py",
    "gateway/api/routes/auth_oauth.py",
    "gateway/api/routes/auth_password.py",
    "gateway/api/routes/auth_password_reset.py",
    "gateway/api/routes/auth_profile.py",
    "gateway/api/routes/auth_session.py",
    "gateway/api/routes/auth_signup.py",
    "gateway/api/routes/auth_webauthn.py",
    "gateway/api/routes/batches.py",
    "gateway/api/routes/bootstrap.py",
    "gateway/api/routes/budgets.py",
    "gateway/api/routes/catalog.py",
    "gateway/api/routes/chat.py",
    "gateway/api/routes/code_execution.py",
    "gateway/api/routes/embeddings.py",
    "gateway/api/routes/health.py",
    "gateway/api/routes/images.py",
    "gateway/api/routes/keys.py",
    "gateway/api/routes/maintenance_mode.py",
    "gateway/api/routes/mcp.py",
    "gateway/api/routes/messages.py",
    "gateway/api/routes/models.py",
    "gateway/api/routes/moderations.py",
    "gateway/api/routes/organization_keys.py",
    "gateway/api/routes/organization_pricing.py",
    "gateway/api/routes/organization_routing.py",
    "gateway/api/routes/otlp.py",
    "gateway/api/routes/playground.py",
    "gateway/api/routes/pricing.py",
    "gateway/api/routes/rerank.py",
    "gateway/api/routes/responses.py",
    "gateway/api/routes/routing.py",
    "gateway/api/routes/settings.py",
    "gateway/api/routes/tool_settings.py",
    "gateway/api/routes/usage.py",
    "gateway/api/routes/users.py",
)


@functools.cache
def _parsed(source: str, filename: str) -> ast.Module:
    """The tree of ``source``, parsed once however many rules read the file.

    Keyed on the text rather than the path, so a file rewritten between two
    checks is parsed again. Every rule shares the tree, so none may change it.
    """
    return ast.parse(source, filename=filename)


def _walk(node: ast.AST) -> Iterable[ast.AST]:
    """Every node under ``node``, in ``ast.walk``'s order, with a module's walk kept on the module.

    Most rules walk whole modules, and they share the trees ``_parsed`` keeps, so the walk is made once.
    """
    if not isinstance(node, ast.Module):
        return ast.walk(node)
    walked: list[ast.AST] | None = getattr(node, "_walked", None)
    if walked is None:
        walked = list(ast.walk(node))
        node._walked = walked  # type: ignore[attr-defined]
    return walked


def _parsed_modules(src_root: Path, scope: str, exempt: tuple[str, ...] = ()) -> Iterator[tuple[str, ast.Module]]:
    """Yield the path relative to src_root and the tree of each parseable module under scope, in path order."""
    for py_file in sorted((src_root / scope).rglob("*.py")):
        relative_path = py_file.relative_to(src_root).as_posix()
        # An exempt entry ending in "/" names a package, so every module in it is exempt.
        exempted = any(
            relative_path == entry or (entry.endswith("/") and relative_path.startswith(entry)) for entry in exempt
        )
        if exempted or "__pycache__" in py_file.parts:
            continue
        try:
            tree = _parsed(py_file.read_text(encoding="utf-8"), str(py_file))
        except SyntaxError:
            continue  # check_file already reports an unparseable file.
        yield relative_path, tree


def _database_imports(tree: ast.Module) -> list[tuple[int, str]]:
    """Return the line and module of each import of a database library in a module."""
    found: list[tuple[int, str]] = []
    for node in _walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module is not None:
            modules = [node.module]
        else:
            continue
        found.extend(
            (node.lineno, module)
            for module in modules
            if any(_matches(module, library) for library in DATABASE_LIBRARIES)
        )
    return sorted(found)


def _check_layer_database_imports(src_root: Path, scope: str, baseline: tuple[str, ...], remedy: str) -> list[str]:
    """Check one layer against its database import baseline, reporting new importers and stale entries."""
    violations: list[str] = []
    importing: set[str] = set()
    for relative_path, tree in _parsed_modules(src_root, scope):
        imports = _database_imports(tree)
        if not imports:
            continue
        importing.add(relative_path)
        if relative_path not in baseline:
            violations.extend(f"{relative_path}:{line} imports {module}; {remedy}" for line, module in imports)
    violations.extend(
        f"{relative_path} is on the database import baseline but imports no database library; "
        "remove it from the baseline"
        for relative_path in sorted(set(baseline) - importing)
    )
    return violations


def check_database_imports(src_root: Path) -> list[str]:
    """Check that no service or route off its layer's baseline imports a database library."""
    return [
        *_check_layer_database_imports(
            src_root,
            SERVICE_SCOPE,
            SERVICE_DATABASE_IMPORT_BASELINE,
            "a service reaches the database through its repositories and the Unit of Work",
        ),
        *_check_layer_database_imports(
            src_root, ROUTE_SCOPE, ROUTE_DATABASE_IMPORT_BASELINE, "a route reaches the database through a service"
        ),
    ]


TRANSACTION_CALLS = ("commit", "rollback", "begin_nested")
SAVEPOINT_CALL = "begin_nested"
UNIT_OF_WORK = "gateway/core/unit_of_work.py"
# Modules that ended a transaction themselves when rule 14 landed. An entry
# that stops calling commit and rollback fails the check until it is removed,
# so the list only shrinks.
TRANSACTION_CONTROL_BASELINE = (
    "gateway/adapters/telemetry_storage_adapter.py",
    "gateway/api/deps/auth.py",
    "gateway/api/routes/_passthrough.py",
    "gateway/api/routes/_pipeline.py",
    "gateway/api/routes/aliases.py",
    "gateway/api/routes/auth_oauth.py",
    "gateway/api/routes/auth_session.py",
    "gateway/api/routes/auth_webauthn.py",
    "gateway/api/routes/batches.py",
    "gateway/api/routes/budgets.py",
    "gateway/api/routes/keys.py",
    "gateway/api/routes/maintenance_mode.py",
    "gateway/api/routes/organization_keys.py",
    "gateway/api/routes/organization_pricing.py",
    "gateway/api/routes/pricing.py",
    "gateway/api/routes/routing.py",
    "gateway/api/routes/settings.py",
    "gateway/api/routes/tool_settings.py",
    "gateway/api/routes/users.py",
    "gateway/core/database.py",
    "gateway/services/batch_service.py",
    "gateway/services/bootstrap_service.py",
    "gateway/services/budgets/_ledger.py",
    "gateway/services/budgets/_reservations.py",
    "gateway/services/budgets/_scoped_enforcement.py",
    "gateway/services/dashboard_session_service.py",
    "gateway/services/external_usage_service.py",
    "gateway/services/log_writer.py",
    "gateway/services/master_key_service.py",
    "gateway/services/organization_pricing_service.py",
    "gateway/services/playground_service.py",
    "gateway/services/pricing_init_service.py",
    "gateway/services/pricing_refresh_service.py",
    "gateway/services/tenancy/org_provider_key_service.py",
    "gateway/services/tenancy/organization_domain_service.py",
    "gateway/services/tenancy/organization_guardrail_service.py",
    "gateway/services/tenancy/organization_service.py",
    "gateway/services/tenancy/user_service.py",
    "gateway/services/tenancy/webauthn_service.py",
    "gateway/services/tenancy/workspace_activation_service.py",
    "gateway/services/tenancy/workspace_mcp_server_service.py",
    "gateway/services/tenancy/workspace_web_search_service.py",
    "gateway/services/usage_admin_service.py",
)
# Repositories that open a savepoint, which DOMAINS.md allows only to diagnose a
# refusal of the repository's own write. A new one fails the check until it is
# added here, and an entry that stops opening one fails until it is removed.
SAVEPOINT_BASELINE = (
    "gateway/repositories/api_keys/api_key_repository.py",
    "gateway/repositories/budgets/budget_repository.py",
    "gateway/repositories/budgets/end_user_repository.py",
    "gateway/repositories/budgets/reservation_repository.py",
    "gateway/repositories/budgets/scoped_budget_repository.py",
    "gateway/repositories/budgets/workspace_budget_default_repository.py",
    "gateway/repositories/catalog/served_model_repository.py",
    "gateway/repositories/identity/blocked_email_repository.py",
    "gateway/repositories/identity/oidc_connection_repository.py",
    "gateway/repositories/providers/workspace_hosted_access_repository.py",
    "gateway/repositories/tenancy/organization_guardrail_definition_repository.py",
    "gateway/repositories/tenancy/organization_member_repository.py",
    "gateway/repositories/tools/workspace_code_execution_policy_repository.py",
    "gateway/repositories/tools/workspace_mcp_server_grant_repository.py",
    "gateway/repositories/users_repository.py",
)


def _transaction_calls(tree: ast.Module) -> list[tuple[int, str]]:
    """Return the line and name of each commit, rollback or begin_nested call in a module."""
    return sorted(
        (node.lineno, node.func.attr)
        for node in _walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in TRANSACTION_CALLS
    )


def check_transaction_control(src_root: Path) -> list[str]:
    """Check that no module off its baseline ends a transaction or opens a savepoint, and every entry still does."""
    violations: list[str] = []
    ending: set[str] = set()
    saving: set[str] = set()
    for relative_path, tree in _parsed_modules(src_root, "gateway", exempt=(UNIT_OF_WORK,)):
        for line, call in _transaction_calls(tree):
            if call == SAVEPOINT_CALL:
                if relative_path in SAVEPOINT_BASELINE:
                    saving.add(relative_path)
                elif relative_path not in TRANSACTION_CONTROL_BASELINE:
                    violations.append(
                        f"{relative_path}:{line} calls {call}; "
                        "a repository opens a savepoint only to diagnose a refusal of its own write"
                    )
                continue
            ending.add(relative_path)
            if relative_path not in TRANSACTION_CONTROL_BASELINE:
                violations.append(f"{relative_path}:{line} calls {call}; only a Unit of Work block ends a transaction")
    violations.extend(
        f"{relative_path} is on the transaction control baseline but calls neither commit nor rollback; "
        "remove it from the baseline"
        for relative_path in sorted(set(TRANSACTION_CONTROL_BASELINE) - ending)
    )
    violations.extend(
        f"{relative_path} is on the savepoint baseline but opens no savepoint; remove it from the baseline"
        for relative_path in sorted(set(SAVEPOINT_BASELINE) - saving)
    )
    return violations


UNIT_OF_WORK_TYPE = "UnitOfWork"
UNIT_OF_WORK_MODULE = "gateway.core.unit_of_work"
UNIT_OF_WORK_FACTORY = "gateway/api/deps/_base.py"
UNIT_OF_WORK_FACTORY_FUNCTION = "get_unit_of_work"
UNIT_OF_WORK_WORKER_FACTORIES = "create_unit_of_work or create_log_unit_of_work"


def _called_name(func: ast.expr) -> str | None:
    """Return the name being called, whether it was imported or reached through its module."""
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _unit_of_work_constructions(node: ast.AST) -> list[ast.Call]:
    """Return each Unit of Work construction under a node, in source order."""
    calls = (
        call for call in _walk(node) if isinstance(call, ast.Call) and _called_name(call.func) == UNIT_OF_WORK_TYPE
    )
    return sorted(calls, key=lambda call: call.lineno)


def _factory_constructions(tree: ast.Module) -> set[ast.Call]:
    """Return the constructions inside the module-level function that is the request's factory."""
    return {
        call
        for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == UNIT_OF_WORK_FACTORY_FUNCTION
        for call in _unit_of_work_constructions(node)
    }


def _renamed_unit_of_work_imports(tree: ast.Module, file_path: Path, src_root: Path) -> list[tuple[int, str]]:
    """Return the line and new name of each import that renames the Unit of Work.

    A relative import is resolved first, because it names the module by a path relative to its own package.
    """
    return sorted(
        (node.lineno, alias.asname)
        for node in _walk(tree)
        if isinstance(node, ast.ImportFrom)
        and (node.module if node.level == 0 else _resolve_relative(node, file_path, src_root)) == UNIT_OF_WORK_MODULE
        for alias in node.names
        if alias.name == UNIT_OF_WORK_TYPE and alias.asname is not None
    )


def check_unit_of_work_construction(src_root: Path) -> list[str]:
    """Check that only the request's factory constructs a Unit of Work.

    The module that defines the Unit of Work is exempt, because the worker factories live there.
    A Unit of Work counts its open blocks on itself.
    A second one over the same session therefore cannot see a block the first has open,
    and the rule that an inner block joins the outer one no longer holds between them.
    Renaming or moving the factory is caught as well, because its own construction then has no exemption.

    Gotcha: the rule reads the name at the call site.
    An import that renames the Unit of Work would hide a construction from it, so such an import is refused.
    """
    violations: list[str] = []
    for relative_path, tree in _parsed_modules(src_root, "gateway", exempt=(UNIT_OF_WORK,)):
        allowed = _factory_constructions(tree) if relative_path == UNIT_OF_WORK_FACTORY else set()
        violations.extend(
            f"{relative_path}:{call.lineno} constructs a {UNIT_OF_WORK_TYPE}; a request takes one from "
            f"{UNIT_OF_WORK_FACTORY_FUNCTION} and a worker job from {UNIT_OF_WORK_WORKER_FACTORIES}"
            for call in _unit_of_work_constructions(tree)
            if call not in allowed
        )
        violations.extend(
            f"{relative_path}:{line} imports {UNIT_OF_WORK_TYPE} as {name}; the rule reads the name at the "
            "call site, so import it under its own name"
            for line, name in _renamed_unit_of_work_imports(tree, src_root / relative_path, src_root)
        )
    return violations


LISTENER_TYPE_MARKER = "Listener"
# A Literal holds values rather than types, and a ClassVar is not a constructor parameter.
LISTENER_SKIPPED_SUBSCRIPTS = ("ClassVar", "Literal")
# Only the first argument of Annotated is a type. The rest is metadata.
LISTENER_METADATA_SUBSCRIPTS = ("Annotated",)
# A Callable that returns a listener builds one, and a Callable that takes one only consumes it.
LISTENER_CALLABLE_SUBSCRIPTS = ("Callable",)
# These constructors match by name, because no module under gateway/ binds the names to anything else.
DATACLASS_FIELD_CONSTRUCTOR = "field"
PYDANTIC_FIELD_CONSTRUCTOR = "Field"
PYDANTIC_PRIVATE_ATTRIBUTE_CONSTRUCTOR = "PrivateAttr"
FIELD_DEFAULT_KEYWORDS = ("default", "default_factory")
# The listener parameters and fields that still have a default, as (module, path, name).
# The path is the dotted chain of enclosing class and function names, not Python's __qualname__.
# An entry whose default is gone fails the check until it is removed, so the list only shrinks.
LISTENER_DEFAULT_BASELINE: tuple[tuple[str, str, str], ...] = (
    ("gateway/container.py", "build_container", "membership_listener"),
)


def _names_a_listener(annotation: ast.expr) -> bool:
    """Return whether a type annotation names a listener type, including in a quoted forward reference."""
    if isinstance(annotation, ast.Constant):
        if not isinstance(annotation.value, str):
            return False
        try:
            return _names_a_listener(ast.parse(annotation.value, mode="eval").body)
        except (SyntaxError, ValueError):
            return False
    if isinstance(annotation, ast.Subscript):
        subscript = _called_name(annotation.value)
        if subscript in LISTENER_SKIPPED_SUBSCRIPTS:
            return False
        if subscript in LISTENER_METADATA_SUBSCRIPTS:
            arguments = annotation.slice.elts if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]
            return bool(arguments) and _names_a_listener(arguments[0])
        if subscript in LISTENER_CALLABLE_SUBSCRIPTS:
            arguments = annotation.slice.elts if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]
            return bool(arguments) and _names_a_listener(arguments[-1])
    name = _called_name(annotation)
    if name is not None and LISTENER_TYPE_MARKER in name:
        return True
    # NOTE: An attribute chain names the type by its last name, so a type nested in a listener is not one.
    if isinstance(annotation, ast.Attribute):
        return False
    return any(_names_a_listener(child) for child in ast.iter_child_nodes(annotation) if isinstance(child, ast.expr))


def _defaulted_parameters(function: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[ast.arg]:
    """Yield each parameter of a function that has a default."""
    positional = [*function.args.posonlyargs, *function.args.args]
    yield from positional[len(positional) - len(function.args.defaults) :]
    yield from (
        parameter
        for parameter, default in zip(function.args.kwonlyargs, function.args.kw_defaults, strict=True)
        if default is not None
    )


def _is_pydantic_missing(value: ast.expr, keyword: str) -> bool:
    """Return whether a default argument to Pydantic's Field leaves the field required."""
    # Pydantic marks a required field with a default of ..., and a default_factory of None means no factory.
    missing = None if keyword == "default_factory" else Ellipsis
    return isinstance(value, ast.Constant) and value.value is missing


def _supplies_default(value: ast.expr) -> bool:
    """Return whether a class field's value gives the constructor a default.

    A call to a dataclass or Pydantic field constructor supplies one only through a default argument,
    and never when the field is left out of the constructor.
    An unpacked mapping counts as a default argument, because it may carry one.
    """
    if not isinstance(value, ast.Call):
        return True
    constructor = _called_name(value.func)
    if constructor == PYDANTIC_PRIVATE_ATTRIBUTE_CONSTRUCTOR:
        return False
    if constructor == DATACLASS_FIELD_CONSTRUCTOR:
        if any(
            keyword.arg == "init" and isinstance(keyword.value, ast.Constant) and keyword.value.value is False
            for keyword in value.keywords
        ):
            return False
        return any(keyword.arg is None or keyword.arg in FIELD_DEFAULT_KEYWORDS for keyword in value.keywords)
    if constructor == PYDANTIC_FIELD_CONSTRUCTOR:
        if any(
            keyword.arg is None
            or (keyword.arg in FIELD_DEFAULT_KEYWORDS and not _is_pydantic_missing(keyword.value, keyword.arg))
            for keyword in value.keywords
        ):
            return True
        return bool(value.args) and not _is_pydantic_missing(value.args[0], "default")
    return True


def _listener_defaults(tree: ast.Module) -> list[tuple[int, str, str]]:
    """Return the line, path and name of each listener parameter or class field with a default in a module.

    A class field counts because a dataclass or a Pydantic model turns its default into a constructor default.
    """
    found: list[tuple[int, str, str]] = []

    def visit(node: ast.AST, path: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                found.extend(
                    (field.lineno, f"{path}{child.name}", field.target.id)
                    for field in child.body
                    if isinstance(field, ast.AnnAssign)
                    and isinstance(field.target, ast.Name)
                    and field.value is not None
                    and _supplies_default(field.value)
                    and _names_a_listener(field.annotation)
                )
                visit(child, f"{path}{child.name}.")
            elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                function = f"{path}{child.name}"
                found.extend(
                    (parameter.lineno, function, parameter.arg)
                    for parameter in _defaulted_parameters(child)
                    if parameter.annotation is not None and _names_a_listener(parameter.annotation)
                )
                visit(child, f"{function}.")
            else:
                visit(child, path)

    visit(tree, "")
    return sorted(found)


def check_listener_defaults(src_root: Path) -> list[str]:
    """Check that no listener off the baseline has a default, and that every baseline entry still has one."""
    violations: list[str] = []
    defaulted: set[tuple[str, str, str]] = set()
    for relative_path, tree in _parsed_modules(src_root, "gateway"):
        for line, path, name in _listener_defaults(tree):
            defaulted.add((relative_path, path, name))
            if (relative_path, path, name) not in LISTENER_DEFAULT_BASELINE:
                violations.append(
                    f"{relative_path}:{line} gives the listener {name} of {path} a default; "
                    "a caller that leaves a listener out skips it with no error, so every caller passes one"
                )
    violations.extend(
        f"{relative_path} is on the listener default baseline for {name} of {path}, "
        "but no such listener has a default; remove it from the baseline"
        for relative_path, path, name in sorted(set(LISTENER_DEFAULT_BASELINE) - defaulted)
    )
    return violations


COMPOSITION_ROOT_SCOPE = "gateway/api/deps"
# The classes with behavior that stood in the composition root when rule 26 landed,
# each as its path and its qualified name. A class that moves to the domain it
# belongs to, or loses its methods, fails the check until its entry is removed, so
# the list only shrinks. Four of them hold a raw session and cannot move until the
# session-taking service functions take a Unit of Work instead.
COMPOSITION_ROOT_BEHAVIOR_BASELINE: tuple[tuple[str, str], ...] = (
    ("gateway/api/deps/tools.py", "_CodeExecutionEnvironmentPrices"),
    ("gateway/api/deps/tools.py", "_DirectToolAccounts"),
    ("gateway/api/deps/tools.py", "_DirectToolGates"),
    ("gateway/api/deps/tools.py", "_KeySearchCatalogCaller"),
    ("gateway/api/deps/tools.py", "_ledger_on.Ledger"),
    ("gateway/api/deps/traces.py", "DatabaseSessionOwners"),
    ("gateway/api/deps/traces.py", "NoSessionOwners"),
)


def _method_count(class_node: ast.ClassDef) -> int:
    """The methods a class defines, wherever in its body they stand.

    A method under a conditional block in the body counts, since the block is
    still the class's own scope. A class or a function nested in the body opens a
    scope of its own, so what it holds is not the enclosing class's.
    """
    methods = 0
    pending: list[ast.AST] = list(class_node.body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            methods += 1
        elif not isinstance(node, ast.ClassDef):
            pending.extend(ast.iter_child_nodes(node))
    return methods


def _classes_with_methods(tree: ast.Module) -> Iterator[tuple[int, str, int]]:
    """Yield the line, qualified name and method count of each class that defines a method.

    Every node is descended through, not only class and function bodies, so a class
    under a conditional block, a try or a match case is found. Only a class or a
    function extends the qualified name, because only those name a scope.
    """

    def walk(node: ast.AST, path: tuple[str, ...]) -> Iterator[tuple[int, str, int]]:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                methods = _method_count(child)
                if methods:
                    yield child.lineno, ".".join((*path, child.name)), methods
                yield from walk(child, (*path, child.name))
            elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                yield from walk(child, (*path, child.name))
            else:
                yield from walk(child, path)

    return walk(tree, ())


def check_composition_root_behavior(src_root: Path) -> list[str]:
    """Check that no class off the baseline has a method under api/deps/, and that every entry still does."""
    violations: list[str] = []
    found: set[tuple[str, str]] = set()
    for relative_path, tree in _parsed_modules(src_root, COMPOSITION_ROOT_SCOPE):
        for line, name, methods in _classes_with_methods(tree):
            found.add((relative_path, name))
            if (relative_path, name) not in COMPOSITION_ROOT_BEHAVIOR_BASELINE:
                violations.append(
                    f"{relative_path}:{line} defines {name} with {methods} method(s); the composition root builds "
                    "things and holds no implementation, so this belongs to the domain whose work it does"
                )
    violations.extend(
        f"{relative_path} is on the composition root behavior baseline for {name}, "
        "which no longer defines a method there; remove it from the baseline"
        for relative_path, name in sorted(set(COMPOSITION_ROOT_BEHAVIOR_BASELINE) - found)
    )
    return violations


# Service modules are purpose-named (guardrails.py, url_safety.py, ...), so
# there is no *_service.py naming rule to enforce.
def check_naming_conventions(src_root: Path) -> list[str]:
    """Check that repository modules follow the *_repository.py convention.

    A module that bundles a domain's repositories ends in _repositories.py instead.
    """
    violations: list[str] = []
    repositories_path = src_root / "gateway" / "repositories"
    if not repositories_path.is_dir():
        return violations
    for repository_file in sorted(repositories_path.rglob("*.py")):
        if repository_file.name == "__init__.py":
            continue
        if not repository_file.name.endswith(("_repository.py", "_repositories.py")):
            violations.append(
                f"Repository file {repository_file.relative_to(src_root)} must end with '_repository.py'"
                " or, for a bundle of repositories, '_repositories.py'"
            )
    return violations


def check_top_level_packages(src_root: Path) -> list[str]:
    """Check that src/ holds no importable package or module outside the allowed list."""
    violations: list[str] = []
    for entry in sorted(src_root.iterdir()):
        is_module = entry.is_file() and entry.suffix == ".py"
        is_package = entry.is_dir() and any(entry.rglob("*.py"))
        name = entry.stem if is_module else entry.name
        if (is_module or is_package) and name not in ALLOWED_TOP_LEVEL_PACKAGES:
            violations.append(
                f"Top-level package src/{entry.name} is not allowed; "
                "a feature in this repository belongs under src/gateway and in its feature registry"
            )
    return violations


DOMAIN_PACKAGE_LAYERS = ("gateway/services", "gateway/repositories")
# The flat modules the domain layers held when rule 13 landed. An entry whose
# module no longer exists fails the check until it is removed.
FLAT_MODULE_BASELINE = (
    "gateway/repositories/base_repository.py",
    "gateway/repositories/users_repository.py",
    "gateway/services/_tool_loop.py",
    "gateway/services/agent_telemetry_admin_service.py",
    "gateway/services/agent_telemetry_service.py",
    "gateway/services/alias_service.py",
    "gateway/services/batch_service.py",
    "gateway/services/bootstrap_service.py",
    "gateway/services/content_normalizer.py",
    "gateway/services/dashboard_session_service.py",
    "gateway/services/external_usage_service.py",
    "gateway/services/file_extractors.py",
    "gateway/services/guardrail_catalog.py",
    "gateway/services/guardrails.py",
    "gateway/services/log_writer.py",
    "gateway/services/maintenance_mode_service.py",
    "gateway/services/master_key_service.py",
    "gateway/services/mcp_client.py",
    "gateway/services/mcp_loop.py",
    "gateway/services/mcp_loop_messages.py",
    "gateway/services/mcp_loop_responses.py",
    "gateway/services/mcp_stateless.py",
    "gateway/services/merged_catalog_service.py",
    "gateway/services/model_access.py",
    "gateway/services/model_capabilities.py",
    "gateway/services/model_catalog_service.py",
    "gateway/services/model_discovery_service.py",
    "gateway/services/model_identity.py",
    "gateway/services/oauth_service.py",
    "gateway/services/organization_pricing_service.py",
    "gateway/services/password_service.py",
    "gateway/services/playground_service.py",
    "gateway/services/policy_store.py",
    "gateway/services/pricing_init_service.py",
    "gateway/services/pricing_refresh_service.py",
    "gateway/services/pricing_service.py",
    "gateway/services/provider_health_service.py",
    "gateway/services/provider_kwargs.py",
    "gateway/services/provider_metadata_service.py",
    "gateway/services/runtime_settings_service.py",
    "gateway/services/sandbox_backend.py",
    "gateway/services/secret_box.py",
    "gateway/services/selector_index_service.py",
    "gateway/services/tool_format.py",
    "gateway/services/tool_settings_service.py",
    "gateway/services/tool_usage.py",
    "gateway/services/upstream_redaction.py",
    "gateway/services/url_safety.py",
    "gateway/services/usage_admin_service.py",
    "gateway/services/vision.py",
    "gateway/services/web_extraction.py",
    "gateway/services/web_fetch_service.py",
    "gateway/services/web_retrieval_network.py",
    "gateway/services/web_retrieval_policy.py",
    "gateway/services/workspace_scope.py",
)


def check_flat_modules(src_root: Path) -> list[str]:
    """Check that the domain layers hold no new top-level module and no directory of modules without an __init__.py."""
    violations: list[str] = []
    for layer in DOMAIN_PACKAGE_LAYERS:
        layer_root = src_root / layer
        if not layer_root.is_dir():
            continue
        for entry in sorted(layer_root.iterdir()):
            relative_path = entry.relative_to(src_root).as_posix()
            is_module = entry.is_file() and entry.suffix == ".py" and entry.name != "__init__.py"
            if is_module and relative_path not in FLAT_MODULE_BASELINE:
                violations.append(
                    f"{relative_path} is a new top-level module; put it in its domain's package under {layer}/"
                )
        directories = sorted(
            path for path in layer_root.rglob("*") if path.is_dir() and "__pycache__" not in path.parts
        )
        violations.extend(
            f"{directory.relative_to(src_root).as_posix()} has no __init__.py; a domain package needs one"
            for directory in directories
            if not (directory / "__init__.py").is_file() and any(directory.rglob("*.py"))
        )
    violations.extend(
        f"{relative_path} is on the flat module baseline but no longer exists; remove it from the baseline"
        for relative_path in FLAT_MODULE_BASELINE
        if not (src_root / relative_path).is_file()
    )
    return violations


DOMAINS_DOC = "DOMAINS.md"
DOMAINS_SECTION = "## The domains"
DOMAIN_HEADING = re.compile(r"^### (.*)$", re.MULTILINE)
DOMAIN_NAME = re.compile(r"^[a-z][a-z0-9]*(-[a-z0-9]+)*$")
SHARED_HEADING = "Shared"
# These names do not match a domain yet. The baseline only shrinks, so a reviewer refuses a new entry.
# A package's entry names every module it holds, so a new module in it is refused.
DOMAIN_NAME_BASELINE: dict[str, tuple[str, ...]] = {
    "gateway/exceptions/budget_exceptions.py": (),
    "gateway/repositories/code_execution/": (
        "__init__.py",
        "sandbox_container_repository.py",
    ),
    "gateway/repositories/tenancy/": (
        "__init__.py",
        "invitation_repository.py",
        "org_provider_key_repository.py",
        "organization_domain_repository.py",
        "organization_guardrail_definition_repository.py",
        "organization_member_repository.py",
        "organization_repository.py",
        "user_repository.py",
        "workspace_repository.py",
    ),
    "gateway/services/code_execution/": (
        "__init__.py",
        "container_sweeper.py",
        "containers.py",
    ),
    "gateway/services/mail/": (
        "__init__.py",
        "mailer.py",
        "message.py",
        "templates.py",
        "transports.py",
    ),
    "gateway/services/tenancy/": (
        "__init__.py",
        "authorization.py",
        "domain_verification.py",
        "email_address.py",
        "invitation_email.py",
        "org_provider_key_service.py",
        "organization_domain_service.py",
        "organization_guardrail_definition_service.py",
        "organization_guardrail_runner.py",
        "organization_guardrail_service.py",
        "organization_model_access.py",
        "organization_service.py",
        "password_policy.py",
        "password_reset_email.py",
        "provisioning_service.py",
        "user_service.py",
        "verification_email.py",
        "webauthn_service.py",
        "workspace_activation_service.py",
        "workspace_mcp_server_service.py",
        "workspace_service.py",
        "workspace_web_search_service.py",
    ),
}
# These modules belong to no domain. The set grows when the shared set does.
SHARED_EXCEPTION_MODULES = ("gateway/exceptions/_base.py", "gateway/exceptions/shared_exceptions.py")


def documented_domains(doc_text: str) -> tuple[set[str], list[str]]:
    """Return the domains the page gives a section, and each problem with its headings."""
    start = re.search(rf"^{DOMAINS_SECTION}$", doc_text, re.MULTILINE)
    if start is None:
        return set(), [f"{DOMAINS_DOC} has no '{DOMAINS_SECTION}' section"]
    end = re.compile(r"^## ", re.MULTILINE).search(doc_text, start.end())
    section = doc_text[start.end() : end.start() if end else len(doc_text)]
    domains: set[str] = set()
    violations: list[str] = []
    for heading in DOMAIN_HEADING.findall(section):
        if heading.casefold() == SHARED_HEADING.casefold():
            continue
        name = heading.replace("-", "_")
        if not DOMAIN_NAME.fullmatch(heading):
            violations.append(f"{DOMAINS_DOC} heading '### {heading}' is not a domain name in lower case with hyphens")
        elif name in domains:
            violations.append(f"{DOMAINS_DOC} names the domain '{heading}' twice")
        domains.add(name)
    if not domains and not violations:
        violations.append(f"{DOMAINS_DOC} gives no domain a section")
    return domains, violations


def _domain_named_locations(src_root: Path) -> tuple[dict[str, str], list[str]]:
    """Return the domain each domain package and domain module is named for, and each misnamed exceptions module."""
    locations: dict[str, str] = {}
    misnamed: list[str] = []
    for layer in DOMAIN_PACKAGE_LAYERS:
        layer_root = src_root / layer
        if layer_root.is_dir():
            for package in sorted(layer_root.iterdir()):
                if (package / "__init__.py").is_file():
                    locations[f"{layer}/{package.name}/"] = package.name
    schemas_root = src_root / "gateway" / "schemas"
    for module in sorted(schemas_root.glob("*.py")):
        if module.name != "__init__.py":
            locations[f"gateway/schemas/{module.name}"] = module.stem
    exceptions_root = src_root / "gateway" / "exceptions"
    for module in sorted(exceptions_root.glob("*.py")):
        relative_path = f"gateway/exceptions/{module.name}"
        if module.name == "__init__.py" or relative_path in SHARED_EXCEPTION_MODULES:
            continue
        if module.stem.endswith("_exceptions"):
            locations[relative_path] = module.stem.removesuffix("_exceptions")
        elif relative_path not in DOMAIN_NAME_BASELINE:
            misnamed.append(f"{relative_path} is not named <domain>_exceptions.py")
    return locations, misnamed


def read_domains_page(doc_path: Path) -> tuple[set[str], list[str]]:
    """Return the domains the domains page gives a section, and each problem with the page."""
    if not doc_path.is_file():
        return set(), [f"{DOMAINS_DOC} not found; the domain names are read from its '{DOMAINS_SECTION}' section"]
    return documented_domains(doc_path.read_text(encoding="utf-8"))


def _baseline_package_modules(src_root: Path) -> list[str]:
    """Return each module a package on the domain name baseline holds but does not list, and each it lists but lacks."""
    violations: list[str] = []
    for package, listed in DOMAIN_NAME_BASELINE.items():
        package_root = src_root / package
        if not package.endswith("/"):
            if listed:
                violations.append(f"{package} is a module, so its domain name baseline entry lists no modules")
            continue
        if not package_root.is_dir():
            continue
        held = {
            module.relative_to(package_root).as_posix()
            for module in package_root.rglob("*.py")
            if "__pycache__" not in module.parts
        }
        violations.extend(
            f"{package}{module} is a new module in a package named for no domain; put it in its domain's package"
            for module in sorted(held - set(listed))
        )
        violations.extend(
            f"{package}{module} is on the domain name baseline but no longer exists; remove it from the baseline"
            for module in sorted(set(listed) - held)
        )
    return violations


def check_domain_names(src_root: Path, domains: set[str]) -> list[str]:
    """Check that each domain package and domain module names one of the documented domains.

    A package whose name is not a domain yet holds only the modules its baseline entry lists.
    """
    locations, misnamed = _domain_named_locations(src_root)
    violations = list(misnamed)
    violations.extend(
        f"{relative_path} names no domain in {DOMAINS_DOC}; "
        "name it for a domain there, or give the new domain a section"
        for relative_path, name in locations.items()
        if name not in domains and relative_path not in DOMAIN_NAME_BASELINE
    )
    violations.extend(
        f"{relative_path} is on the domain name baseline but no longer exists or now names a domain; "
        "remove it from the baseline"
        for relative_path in DOMAIN_NAME_BASELINE
        if not (src_root / relative_path).exists() or locations.get(relative_path) in domains
    )
    violations.extend(_baseline_package_modules(src_root))
    return violations


# How many import statements outside each non-domain service package reach below
# its root. A package here is one DOMAINS.md gives no section, so the target shape
# dissolves it into the domains it names. The count may only fall, and a fall must
# be recorded here, which is how the dissolution is proved. This baseline counts
# rather than enumerates, because the enumeration runs to hundreds of entries and
# the number is what has to come down.
NON_DOMAIN_SERVICE_IMPORT_BASELINE: dict[str, int] = {
    "code_execution": 1,
    "tenancy": 66,
}


def _non_domain_service_packages(src_root: Path, domains: set[str]) -> list[str]:
    """The service-layer packages whose name is not a domain DOMAINS.md gives a section."""
    layer = src_root / SERVICE_SCOPE
    if not layer.is_dir():
        return []
    return sorted(
        entry.name
        for entry in layer.iterdir()
        if entry.is_dir() and (entry / "__init__.py").is_file() and entry.name not in domains
    )


def _below_root_imports(src_root: Path, package: str) -> int:
    """How many import statements outside a service package name a module below its root.

    The statement's own module decides it, not the names it binds: ``from pkg import Name``
    reaches the root and is allowed, while ``from pkg.module import Name`` reaches past it.
    ``_imported_modules`` cannot tell those apart, because it reports ``pkg.Name`` for the
    first, so the module is read here instead.
    """
    prefix = f"{SERVICE_SCOPE.replace('/', '.')}.{package}."
    inside = f"{SERVICE_SCOPE}/{package}/"
    counted = 0
    for relative_path, tree in _parsed_modules(src_root, "gateway"):
        if relative_path.startswith(inside):
            continue
        for node in _walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = node.module if node.level == 0 else _resolve_relative(node, src_root / relative_path, src_root)
                reaches = module is not None and module.startswith(prefix)
            elif isinstance(node, ast.Import):
                reaches = any(alias.name.startswith(prefix) for alias in node.names)
            else:
                continue
            if reaches:
                counted += 1
    return counted


def check_non_domain_service_imports(src_root: Path, domains: set[str]) -> list[str]:
    """Check each non-domain service package's below-root import count against its ceiling."""
    if not (src_root / SERVICE_SCOPE).is_dir():
        return []
    packages = _non_domain_service_packages(src_root, domains)
    violations: list[str] = []
    for package in packages:
        counted = _below_root_imports(src_root, package)
        ceiling = NON_DOMAIN_SERVICE_IMPORT_BASELINE.get(package)
        if ceiling is None and counted == 0:
            # Nothing reaches below this package's root, so it carries no debt to cap.
            continue
        if ceiling is None:
            violations.append(
                f"services/{package}/ is not a domain DOMAINS.md gives a section and has no import ceiling; "
                f"give it one of {counted}, or give the package a section"
            )
        elif counted > ceiling:
            violations.append(
                f"{counted} imports reach below services/{package}/, above its ceiling of {ceiling}; "
                f"import what services.{package} exports, or split the package into the domains DOMAINS.md names"
            )
        elif counted < ceiling:
            violations.append(
                f"only {counted} imports now reach below services/{package}/, under its ceiling of {ceiling}; "
                "lower the ceiling to that, so the removal cannot be spent again"
            )
    violations.extend(
        f"services/{package}/ has an import ceiling but is no longer a service package that is not a domain; "
        "remove its ceiling"
        for package in sorted(set(NON_DOMAIN_SERVICE_IMPORT_BASELINE) - set(packages))
    )
    return violations


COMPOSITION_ROOT_MODULE = "gateway/api/deps/__init__.py"
# How many definitions the composition root holds. It may only fall: the root is
# where a builder lands when nothing says otherwise, and over two days it took
# back three hundred lines of what a split had moved out. A fall must be recorded
# here, so the room made cannot be spent again. The count says nothing about where
# a builder belongs, which is a judgment no check can make.
COMPOSITION_ROOT_SIZE_BASELINE = 81


def _module_scope_statements(body: Iterable[ast.stmt]) -> Iterator[ast.stmt]:
    """Yield each statement that runs at module scope, descending through control flow but not into a new scope."""
    for node in body:
        yield node
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ExceptHandler | ast.match_case):
                yield from _module_scope_statements(child.body)
            elif isinstance(child, ast.stmt):
                yield from _module_scope_statements([child])


def _header_expressions(node: ast.AST) -> Iterator[ast.expr]:
    """Yield each expression of a definition that can bind a name in the scope the definition sits in.

    A decorator, a parameter default and a class base are evaluated where the definition
    runs, so an assignment expression in one binds in the surrounding scope. An annotation
    does the same on a Python that evaluates annotations eagerly.

    NOTE: A generic definition evaluates its bases and its annotations in the scope its type
    parameters open rather than the surrounding one. That needs no case of its own here,
    because Python rejects an assignment expression anywhere inside a type-parameter scope.
    """
    if isinstance(node, ast.ClassDef):
        yield from node.decorator_list
        yield from node.bases
        yield from (keyword.value for keyword in node.keywords)
        return
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        yield from node.decorator_list
        if node.returns is not None:
            yield node.returns
    elif not isinstance(node, ast.Lambda):
        return
    yield from node.args.defaults
    yield from (default for default in node.args.kw_defaults if default is not None)
    parameters = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, node.args.vararg, node.args.kwarg)
    yield from (one.annotation for one in parameters if one is not None and one.annotation is not None)


def _statement_bindings(node: ast.stmt) -> Iterator[str]:
    """Yield each name one statement binds in the scope it sits in, not counting what its own body binds.

    A name reaches this through a store-context ``ast.Name`` or a capture pattern, so a
    write to an attribute or a subscript binds nothing and the target of an ``except``
    clause does not either, which matches the clause unbinding it on the way out.

    NOTE: An import binds a name, but is excluded, because the root re-exports what its
    modules define and a re-export is not a definition.
    """
    if isinstance(node, ast.Import | ast.ImportFrom):
        return
    pending: list[ast.AST] = []
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        yield node.name
        pending.extend(_header_expressions(node))
    elif isinstance(node, ast.AnnAssign) and node.value is None:
        # An annotation with no value leaves a plain target unbound, while a subscript or
        # attribute target is still evaluated, as the annotation itself may be.
        pending.append(node.annotation)
        if not isinstance(node.target, ast.Name):
            pending.append(node.target)
    else:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.stmt):
                continue
            if isinstance(child, ast.match_case):
                pending.extend(part for part in (child.pattern, child.guard) if part is not None)
            else:
                pending.append(child)
    while pending:
        current = pending.pop()
        if isinstance(current, ast.Name) and isinstance(current.ctx, ast.Store):
            yield current.id
        elif isinstance(current, ast.MatchAs | ast.MatchStar) and current.name is not None:
            yield current.name
        elif isinstance(current, ast.MatchMapping) and current.rest is not None:
            yield current.rest
        if isinstance(current, ast.Lambda):
            pending.extend(_header_expressions(current))
            continue
        if isinstance(current, ast.comprehension):
            # The iteration variable belongs to the comprehension's own scope, while an
            # assignment expression anywhere in the clause binds in this one.
            pending.append(current.iter)
            pending.extend(current.ifs)
            continue
        pending.extend(child for child in ast.iter_child_nodes(current) if not isinstance(child, ast.stmt))


def _module_definitions(tree: ast.Module) -> int:
    """How many distinct names a module binds at its own scope, not counting its public surface list."""
    bound = {
        name for node in _module_scope_statements(tree.body) for name in _statement_bindings(node) if name != "__all__"
    }
    return len(bound)


def check_composition_root_size(src_root: Path) -> list[str]:
    """Check the composition root's definition count against its baseline."""
    module = src_root / COMPOSITION_ROOT_MODULE
    counted = 0
    if module.is_file():
        try:
            tree = ast.parse(module.read_text(encoding="utf-8"))
        except SyntaxError:
            return []
        counted = _module_definitions(tree)
    if counted > COMPOSITION_ROOT_SIZE_BASELINE:
        return [
            f"{COMPOSITION_ROOT_MODULE} holds {counted} definitions, above its baseline of "
            f"{COMPOSITION_ROOT_SIZE_BASELINE}; put the new one in the module of the domain whose "
            "work it does, which the root re-exports"
        ]
    if counted < COMPOSITION_ROOT_SIZE_BASELINE:
        return [
            f"{COMPOSITION_ROOT_MODULE} holds {counted} definitions, under its baseline of "
            f"{COMPOSITION_ROOT_SIZE_BASELINE}; lower the baseline to that, so the room made "
            "cannot be spent again"
        ]
    return []


REPOSITORY_SCOPE = "gateway/repositories"
SERVICE_BUILDERS = "gateway/api/deps/"


def _domain_packages(src_root: Path, layer: str, domains: set[str]) -> set[str]:
    """Return the name of each package in a layer that is named for a documented domain."""
    layer_root = src_root / layer
    if not layer_root.is_dir():
        return set()
    return {
        package.name
        for package in layer_root.iterdir()
        if package.name in domains and (package / "__init__.py").is_file()
    }


def _imported_domain(module: str, layer: str, packages: Container[str]) -> str | None:
    """Return the domain package of a layer that a module path lies in, or None if it lies in none."""
    prefix = layer.replace("/", ".") + "."
    if not module.startswith(prefix):
        return None
    package = module.removeprefix(prefix).split(".")[0]
    return package if package in packages else None


def _import_statements(tree: ast.Module, file_path: Path, src_root: Path) -> Iterator[tuple[int, list[str]]]:
    """Yield the line of each import statement in a module and the absolute module paths it pulls in."""
    for node in _walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            yield node.lineno, _imported_modules(node, file_path, src_root)


def _is_old_shape_service(relative_path: str, service_packages: set[str]) -> bool:
    """Return whether a module is service code outside every domain service package."""
    return relative_path.startswith(f"{SERVICE_SCOPE}/") and not any(
        relative_path.startswith(f"{SERVICE_SCOPE}/{package}/") for package in service_packages
    )


def _foreign_repository_import(modules: list[str], relative_path: str, repository_packages: set[str]) -> str | None:
    """Return the first of an import's modules that lies in another domain's repository package, or None."""
    for module in modules:
        domain = _imported_domain(module, REPOSITORY_SCOPE, repository_packages)
        if domain is not None and not relative_path.startswith(
            (f"{SERVICE_SCOPE}/{domain}/", f"{REPOSITORY_SCOPE}/{domain}/")
        ):
            return module
    return None


def check_repository_imports(src_root: Path, domains: set[str]) -> list[str]:
    """Check that only a domain's own packages and the service builders import its repositories.

    NOTE: Service code outside every domain package is skipped, because its path does not say which domain owns it.
    """
    repository_packages = _domain_packages(src_root, REPOSITORY_SCOPE, domains)
    service_packages = _domain_packages(src_root, SERVICE_SCOPE, domains)
    found: list[tuple[str, int, str]] = []
    for relative_path, tree in _parsed_modules(src_root, "gateway", exempt=(SERVICE_BUILDERS,)):
        if _is_old_shape_service(relative_path, service_packages):
            continue
        for line, modules in _import_statements(tree, src_root / relative_path, src_root):
            module = _foreign_repository_import(modules, relative_path, repository_packages)
            if module is not None:
                found.append((relative_path, line, module))
    return [
        f"{relative_path}:{line} imports {module}; only the domain's own service and repository packages and the "
        f"builders in {SERVICE_BUILDERS} import its repositories"
        for relative_path, line, module in sorted(found)
    ]


def _package_members(package_root: Path) -> set[str]:
    """Return the name of each module and subpackage directly inside a package, spelled as it is on disk.

    NOTE: A path test on a case-insensitive file system would match a class such as Mailer to mailer.py.
    """
    return {
        entry.stem if entry.is_file() else entry.name
        for entry in package_root.iterdir()
        if (entry.suffix == ".py" and entry.name != "__init__.py") or (entry / "__init__.py").is_file()
    }


def _below_root_service_import(modules: list[str], relative_path: str, members: dict[str, set[str]]) -> str | None:
    """Return the first of an import's modules that lies below another domain's service package root, or None."""
    for module in modules:
        domain = _imported_domain(module, SERVICE_SCOPE, members)
        if domain is None or relative_path.startswith(f"{SERVICE_SCOPE}/{domain}/"):
            continue
        package_root = f"{SERVICE_SCOPE.replace('/', '.')}.{domain}."
        if module.removeprefix(package_root).split(".")[0] in members[domain]:
            return module
    return None


def check_service_package_imports(src_root: Path, domains: set[str]) -> list[str]:
    """Check that code outside a domain service package imports only the package root."""
    members = {
        package: _package_members(src_root / SERVICE_SCOPE / package)
        for package in _domain_packages(src_root, SERVICE_SCOPE, domains)
    }
    found: list[tuple[str, int, str]] = []
    for relative_path, tree in _parsed_modules(src_root, "gateway"):
        for line, modules in _import_statements(tree, src_root / relative_path, src_root):
            module = _below_root_service_import(modules, relative_path, members)
            if module is not None:
                found.append((relative_path, line, module))
    return [
        f"{relative_path}:{line} imports {module}; code outside a domain imports what its service package root exports"
        for relative_path, line, module in sorted(found)
    ]


# The free functions and constants each service package root still exports. A root
# exports the one service and the types its public methods use (DOMAINS.md), so an
# entry here records debt rather than granting permission. The baseline only
# shrinks: a name that stops being exported fails the check until its entry goes.
SERVICE_ROOT_EXPORT_BASELINE: dict[str, tuple[str, ...]] = {
    "gateway/services/api_keys/": (
        "API_KEY_NO_USER_DETAIL",
        "API_KEY_VALIDATION_FAILED_DETAIL",
        "DEFAULT_ORGANIZATION_MAX_END_USERS",
        "END_USER_SETTINGS",
        "JWT_BEARER_GRANT",
        "MASTER_KEY_USER_REQUIRED_DETAIL",
        "USER_MISMATCH_DETAIL",
        "access_token_expiry",
        "admit_organization_key",
        "declared_secret_problem",
        "grant_names_organization",
        "is_access_token",
        "key_refusal",
        "match_federation_rules",
        "mint_access_token",
        "names_end_user",
        "operator_enable_refusal",
        "operator_max_end_users",
        "operator_set_active",
        "organization_key_changes",
        "read_access_token",
        "refuse_service_key_flag_change",
        "refuse_unusable_declared_secrets",
        "resolve_user_id",
        "rule_matches",
        "unverified_issuer",
    ),
    "gateway/services/budgets/": (
        "ZERO",
        "budget_window",
        "cadence_of",
        "check_path_external_id",
        "count_estimate",
        "end_user_fields",
        "estimate_abandoned_stream_usage",
        "estimate_cost",
        "estimate_output_tokens",
        "estimate_tokens",
        "get_budget_state",
        "hold_tool_call",
        "increase_reservation",
        "lock_workspace_for_scope",
        "period_window",
        "reconcile_reservation",
        "record_external_spend",
        "refund_reservation",
        "report_estimate",
        "rerank_estimate",
        "reserve_budget",
        "retime_ceilings_for_budget",
        "run_reservation_sweeper",
        "settle_abandoned_stream",
        "settle_cut_stream",
        "user_subject",
    ),
    "gateway/services/catalog/": (
        "apply_model_metadata",
        "build_organization_selectors",
        "build_selector_index",
        "catalog_model_type",
        "catalog_models",
        "common_price_unit",
        "current_selector_index",
        "dated_builds",
        "hide_alias_target",
        "load_catalog_metadata",
        "load_served_models_at_startup",
        "metadata_entry",
        "model_selector_for_slug",
        "model_type",
        "not_chat_detail",
        "not_embedding_detail",
        "offered_model_types",
        "offering_input_rate",
        "offering_model_type",
        "organization_offerings",
        "query_catalog",
        "read_engine_settings",
        "record_served_models",
        "reset_selector_index",
        "reset_served_models",
        "resolve_catalog_offerings",
        "resolve_catalog_selector",
        "resolve_undated_selector",
        "run_served_model_refresher",
        "served_context_window",
        "set_selector_index",
        "short_selector_for",
    ),
    "gateway/services/code_execution/": (
        "CONTAINER_AUTO",
        "CONTAINER_CLAIM_TTL_S",
        "CONTAINER_ID_PREFIX",
        "gateway_container_value",
        "names_provider_container",
        "new_container_id",
        "requested_container",
    ),
    "gateway/services/feedback/": ("new_feedback_rate_limiter",),
    "gateway/services/files/": ("run_file_sweeper",),
    "gateway/services/health_checks/": ("run_health_check_worker",),
    "gateway/services/identity/": ("exchange_sso_code",),
    "gateway/services/inference/": (
        "CONVERSATION_CACHE_KEY_FIELD",
        "EMBEDDINGS_BILLING",
        "EMPTY_COMPLETION_DETAIL",
        "ESTIMATED_VIDEO_SECONDS",
        "IMAGES_BILLING",
        "MODERATION_BILLING",
        "REASONING_ITEM_ID_PREFIX",
        "REASONING_SIGNATURE_PREFIX",
        "RERANK_BILLING",
        "UPSTREAM_USER_FIELD",
        "VIDEO_BILLING",
        "actor_user_id_for",
        "admit_deployment_paid",
        "aresponses_via_chat_completions",
        "audio_seconds",
        "billed_model",
        "bind_upstream_user",
        "call_messages",
        "call_responses",
        "chat_user_fields",
        "client_country",
        "close_decision_client",
        "configure_closed_models",
        "conversation_cache_key",
        "decision_body",
        "decision_provider_for",
        "deferred_charge",
        "describe_port_error",
        "embedding_usage",
        "end_user_identifier",
        "image_billing",
        "image_megapixels",
        "image_quantities",
        "image_usage",
        "is_chat_stream_cost_carrier",
        "is_empty_completion",
        "is_provider_billing_error",
        "is_provider_credential_rejection",
        "is_provider_cut",
        "is_retry_futile",
        "is_upstream_connect_failure",
        "is_upstream_request_fault",
        "is_upstream_stream_interrupted",
        "keep_claim_alive",
        "load_stored_country_database_at_startup",
        "messages_user_fields",
        "moderation_usage",
        "open_country_database",
        "organization_slot_key",
        "provider_failure",
        "reasoning_signature",
        "reported_charge",
        "request_country_gate",
        "request_decision",
        "require_choices",
        "rerank_usage",
        "reset_stored_country_database",
        "resolve_decision_provider",
        "responses_user_fields",
        "run_idempotency_sweeper",
        "run_stored_country_database_refresher",
        "serves_responses",
        "speech_billing",
        "speech_cost_headers",
        "speech_usage",
        "strip_gateway_minted_items",
        "transcription_billing",
        "transcription_usage",
        "upstream_body_messages",
        "upstream_error_message",
        "upstream_error_tag",
        "upstream_exception_chain",
        "upstream_exception_shape",
        "upstream_retry_after",
        "upstream_user_identifier",
        "usage_unreported",
        "uses_chat_completions_bridge",
        "video_usage",
        "with_responses_instance",
        "with_upstream_user",
    ),
    "gateway/services/mail/": (
        "normalized_address",
        "render_email",
        "sanitize_header_value",
        "select_transport",
    ),
    "gateway/services/pricing/": (
        "BUNDLED_SNAPSHOT_NAME",
        "MAX_RATE_PER_MILLION",
        "MAX_RESIDENT_GENERATIONS",
        "MEASURED_UNITS",
        "NO_FACTS",
        "PROVIDER_TOOL_LIST_PRICES",
        "UNIT_METER",
        "VIDEO_SECONDS",
        "active_generations",
        "active_timeline",
        "add_accepted_generation",
        "apply_rules",
        "billed_provider_searches",
        "billed_search_units",
        "bundled_catalog",
        "bundled_generation",
        "can_price",
        "charge_tool_calls",
        "charged_as_reported",
        "current_index",
        "estimate_settles",
        "estimate_slot_cost",
        "estimate_video_cost",
        "has_completion_meter",
        "invalid_rate_count",
        "load_bundled_index",
        "model_search_rate",
        "paid_by_the_deployment",
        "parse_rate",
        "price_completion",
        "price_slot",
        "price_usage",
        "price_video",
        "reported_video_cost",
        "request_rate",
        "reset_generations",
        "resolve_as_of",
        "resolve_rates",
        "search_rate",
        "select_generation",
        "set_accepted_generations",
        "slot_rate",
        "tool_rate_lookup",
        "validated_units",
        "video_rate",
    ),
    "gateway/services/providers/": (
        "PLATFORM_PROVIDER_NAME",
        "acompletion",
        "amessages",
        "aresponses",
        "cached_owned_endpoint",
        "dispatch_on_hosted_credential",
        "ensure_hosted_country",
        "ensure_provider_country",
        "hosted_credential_for",
        "hosted_implementation",
        "hosted_models_for",
        "last4",
        "load_hosted_names_at_startup",
        "load_provider_endpoints_at_startup",
        "load_workspace_hosted_access_at_startup",
        "missing_provider_credential",
        "narrow_hosted_models",
        "new_platform_connect_rate_limiter",
        "normalize_api_base",
        "organization_to_serve",
        "owned_endpoint_http_client",
        "owned_endpoint_sdk_client",
        "provider_for",
        "public_api_base",
        "refresh_provider_endpoint_cache",
        "refresh_workspace_hosted_access_cache",
        "refuse_unsafe_configured_endpoints",
        "reset_hosted_name_index",
        "reset_provider_endpoint_cache",
        "reset_workspace_hosted_access_cache",
        "run_catalog_updater",
        "run_hosted_name_refresher",
        "run_provider_endpoint_refresher",
        "run_workspace_hosted_access_refresher",
        "serve_on_hosted_provider",
        "unpriced_model_refusal",
        "workspace_may_use_hosted",
        "workspace_requires_zero_data_retention",
    ),
    "gateway/services/rate_limits/": (
        "load_rate_limit_rules_at_startup",
        "run_rate_limit_refresher",
    ),
    "gateway/services/routing/": (
        "FALLBACK_WINDOW",
        "HOLD_INPUT_TOKENS",
        "HOLD_OUTPUT_TOKENS",
        "PRIORITY_BACKEND",
        "ROUTER_LABEL",
        "ROUTER_LABEL_MODEL",
        "ROUTER_LABEL_PROVIDER",
        "WEIGHTED_BACKEND",
        "active_agent_recommender",
        "apply_agent_recommenders",
        "backend_is_priority",
        "backend_is_weighted",
        "build_decision_request",
        "candidates_for",
        "check_recommender",
        "clear_router_backend_cache",
        "compile_catalog_plan",
        "compile_policy",
        "decide_ordering",
        "explain_router_ordering",
        "get_router_backend",
        "known_backends",
        "load_agent_recommenders_at_startup",
        "needs_budget_state",
        "preferred_region",
        "recommendation_from_decision",
        "refresh_agent_recommenders",
        "reset_agent_recommenders",
        "run_agent_recommender_refresher",
        "selection_consults_router",
    ),
    "gateway/services/tenancy/": (
        "describe_caller",
        "ensure_bootstrap_identity",
        "forget_unproven_access",
        "render_password_reset_email",
        "report_new_account",
        "report_sign_in",
        "sso_blocks_membership",
        "sso_would_block_membership",
        "unverified_identity_is_claimable",
        "update_avatar_face",
        "update_full_name",
    ),
    "gateway/services/tools/": (
        "BUILTIN_TOOLS",
        "CHARS_PER_TOKEN",
        "CODE_EXECUTION_HEADER",
        "CODE_EXECUTION_TOOL",
        "CODE_INTERPRETER_CALL_ID_PREFIX",
        "CONTAINER_GONE_DETAIL_TEMPLATE",
        "DEFAULT_MAX_RESULTS",
        "DEFAULT_MAX_TOKENS_PER_PAGE",
        "DIRECT_DEFAULT_MAX_RESULTS",
        "MAX_TOOL_ITERATIONS_CAP",
        "MAX_USES_EXCEEDED_ERROR",
        "NO_WEB_TOOLS",
        "OTARI_TOOL_CALLS_FIELD",
        "SANDBOX_KEY_ENV",
        "SERVER_TOOL_USE_ID_PREFIX",
        "WEB_FETCH_HEADER",
        "WEB_FETCH_TOOL_NAME",
        "WEB_RETRIEVAL_RESULT_MAX_BYTES",
        "WEB_SEARCH_CALL_ID_PREFIX",
        "WEB_SEARCH_HEADER",
        "WEB_SEARCH_NATIVE_TYPE_PREFIX",
        "WEB_SEARCH_PURPOSE_HINT",
        "WEB_SEARCH_TOOL_NAME",
        "admit_mcp_servers",
        "admit_web_access",
        "admitted_tools",
        "apply_web_access_policy",
        "build_web_fetch_backend",
        "build_web_provider_client",
        "build_web_search_backends",
        "builtin_fetch_resolved",
        "check_test_input",
        "clear_sandbox_api_key",
        "code_execution_declaration_forms",
        "configured_tools_to_price",
        "decide_candidate_tools",
        "decide_code_executor",
        "declare_code_execution",
        "declares_code_execution",
        "declares_provider_mcp",
        "deployment_tool_rate_keys",
        "enriching_fetch_tool",
        "enrichment_for",
        "extract_code_execution_tool",
        "extract_web_tools",
        "fetch_resolves",
        "filter_hits_by_domain",
        "first_provider_code_execution_tool",
        "is_capped_call",
        "load_sandbox_credentials_at_startup",
        "mcp_entry",
        "native_code_execution_dialect",
        "native_rendering",
        "owning_backend",
        "page_budget_chars",
        "parse_code_execution_header",
        "pick_direct_fetch_instance",
        "pick_direct_search_instance",
        "provider_attempt_kwargs",
        "provider_runs_code_natively",
        "provider_tools",
        "provider_web_searches",
        "read_web_declarations",
        "read_web_fetch_max_uses",
        "read_web_search_max_uses",
        "refuse_shadowed_builtin_tools",
        "register_builtin_fetcher",
        "reset_sandbox_credential_cache",
        "reset_search_tool_cache",
        "resolve_code_executor_preference",
        "resolve_direct_fetch",
        "resolve_direct_search",
        "resolve_fetch",
        "resolve_in_loop_search",
        "resolve_search",
        "retargeted_tool_choice",
        "run_connection_test",
        "run_direct_fetch",
        "run_direct_search",
        "run_sandbox_credential_refresher",
        "run_search_tool_refresher",
        "sandbox_api_key",
        "sandbox_credential_status",
        "screened_backend",
        "search_provider_catalog",
        "search_resolves",
        "store_sandbox_api_key",
        "tools_to_price",
        "unfunded_tool_detail",
        "unfunded_tools",
        "unpriced_direct_fetch_detail",
        "unpriced_direct_search_detail",
        "unpriced_tool_detail",
        "validate_web_declarations",
        "warn_about_legacy_search_settings",
        "warn_about_tool_instances",
        "web_access_disabled_refusal",
        "web_fetch_tool_definition",
        "web_search_configured",
        "web_search_declaration_forms",
        "web_search_intercept_enabled",
        "web_search_max_results_baseline",
        "web_search_tool_definition",
        "with_native_code_execution_tool",
        "with_provider_web_searches",
        "with_typed_code_execution_tool",
        "without_otari_tool_calls",
    ),
    "gateway/services/traces/": (
        "CACHE_WRITE_ATTRIBUTES",
        "CLAUDE_CODE_USAGE_SOURCE",
        "HOOK_SCOPE",
        "HOOK_USAGE_SOURCE",
        "MAX_SPANS_PER_EXPORT",
        "cache_in_input",
        "context_of",
        "gate_usage_event_id",
        "identifier_or_none",
        "is_subagent",
        "otlp_sessions",
        "priced_requests",
        "project_otlp_spans",
        "read_context",
        "read_turn",
        "read_turn_content",
        "record_otlp_export",
        "record_priced_requests",
        "resolve_session",
        "run_trace_retention",
    ),
    "gateway/services/usage_and_telemetry/": (
        "MAX_SERIES_POINTS",
        "SERIES_TOP_N",
        "dense_series",
        "error_class_for",
        "parse_tag_filters",
        "resolve_window",
    ),
}


def _declared_all(tree: ast.Module) -> list[str] | None:
    """Return the names a module's ``__all__`` lists, or None where it declares none."""
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not any(
            isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
        ):
            continue
        if isinstance(node.value, ast.List | ast.Tuple):
            return [
                element.value
                for element in node.value.elts
                if isinstance(element, ast.Constant) and isinstance(element.value, str)
            ]
    return None


def _bound_names(tree: ast.Module) -> set[str]:
    """Return the public names a module binds at its top level, by import or by definition."""
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            names.update(alias.asname or alias.name for alias in node.names if alias.name != "*")
        elif isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            names.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.Assign):
            names.update(target.id for target in node.targets if isinstance(target, ast.Name))
    return {name for name in names if not name.startswith("_")}


def _offered_names(tree: ast.Module, file_path: Path, src_root: Path) -> set[str]:
    """Return the names a package root offers a caller, including those a star import binds.

    NOTE: ``__all__`` governs a star import alone, so a name the root binds and
    leaves out of it is still importable and is offered just the same.
    """
    starred = {name for module in _star_modules(tree, file_path, src_root) for name in _star_names(module, src_root)}
    return _bound_names(tree) | set(_declared_all(tree) or ()) | starred


def _import_sources(tree: ast.Module, file_path: Path, src_root: Path) -> dict[str, tuple[str, str]]:
    """Return each name a module binds by import, mapped to the module and the name it is defined under there."""
    sources: dict[str, tuple[str, str]] = {}
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom):
            continue
        module = node.module if node.level == 0 else _resolve_relative(node, file_path, src_root)
        if module is None:
            continue
        for alias in node.names:
            if alias.name != "*":
                sources[alias.asname or alias.name] = (module, alias.name)
    return sources


def _star_modules(tree: ast.Module, file_path: Path, src_root: Path) -> list[str]:
    """Return the modules a module star-imports from."""
    modules: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom) or not any(alias.name == "*" for alias in node.names):
            continue
        module = node.module if node.level == 0 else _resolve_relative(node, file_path, src_root)
        if module is not None:
            modules.append(module)
    return modules


def _star_names(module: str, src_root: Path, seen: frozenset[str] = frozenset()) -> set[str]:
    """Return the names ``from module import *`` binds: its ``__all__``, or else every public name it binds."""
    file_path = _module_file(module, src_root)
    if module in seen or file_path is None:
        return set()
    tree = ast.parse(file_path.read_text())
    declared = _declared_all(tree)
    if declared is not None:
        return set(declared)
    names = _bound_names(tree)
    for inner in _star_modules(tree, file_path, src_root):
        names |= _star_names(inner, src_root, seen | {module})
    return names


def _module_file(module: str, src_root: Path) -> Path | None:
    """Return the file a dotted module path names, whether it is a module or a package."""
    relative = Path(module.replace(".", "/"))
    candidates = (src_root / relative.with_suffix(".py"), src_root / relative / "__init__.py")
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _assigns_constant(node: ast.stmt, name: str) -> bool:
    """Return whether a statement assigns ``name`` as an upper-case module constant, annotated or not."""
    if not name.isupper():
        return False
    if isinstance(node, ast.AnnAssign):
        return isinstance(node.target, ast.Name) and node.target.id == name
    return isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == name for target in node.targets
    )


def _definition_kind(
    module: str, name: str, src_root: Path, seen: frozenset[tuple[str, str]] = frozenset()
) -> str | None:
    """Return whether ``name`` is a function or an upper-case constant, following re-exports to its definition.

    NOTE: A name this cannot resolve to a definition under ``src_root`` returns
    None, so an export it cannot classify is left alone rather than guessed at.
    """
    if (module, name) in seen:
        return None
    file_path = _module_file(module, src_root)
    if file_path is None:
        return None
    tree = ast.parse(file_path.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == name:
            return "function"
        if _assigns_constant(node, name):
            return "constant"
    source = _import_sources(tree, file_path, src_root).get(name)
    if source is not None:
        return _definition_kind(*source, src_root, seen | {(module, name)})
    for starred in _star_modules(tree, file_path, src_root):
        if name in _star_names(starred, src_root):
            kind = _definition_kind(starred, name, src_root, seen | {(module, name)})
            if kind is not None:
                return kind
    return None


def check_service_root_exports(src_root: Path) -> list[str]:
    """Check that no service package root offers a free function or a constant beyond its baseline."""
    scope_root = src_root / SERVICE_SCOPE
    exported: dict[str, set[str]] = {}
    violations: list[str] = []
    packages = (
        sorted(path for path in scope_root.iterdir() if (path / "__init__.py").is_file()) if scope_root.is_dir() else []
    )
    for package in packages:
        key = f"{package.relative_to(src_root).as_posix()}/"
        init = package / "__init__.py"
        tree = ast.parse(init.read_text())
        module = package.relative_to(src_root).as_posix().replace("/", ".")
        offered = _offered_names(tree, init, src_root)
        exported[key] = {name for name in offered if _definition_kind(module, name, src_root) is not None}
        violations.extend(
            f"{key}__init__.py exports {name}, which is neither the service nor a type its public methods use; "
            f"make it a method on what owns it, move it below the domain, or stop exporting it"
            for name in sorted(exported[key] - set(SERVICE_ROOT_EXPORT_BASELINE.get(key, ())))
        )
    violations.extend(
        f"{key} is on the service root export baseline but no longer exports {name}; remove it from the baseline"
        for key, names in SERVICE_ROOT_EXPORT_BASELINE.items()
        for name in sorted(set(names) - exported.get(key, set()))
    )
    return violations


IMPORT_CYCLE_SCOPE = "gateway"


TYPE_CHECKING_NAMES = ("TYPE_CHECKING", "typing.TYPE_CHECKING")


def _guards_type_checking(test: ast.expr) -> bool:
    """Whether an if guards a block that only a type checker reads."""
    return _dotted_name(test) in TYPE_CHECKING_NAMES


def _executed_imports(tree: ast.Module) -> Iterator[ast.Import | ast.ImportFrom]:
    """Every import that runs when the module is imported.

    Descends into the blocks that run as the module body does, an if, a try, a with or a loop,
    and not into a function or class body, which runs when it is called, nor into a
    ``TYPE_CHECKING`` guard, which never runs. Deferring an import is how a cycle is broken,
    so reading a deferred one as a dependency would refuse the fix.
    """
    pending: list[ast.stmt] = list(tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Import | ast.ImportFrom):
            yield node
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        elif isinstance(node, ast.If) and _guards_type_checking(node.test):
            pending.extend(node.orelse)
        else:
            pending.extend(getattr(node, "body", []))
            pending.extend(getattr(node, "orelse", []))
            pending.extend(getattr(node, "finalbody", []))
            pending.extend(statement for handler in getattr(node, "handlers", []) for statement in handler.body)


def _namespace_read(node: ast.Import | ast.ImportFrom, targets: list[str], modules: set[str]) -> str | None:
    """The module an import statement reads a plain name out of, or None when it reads none.

    ``from pkg import name`` waits for ``pkg`` to bind ``name``, while ``from pkg import submodule``
    waits only for the submodule, because the import system loads it when the attribute is missing.
    """
    if not isinstance(node, ast.ImportFrom) or not targets:
        return None
    base = targets[0]
    return base if any(f"{base}.{alias.name}" not in modules for alias in node.names) else None


def _import_graph(src_root: Path) -> dict[str, set[str]]:
    """Each module under the scope and the modules it waits for when it is itself imported.

    NOTE: only the imports that run when the module is imported are read, which
    :func:`_executed_imports` decides.
    """
    files = [f for f in sorted((src_root / IMPORT_CYCLE_SCOPE).rglob("*.py")) if "__pycache__" not in f.parts]
    modules = {_module_name(f.relative_to(src_root).as_posix()) for f in files}
    graph: dict[str, set[str]] = {}
    for file_path in files:
        name = _module_name(file_path.relative_to(src_root).as_posix())
        try:
            tree = _parsed(file_path.read_text(encoding="utf-8"), str(file_path))
        except SyntaxError:
            continue
        imported: set[str] = set()
        for node in _executed_imports(tree):
            targets = _imported_modules(node, file_path, src_root)
            read = _namespace_read(node, targets, modules)
            for module in targets:
                # Importing a.b.c runs a, then a.b, then a.b.c, so each package above it is an edge too.
                parts = module.split(".")
                for candidate in (".".join(parts[: i + 1]) for i in range(len(parts))):
                    if candidate not in modules or candidate == name:
                        continue
                    # A module's own package is already running when the module's body does, so passing
                    # through it waits for nothing. Reading a name out of it waits for the rest of it.
                    if name.startswith(f"{candidate}.") and candidate != read:
                        continue
                    imported.add(candidate)
        graph[name] = imported
    return graph


def _reachable(graph: dict[str, set[str]], start: str) -> set[str]:
    """Every module reachable from ``start`` by following imports."""
    seen: set[str] = set()
    stack = [start]
    while stack:
        for module in graph.get(stack.pop(), ()):
            if module not in seen:
                seen.add(module)
                stack.append(module)
    return seen


def _cycle_groups(graph: dict[str, set[str]]) -> list[list[str]]:
    """The modules that import themselves back, grouped so each group is one cycle."""
    reachable = {module: _reachable(graph, module) for module in graph}
    on_cycle = [module for module in graph if module in reachable[module]]
    groups: list[list[str]] = []
    placed: set[str] = set()
    for module in sorted(on_cycle):
        if module in placed:
            continue
        group = sorted({other for other in on_cycle if other in reachable[module] and module in reachable[other]})
        placed.update(group)
        groups.append(group)
    return groups


def check_import_cycles(src_root: Path) -> list[str]:
    """Check that no import cycle runs between modules that must each finish loading before the other.

    A module waits for every module it reads a plain name out of, and for every package it loads on
    the way to one, except its own packages, which are already running when its body does. Python
    refuses a cycle of those waits with a partially initialized module.
    """
    return [
        f"{', '.join(group)} import each other; no module in the cycle finishes loading "
        f"before another needs a name from it"
        for group in _cycle_groups(_import_graph(src_root))
    ]


MODELS_SCOPE = "gateway/models"
TABLE_ATTRIBUTES = ("__table__", "__tablename__")
TYPE_ALIAS = ("TypeAlias", "typing.TypeAlias", "typing_extensions.TypeAlias")
ANNOTATED = ("Annotated", "typing.Annotated", "typing_extensions.Annotated")


def _annotated_type(node: ast.Assign, bindings: dict[str, str]) -> ast.expr | None:
    """The type ``Annotated[T, ...]`` names in an assignment, or None where the value is not one.

    NOTE: only the type is returned. The metadata beside it runs when the module loads, so it
    stays subject to every rule a type position is exempt from.
    """
    if not isinstance(node.value, ast.Subscript):
        return None
    dotted = _dotted_name(node.value.value) or ""
    head, _, rest = dotted.partition(".")
    target = bindings.get(head)
    resolved = (f"{target}.{rest}" if rest else target) if target is not None else dotted
    if resolved not in ANNOTATED:
        return None
    arguments = node.value.slice
    return arguments.elts[0] if isinstance(arguments, ast.Tuple) and arguments.elts else arguments


TYPE_CHECKS = ("isinstance", "issubclass")
TYPING_CASTS = ("typing.cast", "typing_extensions.cast")


class ModelAccess(TypedDict):
    """Each field names modules that may use one ORM model: its repository, and the others that still do."""

    repository: str | None
    baseline: tuple[str, ...]


# The map has an entry for each ORM model, keyed by its import path.
# Its repository is the one module that may construct or query the model,
# or None where no repository holds its queries yet.
# Its baseline names the other modules that still use the model, and a baseline only shrinks.
MODEL_ACCESS: dict[str, ModelAccess] = {
    "gateway.models.api_keys.APIKey": {
        "repository": "gateway/repositories/api_keys/api_key_repository.py",
        "baseline": (
            "gateway/api/routes/batches.py",
            "gateway/api/routes/catalog.py",
            "gateway/api/routes/keys.py",
            "gateway/api/routes/organization_keys.py",
            "gateway/api/routes/users.py",
            "gateway/repositories/overview/overview_repository.py",
            "gateway/repositories/users_repository.py",
            "gateway/services/bootstrap_service.py",
            "gateway/services/tenancy/workspace_activation_service.py",
            "gateway/services/workspace_scope.py",
        ),
    },
    "gateway.models.api_keys.APIKeyFederationRule": {
        "repository": "gateway/repositories/api_keys/federation_rule_repository.py",
        "baseline": (),
    },
    "gateway.models.catalog.ModelMetadataOverride": {
        "repository": "gateway/repositories/catalog/model_metadata_override_repository.py",
        "baseline": (),
    },
    "gateway.models.catalog.ServedModel": {
        "repository": "gateway/repositories/catalog/served_model_repository.py",
        "baseline": (),
    },
    "gateway.models.budgets.Budget": {
        "repository": "gateway/repositories/budgets/budget_repository.py",
        "baseline": (
            "gateway/api/routes/budgets.py",
            "gateway/api/routes/users.py",
            "gateway/repositories/budgets/scoped_budget_repository.py",
            "gateway/repositories/overview/overview_repository.py",
            "gateway/repositories/tenancy/organization_member_repository.py",
            "gateway/services/budgets/_organization_surface.py",
            "gateway/services/budgets/_reservations.py",
        ),
    },
    "gateway.models.budgets.BudgetReservation": {
        "repository": "gateway/repositories/budgets/reservation_repository.py",
        "baseline": (),
    },
    "gateway.models.budgets.BudgetReservationScope": {
        "repository": "gateway/repositories/budgets/reservation_repository.py",
        "baseline": (),
    },
    "gateway.models.budgets.BudgetResetLog": {
        "repository": "gateway/repositories/budgets/budget_repository.py",
        "baseline": (
            "gateway/api/routes/budgets.py",
            "gateway/services/budgets/_reservations.py",
        ),
    },
    "gateway.models.budgets.ScopedBudget": {
        "repository": "gateway/repositories/budgets/scoped_budget_repository.py",
        "baseline": (
            "gateway/repositories/overview/overview_repository.py",
            "gateway/repositories/tenancy/organization_member_repository.py",
            "gateway/services/budgets/_member_policies.py",
            "gateway/services/budgets/_organization_surface.py",
            "gateway/services/budgets/_retiming.py",
        ),
    },
    "gateway.models.budgets.WorkspaceBudgetDefault": {
        "repository": "gateway/repositories/budgets/workspace_budget_default_repository.py",
        "baseline": ("gateway/services/budgets/_member_policies.py",),
    },
    "gateway.models.files.FileObject": {
        "repository": "gateway/repositories/files/file_repository.py",
        "baseline": ("gateway/services/files/_service.py",),
    },
    "gateway.models.files.FileProviderCopy": {
        "repository": "gateway/repositories/files/file_provider_copy_repository.py",
        "baseline": ("gateway/services/files/_provider_uploads.py",),
    },
    "gateway.models.guardrails.OrganizationGuardrail": {
        "repository": None,
        "baseline": (
            "gateway/repositories/tenancy/organization_guardrail_definition_repository.py",
            "gateway/services/tenancy/organization_guardrail_service.py",
        ),
    },
    "gateway.models.guardrails.OrganizationGuardrailDefinition": {
        "repository": "gateway/repositories/tenancy/organization_guardrail_definition_repository.py",
        "baseline": (
            "gateway/services/tenancy/organization_guardrail_definition_service.py",
            "gateway/services/tenancy/organization_guardrail_service.py",
        ),
    },
    "gateway.models.guardrails.OrganizationGuardrailWorkspace": {
        "repository": None,
        "baseline": ("gateway/services/tenancy/organization_guardrail_service.py",),
    },
    "gateway.models.identity.BlockedEmail": {
        "repository": "gateway/repositories/identity/blocked_email_repository.py",
        "baseline": (),
    },
    "gateway.models.identity.ErasedAccount": {
        "repository": "gateway/repositories/identity/erased_account_repository.py",
        "baseline": (),
    },
    "gateway.models.identity.OAuthAppGrant": {
        "repository": "gateway/repositories/identity/oauth_app_grant_repository.py",
        "baseline": (),
    },
    "gateway.models.identity.OAuthDynamicClient": {
        "repository": "gateway/repositories/identity/oauth_dynamic_client_repository.py",
        "baseline": (),
    },
    "gateway.models.identity.OAuthIdentityLink": {
        "repository": "gateway/repositories/identity/oauth_identity_link_repository.py",
        "baseline": (),
    },
    "gateway.models.identity.PersonalAccessToken": {
        "repository": "gateway/repositories/identity/personal_access_token_repository.py",
        "baseline": (),
    },
    "gateway.models.identity.OIDCConnection": {
        "repository": "gateway/repositories/identity/oidc_connection_repository.py",
        "baseline": (),
    },
    "gateway.models.inference.BatchRecord": {
        "repository": "gateway/repositories/inference/batch_repository.py",
        "baseline": ("gateway/services/batch_service.py",),
    },
    "gateway.models.inference.IdempotencyRecord": {
        "repository": "gateway/repositories/inference/idempotency_repository.py",
        "baseline": (),
    },
    "gateway.models.inference.StoredCountryDatabase": {
        "repository": "gateway/repositories/inference/country_database_repository.py",
        "baseline": (),
    },
    "gateway.models.inference.VideoJobRecord": {
        "repository": "gateway/repositories/inference/video_job_repository.py",
        "baseline": (),
    },
    "gateway.models.organizations.OrganizationInvitation": {
        "repository": "gateway/repositories/organizations/organization_invitation_repository.py",
        "baseline": (),
    },
    "gateway.models.organizations.OrganizationMembershipOrigin": {
        "repository": "gateway/repositories/organizations/membership_origin_repository.py",
        "baseline": (),
    },
    "gateway.models.platform.RuntimeSetting": {
        "repository": "gateway/repositories/organizations/bootstrap_marker_repository.py",
        "baseline": (
            "gateway/services/dashboard_session_service.py",
            "gateway/services/maintenance_mode_service.py",
            "gateway/services/master_key_service.py",
            "gateway/services/runtime_settings_service.py",
            "gateway/services/tenancy/provisioning_service.py",
            "gateway/services/tool_settings_service.py",
        ),
    },
    "gateway.models.playground.PlaygroundComparison": {
        "repository": None,
        "baseline": ("gateway/services/playground_service.py",),
    },
    "gateway.models.playground.PlaygroundConsent": {
        "repository": None,
        "baseline": ("gateway/services/playground_service.py",),
    },
    "gateway.models.playground.PlaygroundConversation": {
        "repository": None,
        "baseline": ("gateway/services/playground_service.py",),
    },
    "gateway.models.playground.PlaygroundFavoriteModel": {
        "repository": None,
        "baseline": ("gateway/services/playground_service.py",),
    },
    "gateway.models.playground.PlaygroundMessage": {
        "repository": None,
        "baseline": ("gateway/services/playground_service.py",),
    },
    "gateway.models.pricing.ModelPricing": {
        "repository": "gateway/repositories/pricing/model_pricing_repository.py",
        "baseline": (
            "gateway/api/routes/pricing.py",
            "gateway/repositories/pricing/organization_model_pricing_repository.py",
            "gateway/services/external_usage_service.py",
            "gateway/services/merged_catalog_service.py",
            "gateway/services/pricing_init_service.py",
            "gateway/services/pricing_service.py",
            "gateway/services/usage_admin_service.py",
        ),
    },
    "gateway.models.pricing.OrganizationModelPricing": {
        "repository": "gateway/repositories/pricing/organization_model_pricing_repository.py",
        "baseline": (
            "gateway/services/organization_pricing_service.py",
            "gateway/services/pricing_service.py",
            "gateway/services/providers/_org_provider_model_service.py",
        ),
    },
    "gateway.models.pricing.PricingSnapshot": {
        "repository": None,
        "baseline": (
            "gateway/api/routes/catalog.py",
            "gateway/services/pricing_refresh_service.py",
        ),
    },
    "gateway.models.pricing.PricingSnapshotHistory": {
        "repository": None,
        "baseline": ("gateway/services/pricing_refresh_service.py",),
    },
    "gateway.models.provider_keys.OrgProviderKey": {
        "repository": "gateway/repositories/tenancy/org_provider_key_repository.py",
        "baseline": ("gateway/services/tenancy/org_provider_key_service.py",),
    },
    "gateway.models.provider_keys.OrgProviderKeyModel": {
        "repository": "gateway/repositories/providers/org_provider_key_model_repository.py",
        "baseline": ("gateway/services/providers/_org_provider_model_service.py",),
    },
    "gateway.models.provider_keys.WorkspaceProviderKeyOverride": {
        "repository": "gateway/repositories/tenancy/org_provider_key_repository.py",
        "baseline": ("gateway/services/tenancy/org_provider_key_service.py",),
    },
    "gateway.models.provider_keys.WorkspaceProviderModelRestriction": {
        "repository": "gateway/repositories/tenancy/org_provider_key_repository.py",
        "baseline": ("gateway/services/tenancy/org_provider_key_service.py",),
    },
    "gateway.models.providers.ConfiguredProviderImport": {
        "repository": "gateway/repositories/providers/hosted_provider_repository.py",
        "baseline": (),
    },
    "gateway.models.providers.HostedProvider": {
        "repository": "gateway/repositories/providers/hosted_provider_repository.py",
        "baseline": (),
    },
    "gateway.models.providers.HostedProviderRegion": {
        "repository": "gateway/repositories/providers/hosted_provider_region_repository.py",
        "baseline": (),
    },
    "gateway.models.providers.HostedProviderModel": {
        "repository": "gateway/repositories/providers/hosted_provider_repository.py",
        "baseline": (),
    },
    "gateway.models.providers.HostedProviderDisabledVendor": {
        "repository": "gateway/repositories/providers/hosted_provider_repository.py",
        "baseline": (),
    },
    "gateway.models.providers.PlatformConnectAttempt": {
        "repository": "gateway/repositories/providers/platform_connect_repository.py",
        "baseline": (),
    },
    "gateway.models.providers.ModelAlias": {
        "repository": None,
        "baseline": (
            "gateway/api/routes/aliases.py",
            "gateway/api/routes/organization_routing.py",
            "gateway/services/alias_service.py",
        ),
    },
    "gateway.models.providers.ProviderCredential": {
        "repository": "gateway/repositories/providers/hosted_provider_repository.py",
        "baseline": (),
    },
    "gateway.models.health_checks.HealthCheckRecovery": {
        "repository": "gateway/repositories/health_checks/health_check_recovery_repository.py",
        "baseline": (),
    },
    "gateway.models.health_checks.HealthCheckResult": {
        "repository": "gateway/repositories/health_checks/health_check_result_repository.py",
        "baseline": (),
    },
    "gateway.models.health_checks.HealthCheckRun": {
        "repository": "gateway/repositories/health_checks/health_check_run_repository.py",
        "baseline": (),
    },
    "gateway.models.health_checks.HealthCheckSettings": {
        "repository": "gateway/repositories/health_checks/health_check_settings_repository.py",
        "baseline": (),
    },
    "gateway.models.mcp_catalog.McpCatalogServer": {
        "repository": "gateway/repositories/mcp_catalog/mcp_catalog_server_repository.py",
        "baseline": (),
    },
    "gateway.models.mcp_catalog.McpCatalogSyncState": {
        "repository": "gateway/repositories/mcp_catalog/mcp_catalog_sync_state_repository.py",
        "baseline": (),
    },
    "gateway.models.mcp_catalog.McpLogo": {
        "repository": "gateway/repositories/mcp_catalog/mcp_logo_repository.py",
        "baseline": (),
    },
    "gateway.models.update_check.UpdateCheckState": {
        "repository": "gateway/repositories/update_check/update_check_state_repository.py",
        "baseline": (),
    },
    "gateway.models.providers.ProviderEndpoint": {
        "repository": "gateway/repositories/providers/provider_endpoint_repository.py",
        "baseline": (),
    },
    "gateway.models.providers.WorkspaceHostedProviderAccess": {
        "repository": "gateway/repositories/providers/workspace_hosted_access_repository.py",
        "baseline": (),
    },
    "gateway.models.providers.WorkspaceProviderPolicy": {
        "repository": "gateway/repositories/providers/workspace_hosted_access_repository.py",
        "baseline": (),
    },
    "gateway.models.rate_limits.StoredRateLimitRule": {
        "repository": "gateway/repositories/rate_limits/rate_limit_rule_repository.py",
        "baseline": ("gateway/services/rate_limits/_service.py",),
    },
    "gateway.models.routing.AgentRecommender": {
        "repository": "gateway/repositories/routing/agent_recommender_repository.py",
        "baseline": (),
    },
    "gateway.models.routing.SubagentDecision": {
        "repository": "gateway/repositories/routing/subagent_decision_repository.py",
        "baseline": (),
    },
    "gateway.models.routing.RoutingPolicy": {
        "repository": "gateway/repositories/routing/routing_policy_repository.py",
        "baseline": (
            "gateway/api/routes/organization_routing.py",
            "gateway/api/routes/routing.py",
            "gateway/services/policy_store.py",
        ),
    },
    "gateway.models.tenancy.DashboardSession": {
        "repository": "gateway/repositories/identity/dashboard_session_repository.py",
        "baseline": ("gateway/services/dashboard_session_service.py",),
    },
    "gateway.models.tenancy.Invitation": {
        "repository": "gateway/repositories/tenancy/invitation_repository.py",
        "baseline": (),
    },
    "gateway.models.tenancy.OAuthPendingState": {
        "repository": "gateway/repositories/identity/oauth_pending_state_repository.py",
        "baseline": (),
    },
    "gateway.models.tenancy.Organization": {
        "repository": "gateway/repositories/tenancy/organization_repository.py",
        "baseline": (
            "gateway/repositories/tenancy/invitation_repository.py",
            "gateway/repositories/tenancy/organization_member_repository.py",
            "gateway/services/tenancy/provisioning_service.py",
            "gateway/services/workspace_scope.py",
        ),
    },
    "gateway.models.tenancy.OrganizationDomain": {
        "repository": "gateway/repositories/tenancy/organization_domain_repository.py",
        "baseline": (),
    },
    "gateway.models.tenancy.OrganizationMember": {
        "repository": "gateway/repositories/tenancy/organization_member_repository.py",
        "baseline": (
            "gateway/repositories/tenancy/invitation_repository.py",
            "gateway/repositories/users_repository.py",
            "gateway/services/budgets/_scoped_enforcement.py",
        ),
    },
    "gateway.models.tenancy.User": {
        "repository": "gateway/repositories/tenancy/user_repository.py",
        "baseline": (
            "gateway/repositories/tenancy/organization_member_repository.py",
            "gateway/repositories/tenancy/workspace_repository.py",
            "gateway/services/dashboard_session_service.py",
            "gateway/services/tenancy/webauthn_service.py",
        ),
    },
    "gateway.models.tenancy.WebAuthnChallenge": {
        "repository": None,
        "baseline": ("gateway/services/tenancy/webauthn_service.py",),
    },
    "gateway.models.tenancy.WebAuthnCredential": {
        "repository": "gateway/repositories/identity/webauthn_credential_repository.py",
        "baseline": ("gateway/services/tenancy/webauthn_service.py",),
    },
    "gateway.models.tenancy.Workspace": {
        "repository": "gateway/repositories/tenancy/workspace_repository.py",
        "baseline": (
            "gateway/api/routes/_helpers.py",
            "gateway/api/routes/keys.py",
            "gateway/api/routes/organization_keys.py",
            "gateway/api/routes/organization_routing.py",
            "gateway/repositories/budgets/workspace_budget_default_repository.py",
            "gateway/repositories/overview/overview_repository.py",
            "gateway/repositories/tenancy/organization_member_repository.py",
            "gateway/repositories/users_repository.py",
            "gateway/services/budgets/_scoped_enforcement.py",
            "gateway/services/tenancy/org_provider_key_service.py",
            "gateway/services/tenancy/organization_model_access.py",
            "gateway/services/workspace_scope.py",
        ),
    },
    "gateway.models.tenancy.WorkspaceActivationState": {
        "repository": None,
        "baseline": ("gateway/services/tenancy/workspace_activation_service.py",),
    },
    "gateway.models.tenancy.WorkspaceMemberActivationState": {
        "repository": "gateway/repositories/organizations/workspace_member_activation_repository.py",
        "baseline": (),
    },
    "gateway.models.tenancy.WorkspaceMember": {
        "repository": "gateway/repositories/tenancy/workspace_repository.py",
        "baseline": (
            "gateway/repositories/overview/overview_repository.py",
            "gateway/repositories/tenancy/organization_member_repository.py",
            "gateway/services/budgets/_scoped_enforcement.py",
        ),
    },
    "gateway.models.tools.OrgWebSearchKey": {
        "repository": "gateway/repositories/tools/web_search_key_repository.py",
        "baseline": (),
    },
    "gateway.models.tools.SandboxContainer": {
        "repository": "gateway/repositories/code_execution/sandbox_container_repository.py",
        "baseline": (),
    },
    "gateway.models.tools.SandboxCredential": {
        "repository": "gateway/repositories/tools/sandbox_credential_repository.py",
        "baseline": (),
    },
    "gateway.models.tools.McpOAuthFlow": {
        "repository": "gateway/repositories/tools/mcp_oauth_flow_repository.py",
        "baseline": (),
    },
    "gateway.models.tools.McpSignInLinkUse": {
        "repository": "gateway/repositories/tools/mcp_sign_in_link_use_repository.py",
        "baseline": (),
    },
    "gateway.models.tools.McpServerAlias": {
        "repository": "gateway/repositories/tools/mcp_server_alias_repository.py",
        "baseline": (),
    },
    "gateway.models.tools.McpServerRequest": {
        "repository": "gateway/repositories/tools/mcp_server_request_repository.py",
        "baseline": (),
    },
    "gateway.models.tools.McpSharedConnection": {
        "repository": "gateway/repositories/tools/mcp_user_connection_repository.py",
        "baseline": (),
    },
    "gateway.models.tools.McpUserConnection": {
        "repository": "gateway/repositories/tools/mcp_user_connection_repository.py",
        "baseline": (),
    },
    "gateway.models.tools.SearchToolCredential": {
        "repository": "gateway/repositories/tools/search_tool_repository.py",
        "baseline": (),
    },
    "gateway.models.tools.WorkspaceCodeExecutionPolicy": {
        "repository": "gateway/repositories/tools/workspace_code_execution_policy_repository.py",
        "baseline": (),
    },
    "gateway.models.tools.WorkspaceMcpServer": {
        "repository": "gateway/repositories/tools/workspace_mcp_server_repository.py",
        "baseline": ("gateway/services/tenancy/workspace_mcp_server_service.py",),
    },
    "gateway.models.tools.WorkspaceMcpServerGrant": {
        "repository": "gateway/repositories/tools/workspace_mcp_server_grant_repository.py",
        "baseline": (),
    },
    "gateway.models.tools.WorkspaceMcpServerLogo": {
        "repository": "gateway/repositories/tools/workspace_mcp_server_logo_repository.py",
        "baseline": (),
    },
    "gateway.models.tools.WorkspaceMcpServerOverride": {
        "repository": "gateway/repositories/tools/workspace_mcp_server_override_repository.py",
        "baseline": (),
    },
    "gateway.models.tools.WorkspaceWebSearchConfig": {
        "repository": None,
        "baseline": (
            "gateway/services/playground_service.py",
            "gateway/services/tenancy/workspace_web_search_service.py",
        ),
    },
    "gateway.models.tools.WorkspaceWebSearchKeyOverride": {
        "repository": "gateway/repositories/tools/web_search_key_repository.py",
        "baseline": (),
    },
    "gateway.models.traces.Trace": {
        "repository": "gateway/repositories/traces/trace_repository.py",
        "baseline": (),
    },
    "gateway.models.traces.TraceSpan": {
        "repository": "gateway/repositories/traces/span_repository.py",
        "baseline": (),
    },
    "gateway.models.traces.TraceGuardrailDefinition": {
        "repository": "gateway/repositories/traces/definition_repository.py",
        "baseline": (),
    },
    "gateway.models.traces.TraceContentShare": {
        "repository": "gateway/repositories/traces/share_repository.py",
        "baseline": (),
    },
    "gateway.models.traces.TraceContentRead": {
        "repository": "gateway/repositories/traces/share_repository.py",
        "baseline": (),
    },
    "gateway.models.traces.TraceContentBarrier": {
        "repository": "gateway/repositories/traces/barrier_repository.py",
        "baseline": (),
    },
    "gateway.models.traces.TraceUserBarrier": {
        "repository": "gateway/repositories/traces/barrier_repository.py",
        "baseline": (),
    },
    "gateway.models.traces.TraceBreakGlassRead": {
        "repository": "gateway/repositories/traces/break_glass_repository.py",
        "baseline": (),
    },
    "gateway.models.usage.AgentTelemetry": {
        "repository": None,
        "baseline": ("gateway/adapters/telemetry_storage_adapter.py",),
    },
    "gateway.models.usage.AgentTelemetryUserBarrier": {
        "repository": None,
        "baseline": ("gateway/adapters/telemetry_storage_adapter.py",),
    },
    "gateway.models.usage.UsageLog": {
        "repository": "gateway/repositories/usage_and_telemetry/usage_log_repository.py",
        "baseline": (
            "gateway/api/routes/_passthrough.py",
            "gateway/api/routes/_pipeline.py",
            "gateway/api/routes/agent_telemetry.py",
            "gateway/api/routes/batches.py",
            "gateway/api/routes/code_execution.py",
            "gateway/api/routes/users.py",
            "gateway/repositories/users_repository.py",
            "gateway/services/external_usage_service.py",
            "gateway/services/tenancy/workspace_activation_service.py",
            "gateway/services/usage_admin_service.py",
        ),
    },
    "gateway.models.usage.UsageTaskContext": {
        "repository": "gateway/repositories/usage_and_telemetry/task_context_repository.py",
        "baseline": (),
    },
    "gateway.models.users.User": {
        "repository": "gateway/repositories/users_repository.py",
        "baseline": (
            "gateway/api/routes/budgets.py",
            "gateway/api/routes/keys.py",
            "gateway/api/routes/users.py",
            "gateway/repositories/budgets/budget_repository.py",
            "gateway/repositories/budgets/end_user_repository.py",
            "gateway/repositories/inference/idempotency_repository.py",
            "gateway/repositories/overview/overview_repository.py",
            "gateway/services/budgets/_end_users.py",
            "gateway/services/budgets/_ledger.py",
            "gateway/services/budgets/_reservations.py",
            "gateway/services/external_usage_service.py",
            "gateway/services/model_access.py",
        ),
    },
    "gateway.models.vector_stores.VectorDatabaseConnection": {
        "repository": "gateway/repositories/vector_stores/vector_database_connection_repository.py",
        "baseline": (),
    },
    "gateway.models.vector_stores.VectorStore": {
        "repository": "gateway/repositories/vector_stores/vector_store_repository.py",
        "baseline": (),
    },
    "gateway.models.vector_stores.VectorStoreChunk": {
        "repository": "gateway/repositories/vector_stores/vector_store_chunk_repository.py",
        "baseline": (),
    },
    "gateway.models.vector_stores.VectorStoreFile": {
        "repository": "gateway/repositories/vector_stores/vector_store_file_repository.py",
        "baseline": (),
    },
    "gateway.models.vector_stores.ForgottenVectorStore": {
        "repository": "gateway/repositories/vector_stores/forgotten_vector_store_repository.py",
        "baseline": (),
    },
    "gateway.models.vector_stores.VectorStoreJob": {
        "repository": "gateway/repositories/vector_stores/vector_store_job_repository.py",
        "baseline": (),
    },
}


def _module_name(relative_path: str) -> str:
    """Return the import path of a module from its path below the source root."""
    return relative_path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")


def _assigned_names(statement: ast.stmt) -> list[str]:
    """Return each plain name an assignment statement binds, or none for any other statement."""
    if isinstance(statement, ast.Assign):
        targets = statement.targets
    elif isinstance(statement, ast.AnnAssign):
        targets = [statement.target]
    else:
        return []
    return [target.id for target in targets if isinstance(target, ast.Name)]


def _declares_table(node: ast.ClassDef) -> bool:
    """Return whether a class is an ORM model, which it is when it passes table=True or assigns a table attribute."""
    if any(
        keyword.arg == "table" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
        for keyword in node.keywords
    ):
        return True
    return any(name in TABLE_ATTRIBUTES for statement in node.body for name in _assigned_names(statement))


def _orm_models(src_root: Path) -> set[str]:
    """Return the import path of each ORM model in the models package."""
    return {
        f"{_module_name(relative_path)}.{node.name}"
        for relative_path, tree in _parsed_modules(src_root, MODELS_SCOPE)
        for node in tree.body
        if isinstance(node, ast.ClassDef) and _declares_table(node)
    }


def _module_bindings(tree: ast.Module, file_path: Path, src_root: Path) -> dict[str, dict[str, int]]:
    """Return each import path a name in a module is bound to, with the first line that binds it.

    A name is bound by an import anywhere in the module, or by a module-level assignment from a bound name.
    """
    bindings: dict[str, dict[str, int]] = {}

    def bind(name: str, target: str, line: int) -> None:
        bindings.setdefault(name, {}).setdefault(target, line)

    for node in _walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                head = alias.name.split(".")[0]
                bind(alias.asname or head, alias.name if alias.asname else head, node.lineno)
        elif isinstance(node, ast.ImportFrom):
            base = node.module if node.level == 0 else _resolve_relative(node, file_path, src_root)
            for alias in node.names:
                if base is not None and alias.name != "*":
                    bind(alias.asname or alias.name, f"{base}.{alias.name}", node.lineno)
    for statement in tree.body:
        value = statement.value if isinstance(statement, ast.Assign | ast.AnnAssign) else None
        dotted = None if value is None else _dotted_name(value)
        head, _, rest = (dotted or "").partition(".")
        if dotted is None or len(bindings.get(head, {})) != 1:
            continue
        target = next(iter(bindings[head]))
        for name in _assigned_names(statement):
            bind(name, f"{target}.{rest}" if rest else target, statement.lineno)
    return bindings


def _star_imports(tree: ast.Module, file_path: Path, src_root: Path) -> list[tuple[int, str]]:
    """Return the line and module of each star import in a module."""
    found: list[tuple[int, str]] = []
    for node in _walk(tree):
        if not isinstance(node, ast.ImportFrom) or all(alias.name != "*" for alias in node.names):
            continue
        base = node.module if node.level == 0 else _resolve_relative(node, file_path, src_root)
        if base is not None:
            found.append((node.lineno, base))
    return sorted(found)


def _resolve_reexports(path: str, reexports: dict[str, str]) -> str:
    """Follow an import path through the modules that re-export it to where the name is defined."""
    seen: set[str] = set()
    while path not in seen:
        seen.add(path)
        parts = path.split(".")
        prefixes = (".".join(parts[:end]) for end in range(len(parts), 0, -1))
        prefix = next((candidate for candidate in prefixes if candidate in reexports), None)
        if prefix is None:
            break
        path = reexports[prefix] + path.removeprefix(prefix)
    return path


def _dotted_name(node: ast.expr) -> str | None:
    """Return the dotted name an expression spells, such as tools.Workspace, or None if it is not one.

    A getattr call with a literal name spells the attribute it reads.
    """
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        return None if base is None else f"{base}.{node.attr}"
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) > 1
        and isinstance(node.args[1], ast.Constant)
        and isinstance(node.args[1].value, str)
    ):
        base = _dotted_name(node.args[0])
        return None if base is None else f"{base}.{node.args[1].value}"
    return None


def _type_position_nodes(tree: ast.Module, bindings: dict[str, str]) -> set[int]:
    """Return the identity of every node in a module that names a type without constructing or querying it.

    Such a node sits in an annotation, a type alias, the target type of a typing cast, the bound of a TypeVar,
    or the types an isinstance or issubclass call checks against.
    A SQL cast takes a column, so its arguments stay uses.
    """
    positions: list[ast.expr] = []
    for node in _walk(tree):
        if isinstance(node, ast.arg) and node.annotation is not None:
            positions.append(node.annotation)
        elif isinstance(node, ast.AnnAssign):
            positions.append(node.annotation)
            if node.value is not None and _dotted_name(node.annotation) in TYPE_ALIAS:
                positions.append(node.value)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.returns is not None:
            positions.append(node.returns)
        elif isinstance(node, ast.TypeAlias):
            positions.append(node.value)
        elif isinstance(node, ast.Assign) and (annotated := _annotated_type(node, bindings)) is not None:
            positions.append(annotated)
        elif isinstance(node, ast.Call):
            called = _called_name(node.func)
            dotted = _dotted_name(node.func) or ""
            head, _, rest = dotted.partition(".")
            target = bindings.get(head)
            if target is not None and (f"{target}.{rest}" if rest else target) in TYPING_CASTS and node.args:
                positions.append(node.args[0])
            elif called == "TypeVar":
                positions.extend(keyword.value for keyword in node.keywords if keyword.arg == "bound")
            elif called in TYPE_CHECKS and len(node.args) > 1:
                positions.append(node.args[1])
    return {id(inner) for position in positions for inner in _walk(position)}


def _model_uses(
    tree: ast.Module, bindings: dict[str, str], reexports: dict[str, str], models: set[str]
) -> dict[str, int]:
    """Return the first line on which a module names each ORM model in an expression."""
    type_positions = _type_position_nodes(tree, bindings)
    uses: dict[str, int] = {}
    for node in _walk(tree):
        if not isinstance(node, ast.Name | ast.Attribute | ast.Call) or id(node) in type_positions:
            continue
        if isinstance(node, ast.Name | ast.Attribute) and not isinstance(node.ctx, ast.Load):
            continue
        dotted = _dotted_name(node)
        if dotted is None:
            continue
        head, _, rest = dotted.partition(".")
        if head not in bindings:
            continue
        model = _resolve_reexports(f"{bindings[head]}.{rest}" if rest else bindings[head], reexports)
        if model in models:
            uses[model] = min(uses.get(model, node.lineno), node.lineno)
    return uses


def _model_access_violations(model: str, access: ModelAccess, users: dict[str, int], src_root: Path) -> list[str]:
    """Check one ORM model's entry in the model access map against the modules that use it."""
    repository = access["repository"]
    violations: list[str] = []
    if repository is not None and not repository.startswith(f"{REPOSITORY_SCOPE}/"):
        violations.append(f"{model} names {repository} as its repository, which is not under {REPOSITORY_SCOPE}/")
    elif repository is not None and not (src_root / repository).is_file():
        violations.append(f"{model} names {repository} as its repository, which does not exist")
    elif repository is not None and repository not in users:
        violations.append(f"{model} names {repository} as its repository, which does not use it")
    if repository is not None and repository in access["baseline"]:
        violations.append(f"{model} has its repository {repository} on its baseline; remove it from the baseline")
    remedy = (
        f"only {repository} constructs or queries it"
        if repository is not None
        else "its queries belong in a repository, which the model access map names"
    )
    violations.extend(
        f"{module}:{line} uses {model}; {remedy}"
        for module, line in sorted(users.items())
        if module != repository and module not in access["baseline"]
    )
    violations.extend(
        f"{module} is on the baseline for {model} but does not use it; remove it from the baseline"
        for module in access["baseline"]
        if module not in users and module != repository
    )
    return violations


def _ambiguous_model_names(
    relative_path: str,
    bindings: dict[str, dict[str, int]],
    resolve: Callable[[str], str],
    holds_model: Callable[[str], bool],
) -> list[str]:
    """Return a violation for each name a module binds to more than one target when one of them holds an ORM model."""
    return [
        f"{relative_path}:{sorted(targets.values())[1]} binds {name} to more than one target, one of them an ORM "
        "model or a module that holds one; import each under a name of its own"
        for name, targets in sorted(bindings.items())
        if len({resolve(target) for target in targets}) > 1 and any(holds_model(target) for target in targets)
    ]


# The two columns that say an identity's address is usable and that somebody proved its
# holder. Domain auto-join and the add-or-invite refusals read the second to grant access
# across organizations, so what may write either is a rule rather than a preference.
# Each entry names the modules that may write the column. A module that stops writing one
# fails the check until its entry goes, so a consolidation is proved rather than asserted.
# Deliberately not a baseline: a baseline records debt and only shrinks, and this records the
# design, which changes when the design does. Freezing it would block the move DOMAINS.md
# schedules for these modules.
class ColumnOwners(NamedTuple):
    """The modules that may write one column, and what keeping them few protects."""

    modules: tuple[str, ...]
    reason: str


COLUMN_WRITERS: dict[str, ColumnOwners] = {
    "email_proven_at": ColumnOwners(
        ("gateway/core/address_proof.py",), "so that what an address proves is decided in one place"
    ),
    "email_verified_at": ColumnOwners(
        ("gateway/core/address_proof.py",), "so that what an address proves is decided in one place"
    ),
    "granted_through": ColumnOwners(
        (
            "gateway/repositories/tenancy/organization_member_repository.py",
            "gateway/services/tenancy/organization_domain_service.py",
            "gateway/services/tenancy/organization_service.py",
            "gateway/services/tenancy/provisioning_service.py",
        ),
        "so that what granted a membership is recorded only where one is granted",
    ),
    "ended_reason": ColumnOwners(
        ("gateway/services/tenancy/organization_service.py",),
        "so that why a membership ended is decided where its status changes",
    ),
}


def _assigned_column_names(node: ast.AST) -> Iterator[str]:
    """Yield the column name each node writes, by any spelling that reaches the database.

    A write is an attribute store, a subscript store under a string key, a key in a mapping
    literal, a keyword argument, or a ``setattr`` naming the column. All of them land the same
    value in the same column, so a rule that reads one spelling is not a rule. A store is what the
    parser marks as one, so a loop target and a context manager's target count, and a column read
    to build a key does not. The mark is the grammar's, so a declaration carrying no value counts
    as well, which fails a build rather than letting a writer through.

    NOTE: The name is what this matches, not the type, so a field of the same name on anything
    else counts. Modules outside ``src/gateway``, including the migrations, are out of scope.

    NOTE: A function's own parameter named for a column is not a write. It is a conduit, and
    whatever it conducts into is one of the forms above.
    """
    if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
        yield node.attr
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            yield node.slice.value
    if isinstance(node, ast.Dict):
        for key in node.keys:
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                yield key.value
    if isinstance(node, ast.Call):
        for keyword in node.keywords:
            if keyword.arg is not None:
                yield keyword.arg
        if isinstance(node.func, ast.Name) and node.func.id == "setattr" and len(node.args) >= 2:
            named = node.args[1]
            if isinstance(named, ast.Constant) and isinstance(named.value, str):
                yield named.value


def check_column_writers(src_root: Path) -> list[str]:
    """Check that only the listed modules write each column the map names.

    What counts as a write is in :func:`_assigned_column_names`. Reading a column, naming it
    in a docstring and comparing against it are not writes.

    NOTE: This watches writes, not calls. It says nothing about which authority a caller
    names, only about who may turn one into a column value.
    """
    violations: list[str] = []
    seen: dict[str, set[str]] = {column: set() for column in COLUMN_WRITERS}
    for relative_path, tree in _parsed_modules(src_root, "gateway"):
        for node in _walk(tree):
            for column in _assigned_column_names(node):
                if column not in COLUMN_WRITERS:
                    continue
                seen[column].add(relative_path)
                if relative_path not in COLUMN_WRITERS[column].modules:
                    line = getattr(node, "lineno", 0)
                    violations.append(
                        f"{relative_path}:{line} assigns {column}; "
                        f"only {', '.join(COLUMN_WRITERS[column].modules)} may, "
                        f"{COLUMN_WRITERS[column].reason}"
                    )
    for column, owners in COLUMN_WRITERS.items():
        # A listed module that is gone wrote nothing because it does not exist, which is a
        # different thing from one that stopped, and is plain in the diff that removed it.
        still_there = {writer for writer in owners.modules if (src_root / writer).is_file()}
        violations.extend(
            f"{stale} no longer assigns {column}; remove it from COLUMN_WRITERS"
            for stale in sorted(still_there - seen[column])
        )
    return violations


def check_model_access(src_root: Path) -> list[str]:
    """Check that only an ORM model's repository and the modules on its baseline use it.

    A module uses a model when it names it in an expression, which is how a module constructs or queries one.
    Naming a type without constructing or querying it, as an annotation or a cast does, is not a use.
    The module that declares a model may name it.
    A star import from a module that holds a model is refused, because it would hide a use.
    So is a name bound both to a model or a module that holds one and to something else.

    NOTE: Names are resolved per module, not per scope, so a parameter that shadows an imported model counts as a use.
    """
    models = _orm_models(src_root)
    parsed = list(_parsed_modules(src_root, "gateway"))
    bindings = {
        relative_path: _module_bindings(tree, src_root / relative_path, src_root) for relative_path, tree in parsed
    }
    reexports = {
        f"{_module_name(relative_path)}.{name}": next(iter(targets))
        for relative_path, names in bindings.items()
        for name, targets in names.items()
        if len(targets) == 1 and f"{_module_name(relative_path)}.{name}" not in targets
    }

    def resolve(path: str) -> str:
        return _resolve_reexports(path, reexports)

    model_holders = {model.rpartition(".")[0] for model in models} | {
        name.rpartition(".")[0] for name, target in reexports.items() if resolve(target) in models
    }

    def holds_model(path: str) -> bool:
        resolved = resolve(path)
        return resolved in models or any(
            holder == resolved or holder.startswith(f"{resolved}.") for holder in model_holders
        )

    violations: list[str] = []
    uses: dict[str, dict[str, int]] = {model: {} for model in models}
    for relative_path, tree in parsed:
        names = bindings[relative_path]
        violations.extend(_ambiguous_model_names(relative_path, names, resolve, holds_model))
        violations.extend(
            f"{relative_path}:{line} imports * from {module}, which holds an ORM model; import the names it uses"
            for line, module in _star_imports(tree, src_root / relative_path, src_root)
            if holds_model(module)
        )
        resolved = {name: {resolve(target) for target in targets} for name, targets in names.items()}
        unambiguous = {name: next(iter(paths)) for name, paths in resolved.items() if len(paths) == 1}
        for model, line in _model_uses(tree, unambiguous, reexports, models).items():
            uses[model][relative_path] = line
    violations.extend(
        f"{model} is an ORM model with no entry in the model access map; name the repository that may use it"
        for model in sorted(models - MODEL_ACCESS.keys())
    )
    violations.extend(
        f"{model} is in the model access map but is not an ORM model; remove it from the map"
        for model in sorted(MODEL_ACCESS.keys() - models)
    )
    for model, access in sorted(MODEL_ACCESS.items()):
        if model in models:
            violations.extend(_model_access_violations(model, access, uses[model], src_root))
    return violations


def main() -> int:
    """Run the architecture checks over the gateway package, the light CLI, the libraries and the OSS test suite."""
    # All must exist: silently skipping one would let its rules (including
    # the OSS/enterprise boundary) stop enforcing while the check stays green.
    for required_root in (GATEWAY_ROOT, TESTS_ROOT, CLI_ROOT, *LIBRARY_ROOTS.values()):
        if not required_root.is_dir():
            print(f"❌ Expected directory not found at {required_root}")
            return 1

    import_violations: list[tuple[Path, int, str, str]] = []
    for py_file in sorted(GATEWAY_ROOT.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        import_violations.extend(
            (py_file, lineno, module, message) for lineno, module, message in check_file(py_file, SRC_ROOT)
        )
    for py_file in sorted(CLI_ROOT.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        import_violations.extend(
            (py_file, lineno, module, message) for lineno, module, message in check_file(py_file, CLI_ROOT)
        )
    for rule_key, library_root in LIBRARY_ROOTS.items():
        for py_file in sorted(library_root.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            import_violations.extend(
                (py_file, lineno, module, message)
                for lineno, module, message in check_file(py_file, library_root, rule_key)
            )
    # tests/ sits beside src/, not under it, so its relative paths (and the
    # "tests" rule key above) are rooted at the repo root instead.
    for py_file in sorted(TESTS_ROOT.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        import_violations.extend(
            (py_file, lineno, module, message) for lineno, module, message in check_file(py_file, REPO_ROOT)
        )

    naming_violations = check_naming_conventions(SRC_ROOT)
    package_violations = check_top_level_packages(SRC_ROOT)
    flat_module_violations = check_flat_modules(SRC_ROOT)
    database_violations = check_database_imports(SRC_ROOT)
    transaction_violations = check_transaction_control(SRC_ROOT)
    unit_of_work_violations = check_unit_of_work_construction(SRC_ROOT)
    listener_default_violations = check_listener_defaults(SRC_ROOT)
    # NOTE: A page with no domains fails here, so a rule that reads them cannot pass by checking nothing.
    domains, domains_page_violations = read_domains_page(REPO_ROOT / DOMAINS_DOC)
    domain_name_violations = domains_page_violations + (check_domain_names(SRC_ROOT, domains) if domains else [])
    repository_import_violations = check_repository_imports(SRC_ROOT, domains)
    service_package_import_violations = check_service_package_imports(SRC_ROOT, domains)
    non_domain_import_violations = check_non_domain_service_imports(SRC_ROOT, domains) if domains else []
    service_root_export_violations = check_service_root_exports(SRC_ROOT)
    model_access_violations = check_model_access(SRC_ROOT)
    column_writer_violations = check_column_writers(SRC_ROOT)
    import_cycle_violations = check_import_cycles(SRC_ROOT)
    composition_root_violations = check_composition_root_behavior(SRC_ROOT)
    composition_root_size_violations = check_composition_root_size(SRC_ROOT)

    if import_violations:
        print("❌ Architecture violations found:\n")
        for file_path, lineno, module, message in import_violations:
            print(f"  {file_path.relative_to(REPO_ROOT)}:{lineno}")
            print(f"    {message}: {module}\n")
        print(f"Total import violations: {len(import_violations)}")

    if naming_violations:
        print("\n❌ Naming convention violations:\n")
        for violation in naming_violations:
            print(f"  {violation}")
        print(f"\nTotal naming violations: {len(naming_violations)}")

    if package_violations:
        print("\n❌ Top-level package violations:\n")
        for violation in package_violations:
            print(f"  {violation}")
        print(f"\nTotal top-level package violations: {len(package_violations)}")

    if database_violations:
        print("\n❌ Database import violations:\n")
        for violation in database_violations:
            print(f"  {violation}")
        print(f"\nTotal database import violations: {len(database_violations)}")

    if transaction_violations:
        print("\n❌ Transaction control violations:\n")
        for violation in transaction_violations:
            print(f"  {violation}")
        print(f"\nTotal transaction control violations: {len(transaction_violations)}")

    if unit_of_work_violations:
        print("\n❌ Unit of Work construction violations:\n")
        for violation in unit_of_work_violations:
            print(f"  {violation}")
        print(f"\nTotal Unit of Work construction violations: {len(unit_of_work_violations)}")

    if listener_default_violations:
        print("\n❌ Listener default violations:\n")
        for violation in listener_default_violations:
            print(f"  {violation}")
        print(f"\nTotal listener default violations: {len(listener_default_violations)}")

    if flat_module_violations:
        print("\n❌ Flat module violations:\n")
        for violation in flat_module_violations:
            print(f"  {violation}")
        print(f"\nTotal flat module violations: {len(flat_module_violations)}")

    if domain_name_violations:
        print("\n❌ Domain name violations:\n")
        for violation in domain_name_violations:
            print(f"  {violation}")
        print(f"\nTotal domain name violations: {len(domain_name_violations)}")

    if repository_import_violations:
        print("\n❌ Repository import violations:\n")
        for violation in repository_import_violations:
            print(f"  {violation}")
        print(f"\nTotal repository import violations: {len(repository_import_violations)}")

    if service_package_import_violations:
        print("\n❌ Service package import violations:\n")
        for violation in service_package_import_violations:
            print(f"  {violation}")
        print(f"\nTotal service package import violations: {len(service_package_import_violations)}")

    if service_root_export_violations:
        print("\n❌ Service root export violations:\n")
        for violation in service_root_export_violations:
            print(f"  {violation}")
        print(f"\nTotal service root export violations: {len(service_root_export_violations)}")

    if import_cycle_violations:
        print("\n❌ Import cycle violations:\n")
        for violation in import_cycle_violations:
            print(f"  {violation}")
        print(f"\nTotal import cycle violations: {len(import_cycle_violations)}")

    if non_domain_import_violations:
        print("\n❌ Non-domain service import violations:\n")
        for violation in non_domain_import_violations:
            print(f"  {violation}")
        print(f"\nTotal non-domain service import violations: {len(non_domain_import_violations)}")

    if composition_root_size_violations:
        print("\n❌ Composition root size violations:\n")
        for violation in composition_root_size_violations:
            print(f"  {violation}")
        print(f"\nTotal composition root size violations: {len(composition_root_size_violations)}")

    if composition_root_violations:
        print("\n❌ Composition root behavior violations:\n")
        for violation in composition_root_violations:
            print(f"  {violation}")
        print(f"\nTotal composition root behavior violations: {len(composition_root_violations)}")

    if column_writer_violations:
        print("\n❌ Address column writer violations:\n")
        for violation in column_writer_violations:
            print(f"  {violation}")
        print(f"\nTotal address column writer violations: {len(column_writer_violations)}")

    if model_access_violations:
        print("\n❌ Model access violations:\n")
        for violation in model_access_violations:
            print(f"  {violation}")
        print(f"\nTotal model access violations: {len(model_access_violations)}")

    if (
        import_violations
        or naming_violations
        or package_violations
        or database_violations
        or transaction_violations
        or unit_of_work_violations
        or listener_default_violations
        or flat_module_violations
        or domain_name_violations
        or repository_import_violations
        or service_package_import_violations
        or service_root_export_violations
        or model_access_violations
        or column_writer_violations
        or import_cycle_violations
        or composition_root_violations
        or composition_root_size_violations
        or non_domain_import_violations
    ):
        print("\n💡 See ARCHITECTURE.md for the intended layering")
        return 1

    print("✅ No architecture violations found")
    return 0


if __name__ == "__main__":
    sys.exit(main())
