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
24. Libraries: nothing under any-search/, any-fetch/, any-vector/ or
    any-memory/, tests and scripts included, imports the gateway, SQLAlchemy,
    SQLModel, FastAPI, uvicorn or another of the libraries, so each runs on its
    own with httpx and pydantic. A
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
from typing import TypedDict

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
GATEWAY_ROOT = SRC_ROOT / "gateway"
TESTS_ROOT = REPO_ROOT / "tests"
CLI_ROOT = REPO_ROOT / "cli" / "src"
LIBRARY_ROOTS: dict[str, Path] = {
    "any_search": REPO_ROOT / "any-search",
    "any_fetch": REPO_ROOT / "any-fetch",
    "any_vector": REPO_ROOT / "any-vector",
    "any_memory": REPO_ROOT / "any-memory",
}


SESSION_ACCESSOR_IMPORT = "gateway.core.unit_of_work.session_for"
SESSION_ACCESSOR_PACKAGE = "gateway/repositories/"
SESSION_ACCESSOR_RULE = "Repositories only (a query, and the session it runs on, stays in the repository layer)"


class LayerRule(TypedDict):
    """Import rules for one gateway layer."""

    allowed: list[str]
    forbidden: list[str]
    description: str


# Only ``forbidden`` is enforced; ``allowed`` documents the layer contract for reviewers.
RULES: dict[str, LayerRule] = {
    "gateway": {
        "allowed": [],
        "forbidden": ["gateway.overlay", "overlay", "gateway.adapters", SESSION_ACCESSOR_IMPORT],
        "description": "OSS base",
    },
    "tests": {
        "allowed": [],
        "forbidden": ["gateway.overlay", "overlay"],
        "description": "OSS test suite",
    },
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
    "any_search": {
        "allowed": [],
        "forbidden": [
            "gateway",
            "sqlalchemy",
            "sqlmodel",
            "fastapi",
            "uvicorn",
            "any_fetch",
            "any_vector",
            "any_memory",
        ],
        "description": "Library (any-search)",
    },
    "any_fetch": {
        "allowed": [],
        "forbidden": [
            "gateway",
            "sqlalchemy",
            "sqlmodel",
            "fastapi",
            "uvicorn",
            "any_search",
            "any_vector",
            "any_memory",
        ],
        "description": "Library (any-fetch)",
    },
    "any_vector": {
        "allowed": [],
        "forbidden": [
            "gateway",
            "sqlalchemy",
            "sqlmodel",
            "fastapi",
            "uvicorn",
            "any_search",
            "any_fetch",
            "any_memory",
        ],
        "description": "Library (any-vector)",
    },
    "any_memory": {
        "allowed": [],
        "forbidden": [
            "gateway",
            "sqlalchemy",
            "sqlmodel",
            "fastapi",
            "uvicorn",
            "any_search",
            "any_fetch",
            "any_vector",
        ],
        "description": "Library (any-memory)",
    },
    "gateway/services": {
        "allowed": ["gateway.repositories", "gateway.models", "gateway.core", "gateway.auth", "gateway.ports"],
        "forbidden": ["gateway.api", "gateway.adapters", "gateway.features"],
        "description": "Services",
    },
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
        "allowed": [
            "gateway.api",
            "gateway.services",
            "gateway.repositories",
            "gateway.models",
            "gateway.core",
            "gateway.auth",
        ],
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
    "gateway/types": {
        "allowed": [],
        "forbidden": ["gateway.api", "gateway.services", "gateway.repositories", "gateway.core", "gateway.adapters"],
        "description": "Shared types",
    },
    "gateway/ports": {
        "allowed": ["gateway.models", "gateway.exceptions", "gateway.core"],
        "forbidden": ["gateway.api", "gateway.services", "gateway.repositories", "gateway.adapters"],
        "description": "Ports",
    },
    "gateway/adapters": {
        "allowed": ["gateway.ports", "gateway.services", "gateway.repositories", "gateway.models", "gateway.core"],
        "forbidden": ["gateway.api"],
        "description": "Adapters",
    },
}


FILE_RULES: dict[str, LayerRule] = {
    "gateway/main.py": {
        "allowed": ["gateway.api.main", "gateway.api.deps", "gateway.services", "gateway.core"],
        "forbidden": ["gateway.api.routes"],
        "description": "Application entrypoint",
    },
}


COMPOSITION_ROOT = "gateway/container.py"
ADAPTERS_PACKAGE = "gateway/adapters/"
ADAPTER_IMPORT = "gateway.adapters"

LIGHT_CLI_ATTACH_POINT = "otari_agent/cli.py"
LIGHT_CLI_ATTACH_IMPORT = "gateway.cli"

DISCOVERY_SCOPE = ("gateway/", "otari_agent/", "any_search/", "any_fetch/", "any_vector/", "any_memory/")
DISCOVERY_IMPORTS = ("importlib.metadata", "importlib_metadata", "pkg_resources")
DISCOVERY_RULE = "OSS base (no entry-point discovery; the feature registry is a literal tuple)"

ALLOWED_TOP_LEVEL_PACKAGES = ("gateway",)


def _matches(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


def _resolve_relative(node: ast.ImportFrom, file_path: Path, src_root: Path) -> str | None:
    package_parts = file_path.parent.relative_to(src_root).parts
    drop = node.level - 1
    if drop >= len(package_parts):
        return None
    base = ".".join(package_parts[: len(package_parts) - drop])
    if node.module:
        return f"{base}.{node.module}"
    return base


def _imported_modules(node: ast.Import | ast.ImportFrom, file_path: Path, src_root: Path) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    base = node.module if node.level == 0 else _resolve_relative(node, file_path, src_root)
    if base is None:
        return []
    # `from pkg import name` may bind the submodule pkg.name, so check it too.
    return [base] + [f"{base}.{alias.name}" for alias in node.names]


def check_file(file_path: Path, src_root: Path, rule_key: str | None = None) -> list[tuple[int, str, str]]:
    relative_path = file_path.relative_to(src_root).as_posix()
    if rule_key is not None:
        relative_path = f"{rule_key}/{relative_path}"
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
    "gateway/api/routes/_pipeline_admission.py",
    "gateway/api/routes/_pipeline_settlement.py",
    "gateway/api/routes/_pipeline_types.py",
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
    """Every rule shares the parsed tree, so none may change it."""
    return ast.parse(source, filename=filename)


def _walk(node: ast.AST) -> Iterable[ast.AST]:
    if not isinstance(node, ast.Module):
        return ast.walk(node)
    walked: list[ast.AST] | None = getattr(node, "_walked", None)
    if walked is None:
        walked = list(ast.walk(node))
        node._walked = walked  # type: ignore[attr-defined]
    return walked


def _parsed_modules(src_root: Path, scope: str, exempt: tuple[str, ...] = ()) -> Iterator[tuple[str, ast.Module]]:
    for py_file in sorted((src_root / scope).rglob("*.py")):
        relative_path = py_file.relative_to(src_root).as_posix()
        exempted = any(
            relative_path == entry or (entry.endswith("/") and relative_path.startswith(entry)) for entry in exempt
        )
        if exempted or "__pycache__" in py_file.parts:
            continue
        try:
            tree = _parsed(py_file.read_text(encoding="utf-8"), str(py_file))
        except SyntaxError:
            continue
        yield relative_path, tree


def _database_imports(tree: ast.Module) -> list[tuple[int, str]]:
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
TRANSACTION_CONTROL_BASELINE = (
    "gateway/adapters/telemetry_storage_adapter.py",
    "gateway/api/deps/auth.py",
    "gateway/api/routes/_passthrough.py",
    "gateway/api/routes/_pipeline_admission.py",
    "gateway/api/routes/_pipeline_settlement.py",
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
    return sorted(
        (node.lineno, node.func.attr)
        for node in _walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in TRANSACTION_CALLS
    )


def check_transaction_control(src_root: Path) -> list[str]:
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
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _unit_of_work_constructions(node: ast.AST) -> list[ast.Call]:
    calls = (
        call for call in _walk(node) if isinstance(call, ast.Call) and _called_name(call.func) == UNIT_OF_WORK_TYPE
    )
    return sorted(calls, key=lambda call: call.lineno)


def _factory_constructions(tree: ast.Module) -> set[ast.Call]:
    return {
        call
        for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == UNIT_OF_WORK_FACTORY_FUNCTION
        for call in _unit_of_work_constructions(node)
    }


def _renamed_unit_of_work_imports(tree: ast.Module, file_path: Path, src_root: Path) -> list[tuple[int, str]]:
    return sorted(
        (node.lineno, alias.asname)
        for node in _walk(tree)
        if isinstance(node, ast.ImportFrom)
        and (node.module if node.level == 0 else _resolve_relative(node, file_path, src_root)) == UNIT_OF_WORK_MODULE
        for alias in node.names
        if alias.name == UNIT_OF_WORK_TYPE and alias.asname is not None
    )


def check_unit_of_work_construction(src_root: Path) -> list[str]:
    """A Unit of Work counts its open blocks on itself, so a second one over the same session cannot
    see the first's open block.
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


COMPOSITION_ROOT_SCOPE = "gateway/api/deps"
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


def check_naming_conventions(src_root: Path) -> list[str]:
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
DOMAIN_NAME_BASELINE: dict[str, tuple[str, ...]] = {
    "gateway/exceptions/budget_exceptions.py": (),
    "gateway/repositories/code_execution/": (
        "__init__.py",
        "sandbox_container_repository.py",
    ),
    "gateway/repositories/tenancy/": (
        "__init__.py",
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
SHARED_EXCEPTION_MODULES = ("gateway/exceptions/_base.py", "gateway/exceptions/shared_exceptions.py")


def documented_domains(doc_text: str) -> tuple[set[str], list[str]]:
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
    if not doc_path.is_file():
        return set(), [f"{DOMAINS_DOC} not found; the domain names are read from its '{DOMAINS_SECTION}' section"]
    return documented_domains(doc_path.read_text(encoding="utf-8"))


def _baseline_package_modules(src_root: Path) -> list[str]:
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


NON_DOMAIN_SERVICE_IMPORT_BASELINE: dict[str, int] = {
    "code_execution": 1,
    "tenancy": 62,
}


def _non_domain_service_packages(src_root: Path, domains: set[str]) -> list[str]:
    layer = src_root / SERVICE_SCOPE
    if not layer.is_dir():
        return []
    return sorted(
        entry.name
        for entry in layer.iterdir()
        if entry.is_dir() and (entry / "__init__.py").is_file() and entry.name not in domains
    )


def _below_root_imports(src_root: Path, package: str) -> int:
    """``_imported_modules`` reports ``pkg.Name`` for ``from pkg import Name``, so the statement's
    own module is read here.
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
    if not (src_root / SERVICE_SCOPE).is_dir():
        return []
    packages = _non_domain_service_packages(src_root, domains)
    violations: list[str] = []
    for package in packages:
        counted = _below_root_imports(src_root, package)
        ceiling = NON_DOMAIN_SERVICE_IMPORT_BASELINE.get(package)
        if ceiling is None and counted == 0:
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


REPOSITORY_SCOPE = "gateway/repositories"
SERVICE_BUILDERS = "gateway/api/deps/"


def _domain_packages(src_root: Path, layer: str, domains: set[str]) -> set[str]:
    layer_root = src_root / layer
    if not layer_root.is_dir():
        return set()
    return {
        package.name
        for package in layer_root.iterdir()
        if package.name in domains and (package / "__init__.py").is_file()
    }


def _imported_domain(module: str, layer: str, packages: Container[str]) -> str | None:
    prefix = layer.replace("/", ".") + "."
    if not module.startswith(prefix):
        return None
    package = module.removeprefix(prefix).split(".")[0]
    return package if package in packages else None


def _import_statements(tree: ast.Module, file_path: Path, src_root: Path) -> Iterator[tuple[int, list[str]]]:
    for node in _walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            yield node.lineno, _imported_modules(node, file_path, src_root)


def _is_old_shape_service(relative_path: str, service_packages: set[str]) -> bool:
    return relative_path.startswith(f"{SERVICE_SCOPE}/") and not any(
        relative_path.startswith(f"{SERVICE_SCOPE}/{package}/") for package in service_packages
    )


def _foreign_repository_import(modules: list[str], relative_path: str, repository_packages: set[str]) -> str | None:
    for module in modules:
        domain = _imported_domain(module, REPOSITORY_SCOPE, repository_packages)
        if domain is not None and not relative_path.startswith(
            (f"{SERVICE_SCOPE}/{domain}/", f"{REPOSITORY_SCOPE}/{domain}/")
        ):
            return module
    return None


def check_repository_imports(src_root: Path, domains: set[str]) -> list[str]:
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
    """A path test on a case-insensitive file system would match a class such as ``Mailer`` to
    ``mailer.py``.
    """
    return {
        entry.stem if entry.is_file() else entry.name
        for entry in package_root.iterdir()
        if (entry.suffix == ".py" and entry.name != "__init__.py") or (entry / "__init__.py").is_file()
    }


def _below_root_service_import(modules: list[str], relative_path: str, members: dict[str, set[str]]) -> str | None:
    for module in modules:
        domain = _imported_domain(module, SERVICE_SCOPE, members)
        if domain is None or relative_path.startswith(f"{SERVICE_SCOPE}/{domain}/"):
            continue
        package_root = f"{SERVICE_SCOPE.replace('/', '.')}.{domain}."
        if module.removeprefix(package_root).split(".")[0] in members[domain]:
            return module
    return None


def check_service_package_imports(src_root: Path, domains: set[str]) -> list[str]:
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


IMPORT_CYCLE_SCOPE = "gateway"


TYPE_CHECKING_NAMES = ("TYPE_CHECKING", "typing.TYPE_CHECKING")


def _guards_type_checking(test: ast.expr) -> bool:
    return _dotted_name(test) in TYPE_CHECKING_NAMES


def _executed_imports(tree: ast.Module) -> Iterator[ast.Import | ast.ImportFrom]:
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
    """``from pkg import name`` waits for ``pkg`` to bind ``name``, while ``from pkg import
    submodule`` loads the submodule if the attribute is missing.
    """
    if not isinstance(node, ast.ImportFrom) or not targets:
        return None
    base = targets[0]
    return base if any(f"{base}.{alias.name}" not in modules for alias in node.names) else None


def _import_graph(src_root: Path) -> dict[str, set[str]]:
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
                    # A module's own package is already running when its body does, so passing
                    # through it waits for nothing.
                    if name.startswith(f"{candidate}.") and candidate != read:
                        continue
                    imported.add(candidate)
        graph[name] = imported
    return graph


def _reachable(graph: dict[str, set[str]], start: str) -> set[str]:
    seen: set[str] = set()
    stack = [start]
    while stack:
        for module in graph.get(stack.pop(), ()):
            if module not in seen:
                seen.add(module)
                stack.append(module)
    return seen


def _cycle_groups(graph: dict[str, set[str]]) -> list[list[str]]:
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
    "gateway.models.audit.AuditEvent": {
        "repository": "gateway/repositories/audit/audit_event_repository.py",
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
    "gateway.models.identity.RetiredMcpRefreshToken": {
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
    "gateway.models.memory.MemoryKey": {
        "repository": "gateway/repositories/memory/key_repository.py",
        "baseline": (),
    },
    "gateway.models.memory.MemoryEntry": {
        "repository": "gateway/repositories/memory/entry_repository.py",
        "baseline": (),
    },
    "gateway.models.memory.MemoryProposal": {
        "repository": "gateway/repositories/memory/proposal_repository.py",
        "baseline": (),
    },
    "gateway.models.memory.MemorySignal": {
        "repository": "gateway/repositories/memory/signal_repository.py",
        "baseline": (),
    },
    "gateway.models.memory.MemoryTombstone": {
        "repository": "gateway/repositories/memory/tombstone_repository.py",
        "baseline": (),
    },
    "gateway.models.memory.MemoryRead": {
        "repository": "gateway/repositories/memory/read_repository.py",
        "baseline": (),
    },
    "gateway.models.memory.MemoryProviderEvent": {
        "repository": "gateway/repositories/memory/provider_event_repository.py",
        "baseline": (),
    },
    "gateway.models.memory.MemoryOrganizationSettings": {
        "repository": "gateway/repositories/memory/organization_settings_repository.py",
        "baseline": (),
    },
    "gateway.models.memory.MemoryWorkspaceSettings": {
        "repository": "gateway/repositories/memory/settings_repository.py",
        "baseline": (),
    },
    "gateway.models.memory.MemoryProvider": {
        "repository": "gateway/repositories/memory/provider_repository.py",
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
    "gateway.models.providers.OrganizationProviderFilters": {
        "repository": "gateway/repositories/providers/workspace_hosted_access_repository.py",
        "baseline": (),
    },
    "gateway.models.providers.WorkspaceProviderFilters": {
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
    "gateway.models.tenancy.DepartedWorkspaceMember": {
        "repository": "gateway/repositories/tenancy/workspace_repository.py",
        "baseline": (),
    },
    "gateway.models.tenancy.OAuthPendingState": {
        "repository": "gateway/repositories/identity/oauth_pending_state_repository.py",
        "baseline": (),
    },
    "gateway.models.tenancy.Organization": {
        "repository": "gateway/repositories/tenancy/organization_repository.py",
        "baseline": (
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
    "gateway.models.usage.MemoryProviderCall": {
        "repository": "gateway/repositories/usage_and_telemetry/memory_provider_call_repository.py",
        "baseline": (),
    },
    "gateway.models.usage.UsageLog": {
        "repository": "gateway/repositories/usage_and_telemetry/usage_log_repository.py",
        "baseline": (
            "gateway/api/routes/_passthrough.py",
            "gateway/api/routes/_pipeline_settlement.py",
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
    "gateway.models.usage.UsageHourly": {
        "repository": "gateway/repositories/usage_and_telemetry/usage_rollup_repository.py",
        "baseline": (),
    },
    "gateway.models.usage.UsageHourlyCoverage": {
        "repository": "gateway/repositories/usage_and_telemetry/usage_rollup_repository.py",
        "baseline": (),
    },
    "gateway.models.usage.UsageTaskBudget": {
        "repository": "gateway/repositories/usage_and_telemetry/task_budget_repository.py",
        "baseline": (),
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
    "gateway.models.vector_stores.VectorStoreLeftover": {
        "repository": "gateway/repositories/vector_stores/vector_store_leftover_repository.py",
        "baseline": (),
    },
    "gateway.models.vector_stores.VectorStoreRemovalDatabase": {
        "repository": "gateway/repositories/vector_stores/vector_store_leftover_repository.py",
        "baseline": (),
    },
    "gateway.models.vector_stores.VectorStoreJob": {
        "repository": "gateway/repositories/vector_stores/vector_store_job_repository.py",
        "baseline": (),
    },
}


def _module_name(relative_path: str) -> str:
    return relative_path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")


def _assigned_names(statement: ast.stmt) -> list[str]:
    if isinstance(statement, ast.Assign):
        targets = statement.targets
    elif isinstance(statement, ast.AnnAssign):
        targets = [statement.target]
    else:
        return []
    return [target.id for target in targets if isinstance(target, ast.Name)]


def _declares_table(node: ast.ClassDef) -> bool:
    if any(
        keyword.arg == "table" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
        for keyword in node.keywords
    ):
        return True
    return any(name in TABLE_ATTRIBUTES for statement in node.body for name in _assigned_names(statement))


def _orm_models(src_root: Path) -> set[str]:
    return {
        f"{_module_name(relative_path)}.{node.name}"
        for relative_path, tree in _parsed_modules(src_root, MODELS_SCOPE)
        for node in tree.body
        if isinstance(node, ast.ClassDef) and _declares_table(node)
    }


def _module_bindings(tree: ast.Module, file_path: Path, src_root: Path) -> dict[str, dict[str, int]]:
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
    found: list[tuple[int, str]] = []
    for node in _walk(tree):
        if not isinstance(node, ast.ImportFrom) or all(alias.name != "*" for alias in node.names):
            continue
        base = node.module if node.level == 0 else _resolve_relative(node, file_path, src_root)
        if base is not None:
            found.append((node.lineno, base))
    return sorted(found)


def _resolve_reexports(path: str, reexports: dict[str, str]) -> str:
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
    return [
        f"{relative_path}:{sorted(targets.values())[1]} binds {name} to more than one target, one of them an ORM "
        "model or a module that holds one; import each under a name of its own"
        for name, targets in sorted(bindings.items())
        if len({resolve(target) for target in targets}) > 1 and any(holds_model(target) for target in targets)
    ]


def check_model_access(src_root: Path) -> list[str]:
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
    domains, domains_page_violations = read_domains_page(REPO_ROOT / DOMAINS_DOC)
    domain_name_violations = domains_page_violations + (check_domain_names(SRC_ROOT, domains) if domains else [])
    repository_import_violations = check_repository_imports(SRC_ROOT, domains)
    service_package_import_violations = check_service_package_imports(SRC_ROOT, domains)
    non_domain_import_violations = check_non_domain_service_imports(SRC_ROOT, domains) if domains else []
    model_access_violations = check_model_access(SRC_ROOT)
    import_cycle_violations = check_import_cycles(SRC_ROOT)
    composition_root_violations = check_composition_root_behavior(SRC_ROOT)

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

    if composition_root_violations:
        print("\n❌ Composition root behavior violations:\n")
        for violation in composition_root_violations:
            print(f"  {violation}")
        print(f"\nTotal composition root behavior violations: {len(composition_root_violations)}")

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
        or flat_module_violations
        or domain_name_violations
        or repository_import_violations
        or service_package_import_violations
        or model_access_violations
        or import_cycle_violations
        or composition_root_violations
        or non_domain_import_violations
    ):
        print("\n💡 See ARCHITECTURE.md for the intended layering")
        return 1

    print("✅ No architecture violations found")
    return 0


if __name__ == "__main__":
    sys.exit(main())
