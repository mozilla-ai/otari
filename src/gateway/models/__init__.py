"""ORM models. Importing any module in this package registers every table.

Alembic autogenerate and ``create_all`` need the whole schema in ``Base.metadata``.
A table module missing from the import list below looks deleted to Alembic, which
then proposes dropping its tables.

Put a table in its domain's model module. A module that declares tables must be
in the list; one that declares none (`base`, `mcp`) stays out.
"""

from gateway.models import (  # noqa: F401
    account_import,
    api_keys,
    budgets,
    catalog,
    files,
    guardrails,
    health_checks,
    identity,
    inference,
    mcp_catalog,
    organizations,
    platform,
    playground,
    pricing,
    provider_keys,
    providers,
    rate_limits,
    routing,
    tenancy,
    tools,
    traces,
    update_check,
    usage,
    users,
)
