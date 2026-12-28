import json
import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from gateway.types.audit import AuditEntry

AUDIT_CSV_COLUMNS = (
    "id",
    "occurred_at",
    "organization_id",
    "workspace_id",
    "actor_kind",
    "actor_user_id",
    "actor_email",
    "actor_key_id",
    "resource_type",
    "resource_id",
    "action",
    "changes",
    "trace_id",
)


class AuditActorPublic(BaseModel):
    kind: str = Field(
        description=(
            "How the change was authenticated: 'session' (dashboard sign-in), 'master_key', 'api_key', or 'system' "
            "(a worker or the config.yml sync at startup)."
        )
    )
    user_id: uuid.UUID | None = Field(description="The person who made the change; null for an API key or 'system'.")
    email: str | None = Field(description="That person's current email address; null once the account is gone.")
    key_id: str | None = Field(description="The API key that made the change, when one did.")


class AuditChangePublic(BaseModel):
    old: Any = Field(
        description="The value before the change; null when created, or '<unloaded>' when it was not loaded."
    )
    new: Any = Field(description="The value after the change; null when deleted.")


class AuditEventPublic(BaseModel):
    """One change to an audited setting. A secret's value is never shown: it reads ``"<set>"`` or null."""

    id: int
    occurred_at: datetime
    organization_id: uuid.UUID | None = Field(description="Null for a deployment-wide row.")
    workspace_id: uuid.UUID | None
    actor: AuditActorPublic
    resource_type: str = Field(description="The table the changed row is in, such as 'api_keys' or 'budgets'.")
    resource_id: str = Field(description="The changed row's primary key; a composite key is joined with commas.")
    action: str = Field(description="'create', 'update' or 'delete'.")
    changes: dict[str, AuditChangePublic] = Field(description="Each audited column the change touched.")
    trace_id: str | None = Field(description="The trace of the request that made the change, when traced.")


class AuditEventListPublic(BaseModel):
    data: list[AuditEventPublic]
    next_cursor: int | None = Field(description="Pass as ``cursor`` for the next, older page; null on the last.")


def audit_event_public(entry: AuditEntry) -> AuditEventPublic:
    event = entry.event
    return AuditEventPublic(
        id=event.id,
        occurred_at=event.occurred_at,
        organization_id=event.organization_id,
        workspace_id=event.workspace_id,
        actor=AuditActorPublic(
            kind=event.actor_kind,
            user_id=event.actor_user_id,
            email=entry.actor_email,
            key_id=event.actor_key_id,
        ),
        resource_type=event.resource_type,
        resource_id=event.resource_id,
        action=event.action,
        changes={name: AuditChangePublic(**change) for name, change in event.changes.items()},
        trace_id=event.trace_id,
    )


_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _csv_cell(value: object) -> object:
    if isinstance(value, str) and value.startswith(_CSV_FORMULA_PREFIXES):
        return f"'{value}"
    return value


def audit_csv_row(entry: AuditEntry) -> tuple[object, ...]:
    event = entry.event
    return (
        event.id,
        event.occurred_at.isoformat(),
        event.organization_id or "",
        event.workspace_id or "",
        event.actor_kind,
        event.actor_user_id or "",
        _csv_cell(entry.actor_email or ""),
        _csv_cell(event.actor_key_id or ""),
        event.resource_type,
        _csv_cell(event.resource_id),
        event.action,
        json.dumps(event.changes, sort_keys=True),
        event.trace_id or "",
    )
