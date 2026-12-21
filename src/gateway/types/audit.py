import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime

from gateway.models.audit import AuditEvent


@dataclass(frozen=True)
class AuditFilter:
    workspace_id: uuid.UUID | None = None
    resource_type: str | None = None
    resource_id: str | None = None
    actor_user_id: uuid.UUID | None = None
    since: datetime | None = None
    until: datetime | None = None
    before_id: int | None = None


@dataclass(frozen=True)
class AuditQuery:
    """Built only from the caller's own organization, or by an operator for every organization."""

    organization_id: uuid.UUID | None
    all_organizations: bool
    workspace_id: uuid.UUID | None = None
    resource_type: str | None = None
    resource_id: str | None = None
    actor_user_id: uuid.UUID | None = None
    since: datetime | None = None
    until: datetime | None = None
    before_id: int | None = None

    @classmethod
    def organization(cls, organization_id: uuid.UUID, narrowed: AuditFilter) -> "AuditQuery":
        return cls(organization_id=organization_id, all_organizations=False, **asdict(narrowed))

    @classmethod
    def deployment(cls, narrowed: AuditFilter, *, organization_id: uuid.UUID | None = None) -> "AuditQuery":
        return cls(organization_id=organization_id, all_organizations=organization_id is None, **asdict(narrowed))


@dataclass(frozen=True)
class AuditEntry:
    event: AuditEvent
    actor_email: str | None


@dataclass(frozen=True)
class AuditPage:
    entries: Sequence[AuditEntry]
    next_cursor: int | None
