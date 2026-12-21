from dataclasses import dataclass
from typing import Self

from gateway.core.unit_of_work import UnitOfWork
from gateway.repositories.audit.audit_event_repository import AuditEventRepository


@dataclass(frozen=True)
class AuditRepositories:
    events: AuditEventRepository

    @classmethod
    def on(cls, uow: UnitOfWork) -> Self:
        return cls(events=AuditEventRepository(uow))
