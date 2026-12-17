from dataclasses import dataclass
from typing import Self

from gateway.core.unit_of_work import UnitOfWork
from gateway.repositories.remote.remote_approval_repository import RemoteApprovalRepository
from gateway.repositories.remote.remote_command_repository import RemoteCommandRepository
from gateway.repositories.remote.remote_runner_repository import RemoteRunnerRepository
from gateway.repositories.remote.remote_session_event_repository import RemoteSessionEventRepository
from gateway.repositories.remote.remote_session_repository import RemoteSessionRepository


@dataclass(frozen=True)
class RemoteRepositories:
    runners: RemoteRunnerRepository
    sessions: RemoteSessionRepository
    events: RemoteSessionEventRepository
    commands: RemoteCommandRepository
    approvals: RemoteApprovalRepository

    @classmethod
    def on(cls, uow: UnitOfWork) -> Self:
        return cls(
            runners=RemoteRunnerRepository(uow),
            sessions=RemoteSessionRepository(uow),
            events=RemoteSessionEventRepository(uow),
            commands=RemoteCommandRepository(uow),
            approvals=RemoteApprovalRepository(uow),
        )
