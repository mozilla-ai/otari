import uuid
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps._base import ContainerDep, UnitOfWorkDep, get_config
from gateway.api.deps.auth import (
    CallingKey,
    get_session_identity,
    record_auth_failure,
    refuse_ended_session,
    verify_api_key,
)
from gateway.container import Container, ContainerError
from gateway.core.config import GatewayConfig
from gateway.core.database import get_db
from gateway.core.unit_of_work import UnitOfWork
from gateway.log_config import logger
from gateway.models.api_keys import APIKey
from gateway.models.tenancy import User as TenancyUser
from gateway.ports.content_key_port import ContentKeyPort
from gateway.repositories.remote import RemoteRepositories
from gateway.services.remote import RemoteSessionService

_MEMBER_KEY_REQUIRED = "Otari Remote takes a member's own API key, not a service key."


def build_remote_session_service(uow: UnitOfWork, keys: ContentKeyPort | None) -> RemoteSessionService:
    return RemoteSessionService(uow, RemoteRepositories.on(uow), keys=keys)


def remote_content_keys(container: Container) -> ContentKeyPort | None:
    """None when the deployment's keys cannot be built: every call that reads or writes content then answers 503."""
    try:
        return container.resolve(ContentKeyPort, None)
    except (ContainerError, ValueError, ImportError) as exc:
        logger.warning("Remote cannot build content keys: %s", type(exc).__name__)
        return None


def get_remote_session_service(uow: UnitOfWorkDep, container: ContainerDep) -> RemoteSessionService:
    return build_remote_session_service(uow, remote_content_keys(container))


RemoteSessionServiceDep = Annotated[RemoteSessionService, Depends(get_remote_session_service)]


def _member_key_user(api_key: APIKey) -> str:
    if api_key.is_service_key or not api_key.user_id:
        record_auth_failure("remote_not_member_key")
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=_MEMBER_KEY_REQUIRED)
    return api_key.user_id


async def get_remote_client_user(
    request: Request,
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> str:
    """The signed-in member, or the member whose API key holds the route's scope. Never the master
    key or an access token: either would reach every session's agent from outside the owner's account.
    """
    if session_identity is not None:
        if getattr(request.state, "personal_access_token", False):
            record_auth_failure("remote_access_token")
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access tokens cannot use Otari Remote")
        return str(session_identity.id)
    refuse_ended_session(request, config)
    return _member_key_user(await verify_api_key(request, db, config))


RemoteClientUser = Annotated[str, Depends(get_remote_client_user)]


@dataclass(frozen=True)
class RemoteRunnerCaller:
    user_id: str
    workspace_id: uuid.UUID


async def get_remote_runner_caller(api_key: CallingKey) -> RemoteRunnerCaller:
    return RemoteRunnerCaller(user_id=_member_key_user(api_key), workspace_id=api_key.workspace_id)


RemoteRunnerCallerDep = Annotated[RemoteRunnerCaller, Depends(get_remote_runner_caller)]
