from gateway.core.unit_of_work import UnitOfWork
from gateway.ports.content_key_port import ContentKeyPort
from gateway.repositories.remote import RemoteRepositories
from gateway.services.remote import RemoteSessionService


def build_remote_session_service(uow: UnitOfWork, keys: ContentKeyPort | None) -> RemoteSessionService:
    return RemoteSessionService(uow, RemoteRepositories.on(uow), keys=keys)
