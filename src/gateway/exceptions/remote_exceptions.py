from gateway.exceptions import TenancyConflictError
from gateway.models.remote import RemoteEventType, RemoteSessionState


class RemoteSessionTransitionError(TenancyConflictError):
    error_code = "remote_session_transition"

    def __init__(self, state: RemoteSessionState | None, event: RemoteEventType) -> None:
        super().__init__(f"a session in state {state or 'none'} cannot take a {event} event")
        self.state = state
        self.event = event
