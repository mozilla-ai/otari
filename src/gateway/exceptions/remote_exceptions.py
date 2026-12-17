from fastapi import status

from gateway.exceptions import TenancyConflictError, TenancyError, TenancyNotFoundError, TenancyValidationError
from gateway.models.remote import RemoteEventType, RemoteSessionState


class RemoteSessionTransitionError(TenancyConflictError):
    error_code = "remote_session_transition"

    def __init__(self, state: RemoteSessionState | None, event: RemoteEventType) -> None:
        super().__init__(f"a session in state {state or 'none'} cannot take a {event} event")
        self.state = state
        self.event = event


class RemoteSessionNotFoundError(TenancyNotFoundError):
    def __init__(self) -> None:
        super().__init__("Remote session not found")


class RemoteRunnerNotFoundError(TenancyNotFoundError):
    def __init__(self) -> None:
        super().__init__("Remote runner not found")


class RemoteEventRefusedError(TenancyValidationError):
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
    error_code = "remote_event_refused"


class RemoteContentUnavailableError(TenancyError):
    """Remote never stores a session's content unsealed, so without a content key it stores nothing."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    error_code = "remote_content_unavailable"

    def __init__(self) -> None:
        super().__init__("Remote sessions cannot be read or written: no content key is available")
