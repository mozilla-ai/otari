from fastapi import status

from gateway.core.error_codes import USER_NOT_FOUND
from gateway.exceptions import TenancyConflictError, TenancyError, TenancyNotFoundError, TenancyValidationError


class FilesDisabledError(TenancyNotFoundError):
    """A 404 rather than a 403: a switched-off feature has no resource to refuse access to."""

    def __init__(self) -> None:
        super().__init__("File uploads are disabled")


class FileNotServedError(TenancyNotFoundError):
    """One status and message for an unknown, foreign, deleted or expired file, so the response is
    not an existence oracle over other tenants' uploads.
    """

    def __init__(self) -> None:
        super().__init__("File not found")


class FileOwnerNotFoundError(TenancyNotFoundError):
    error_code = USER_NOT_FOUND

    def __init__(self, user_id: str) -> None:
        super().__init__(f"User '{user_id}' not found")


class EmptyUploadError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("Uploaded file is empty")


class ReservedPurposeError(TenancyValidationError):
    def __init__(self, purpose: str) -> None:
        super().__init__(f"The purpose {purpose!r} is reserved for code-execution outputs")


class UploadTooLargeError(TenancyError):
    status_code = status.HTTP_413_CONTENT_TOO_LARGE

    def __init__(self, max_bytes: int) -> None:
        super().__init__(f"File exceeds maximum upload size of {max_bytes // (1024 * 1024)} MB")


class WorkspaceStorageFullError(TenancyError):
    status_code = status.HTTP_413_CONTENT_TOO_LARGE

    def __init__(self) -> None:
        super().__init__("This upload would exceed the workspace's file storage limit; delete files to upload more")


class InvalidFilePathError(TenancyValidationError):
    """A file path that names no place in a tree: empty, absolute past its root, or climbing out of it."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"Invalid file path: {reason}")


class FilePathNeedsWorkspaceError(TenancyValidationError):
    """A path names a file inside one workspace, and the master key acts in none."""

    def __init__(self) -> None:
        super().__init__("Files addressed by path need an API key: the master key acts in no single workspace")


class FilePathTakenError(TenancyConflictError):
    """Another write landed at the same path while this one was committing, and kept landing on a retry."""

    def __init__(self) -> None:
        super().__init__("Another write to this path landed at the same time; try again")


class UnknownPageCursorError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("Invalid page token")


class FileStorageError(TenancyError):
    """The caller is told only that the deployment failed; the message names the file and reaches
    the operator through the log.
    """

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR

    def __init__(self, message: str) -> None:
        super().__init__(message)


class ProviderAttachmentError(TenancyError): ...


class ProviderAttachmentRefusedError(TenancyValidationError, ProviderAttachmentError): ...


class AttachedFileUnavailableError(ProviderAttachmentRefusedError):
    def __init__(self, file_id: str | None = None) -> None:
        named = f"Attached file {file_id}" if file_id else "An attached file"
        super().__init__(f"{named} does not exist, or holds no bytes here")


class AttachedFileExpiresTooSoonError(ProviderAttachmentRefusedError):
    def __init__(self) -> None:
        super().__init__("An attached file expires too soon to be copied to the provider")


class ProviderUploadDisabledError(ProviderAttachmentRefusedError):
    def __init__(self) -> None:
        super().__init__("This deployment does not upload attached files to a provider")


class NoCandidateHoldsCopiesError(ProviderAttachmentRefusedError):
    def __init__(self) -> None:
        super().__init__("No model this request may use can run code over an attached file")


class ProviderUploadFailedError(ProviderAttachmentError):
    """A 502 because nothing the caller sent is wrong."""

    status_code = status.HTTP_502_BAD_GATEWAY

    def __init__(self) -> None:
        super().__init__("An attached file could not be made available to the provider's code execution")


class InlineAttachmentsTooLargeError(TenancyValidationError):
    def __init__(self, max_bytes: int) -> None:
        super().__init__(
            f"Invalid request: the attachments exceed the {max_bytes} bytes Gemini accepts inline in one request, "
            "and they could not be moved to Gemini's file storage. Send fewer or smaller attachments."
        )


class ProviderCopyNotRecordedError(Exception): ...


class FileOverBudgetError(Exception): ...


class ProviderFileUnavailableError(Exception): ...
