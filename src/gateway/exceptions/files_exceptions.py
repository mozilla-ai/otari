"""Errors that the files domain may raise, each carrying the status it renders as."""

from fastapi import status

from gateway.exceptions import TenancyConflictError, TenancyError, TenancyNotFoundError, TenancyValidationError


class FilesDisabledError(TenancyNotFoundError):
    """The deployment does not serve files.

    A 404 rather than a 403: a switched-off feature has no resource to refuse
    access to, and the paths behave as if they were never mounted.
    """

    def __init__(self) -> None:
        super().__init__("File uploads are disabled")


class FileNotServedError(TenancyNotFoundError):
    """No file under this ID is served to this caller.

    One status and one message for four facts: the ID names nothing, it names
    another user's or another workspace's file, the file is deleted, or it has
    expired. Telling them apart would make the response an existence oracle
    over other tenants' uploads.
    """

    def __init__(self) -> None:
        super().__init__("File not found")


class EmptyUploadError(TenancyValidationError):
    """The upload carried no bytes, which is not a file this API stores."""

    def __init__(self) -> None:
        super().__init__("Uploaded file is empty")


class ReservedPurposeError(TenancyValidationError):
    """The upload named a purpose only the gateway's own code execution stores files under."""

    def __init__(self, purpose: str) -> None:
        super().__init__(f"The purpose {purpose!r} is reserved for code-execution outputs")


class UploadTooLargeError(TenancyError):
    """The upload ran past the deployment's size ceiling."""

    status_code = status.HTTP_413_CONTENT_TOO_LARGE

    def __init__(self, max_bytes: int) -> None:
        super().__init__(f"File exceeds maximum upload size of {max_bytes // (1024 * 1024)} MB")


class WorkspaceStorageFullError(TenancyError):
    """The upload would take its workspace past the deployment's storage allowance."""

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
    """The page token names no position this gateway issued."""

    def __init__(self) -> None:
        super().__init__("Invalid page token")


class FileStorageError(TenancyError):
    """The bytes could not be written, read back or removed.

    The caller is told only that the deployment failed. The message names the
    file, and reaches the operator through the log.
    """

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR

    def __init__(self, message: str) -> None:
        super().__init__(message)


class ProviderAttachmentError(TenancyError):
    """A file a request attached cannot be given to the provider's own code execution.

    Each of these refuses the request rather than answering without the file,
    because the request asked for code to be run over that file and the code
    would not find it.
    The status is each subclass's own.
    """


class ProviderAttachmentRefusedError(TenancyValidationError, ProviderAttachmentError):
    """What the request asked for cannot be done here, whatever the provider says."""


class AttachedFileUnavailableError(ProviderAttachmentRefusedError):
    """The deployment holds no usable file under the ID the request attached."""

    def __init__(self, file_id: str | None = None) -> None:
        named = f"Attached file {file_id}" if file_id else "An attached file"
        super().__init__(f"{named} does not exist, or holds no bytes here")


class AttachedFileExpiresTooSoonError(ProviderAttachmentRefusedError):
    """The file has too little left for a provider to hold a copy no longer than Otari does."""

    def __init__(self) -> None:
        super().__init__("An attached file expires too soon to be copied to the provider")


class ProviderUploadDisabledError(ProviderAttachmentRefusedError):
    """The deployment does not upload a copy of an attached file to a provider."""

    def __init__(self) -> None:
        super().__init__("This deployment does not upload attached files to a provider")


class NoCandidateHoldsCopiesError(ProviderAttachmentRefusedError):
    """No model the request may reach runs code over a file copied to its provider."""

    def __init__(self) -> None:
        super().__init__("No model this request may use can run code over an attached file")


class ProviderUploadFailedError(ProviderAttachmentError):
    """A copy of the attached file could not be put at the provider.

    A 502 because nothing the caller sent is wrong: the provider refused the
    copy, would not be reached, or the bytes could not be read back.
    """

    status_code = status.HTTP_502_BAD_GATEWAY

    def __init__(self) -> None:
        super().__init__("An attached file could not be made available to the provider's code execution")


class InlineAttachmentsTooLargeError(TenancyValidationError):
    """A request's attachments pass what its provider accepts inline, and could not be moved to its file storage."""

    def __init__(self, max_bytes: int) -> None:
        super().__init__(
            f"Invalid request: the attachments exceed the {max_bytes} bytes Gemini accepts inline in one request, "
            "and they could not be moved to Gemini's file storage. Send fewer or smaller attachments."
        )


class ProviderCopyNotRecordedError(Exception):
    """The database refused a provider copy's row, most often because another request recorded one first."""


class FileOverBudgetError(Exception):
    """A file ran past the bytes the reply may still store."""


class ProviderFileUnavailableError(Exception):
    """The provider cannot serve a file now: it refused, the connection failed, or the file names no container."""
