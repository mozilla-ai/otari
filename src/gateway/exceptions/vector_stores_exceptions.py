"""Errors that the vector-stores domain may raise, each carrying the status it renders as.

None carries text the tenant's database sent, its URL or its key: any-vector's
own errors carry none, and a message here names only Otari's own facts.
"""

from collections.abc import Sequence

from fastapi import status

from gateway.exceptions import (
    TenancyConflictError,
    TenancyError,
    TenancyForbiddenError,
    TenancyNotFoundError,
    TenancyValidationError,
)


class VectorStoreNotFoundError(TenancyNotFoundError):
    """No store under this ID is served to this caller: it names nothing, or another workspace's store."""

    def __init__(self) -> None:
        super().__init__("Vector store not found")


class VectorStoreFileNotFoundError(TenancyNotFoundError):
    """The file is not attached to this store."""

    def __init__(self) -> None:
        super().__init__("Vector store file not found")


class VectorStoreFileAlreadyAttachedError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__("The file is already attached to this vector store")


class VectorStoreBeingRemovedError(TenancyConflictError):
    """A delete of the store, or a removal of the file, started and has not finished."""

    def __init__(self) -> None:
        super().__init__("This is being deleted: make the same delete request again to finish it")


class VectorDatabaseConnectionNotFoundError(TenancyNotFoundError):
    def __init__(self) -> None:
        super().__init__("This workspace has no vector database connection")


class NoVectorDatabaseError(TenancyConflictError):
    """Neither the workspace nor the deployment names a vector database to keep a store in."""

    def __init__(self) -> None:
        super().__init__(
            "No vector database is configured for this workspace. Connect one with "
            "PUT /api/v1/workspaces/{workspace_id}/vector-database, or ask the operator to configure one."
        )


class EmbeddingModelRequiredError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__(
            "A vector store needs an embedding model: pass embedding_model, or set a default embedding model on "
            "the workspace's vector database connection"
        )


class EmbeddingModelChangeRefusedError(TenancyValidationError):
    """A store is pinned to its embedding model until managed re-indexing exists."""

    def __init__(self) -> None:
        super().__init__(
            "A vector store's embedding_model and embedding_dimension cannot be changed: its chunks were embedded "
            "with that model. Create a new vector store to use another model."
        )


class ConnectionInUseError(TenancyConflictError):
    def __init__(self, stores: int) -> None:
        super().__init__(
            f"The vector database connection is used by {stores} vector store(s); delete or forget them before "
            "removing it"
        )


class FileReadingRequiredError(TenancyForbiddenError):
    """The key may not read files, so it may not put one where search would hand its text back."""

    def __init__(self) -> None:
        super().__init__("Attaching a file to a vector store needs a key with the files:read scope.")


class InferenceRequiredError(TenancyForbiddenError):
    """The key may not call models, so it may not have a file embedded on its behalf."""

    def __init__(self) -> None:
        super().__init__("Attaching a file to a vector store needs a key with the inference:run scope.")


class ConnectionChangedError(TenancyConflictError):
    """The workspace's connection changed or went away while a store was being created on it."""

    def __init__(self) -> None:
        super().__init__(
            "The workspace's vector database connection changed while the store was being created. Otari did not "
            "save the store, and removing the collection it made is best effort; try again."
        )


class ConnectionChangeRefusedError(TenancyConflictError):
    """The connection's database cannot move while any store is recorded on it, an empty one included."""

    def __init__(self) -> None:
        super().__init__(
            "The connection's provider and api_base cannot change while vector stores are recorded on it, empty "
            "ones included. Delete or forget the stores first, or change only the key and the defaults."
        )


class VectorDatabaseSettingRefusedError(TenancyValidationError):
    """A connection setting cannot be stored as given."""

    def __init__(self, field: str, reason: str) -> None:
        super().__init__(f"{field} {reason}")


class VectorDatabaseUnavailableError(TenancyError):
    """The tenant's vector database refused, did not answer, or did not confirm, so Otari's records stay as they were.

    The database itself may have applied a request whose answer was lost, so the
    message claims nothing about it.

    A 502: the request was sound and the upstream it needs failed. The message
    names the kind of failure from any-vector's error tag, never the database's
    own text.
    """

    status_code = status.HTTP_502_BAD_GATEWAY

    def __init__(self, reason: str) -> None:
        super().__init__(
            f"The vector database could not complete the request ({reason}). Otari could not confirm what the "
            "database did, so it kept its records as they were; try again."
        )


class ConnectionNotSavedError(TenancyError):
    """Otari's own database failed to end the request's first transaction before the address lookup.

    Raised before anything is written, so the connection is as it was.
    """

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    def __init__(self) -> None:
        super().__init__("The connection was not saved because Otari's own database was unavailable; try again.")


class VectorStoresDisabledError(TenancyNotFoundError):
    """The deployment does not serve files, which every vector store is built from. Answers as if unmounted."""

    def __init__(self) -> None:
        super().__init__("Vector stores need the Files API, which this deployment has disabled")


class SharedDatabaseForgetRefusedError(TenancyConflictError):
    """A store on the deployment's shared database is not forgotten while that database is still configured."""

    def __init__(self) -> None:
        super().__init__(
            "This vector store is on the deployment's shared vector database, and forgetting it is refused while "
            "that database is still configured: delete it instead. If that database is down or was replaced, the "
            "operator restores or replaces it as the vector stores documentation describes."
        )


class ForgottenVectorStoreNotFoundError(TenancyNotFoundError):
    """A page cursor names no record this caller may list."""

    def __init__(self) -> None:
        super().__init__("Forgotten vector store record not found")


class VisibilityChangeRefusedError(TenancyForbiddenError):
    """The caller reaches the store but did not create it, so its visibility is not theirs to change."""

    def __init__(self) -> None:
        super().__init__("Only the user who created this vector store may change its visibility")


class OthersFilesBlockPrivateError(TenancyConflictError):
    """The store holds files other people attached, who could no longer see or remove them once it is private."""

    def __init__(self, named: Sequence[str], total: int) -> None:
        """``named`` are some of the ``total`` files in the way. Whoever is told this reaches the store's file list."""
        rest = f" and {total - len(named)} more" if total > len(named) else ""
        super().__init__(
            "This vector store holds files that other people attached, who could no longer see or remove them "
            "once it is private. Remove those files from the store first, then make it private: "
            f"{', '.join(named)}{rest}"
        )


class PrivateStoreOwnerRequiredError(TenancyValidationError):
    """A key with no user asked for a private store, which nobody could then reach."""

    def __init__(self) -> None:
        super().__init__(
            "This API key belongs to no user, so a store it creates cannot be private to anyone: send "
            'visibility "workspace" to create one shared with the workspace'
        )
