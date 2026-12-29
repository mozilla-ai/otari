"""None carries text the tenant's database sent, its URL or its key: any-vector's own errors carry
none, and a message here names only Otari's own facts.
"""

from collections.abc import Sequence

from fastapi import status

from gateway.core.error_codes import KEY_SCOPE_MISSING
from gateway.exceptions import (
    TenancyConflictError,
    TenancyError,
    TenancyForbiddenError,
    TenancyNotFoundError,
    TenancyValidationError,
    scope_challenge,
)
from gateway.types.key_scope import KeyScope


class VectorStoreNotFoundError(TenancyNotFoundError):
    # What a search had already been charged for embedding its query when this was raised, or None.
    charged: object | None = None

    def __init__(self) -> None:
        super().__init__("Vector store not found")


class CallerKeyGoneError(TenancyError):
    """The key, or its user, was deleted after the request authenticated. Worded as authentication words it."""

    status_code = status.HTTP_401_UNAUTHORIZED

    def __init__(self) -> None:
        super().__init__("Invalid API key")


class VectorStoreFileNotFoundError(TenancyNotFoundError):
    def __init__(self) -> None:
        super().__init__("Vector store file not found")


class VectorStoreFileAlreadyAttachedError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__("The file is already attached to this vector store")


class VectorStoreBeingRemovedError(TenancyConflictError):
    """A delete of the store, or a removal of the file, started and has not finished."""

    # What a search had already been charged for embedding its query when this was raised, or None.
    charged: object | None = None

    def __init__(self) -> None:
        super().__init__("This is being deleted: make the same delete request again to finish it")


class VectorDatabaseConnectionNotFoundError(TenancyNotFoundError):
    def __init__(self) -> None:
        super().__init__("This workspace has no vector database connection")


class NoVectorDatabaseError(TenancyConflictError):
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
    def __init__(self) -> None:
        super().__init__(
            "A vector store's embedding_model and embedding_dimension cannot be changed in place: its chunks were "
            "embedded with that model. Re-index the store with POST /api/v1/vector_stores/{vector_store_id}/reindexes."
        )


class ReindexNotFoundError(TenancyNotFoundError):
    def __init__(self) -> None:
        super().__init__("Vector store re-index not found")


class ReindexNotCompletedError(TenancyConflictError):
    def __init__(self, status: str) -> None:
        super().__init__(f"Only a completed re-index leaves an old index; this one is {status}")


class OldIndexGoneError(TenancyConflictError):
    def __init__(self, model: str) -> None:
        super().__init__(
            f"The index this re-index left was deleted, or its time is over. Re-index the vector store to {model} "
            "instead"
        )


class OldIndexBackInUseError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__("The vector store went back to the index this re-index left, so there is none to delete")


class ReindexSupersededError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__("The vector store has changed index since this re-index. Roll back its latest one first")


class ReindexUndoesNothingError(TenancyConflictError):
    def __init__(self, earlier: str, current: str) -> None:
        super().__init__(
            f"The vector store is already on that model: {earlier} reaches the same one as {current}. There is nothing "
            "to go back to"
        )


class ReindexInProgressError(TenancyConflictError):
    def __init__(self, reindex_id: str, model: str) -> None:
        super().__init__(
            f"The vector store is already being re-indexed to {model} ({reindex_id}). Cancel that first, or wait for it"
        )


class ReindexUnnecessaryError(TenancyValidationError):
    def __init__(self, model: str) -> None:
        super().__init__(f"The vector store already uses {model} with that dimension")


class ReindexNotPausedError(TenancyConflictError):
    def __init__(self, status: str) -> None:
        super().__init__(f"Only a paused re-index can be resumed; this one is {status}")


class ReindexOverError(TenancyConflictError):
    def __init__(self, status: str) -> None:
        super().__init__(f"The re-index is {status}, so it can no longer be cancelled")


class ConnectionInUseError(TenancyConflictError):
    def __init__(self, stores: int) -> None:
        super().__init__(
            f"The vector database connection is used by {stores} vector store(s); delete or forget them before "
            "removing it"
        )


class FileReadingRequiredError(TenancyForbiddenError):
    """The key may not read files, so it may not attach one where search hands its text back, or search for it."""

    error_code = KEY_SCOPE_MISSING
    challenge = scope_challenge(KeyScope.FILES_READ)

    def __init__(self, action: str = "Attaching a file to a vector store") -> None:
        super().__init__(f"{action} needs a key with the files:read scope.")


class InferenceRequiredError(TenancyForbiddenError):
    """The key may not call models, so it may not have a file or a query embedded on its behalf."""

    error_code = KEY_SCOPE_MISSING
    challenge = scope_challenge(KeyScope.INFERENCE_RUN)

    def __init__(self, action: str = "Attaching a file to a vector store") -> None:
        super().__init__(f"{action} needs a key with the inference:run scope.")


class ConnectionChangedError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__(
            "The workspace's vector database connection changed while the store was being created. Otari did not "
            "save the store, and removing the collection it made is best effort; try again."
        )


class ConnectionMovedMeanwhileError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__(
            "The workspace's vector database connection changed while this request was being checked, so the key sent "
            "was not saved. Read the connection, then send the request again."
        )


class ConnectionChangeRefusedError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__(
            "The connection's provider and api_base cannot change while vector stores are recorded on it, empty "
            "ones included. Delete or forget the stores first, or change only the key, the CA certificate and the "
            "defaults."
        )


class VectorDatabaseSettingRefusedError(TenancyValidationError):
    def __init__(self, field: str, reason: str) -> None:
        super().__init__(f"{field} {reason}")


class VectorDatabaseUnavailableError(TenancyError):
    """The database may have applied a request whose answer was lost, so the message claims nothing;
    a 502 naming only any-vector's error tag.
    """

    status_code = status.HTTP_502_BAD_GATEWAY
    # What a search had already been charged for embedding its query when this was raised, or None.
    charged: object | None = None

    def __init__(self, reason: str) -> None:
        super().__init__(
            f"The vector database could not complete the request ({reason}). Otari could not confirm what the "
            "database did, so it kept its records as they were; try again."
        )


class WorkspacePostgresDisabledError(VectorDatabaseUnavailableError):
    """The operator has not allowed workspaces a PostgreSQL database of their own, so none is dialed."""

    status_code = status.HTTP_403_FORBIDDEN

    def __init__(self) -> None:
        TenancyError.__init__(
            self,
            "This deployment does not allow a workspace's own PostgreSQL vector database. An operator who trusts the "
            "workspaces' database servers can set vector_store_workspace_postgres_enabled: true in config.yml, or "
            "OTARI_VECTOR_STORE_WORKSPACE_POSTGRES_ENABLED=true.",
        )


class ConnectionNotSavedError(TenancyError):
    """Raised before anything is written, so the connection is as it was."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    def __init__(self) -> None:
        super().__init__("The connection was not saved because Otari's own database was unavailable; try again.")


class VectorStoresDisabledError(TenancyNotFoundError):
    def __init__(self) -> None:
        super().__init__("Vector stores need the Files API, which this deployment has disabled")


class SharedDatabaseForgetRefusedError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__(
            "This vector store is on the deployment's shared vector database, and forgetting it is refused while "
            "that database is still configured: delete it instead. If that database is down or was replaced, the "
            "operator restores or replaces it as the vector stores documentation describes."
        )


class ForgottenVectorStoreNotFoundError(TenancyNotFoundError):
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


class VectorStoreSearchRefusedError(TenancyValidationError):
    """A search option Otari does not serve, or a filter it cannot express. The message names which."""

    # What the search had already been charged for embedding its query when this was raised, or None.
    charged: object | None = None

    def __init__(self, reason: str) -> None:
        super().__init__(reason)


class VectorStoreModelUnavailableError(TenancyConflictError):
    """The model the store's chunks were embedded with no longer resolves, so no query can be compared with them."""

    def __init__(self, model: str) -> None:
        super().__init__(
            f"The store's embedding model {model}, which its chunks were embedded with, no longer resolves on this "
            "deployment, so the store cannot be searched. Restore its configuration, or create a new store."
        )


class VectorStoreIndexMismatchError(TenancyConflictError):
    """The store's collection cannot take the query as asked: another dimension or distance, or no keyword index."""

    # What the search had already been charged for embedding its query when this was raised, or None.
    charged: object | None = None

    def __init__(self, reason: str) -> None:
        super().__init__(f"The vector store's collection cannot serve this search: {reason}.")


class VectorDatabaseTimeoutError(VectorDatabaseUnavailableError):
    """The tenant's vector database did not answer in time. A 504, with no text of the database's own."""

    status_code = status.HTTP_504_GATEWAY_TIMEOUT

    def __init__(self) -> None:
        super().__init__("the database did not answer in time")


class QueryEmbeddingEmptyError(TenancyError):
    """The embedding model answered the search query with no vector. A 502: the upstream failed."""

    status_code = status.HTTP_502_BAD_GATEWAY
    # What the query's embedding was charged, though it gave no vector.
    charged: object | None = None

    def __init__(self) -> None:
        super().__init__("The embedding model returned no vector for the query.")
