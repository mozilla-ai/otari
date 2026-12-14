"""Errors that the vector-stores domain may raise, each carrying the status it renders as.

None carries text the tenant's database sent, its URL or its key: any-vector's
own errors carry none, and a message here names only Otari's own facts.
"""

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
            f"The vector database connection is used by {stores} vector store(s); delete them before removing it"
        )


class FileReadingRequiredError(TenancyForbiddenError):
    """The key may not read files, so it may not attach one where search hands its text back, or search for it."""

    def __init__(self, action: str = "Attaching a file to a vector store") -> None:
        super().__init__(f"{action} needs a key with the files:read scope.")


class InferenceRequiredError(TenancyForbiddenError):
    """The key may not call models, so it may not have a file or a query embedded on its behalf."""

    def __init__(self, action: str = "Attaching a file to a vector store") -> None:
        super().__init__(f"{action} needs a key with the inference:run scope.")


class ConnectionChangedError(TenancyConflictError):
    """The workspace's connection changed or went away while a store was being created on it."""

    def __init__(self) -> None:
        super().__init__(
            "The workspace's vector database connection changed while the store was being created. Nothing was "
            "created; try again."
        )


class ConnectionChangeRefusedError(TenancyConflictError):
    """The connection's database cannot move while stores keep collections in it."""

    def __init__(self) -> None:
        super().__init__(
            "The connection's provider and api_base cannot change while vector stores use it: their chunks live "
            "in that database. Delete the stores first, or change only the key."
        )


class VectorDatabaseSettingRefusedError(TenancyValidationError):
    """A connection setting cannot be stored as given."""

    def __init__(self, field: str, reason: str) -> None:
        super().__init__(f"{field} {reason}")


class VectorDatabaseUnavailableError(TenancyError):
    """The tenant's vector database refused or did not answer, so nothing was changed.

    A 502: the request was sound and the upstream it needs failed. The message
    names the kind of failure from any-vector's error tag, never the database's
    own text.
    """

    status_code = status.HTTP_502_BAD_GATEWAY
    # What a search had already been charged for embedding its query when this was raised, or None.
    charged: object | None = None

    def __init__(self, reason: str) -> None:
        super().__init__(
            f"The vector database could not complete the request ({reason}). Nothing was changed; try again."
        )


class VectorStoresDisabledError(TenancyNotFoundError):
    """The deployment does not serve files, which every vector store is built from. Answers as if unmounted."""

    def __init__(self) -> None:
        super().__init__("Vector stores need the Files API, which this deployment has disabled")


class VectorStoreSearchRefusedError(TenancyValidationError):
    """A search option Otari does not serve, or a filter it cannot express. The message names which."""

    # What the search had already been charged for embedding its query when this was raised, or None.
    charged: object | None = None

    def __init__(self, reason: str) -> None:
        super().__init__(reason)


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
