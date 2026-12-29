from fastapi import status

from gateway.core.error_codes import STORED_STATE_ON_MANAGED_CREDENTIAL
from gateway.exceptions import TenancyConflictError, TenancyError, TenancyNotFoundError, TenancyValidationError


class EmbeddingOptionUnsupportedError(TenancyValidationError):
    def __init__(self, option: str, selector: str) -> None:
        # The selector the caller sent, never the resolved provider, so an alias
        # does not reveal its target.
        super().__init__(f"'{option}' is not supported for model '{selector}'")


class StoredStateOnManagedCredentialError(TenancyValidationError):
    error_code = STORED_STATE_ON_MANAGED_CREDENTIAL

    def __init__(self, field: str) -> None:
        super().__init__(
            f"{field} cannot be used on this route: it resolves to a provider account this gateway manages "
            "on behalf of many workspaces, and the id addresses state stored on that account rather than on "
            "your workspace. Send the previous turns in input instead, or use a model served by your own "
            "provider key."
        )


class CountryDatabaseInvalidError(TenancyValidationError): ...


class CountryDatabaseTooLargeError(TenancyError):
    status_code = status.HTTP_413_CONTENT_TOO_LARGE

    def __init__(self, limit_bytes: int) -> None:
        super().__init__(f"The file is larger than {limit_bytes // (1024 * 1024)} MiB")


class CountryDatabaseNotFoundError(TenancyNotFoundError):
    def __init__(self) -> None:
        super().__init__("No country file is stored")


class VideoJobNotFoundError(TenancyNotFoundError):
    def __init__(self, video_id: str) -> None:
        super().__init__(f"Video '{video_id}' not found")


class CountryDatabaseInUseError(TenancyConflictError):
    def __init__(self, needed_by: str) -> None:
        super().__init__(
            f"The stored country file is the only country source for {needed_by}: set client_country_header or "
            "client_country_database before removing it"
        )
