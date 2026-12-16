from dataclasses import asdict, dataclass
from typing import Any

import any_fetch
import any_search
from gateway.core.error_codes import (
    ERROR_PROVIDER_HEADER,
    ERROR_RETRYABLE_HEADER,
    ERROR_STATUS_HEADER,
    ERROR_TAG_HEADER,
)

CALL_LIMIT_TAG = "call_limit"
INVALID_INPUT_TAG = "invalid_input"
BUDGET_EXCEEDED_TAG = "budget_exceeded"
# A provider call that failed before it was sent: an unreadable instance key, an option the provider
# does not take, or another exception, logged by class alone.
MISSING_CREDENTIAL_TAG = "missing_credential"
UNSUPPORTED_OPTION_TAG = "unsupported_option"
INTERNAL_ERROR_TAG = "internal_error"

_RETRYABLE_TAGS = frozenset({"timeout"})
_CLIENT_ERROR = 400
_TOO_MANY_REQUESTS = 429
_SERVER_ERROR = 500


@dataclass(frozen=True)
class WebToolFailure:
    provider: str | None
    status: int | None
    tag: str
    retryable: bool

    @classmethod
    def of(cls, provider: str | None, status: int | None, tag: str) -> "WebToolFailure":
        """Only an error status is kept: an answer that came back 200 and could not be read failed
        with no status of its own.
        """
        status = status if status is not None and status >= _CLIENT_ERROR else None
        retryable = tag in _RETRYABLE_TAGS or status == _TOO_MANY_REQUESTS or (status or 0) >= _SERVER_ERROR
        return cls(provider=provider, status=status, tag=tag, retryable=retryable)

    @classmethod
    def from_provider_error(cls, error: any_search.ProviderError | any_fetch.ProviderError) -> "WebToolFailure":
        return cls.of(error.provider, error.status, error.tag)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def as_span_error(self) -> dict[str, Any]:
        return {"error_type": self.tag, "error_status": self.status, "error_provider": self.provider}

    def as_headers(self) -> dict[str, str]:
        headers = {ERROR_TAG_HEADER: self.tag, ERROR_RETRYABLE_HEADER: "true" if self.retryable else "false"}
        if self.provider is not None:
            headers[ERROR_PROVIDER_HEADER] = self.provider
        if self.status is not None:
            headers[ERROR_STATUS_HEADER] = str(self.status)
        return headers


def failed_text(provider: str | None, action: str, tag: str, status: int | None) -> str:
    detail = tag if status is None else f"{tag}, HTTP {status}"
    return f"{provider} {action} failed ({detail})"
