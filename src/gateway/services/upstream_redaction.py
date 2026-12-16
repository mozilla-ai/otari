"""Lives in the service layer because model_discovery_service renders the same text and services may
not import gateway.api.
"""

import re

from gateway.core.error_details import ProviderDetail
from gateway.secret_shapes import CREDENTIAL_SHAPES, REDACTION_PLACEHOLDER

PASSTHROUGH_PROVIDER_ERROR_DETAIL = "The request could not be completed by the provider"

# Providers occasionally echo the offending request back in the error body, so an exposed message is
# capped.
MAX_EXPOSED_DETAIL_CHARS = 400
# Applied in order so a URL is masked before the trailing catch-all can pick apart its path.
_SECRET_SHAPES: tuple[re.Pattern[str], ...] = (
    *CREDENTIAL_SHAPES,
    # A managed-model request runs on the platform's provider account; naming it would reveal whose
    # credentials served a workspace user.
    re.compile(r"\b(?:org|proj|acct|account)[-_][A-Za-z0-9]{6,}", re.IGNORECASE),
    # An AWS resource name (ARN) holds the operator's account ID and the names of its resources.
    re.compile(r"\barn:aws[a-z-]*:[A-Za-z0-9:/_.+=@*-]+", re.IGNORECASE),
    # A self-hosted or proxied api_base is gateway topology the caller should not learn, and a
    # credential is sometimes embedded in one.
    re.compile(r"\bhttps?://\S+", re.IGNORECASE),
    # Azure OpenAI and Mistral issue prefixless 32-character API keys.
    re.compile(r"\b[A-Za-z0-9]{32}\b"),
    # Catch-all for key material with no recognizable prefix: long unbroken alphanumeric runs are
    # tokens, not prose.
    re.compile(r"[A-Za-z0-9_-]{40,}"),
    # Masks any whole 12-digit number, since a bare AWS account ID has no other marker; runs after
    # the key shapes.
    re.compile(r"(?<![\d.])\d{4}-?\d{4}-?\d{4}(?!\.?\d)"),
)

# Echoed requests can hold prompt text or tool arguments, so payload-shaped text is rejected whole;
# text after Cohere's invalid request: is exempt.
_PAYLOAD_ECHO = re.compile(
    r"(?:[\"']?(?:messages|input|prompt|tools?|tool_calls|response|request_body|body|content|input_value)[\"']?\s*[:=]|(?<!invalid\s)[\"']?request[\"']?\s*[:=]|[\"']?request[\"']?\s*[:=]\s*[\"'{[]|\b(?:messages|input|tools?|tool_calls)(?:\.\d+|\[[^]]+\])+\.(?:content|input_value)\s*:\s*(?:(?:input_)?value\s*=|[\"'{[]))",
    re.IGNORECASE,
)


def redact_upstream_message(message: str) -> str:
    """The same text is persisted on the usage row every workspace member reads, so it is redacted
    before storing as well as before returning.
    """
    redacted = message.strip()
    if _PAYLOAD_ECHO.search(redacted):
        return ""
    for pattern in _SECRET_SHAPES:
        redacted = pattern.sub(REDACTION_PLACEHOLDER, redacted)
    redacted = " ".join(redacted.split())
    if len(redacted) > MAX_EXPOSED_DETAIL_CHARS:
        redacted = redacted[: MAX_EXPOSED_DETAIL_CHARS - len("...")].rstrip() + "..."
    return redacted


def redacted_upstream_detail(message: str, fallback: str) -> str:
    redacted = redact_upstream_message(message)
    explanatory = redacted.replace("[redacted]", "")
    if not any(char.isalpha() for char in explanatory):
        return fallback
    return redacted


def stored_error_message(error: str | None) -> str | None:
    """Redacting at write time covers every reader of UsageLog.error_message, which includes
    viewers.
    """
    if error is None:
        return None
    return redacted_upstream_detail(error, ProviderDetail.ERROR)
