from enum import StrEnum


class ProviderDetail(StrEnum):
    """These are client-visible API contract values, so a change to one needs a deprecation plan."""

    ACCOUNT_QUOTA = (
        "The upstream provider account is over one of its service quotas. "
        "Raise the quota, or route this model to another provider."
    )
    BAD_REQUEST = "The provider rejected the request as invalid (check the model name and parameters)"
    BILLING = (
        "The upstream provider account is out of credit or over its billing limit. "
        "Top up the provider account, or route this model to a provider that has credit."
    )
    CREDENTIALS = "The provider rejected the gateway's credentials"
    ERROR = "LLM provider error"
    MODEL_NOT_FOUND = "The requested model was not found on the provider"
    RATE_LIMITED = "The provider rate-limited this request"
    REQUEST_TOO_LARGE = "The provider refused the request as too large (reduce the request size)"
    STREAM_INTERRUPTED = "The provider's stream ended before it finished"
    TIMEOUT = "LLM provider timeout"
