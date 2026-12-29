from gateway.exceptions import TenancyError, TenancyValidationError


class SecretBoxUnavailableTenancyError(TenancyError):
    """A 500, not a 400: a missing secret key is a deployment gap that must reach 5xx alerting."""

    def __init__(self, stored: str = "provider credentials") -> None:
        super().__init__(
            f"OTARI_SECRET_KEY is not set or is empty; it is required to store {stored}. "
            "Generate one with `otari gen-secret-key`."
        )


class UnresolvedRedactionError(TenancyValidationError):
    """Raised by ``restore_redacted_values`` when an edited list entry cannot be tied to a stored
    credential; names no field and no value.
    """

    def __init__(self) -> None:
        super().__init__("An edited list entry still contains the masked value ***; re-enter its credential")


__all__ = [
    "SecretBoxUnavailableTenancyError",
    "UnresolvedRedactionError",
]
