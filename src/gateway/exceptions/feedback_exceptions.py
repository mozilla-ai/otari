from fastapi import status

from gateway.exceptions import TenancyValidationError

UNSHAREABLE_EMAIL = "We can't reply to this email address. Send your message without it."
ANOTHER_ACCOUNT = "You're signed in as someone else now. Reload the page and try again."


class FeedbackDeliveryError(Exception):
    def __init__(self, status_code: int = 503, retry_after: int | None = None) -> None:
        self.status_code = status_code
        self.retry_after = retry_after
        super().__init__("Feedback delivery could not be confirmed")


class UnshareableEmailError(TenancyValidationError):
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT

    def __init__(self) -> None:
        super().__init__(UNSHAREABLE_EMAIL)


class AnotherAccountError(TenancyValidationError):
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT

    def __init__(self) -> None:
        super().__init__(ANOTHER_ACCOUNT)
