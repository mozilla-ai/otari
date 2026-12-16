from fastapi import status

from gateway.exceptions import TenancyValidationError


class UsageTagFilterError(TenancyValidationError):
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT

    def __init__(self) -> None:
        super().__init__("A tag filter must be written key:value")


class UsageSeriesTooLongError(TenancyValidationError):
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT

    def __init__(self, limit: int, bucket: str) -> None:
        super().__init__(f"window spans more than {limit} {bucket} buckets; use bucket=day or narrow the range")
