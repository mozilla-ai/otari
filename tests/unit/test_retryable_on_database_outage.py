import pytest
from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError, OperationalError

from gateway.api.routes._helpers import retryable_on_database_outage


@pytest.mark.parametrize(
    "error",
    [
        OperationalError("INSERT", None, Exception("down")),
        TimeoutError("connect timed out"),
        # asyncpg's refused and reset connections reach the caller unwrapped.
        ConnectionRefusedError("refused"),
    ],
    ids=["wrapped", "timeout", "bare"],
)
def test_an_unreachable_database_asks_the_sender_to_retry(error: Exception) -> None:
    with pytest.raises(HTTPException) as raised, retryable_on_database_outage("ingest"):
        raise error

    assert raised.value.status_code == 503


def test_a_refused_row_is_not_asked_for_again() -> None:
    with pytest.raises(IntegrityError), retryable_on_database_outage("ingest"):
        raise IntegrityError("INSERT", None, Exception("duplicate"))
