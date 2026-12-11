"""The address a signup records, as ``SignupOrigin`` reads the one the server saw."""

import pytest

from gateway.types.signup_origin import SignupOrigin


@pytest.mark.parametrize(
    ("seen", "stored"),
    [
        ("203.0.113.7", "203.0.113.7"),
        ("2001:DB8::1", "2001:db8::1"),
        ("testclient", None),
        ("/run/otari.sock", None),
        (None, None),
    ],
)
def test_only_an_ip_address_is_stored(seen: str | None, stored: str | None) -> None:
    assert SignupOrigin(client_ip=seen).stored_ip == stored
