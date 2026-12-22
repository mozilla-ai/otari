"""Internationalized domain normalization parity between addresses and email_domains."""

from gateway.core.addresses import normalized_address, same_address, stored_address
from gateway.core.email_domains import email_domain


def test_idn_domain_is_punycoded_consistently() -> None:
    unicode_addr = "User@M\u00fcnchen.DE"
    ascii_addr = "user@xn--mnchen-3ya.de"

    assert normalized_address(unicode_addr) == ascii_addr
    assert stored_address(unicode_addr) == ascii_addr
    assert same_address(unicode_addr, ascii_addr)
    assert email_domain(unicode_addr) == "xn--mnchen-3ya.de"


def test_invalid_idn_and_empty_label_are_rejected() -> None:
    assert normalized_address("user@bad..m\u00fcnchen.de") is None
    assert normalized_address("user@\u200b.de") is None
    assert normalized_address("user@m\u00fcnchen.de\u3002") is None
