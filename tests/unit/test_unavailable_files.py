"""Header limits for the provider-generated file availability warning."""

import json
from types import SimpleNamespace

import pytest
from fastapi import Response

from gateway.api.routes._unavailable_files import eligible_for_file_header, unavailable_files_header


def test_the_header_keeps_the_longest_ascii_encoded_prefix() -> None:
    ids = ["file_🖼️", "file_" + "a" * 2000, '"' + "\\" * 1030, "file_short"]
    encoded = unavailable_files_header(ids)
    assert encoded.isascii()
    assert len(encoded.encode("ascii")) <= 4096
    assert json.loads(encoded) == {"file_ids": ids[:2], "truncated": True}


def test_the_full_header_can_fit_exactly() -> None:
    size_at_one_byte = len(unavailable_files_header(["a"]))
    ids = ["a" * (4096 - size_at_one_byte + 1)]
    encoded = unavailable_files_header(ids)
    assert len(encoded) == 4096
    assert json.loads(encoded) == {"file_ids": ids, "truncated": False}


def test_an_id_too_large_for_the_header_leaves_an_empty_prefix() -> None:
    assert unavailable_files_header(["a" * 5000, "b"]) == '{"file_ids":[],"truncated":true}'


@pytest.mark.parametrize("dialect", ["messages", "responses"])
def test_a_non_successful_http_status_cannot_carry_a_warning(dialect: str) -> None:
    assert not eligible_for_file_header(dialect, SimpleNamespace(status="completed"), Response(status_code=502))
