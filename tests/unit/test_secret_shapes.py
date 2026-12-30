"""Each credential shape ``secret_shapes`` masks, and the text beside it that it must leave."""

import time

import pytest

from gateway.secret_shapes import REDACTION_PLACEHOLDER, mask_credentials

# Built at runtime so no literal credential sits in the repository.
CREDENTIALS = {
    "bearer header": "Bearer " + "abcd1234" * 3,
    "openai key": "sk-proj-" + "Ab12" * 6,
    "google key": "AIza" + "Sy12" * 5,
    "github oauth token": "gho_" + "A1b2" * 9,
    "github personal token": "ghp_" + "A1b2" * 9,
    "github fine-grained token": "github_pat_" + "A1b2_" * 6,
    "aws access key id": "AKIA" + "ABCD2345" * 2,
    "aws session key id": "ASIA" + "ABCD2345" * 2,
    "slack bot token": "xoxb-" + "1234-abcd-" * 2,
}


@pytest.mark.parametrize("credential", CREDENTIALS.values(), ids=CREDENTIALS.keys())
def test_a_credential_is_masked_and_its_context_kept(credential: str) -> None:
    masked = mask_credentials(f"provider said: {credential} was rejected")

    assert masked == f"provider said: {REDACTION_PLACEHOLDER} was rejected"


def test_a_url_password_is_masked_with_its_user_and_the_host_kept() -> None:
    masked = mask_credentials("redis://default:hunter2@cache.internal:6379/0")

    assert masked == f"redis://{REDACTION_PLACEHOLDER}@cache.internal:6379/0"


def test_a_named_credential_in_a_query_string_is_masked() -> None:
    masked = mask_credentials("GET /v1/models?api_key=abc123")

    assert "abc123" not in masked


# A named field as a provider error echoes the request body back: quoted both ways, in a JSON
# object, and under a name with a prefix.
NAMED_FIELDS = {
    "json object": ('{"password": "hunter2hunter2"}', "hunter2hunter2"),
    "python dict": ("{'api_key': 'abcdefgh12345'}", "abcdefgh12345"),
    "unquoted": ("api_key=abcdefgh12345", "abcdefgh12345"),
    "double quoted": ('{"api_key": "abcdefgh12345"}', "abcdefgh12345"),
    "client secret": ("client_secret=abcdef0123456789abcdef", "abcdef0123456789abcdef"),
    "refresh token": ("refresh_token=abcdef0123456789", "abcdef0123456789"),
    "access token": ('{"access_token": "abcdef0123456789"}', "abcdef0123456789"),
    "nested": ('{"auth": {"client_secret": "abcdef0123456789"}}', "abcdef0123456789"),
}


@pytest.mark.parametrize("field", NAMED_FIELDS.values(), ids=NAMED_FIELDS.keys())
def test_a_named_field_is_masked(field: tuple[str, str]) -> None:
    text, secret = field

    masked = mask_credentials(text)

    assert secret not in masked
    assert REDACTION_PLACEHOLDER in masked


MARKED_VALUES = {
    "bare, with punctuation": ("password=ab,cd]ef next", "[redacted] next"),
    "quoted, with spaces and commas": ('{"password": "a b, c", "model": "gpt"}', '{"[redacted], "model": "gpt"}'),
    "an escaped quote inside": (r'{"password": "a\"b c", "model": "gpt"}', '{"[redacted], "model": "gpt"}'),
    "single quotes": ("{'password': 'a b, c', 'n': 1}", "{'[redacted], 'n': 1}"),
    "compact JSON": ('{"password":"a b","model":"gpt"}', '{"[redacted],"model":"gpt"}'),
    "a quote that never closes": ('password="abcdefgh, and\nTraceback: here', "[redacted]\nTraceback: here"),
    "text attached to the closing quote": ('password=""hunter2"" next', "[redacted] next"),
    "a doubled quote inside": ("password='it''s-hunter' next", "[redacted] next"),
    "JSON inside JSON": (r"{\"password\": \"x1 y2\", \"n\": 1}", r"{\"[redacted], \"n\": 1}"),
    "a bare value in JSON": ('{"token": 12345678,"code":"x"}', '{"[redacted],"code":"x"}'),
    "text after a reference": ('password="${DB}hunter2" next', "[redacted] next"),
    "a comma after a quoted reference": ('password="${DB},hunter2" next', "[redacted] next"),
    "a semicolon after a quoted reference": ("password='${DB};hunter2' next", "[redacted] next"),
    "a reference with a default": ("password=${DB:-hunter2} next", "[redacted] next"),
    "a client secret": ("client_secret=abc def", "[redacted] def"),
    "a camel case name": ('{"refreshToken": "abc"}', '{"[redacted]}'),
    "a cloud secret key": ("aws_secret_access_key = abc def", "[redacted] def"),
}


@pytest.mark.parametrize("field", MARKED_VALUES.values(), ids=MARKED_VALUES.keys())
def test_a_marked_value_is_masked_up_to_its_end(field: tuple[str, str]) -> None:
    text, expected = field

    assert mask_credentials(text) == expected.replace("[redacted]", REDACTION_PLACEHOLDER)


@pytest.mark.parametrize(
    "text",
    [
        '"password": "${SMTP_PASSWORD}"',
        "password='${SMTP_PASSWORD}'",
        "password: ${SMTP_PASSWORD}",
        "password=${SMTP_PASSWORD}",
        r"{\"password\": \"${SMTP_PASSWORD}\"}",
        "nothing is set for password: ${SMTP_PASSWORD}.",
        "`password: ${SMTP_PASSWORD}`",
    ],
)
def test_a_reference_to_a_variable_is_kept_quoted_or_not(text: str) -> None:
    """A reference names where a credential comes from, so no quote around it makes it one."""
    assert "${SMTP_PASSWORD}" in mask_credentials(text)


@pytest.mark.parametrize(
    "text",
    [
        "password=",
        '{"token":null,"code":"model_not_found","message":"Unknown model"}',
        "Ignoring DEEPSEEK_API_KEY: no entry in providers reads it",
    ],
)
def test_text_that_only_names_a_field_is_kept(text: str) -> None:
    assert mask_credentials(text) == text


@pytest.mark.parametrize(
    "filler", ["a-", "a_", "key-", "token ", "token", 'token="', "token=\\", "token:'\\\"", '"token": ', "://a:"]
)
def test_a_long_line_is_masked_quickly(filler: str) -> None:
    line = filler * (200_000 // len(filler))

    started = time.perf_counter()
    mask_credentials(line)
    elapsed = time.perf_counter() - started

    assert elapsed < 1


@pytest.mark.parametrize(
    "text",
    [
        # Twelve characters after the prefix, four short of an access key ID.
        "AKIA" + "ABCD" * 3,
        # An access key ID runs to a word boundary, so a longer run is not one.
        "AKIA" + "ABCD2345" * 3,
        # A GitHub prefix with too short a body.
        "ghp_" + "A1b2" * 3,
        # A URL with a user and no password.
        "https://otari@github.com/mozilla-ai/otari",
        # A reference to where a credential comes from.
        "password: ${SMTP_PASSWORD}",
    ],
)
def test_text_that_only_resembles_a_credential_is_kept(text: str) -> None:
    assert mask_credentials(text) == text


def test_the_placeholder_can_be_chosen() -> None:
    assert mask_credentials("Bearer " + "abcd1234" * 3, "<redacted>") == "<redacted>"
