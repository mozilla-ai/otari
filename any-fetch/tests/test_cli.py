"""The any-fetch command."""

import json
import logging

import httpx
import pytest

from any_fetch import AnyFetch
from any_fetch._logging import RedactProviderUrls
from any_fetch.cli import main
from any_fetch.providers.fake import CANNED_TEXT, CANNED_TITLE


def test_prints_the_canned_page(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["fake", "https://example.com/page"]) == 0
    out = capsys.readouterr().out
    assert CANNED_TITLE in out
    assert "https://example.com/page" in out
    assert CANNED_TEXT in out


def test_max_chars_cuts_the_text(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["fake", "https://example.com/", "--max-chars", "12"]) == 0
    out = capsys.readouterr().out
    assert CANNED_TEXT[:12] in out and CANNED_TEXT not in out
    assert "(truncated)" in out


def test_json_prints_the_page_without_raw(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["fake", "https://example.com/", "--json", "-o", "cost=0.001"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert (printed["text"], printed["cost"], printed["cost_source"]) == (CANNED_TEXT, "0.001", "reported")
    assert "raw" not in printed


def test_raw_prints_the_provider_response(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["fake", "https://example.com/", "--raw", "-o", "account=acme"]) == 0
    assert json.loads(capsys.readouterr().out)["request"]["options"] == {"account": "acme"}


@pytest.mark.parametrize("name", ["api_key", "api_base", "timeout", "client"])
def test_an_option_named_like_an_argument_of_afetch_is_still_a_native_option(
    name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["fake", "https://example.com/", "-o", f"{name}=nope"]) == 1
    assert capsys.readouterr().err.strip() == f"error: fake does not take the option '{name}'"


def test_the_command_and_the_provider_each_get_their_own_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[httpx.Request] = []

    async def send(_client: httpx.AsyncClient, request: httpx.Request, **_kwargs: object) -> httpx.Response:
        sent.append(request)
        return httpx.Response(500, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    monkeypatch.setenv("FIRECRAWL_API_KEY", "key")
    assert main(["firecrawl", "https://example.com/", "--timeout", "70", "-o", "timeout=60000"]) == 1
    assert json.loads(sent[0].content)["timeout"] == 60000
    assert sent[0].extensions["timeout"]["read"] == 70


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "soon"])
def test_a_timeout_that_is_no_length_of_time_is_refused(value: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["fake", "https://example.com/", "--timeout", value])
    assert "argument --timeout: must be" in capsys.readouterr().err


def test_json_and_raw_keep_raw(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["fake", "https://example.com/", "--json", "--raw"]) == 0
    assert "raw" in json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("option", ["error=http_status", "in_body_error=crawl_not_found", "delay=abc"])
def test_an_error_exits_1_without_the_url(option: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["fake", "https://example.com/sentinel-url", "-o", option]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: fake")
    assert "sentinel-url" not in captured.err


def test_a_provider_bug_exits_1_without_the_url(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["fake", "https://sentinel.example/", "-o", "leak_url=true"]) == 1
    captured = capsys.readouterr()
    assert captured.err.strip() == "error: fake failed unexpectedly (RuntimeError)"
    assert "sentinel.example" not in captured.err


def test_builtin_without_a_host_exits_1(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["builtin", "https://example.com/"]) == 1
    assert "register_builtin" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["nope", "https://example.com/"],
        ["fake", "https://example.com/", "--max-chars", "0"],
        ["fake", "https://example.com/", "-o", "max_chars=2"],
    ],
)
def test_a_usage_error_exits_2(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(argv)
    assert exited.value.code == 2


def test_a_count_that_is_not_a_number_names_the_problem(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["fake", "https://example.com/", "--max-chars", "twelve"])
    assert exited.value.code == 2
    err = capsys.readouterr().err
    assert "must be a whole number" in err
    assert "_positive" not in err


def _log_filter_installed() -> bool:
    return any(isinstance(existing, RedactProviderUrls) for existing in logging.getLogger("httpx").filters)


def test_the_command_installs_the_log_filter() -> None:
    assert not _log_filter_installed()
    assert main(["fake", "https://example.com/page"]) == 0
    assert _log_filter_installed()


def _describe(provider: str, capsys: pytest.CaptureFixture[str]) -> str:
    with pytest.raises(SystemExit) as exited:
        main(["--describe", provider])
    assert exited.value.code == 0
    return capsys.readouterr().out


@pytest.mark.parametrize("provider", AnyFetch.get_supported_providers())
def test_describe_lists_every_option_without_a_url(provider: str, capsys: pytest.CaptureFixture[str]) -> None:
    out = _describe(provider, capsys)
    metadata = AnyFetch.get_provider_metadata(provider)
    assert out.startswith(f"{provider}: {metadata.doc_url}\n")
    assert f"Pages: at most {metadata.max_urls_per_call} per call" in out
    assert f"Formats: {', '.join(metadata.formats)}" in out
    assert "Shared parameters: --max-chars" in out
    for option in metadata.options:
        assert f"  {option.name} ({option.type}" in out


def test_describe_shows_the_key_and_base(capsys: pytest.CaptureFixture[str]) -> None:
    out = _describe("exa", capsys)
    assert "API key: required, from EXA_API_KEY" in out
    assert "API base: https://api.exa.ai" in out
    assert "  maxAgeHours (integer)\n      Use a cached copy" in out


def test_describe_shows_the_allowed_values_the_documented_defaults_and_the_base_variable(
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = _describe("tabstack", capsys)
    assert "API base: https://api.tabstack.ai/v1, or TABSTACK_BASE_URL when set" in out
    assert '  effort (string), default "standard"\n      One of: min, standard, max.' in out
    assert "Renders JavaScript: yes" in out
    assert "Final URL: the URL as asked, even after a redirect" in out


def test_describe_says_a_provider_renders_javascript_and_reports_the_final_url(
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = _describe("firecrawl", capsys)
    assert "Renders JavaScript: yes" in out
    assert "Final URL: after redirects" in out
    assert '  parsers (array, operator only), default [{"type": "pdf", "maxPages": 100}, "image"]' in out


def test_describe_shows_defaults_as_json_and_the_test_tier(capsys: pytest.CaptureFixture[str]) -> None:
    out = _describe("fake", capsys)
    assert "For tests:" in out
    assert '  content_type (string), default "text/html"' in out
    assert "  source_truncated (boolean), default false" in out


def test_describe_works_for_builtin_with_no_host(capsys: pytest.CaptureFixture[str]) -> None:
    out = _describe("builtin", capsys)
    assert "API key: none" in out
    assert "Native options: none." in out


def test_describe_refuses_an_unknown_provider(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["--describe", "nope"])
    assert exited.value.code == 2
    assert "invalid choice: 'nope'" in capsys.readouterr().err


def test_describe_marks_a_cost_tier_and_whether_the_cost_is_reported(capsys: pytest.CaptureFixture[str]) -> None:
    out = _describe("fake", capsys)
    assert "Cost: not reported" in out
    assert '  depth (string, cost tier), default "basic"' in out
    assert "Cost tier: the provider bills a call at a price of its own for each value." in out
    assert "Cost: reported with each fetch" in _describe("exa", capsys)
