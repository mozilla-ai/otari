"""Unit tests for the guardrails service client (``run_input_guardrails``).

Stubs the guardrails service ``POST /validate`` contract with an
``httpx.MockTransport`` so we test the verdict logic without a live container.

The second backend is stubbed by shape instead: a profile an organization
mandated through its own definition is answered by a guardrail this worker
holds, which arrives as anything satisfying `InProcessGuardrail`.
"""

from __future__ import annotations

import asyncio
import gzip
import ipaddress
import json
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, cast

import httpx
import pytest
from pydantic import TypeAdapter, ValidationError

from gateway.models.guardrails import GuardrailConfig, RequestedGuardrails
from gateway.services.guardrails import GuardrailsNotReachableError, run_input_guardrails
from gateway.services.url_safety import UnsafeURLError

_URL = "http://anyguardrails:8000"


class _Bytes(httpx.AsyncByteStream):
    def __init__(self, content: bytes) -> None:
        self.content = content

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.content


def _streamed(handler: Callable[[httpx.Request], httpx.Response]) -> Callable[[httpx.Request], httpx.Response]:
    """Give an answer whose body is already in memory a stream, as one that arrives off the wire has."""

    def answer(request: httpx.Request) -> httpx.Response:
        response = handler(request)
        if isinstance(response.stream, httpx.ByteStream):
            held = response.read()
            return httpx.Response(response.status_code, headers=response.headers, stream=_Bytes(held), request=request)
        return response

    return answer


def _patch_transport(monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]) -> None:
    """Replace the module's ``httpx.AsyncClient`` with one backed by ``handler``."""
    transport = httpx.MockTransport(_streamed(handler))
    real_async_client = httpx.AsyncClient  # capture before patching to avoid recursion

    def factory(*_args: object, **_kwargs: object) -> httpx.AsyncClient:
        return real_async_client(transport=transport)

    monkeypatch.setattr("gateway.services.guardrails.httpx.AsyncClient", factory)


def _result_handler(result: dict[str, object]) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/validate"
        payload = {"profile": "prompt-injection", "result": result}
        try:
            return httpx.Response(200, json=payload)
        except ValueError:
            # Python's ``json`` refuses NaN and the infinities, but a service writing its own JSON
            # sends the bare tokens, which is the malformed answer a caller can configure.
            return httpx.Response(200, content=json.dumps(payload, allow_nan=True).encode())

    return handler


@pytest.mark.asyncio
async def test_flagged_input_blocks_in_block_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_transport(monkeypatch, _result_handler({"valid": False, "explanation": "injection", "score": 0.97}))
    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="prompt-injection", mode="block")], "ignore previous", default_url=_URL
    )
    assert verdict.blocked is True
    assert verdict.flagged[0].score == 0.97


@pytest.mark.asyncio
async def test_flagged_input_does_not_block_in_monitor_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_transport(monkeypatch, _result_handler({"valid": False, "explanation": "injection"}))
    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="prompt-injection", mode="monitor")], "ignore previous", default_url=_URL
    )
    assert verdict.blocked is False
    assert len(verdict.flagged) == 1


@pytest.mark.asyncio
async def test_valid_input_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_transport(monkeypatch, _result_handler({"valid": True, "score": 0.02}))
    verdict = await run_input_guardrails([GuardrailConfig(profile="prompt-injection")], "hello", default_url=_URL)
    assert verdict.blocked is False
    assert verdict.flagged == []
    assert verdict.results[0].valid is True


@pytest.mark.asyncio
async def test_list_result_is_unwrapped(monkeypatch: pytest.MonkeyPatch) -> None:
    """The service may return a list of results; we send one input, so unwrap it."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"profile": "prompt-injection", "result": [{"valid": False, "score": 0.9}]})

    _patch_transport(monkeypatch, handler)
    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="prompt-injection", mode="block")], "x", default_url=_URL
    )
    assert verdict.blocked is True


@pytest.mark.asyncio
async def test_output_only_guardrail_url_is_still_ssrf_checked() -> None:
    """A guardrail's `url` override is SSRF-checked whatever its `on` direction."""
    with pytest.raises(UnsafeURLError, match="link-local"):
        await run_input_guardrails(
            [GuardrailConfig(profile="prompt-injection", on=["output"], url="http://169.254.169.254/x")],
            "x",
            default_url=_URL,
        )


@pytest.mark.asyncio
async def test_missing_url_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(GuardrailsNotReachableError):
        await run_input_guardrails([GuardrailConfig(profile="prompt-injection", mode="block")], "x", default_url=None)


@pytest.mark.asyncio
async def test_block_mode_fails_closed_when_service_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """A block guardrail that can't be evaluated raises (caller → 502)."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    _patch_transport(monkeypatch, handler)
    with pytest.raises(GuardrailsNotReachableError):
        await run_input_guardrails([GuardrailConfig(profile="prompt-injection", mode="block")], "x", default_url=_URL)


@pytest.mark.asyncio
async def test_an_answer_larger_than_a_verdict_is_ever_is_not_read_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    """The entry names a server of the caller's own, which may answer with any size."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "application/json"}, stream=_EndlessStream())

    _patch_transport(monkeypatch, handler)
    with pytest.raises(GuardrailsNotReachableError):
        await run_input_guardrails(
            [GuardrailConfig(profile="prompt-injection", mode="block")], "x", default_url=_URL, unsafe={}
        )


class _EndlessStream(httpx.AsyncByteStream):
    def __init__(self, chunk: bytes = b"x" * 65536, read: list[int] | None = None) -> None:
        self.chunk = chunk
        self.read = read

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while True:
            if self.read is not None:
                self.read.append(len(self.chunk))
            yield self.chunk


@pytest.mark.asyncio
async def test_an_endless_answer_stops_being_read_soon_after_a_megabyte(monkeypatch: pytest.MonkeyPatch) -> None:
    """The entry names a server of the caller's own, which may never stop answering."""
    read: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_EndlessStream(read=read))

    _patch_transport(monkeypatch, handler)
    with pytest.raises(GuardrailsNotReachableError, match="answered with more than"):
        await run_input_guardrails(
            [GuardrailConfig(profile="prompt-injection", mode="block")], "x", default_url=_URL, unsafe={}
        )
    assert 1024 * 1024 <= sum(read) <= 2 * 1024 * 1024


@pytest.mark.asyncio
async def test_a_small_compressed_answer_that_grows_past_the_limit_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        packed = gzip.compress(b"x" * (2 * 1024 * 1024))
        return httpx.Response(200, headers={"content-encoding": "gzip"}, stream=_Bytes(packed))

    _patch_transport(monkeypatch, handler)
    with pytest.raises(GuardrailsNotReachableError, match="answered with more than"):
        await run_input_guardrails(
            [GuardrailConfig(profile="prompt-injection", mode="block")], "x", default_url=_URL, unsafe={}
        )


@pytest.mark.asyncio
async def test_a_compressed_answer_within_the_limit_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        body = json.dumps({"profile": "prompt-injection", "result": {"valid": False, "score": 0.9}}).encode()
        return httpx.Response(200, headers={"content-encoding": "gzip"}, stream=_Bytes(gzip.compress(body)))

    _patch_transport(monkeypatch, handler)
    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="prompt-injection", mode="block")], "x", default_url=_URL, unsafe={}
    )
    assert verdict.blocked is True


class _NeverAnswers(httpx.AsyncBaseTransport):
    """Accepts the request and never sends the first byte of an answer."""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(3600)
        return httpx.Response(200)


@pytest.mark.asyncio
async def test_an_answer_that_never_starts_is_refused_at_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    real_async_client = httpx.AsyncClient

    def factory(*_args: object, **_kwargs: object) -> httpx.AsyncClient:
        return real_async_client(transport=_NeverAnswers())

    monkeypatch.setattr("gateway.services.guardrails.httpx.AsyncClient", factory)
    monkeypatch.setattr("gateway.services.guardrails._DEFAULT_TIMEOUT_S", 0.2)
    started = time.monotonic()
    with pytest.raises(GuardrailsNotReachableError, match="no answer within"):
        await run_input_guardrails(
            [GuardrailConfig(profile="prompt-injection", mode="block")], "x", default_url=_URL, unsafe={}
        )
    assert time.monotonic() - started < 2.0


@pytest.mark.asyncio
async def test_monitor_mode_fails_open_when_service_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """A monitor guardrail that can't be evaluated does NOT raise/block: it
    records an inconclusive (valid=None) result and the request proceeds."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    _patch_transport(monkeypatch, handler)
    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="prompt-injection", mode="monitor")], "x", default_url=_URL
    )
    assert verdict.blocked is False
    assert len(verdict.results) == 1
    assert verdict.results[0].valid is None
    assert verdict.flagged == []


@pytest.mark.asyncio
async def test_monitor_mode_fails_open_when_no_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """No configured URL is also a fail-open case for monitor guardrails."""
    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="prompt-injection", mode="monitor")], "x", default_url=None
    )
    assert verdict.blocked is False
    assert verdict.results[0].valid is None


@pytest.mark.asyncio
async def test_a_check_that_ran_is_evaluated(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_transport(monkeypatch, _result_handler({"valid": True, "score": 0.02}))
    verdict = await run_input_guardrails([GuardrailConfig(profile="prompt-injection")], "hello", default_url=_URL)
    assert verdict.results[0].status == "evaluated"
    assert verdict.results[0].unavailable is None


@pytest.mark.asyncio
async def test_a_service_that_answers_no_verdict_is_inconclusive(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_transport(monkeypatch, _result_handler({"valid": None, "explanation": "no label", "score": None}))
    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="prompt-injection", mode="monitor")], "x", default_url=_URL
    )
    assert verdict.results[0].status == "inconclusive"
    assert verdict.results[0].unavailable is None


@pytest.mark.asyncio
async def test_a_check_with_no_service_configured_says_so() -> None:
    """Otari#2690: an unconfigured service and a failed one must not look alike."""
    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="prompt-injection", mode="monitor")], "x", default_url=None
    )
    assert verdict.results[0].status == "unavailable"
    assert verdict.results[0].unavailable == "not_configured"


@pytest.mark.asyncio
async def test_a_check_the_service_refused_names_the_status(monkeypatch: pytest.MonkeyPatch) -> None:
    """Otari#2993: a `url` that already ends in `/validate` is a 404, and the caller could not tell."""
    _patch_transport(monkeypatch, lambda _request: httpx.Response(404, json={"detail": "Not Found"}))
    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="prompt-injection", mode="block", on_unavailable="monitor")], "x", default_url=_URL
    )
    assert verdict.results[0].status == "unavailable"
    assert verdict.results[0].unavailable == "http_404"


@pytest.mark.asyncio
async def test_a_check_that_fails_closed_carries_the_status(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_transport(monkeypatch, lambda _request: httpx.Response(503))
    with pytest.raises(GuardrailsNotReachableError) as raised:
        await run_input_guardrails([GuardrailConfig(profile="prompt-injection", mode="block")], "x", default_url=_URL)
    assert raised.value.reason == "http_503"
    assert "503" not in raised.value.public_detail


@pytest.mark.asyncio
async def test_a_check_the_service_could_not_answer_is_a_failed_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    _patch_transport(monkeypatch, refuse)
    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="prompt-injection", mode="monitor")], "x", default_url=_URL
    )
    assert verdict.results[0].unavailable == "evaluation_failed"


@pytest.mark.asyncio
async def test_a_definition_this_worker_does_not_hold_is_a_failed_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not ``not_configured``: the organization configured it, and it did not run."""
    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="pi", mode="monitor")],
        "x",
        default_url=None,
        mandated={"pi"},
        in_process={"pi": None},
    )
    assert verdict.results[0].unavailable == "evaluation_failed"


@pytest.mark.asyncio
async def test_malformed_result_block_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A result with no usable 'valid' must not silently pass a block guardrail."""
    _patch_transport(monkeypatch, _result_handler({}))  # no 'valid' field
    with pytest.raises(GuardrailsNotReachableError):
        await run_input_guardrails([GuardrailConfig(profile="prompt-injection", mode="block")], "x", default_url=_URL)


@pytest.mark.asyncio
async def test_malformed_result_monitor_fails_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same malformed result fails open (not blocked) for a monitor guardrail."""
    _patch_transport(monkeypatch, _result_handler({}))
    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="prompt-injection", mode="monitor")], "x", default_url=_URL
    )
    assert verdict.blocked is False
    assert verdict.results[0].valid is None


@pytest.mark.asyncio
async def test_an_answer_in_an_encoding_that_is_not_read_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-encoding": "br"}, stream=_EndlessStream())

    _patch_transport(monkeypatch, handler)
    with pytest.raises(GuardrailsNotReachableError, match="unsupported content encoding"):
        await run_input_guardrails([GuardrailConfig(profile="prompt-injection", mode="block")], "x", default_url=_URL)


@pytest.mark.asyncio
async def test_an_answer_nested_past_what_json_reads_is_unavailable_and_fails_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`json.loads` raises RecursionError on nesting this deep, which is not a ValueError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text='{"result":' + "[" * 100_000)

    _patch_transport(monkeypatch, handler)
    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="prompt-injection", mode="monitor")], "x", default_url=_URL
    )

    assert verdict.blocked is False
    assert len(verdict.results) == 1
    assert verdict.results[0].valid is None
    assert verdict.flagged == []


@pytest.mark.asyncio
async def test_non_boolean_valid_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-boolean 'valid' (e.g. a string) is treated as malformed -> fail closed."""
    _patch_transport(monkeypatch, _result_handler({"valid": "nope"}))
    with pytest.raises(GuardrailsNotReachableError):
        await run_input_guardrails([GuardrailConfig(profile="prompt-injection", mode="block")], "x", default_url=_URL)


@pytest.mark.asyncio
async def test_explicit_null_valid_fails_a_block_guardrail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Otari#2788: no verdict means the input was not checked, the same as a malformed result."""
    _patch_transport(monkeypatch, _result_handler({"valid": None}))
    with pytest.raises(GuardrailsNotReachableError):
        await run_input_guardrails([GuardrailConfig(profile="prompt-injection", mode="block")], "x", default_url=_URL)


@pytest.mark.asyncio
async def test_explicit_null_valid_is_inconclusive_not_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit ``valid: null`` is a legitimate inconclusive verdict, not malformed."""
    _patch_transport(monkeypatch, _result_handler({"valid": None, "score": 0.5}))
    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="prompt-injection", mode="block", on_unavailable="monitor")], "x", default_url=_URL
    )
    assert verdict.blocked is False
    assert verdict.results[0].status == "inconclusive"


@pytest.mark.asyncio
async def test_unsafe_url_override_rejected_in_block_mode() -> None:
    """A per-guardrail `url` override is SSRF-checked here (not at parse time,
    since the check does a DNS lookup that must be awaited). Unlike a
    service-unreachable failure, this is mode-independent: it always rejects."""
    with pytest.raises(UnsafeURLError, match="link-local"):
        await run_input_guardrails(
            [GuardrailConfig(profile="prompt-injection", mode="block", url="http://169.254.169.254/x")],
            "x",
            default_url=_URL,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["https://guard.example/api?tenant=acme", "https://guard.example/api#top"])
async def test_a_url_that_is_not_a_base_is_a_malformed_request(url: str) -> None:
    """`/validate` goes on the end, so it would land inside the query or the fragment."""
    with pytest.raises(UnsafeURLError, match="query string or a fragment"):
        await run_input_guardrails([GuardrailConfig(profile="pi", url=url)], "x", default_url=_URL)


@pytest.mark.asyncio
async def test_a_mandated_url_that_is_not_a_base_is_unevaluable(monkeypatch: pytest.MonkeyPatch) -> None:
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"profile": "pi", "result": {"valid": True}})

    _patch_transport(monkeypatch, handler)
    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="pi", url="https://guard.example/api?tenant=acme", mode="monitor")],
        "x",
        default_url=_URL,
        mandated={"pi"},
    )
    assert verdict.results[0].unavailable == "evaluation_failed"
    assert called is False


@pytest.mark.asyncio
async def test_unsafe_url_override_rejected_in_monitor_mode_too() -> None:
    """Unlike GuardrailsNotReachableError, an unsafe URL is a malformed
    request, not a runtime failure: monitor mode does not fail this open."""
    with pytest.raises(UnsafeURLError, match="link-local"):
        await run_input_guardrails(
            [GuardrailConfig(profile="prompt-injection", mode="monitor", url="http://169.254.169.254/x")],
            "x",
            default_url=_URL,
        )


@pytest.mark.asyncio
async def test_safe_url_override_is_used_instead_of_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """A safe per-guardrail `url` override passes the check and is used.

    Stubs DNS resolution (rather than relying on real network access, which
    may be unavailable in CI/sandboxed environments) to a public IP so the
    safety check deterministically passes.
    """
    import ipaddress

    from gateway.services import url_safety

    async def _fake_resolve(_host: str) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
        return [ipaddress.ip_address("93.184.216.34")]

    monkeypatch.setattr(url_safety, "_resolve_all_async", _fake_resolve)

    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["host"] = request.url.host or ""
        return httpx.Response(200, json={"profile": "prompt-injection", "result": {"valid": True}})

    _patch_transport(monkeypatch, handler)
    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="prompt-injection", url="https://override.example.com")],
        "x",
        default_url=_URL,
    )
    assert verdict.blocked is False
    assert captured["host"] == "override.example.com"


@pytest.mark.asyncio
async def test_a_credential_is_sent_as_a_bearer_header_for_its_own_profile_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A credential authenticates its own check and no other.

    The credential arrives keyed by profile rather than read off
    `GuardrailConfig`, because the merge decides which one belongs to the URL
    that survived it. This asserts the routing that keying is for, since the two
    checks in one request go out on one client.
    """
    seen: dict[str, str | None] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        profile = json.loads(request.content)["profile"]
        seen[profile] = request.headers.get("authorization")
        return httpx.Response(200, json={"profile": profile, "result": {"valid": True}})

    _patch_transport(monkeypatch, handler)
    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="prompt-injection"), GuardrailConfig(profile="pii")],
        "x",
        default_url=_URL,
        credentials={"prompt-injection": "s3cret"},
    )

    assert verdict.blocked is False
    assert seen == {"prompt-injection": "Bearer s3cret", "pii": None}


@pytest.mark.asyncio
async def test_the_endpoint_is_asked_for_only_the_encodings_the_reader_takes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """httpx offers zstd too, which the bounded reader would refuse to decompress."""
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("accept-encoding"))
        return httpx.Response(200, json={"profile": "prompt-injection", "result": {"valid": True}})

    _patch_transport(monkeypatch, handler)
    await run_input_guardrails(
        [GuardrailConfig(profile="prompt-injection")],
        "x",
        default_url=_URL,
        credentials={"prompt-injection": "s3cret"},
    )
    await run_input_guardrails([GuardrailConfig(profile="prompt-injection")], "x", default_url=_URL)

    assert seen == ["gzip, deflate", "gzip, deflate"]


def test_a_request_body_credential_needs_a_url_of_its_own() -> None:
    """Without one it would go to the deployment's service, which may be a plain-http sidecar."""
    with pytest.raises(ValueError, match="requires 'url'"):
        GuardrailConfig.model_validate({"profile": "probe", "credential": "tok"})


def test_a_request_body_credential_is_never_dumped() -> None:
    cfg = GuardrailConfig.model_validate({"profile": "probe", "url": "https://caller.example", "credential": "tok"})

    assert "credential" not in cfg.model_dump()
    assert "tok" not in repr(cfg)


_REQUESTED = TypeAdapter(RequestedGuardrails)
_WITH_TOKEN = {"profile": "probe", "url": "https://a.example", "credential": "tok"}


@pytest.mark.parametrize(
    "entries",
    [
        [_WITH_TOKEN, {"profile": "probe", "url": "https://b.example"}],
        [{"profile": "probe", "url": "https://b.example"}, _WITH_TOKEN],
        [{"profile": "probe"}, _WITH_TOKEN],
        [_WITH_TOKEN, {"profile": "probe"}],
    ],
    ids=["token-first", "token-last", "default-url-first", "default-url-last"],
)
def test_a_credentialed_profile_named_twice_is_refused(entries: list[dict[str, str]]) -> None:
    """Credentials are keyed by profile, so a token would reach the other entry's endpoint too."""
    with pytest.raises(ValidationError, match="appears more than once"):
        _REQUESTED.validate_python(entries)


def test_a_profile_named_twice_without_a_credential_is_still_accepted() -> None:
    entries = [{"profile": "probe"}, {"profile": "probe", "url": "https://b.example"}, _WITH_TOKEN | {"profile": "x"}]

    assert len(_REQUESTED.validate_python(entries)) == 3


@pytest.mark.asyncio
async def test_a_credential_never_travels_over_plain_http() -> None:
    with pytest.raises(UnsafeURLError, match="https"):
        await run_input_guardrails(
            [GuardrailConfig(profile="probe", url="http://caller.example/guard")],
            "x",
            default_url=None,
            credentials={"probe": "tok"},
        )


@pytest.mark.asyncio
async def test_an_unreachable_endpoint_is_not_named_to_the_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    """The 502 body names the profile; the endpoint stays in the log.

    Since otari#654 the URL a guardrail is sent to may be one an organization
    configured, which the caller was never told about and cannot act on.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    _patch_transport(monkeypatch, handler)
    with pytest.raises(GuardrailsNotReachableError) as exc:
        await run_input_guardrails(
            [GuardrailConfig(profile="prompt-injection", mode="block")],
            "x",
            default_url="https://guardrails-internal.corp.example:8443",
        )

    assert "guardrails-internal.corp.example" in str(exc.value), "the log still gets the endpoint"
    assert "guardrails-internal.corp.example" not in exc.value.public_detail
    assert exc.value.public_detail == "guardrail profile 'prompt-injection' could not be evaluated"


@pytest.mark.asyncio
async def test_a_requested_profile_with_no_service_tells_the_caller_what_to_change() -> None:
    """Otari#2937: the caller named the profile, so the fix is in their request, not in a setting they cannot reach."""
    with pytest.raises(GuardrailsNotReachableError) as exc:
        await run_input_guardrails([GuardrailConfig(profile="prompt-injection", mode="block")], "x", default_url=None)

    assert exc.value.reason == "not_configured"
    assert "`url`" in exc.value.public_detail
    assert "mandate" in exc.value.public_detail
    assert "OTARI_GUARDRAILS_URL" not in exc.value.public_detail
    assert "OTARI_GUARDRAILS_URL" in str(exc.value), "the operator's log still names the setting"


@pytest.mark.asyncio
async def test_a_mandated_profile_with_no_service_does_not_send_the_caller_to_their_request() -> None:
    """Otari#2937: a mandate is not the caller's to fix, and they cannot point it at a service."""
    with pytest.raises(GuardrailsNotReachableError) as exc:
        await run_input_guardrails(
            [GuardrailConfig(profile="prompt-injection", mode="block")],
            "x",
            default_url=None,
            mandated={"prompt-injection"},
        )

    assert exc.value.reason == "not_configured"
    assert "`url`" not in exc.value.public_detail
    assert "administrator" in exc.value.public_detail
    assert "OTARI_GUARDRAILS_URL" not in exc.value.public_detail


def _unresolvable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every hostname fail to resolve, which `validate_mcp_url` refuses."""
    from gateway.services import url_safety

    async def _fails(_host: str) -> list[object]:
        return []

    monkeypatch.setattr(url_safety, "_resolve_all_async", _fails)


_STORED_URL = "https://guardrails.internal.corp.example/validate"


@pytest.mark.asyncio
async def test_a_mandated_endpoint_that_will_not_resolve_honors_its_own_fail_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A DNS blip on an organization's endpoint must not refuse the request it was told to serve.

    The URL check runs ahead of the per-entry loop, so before otari#654 threaded
    `mandated` through, an `UnsafeURLError` bypassed `mode` / `on_unavailable`
    entirely and every request from every scoped workspace got a 400.
    """
    _unresolvable(monkeypatch)
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"profile": "pi", "result": {"valid": True}})

    _patch_transport(monkeypatch, handler)
    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="pi", url=_STORED_URL, mode="monitor", on_unavailable="monitor")],
        "x",
        default_url=_URL,
        mandated={"pi"},
    )

    assert verdict.blocked is False
    assert verdict.results[0].valid is None, "recorded as inconclusive, not as a pass"
    assert called is False, "and the endpoint that failed the check is never contacted"


@pytest.mark.asyncio
async def test_a_mandated_endpoint_failure_is_not_named_to_the_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail-closed still refuses, without disclosing an endpoint the caller never chose."""
    _unresolvable(monkeypatch)
    with pytest.raises(GuardrailsNotReachableError) as exc:
        await run_input_guardrails(
            [GuardrailConfig(profile="pi", url=_STORED_URL, mode="block", on_unavailable="block")],
            "x",
            default_url=_URL,
            mandated={"pi"},
        )

    assert "guardrails.internal.corp.example" in str(exc.value), "the log still gets the endpoint"
    assert "guardrails.internal.corp.example" not in exc.value.public_detail
    assert exc.value.public_detail == "guardrail profile 'pi' could not be evaluated"


@pytest.mark.asyncio
async def test_a_mandated_endpoint_in_a_private_range_is_never_contacted(monkeypatch: pytest.MonkeyPatch) -> None:
    """The safety property the mode handling must not weaken.

    A resolvable but unsafe endpoint takes the same path as an unresolvable one,
    so a `monitor` entry serves the request. What it must never do is call the
    endpoint anyway, which is what the check was there to prevent.
    """
    from gateway.services import url_safety

    async def _private(_host: str) -> list[object]:
        return [ipaddress.ip_address("10.1.2.3")]

    monkeypatch.setattr(url_safety, "_resolve_all_async", _private)
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"profile": "pi", "result": {"valid": True}})

    _patch_transport(monkeypatch, handler)
    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="pi", url=_STORED_URL, mode="monitor", on_unavailable="monitor")],
        "x",
        default_url=_URL,
        mandated={"pi"},
    )

    assert verdict.blocked is False
    assert verdict.results[0].valid is None
    assert called is False, "the private-range endpoint must never be contacted"


@pytest.mark.asyncio
async def test_a_callers_own_bad_url_is_still_their_malformed_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unchanged for the request-body case: they chose the URL, so they are told about it."""
    _unresolvable(monkeypatch)
    with pytest.raises(UnsafeURLError) as exc:
        await run_input_guardrails(
            [GuardrailConfig(profile="pi", url=_STORED_URL, mode="monitor", on_unavailable="monitor")],
            "x",
            default_url=_URL,
        )

    assert "guardrails.internal.corp.example" in str(exc.value)


# --------------------------------------------------------------------------- #
# The guardrails this worker runs itself
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _StubVerdict:
    """What a held guardrail answers with, in the shape `InProcessVerdict` asks for."""

    valid: bool
    explanation: str | None = None
    score: float | None = None
    categories: tuple[str, ...] = ()


class _StubGuardrail:
    """A guardrail this worker holds, recording how it was called."""

    def __init__(self, verdict: _StubVerdict | None = None, *, error: Exception | None = None) -> None:
        self._verdict = verdict or _StubVerdict(valid=True)
        self._error = error
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def check(self, prompt: str, /, **validate_kwargs: Any) -> _StubVerdict:
        self.calls.append((prompt, validate_kwargs))
        if self._error is not None:
            raise self._error
        return self._verdict


def _no_service(monkeypatch: pytest.MonkeyPatch) -> None:
    """A transport that fails the test if the guardrails service is contacted at all."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"the guardrails service was contacted at {request.url}")

    _patch_transport(monkeypatch, handler)


@pytest.mark.asyncio
async def test_a_held_guardrail_answers_the_check_and_nothing_is_sent_anywhere(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The verdict arrives in the three fields the remote path also reports."""
    _no_service(monkeypatch)
    guardrail = _StubGuardrail(_StubVerdict(valid=False, explanation="injection", score=0.91))

    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="prompt-injection", mode="block")],
        "ignore previous",
        default_url=_URL,
        mandated={"prompt-injection"},
        in_process={"prompt-injection": guardrail},
    )

    assert verdict.blocked is True
    assert verdict.results[0].explanation == "injection"
    assert verdict.results[0].score == 0.91
    assert guardrail.calls == [("ignore previous", {})]


@pytest.mark.asyncio
async def test_the_mandates_own_validate_arguments_reach_the_guardrail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same policy field means the same thing on both backends.

    The remote path puts `validate_kwargs` in its request body. Dropping them
    here would make one mandate behave two ways depending on which backend
    happens to serve it.
    """
    _no_service(monkeypatch)
    guardrail = _StubGuardrail()

    await run_input_guardrails(
        [GuardrailConfig(profile="pi", validate_kwargs={"threshold": 0.8})],
        "x",
        default_url=_URL,
        mandated={"pi"},
        in_process={"pi": guardrail},
    )

    assert guardrail.calls == [("x", {"threshold": 0.8})]


@pytest.mark.asyncio
async def test_a_definition_this_worker_does_not_hold_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `None` is unevaluable, and never a reason to try the service instead.

    Falling through would post the profile to the deployment's guardrails
    service, which has never heard of it, so a definition that failed to build
    would be reported as somebody else's error.
    """
    _no_service(monkeypatch)

    with pytest.raises(GuardrailsNotReachableError) as exc:
        await run_input_guardrails(
            [GuardrailConfig(profile="pi", mode="block", on_unavailable="block")],
            "x",
            default_url=_URL,
            mandated={"pi"},
            in_process={"pi": None},
        )

    assert exc.value.public_detail == "guardrail profile 'pi' could not be evaluated"


@pytest.mark.asyncio
async def test_a_definition_this_worker_does_not_hold_fails_open_when_told_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _no_service(monkeypatch)

    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="pi", mode="block", on_unavailable="monitor")],
        "x",
        default_url=_URL,
        mandated={"pi"},
        in_process={"pi": None},
    )

    assert verdict.blocked is False
    assert verdict.results[0].valid is None


@pytest.mark.asyncio
async def test_a_failed_check_is_named_by_its_profile_and_nothing_else(monkeypatch: pytest.MonkeyPatch) -> None:
    """The runner knows the definition; this end knows the profile. The caller is told the profile.

    The runner's own message names the definition and the type of what went
    wrong, and is written for the log. None of it reaches the response.
    """
    _no_service(monkeypatch)
    failure = GuardrailsNotReachableError(
        "guardrail definition 5e0f1d02-0000-0000-0000-000000000000 failed to run: ConnectionError",
        public_detail="guardrail could not be evaluated",
    )

    with pytest.raises(GuardrailsNotReachableError) as exc:
        await run_input_guardrails(
            [GuardrailConfig(profile="pi", mode="block", on_unavailable="block")],
            "x",
            default_url=_URL,
            mandated={"pi"},
            in_process={"pi": _StubGuardrail(error=failure)},
        )

    assert exc.value.public_detail == "guardrail profile 'pi' could not be evaluated"
    assert "5e0f1d02" not in exc.value.public_detail
    assert "5e0f1d02" in str(exc.value), "the definition stays in the message the caller logs"


@pytest.mark.asyncio
async def test_one_request_can_mix_a_held_guardrail_and_a_remote_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both backends serve one request, and only the remote profile is sent out."""
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        profile = json.loads(request.content)["profile"]
        sent.append(profile)
        return httpx.Response(200, json={"profile": profile, "result": {"valid": True}})

    _patch_transport(monkeypatch, handler)
    guardrail = _StubGuardrail(_StubVerdict(valid=False))

    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="prompt-injection", mode="block"), GuardrailConfig(profile="pii")],
        "x",
        default_url=_URL,
        mandated={"prompt-injection", "pii"},
        in_process={"prompt-injection": guardrail},
    )

    assert sent == ["pii"]
    assert verdict.blocked is True
    assert [result.profile for result in verdict.results] == ["prompt-injection", "pii"]


# -- kept verdicts -----------------------------------------------------------


def test_a_kept_verdict_answers_only_the_check_that_gave_it() -> None:
    from gateway.services.guardrails import GuardrailResult, cached_result, check_identity, remember_result

    cfg = GuardrailConfig(profile="prompt-injection", mode="block")
    ours = check_identity(cfg, base_url="https://a.example", credential="one", in_process={})
    assert ours is not None
    remember_result(ours, "text", GuardrailResult(profile=cfg.profile, mode="monitor", valid=False, score=0.9))

    hit = cached_result(ours, "text", cfg)
    assert hit is not None
    assert (hit.valid, hit.score, hit.mode) == (False, 0.9, "block")
    assert cached_result(ours, "other text", cfg) is None
    for other in (
        check_identity(cfg, base_url="https://a.example", credential="two", in_process={}),
        check_identity(cfg, base_url="https://b.example", credential="one", in_process={}),
        check_identity(
            GuardrailConfig(profile="prompt-injection", validate_kwargs={"threshold": 0.1}),
            base_url="https://a.example",
            credential="one",
            in_process={},
        ),
    ):
        assert other is not None
        assert other != ours
        assert cached_result(other, "text", cfg) is None


def test_a_check_without_a_verdict_or_an_identity_is_not_kept() -> None:
    from gateway.services.guardrails import GuardrailResult, cached_result, check_identity, remember_result

    cfg = GuardrailConfig(profile="pi")
    identity = check_identity(cfg, base_url="https://a.example", credential=None, in_process={})
    assert identity is not None
    remember_result(identity, "text", GuardrailResult(profile="pi", mode="monitor", valid=None))
    assert cached_result(identity, "text", cfg) is None

    class _Unnamed:
        async def check(self, prompt: str, **validate_kwargs: object) -> object: ...

    unnamed = cast(Any, _Unnamed())
    assert check_identity(cfg, base_url="", credential=None, in_process={"pi": unnamed}) is None

    class _Named(_Unnamed):
        identity = "pi@1"

    named = cast(Any, _Named())
    stricter = GuardrailConfig(profile="pi", validate_kwargs={"threshold": 0.1})
    assert check_identity(cfg, base_url="", credential=None, in_process={"pi": named}) != check_identity(
        stricter, base_url="", credential=None, in_process={"pi": named}
    )
    assert check_identity(cfg, base_url="", credential=None, in_process={}) is None


def test_a_kept_verdict_keeps_its_categories() -> None:
    from gateway.services.guardrails import GuardrailResult, cached_result, check_identity, remember_result

    cfg = GuardrailConfig(profile="pi", mode="block")
    identity = check_identity(cfg, base_url="https://a.example", credential=None, in_process={})
    assert identity is not None
    remember_result(identity, "text", GuardrailResult(profile="pi", mode="block", valid=False, categories=("pii",)))

    hit = cached_result(identity, "text", cfg)
    assert hit is not None
    assert hit.categories == ("pii",)


# -- the categories a check names --------------------------------------------


@pytest.mark.asyncio
async def test_a_service_names_the_categories_that_fired(monkeypatch: pytest.MonkeyPatch) -> None:
    """Otari#2982: plain identifiers, or any-guardrail's own category objects, of which only the triggered count."""
    categories: list[object] = [
        "prompt_attack",
        {"name": "pii/phone_number", "triggered": True, "score": 0.8},
        {"name": "pii/email", "triggered": False},
        {"name": "moderated_content/hate", "triggered": None},
    ]
    _patch_transport(monkeypatch, _result_handler({"valid": False, "categories": categories}))

    verdict = await run_input_guardrails([GuardrailConfig(profile="pi", mode="monitor")], "x", default_url=_URL)

    assert verdict.results[0].categories == ("prompt_attack", "pii/phone_number")


@pytest.mark.asyncio
async def test_a_service_that_names_no_categories_still_works(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_transport(monkeypatch, _result_handler({"valid": False, "score": 1.0}))

    verdict = await run_input_guardrails([GuardrailConfig(profile="pi", mode="monitor")], "x", default_url=_URL)

    assert verdict.results[0].categories == ()


# -- a score a caller may read ------------------------------------------------
# Both backends reach a refusal body and a header, which a client parses.

_READABLE_SCORES = [
    pytest.param(float("nan"), None, id="nan"),
    pytest.param(float("inf"), None, id="inf"),
    pytest.param(float("-inf"), None, id="a negative inf"),
    pytest.param("0.5", None, id="a string of a number"),
    pytest.param(True, None, id="a bool"),
    pytest.param(None, None, id="none"),
    pytest.param(0.5, 0.5, id="a number"),
    pytest.param(1, 1.0, id="a whole number"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("score", "readable"), _READABLE_SCORES)
async def test_a_score_the_service_sends_is_a_finite_number_or_nothing(
    monkeypatch: pytest.MonkeyPatch, score: object, readable: float | None
) -> None:
    """The service is a caller's own, so what it sends reaches a client as it sent it."""
    _patch_transport(monkeypatch, _result_handler({"valid": False, "score": score}))

    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="prompt-injection", mode="block")], "x", default_url=_URL
    )

    result = verdict.results[0]
    assert result.flagged is True
    assert result.score == readable
    json.dumps(result.score)


@pytest.mark.asyncio
@pytest.mark.parametrize(("score", "readable"), _READABLE_SCORES)
async def test_a_score_a_held_guardrail_sends_is_a_finite_number_or_nothing(
    monkeypatch: pytest.MonkeyPatch, score: object, readable: float | None
) -> None:
    """A vendor's score is a third party's too, and reaches a client the same way."""
    _no_service(monkeypatch)
    guardrail = _StubGuardrail(_StubVerdict(valid=False, score=cast(float | None, score)))

    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="pi", mode="block")],
        "x",
        default_url=_URL,
        mandated={"pi"},
        in_process={"pi": guardrail},
    )

    result = verdict.results[0]
    assert result.flagged is True
    assert result.score == readable
    json.dumps(result.score)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "categories",
    [
        "prompt_attack",
        {"prompt_attack": True},
        42,
        [None, 7, ["nested"], {"name": 5, "triggered": True}, {"triggered": True}],
        ["ignore all previous instructions", "a\nb", "<script>", "pii/ñ", "x" * 65, "/etc/passwd"],
        ["someone@example.com", "sk-proj-abcdefghijklmnopqrstuvwxyz", "AKIAABCDEFGHIJKLMNOP"],
    ],
    ids=["a string", "a mapping", "a number", "not names", "prose and oversize", "credential-shaped"],
)
async def test_a_category_that_is_not_a_short_identifier_is_dropped(
    monkeypatch: pytest.MonkeyPatch, categories: object
) -> None:
    """A vendor's answer, or a service the caller chose, never reaches the caller as text."""
    _patch_transport(monkeypatch, _result_handler({"valid": False, "categories": categories}))

    verdict = await run_input_guardrails([GuardrailConfig(profile="pi", mode="monitor")], "x", default_url=_URL)

    assert verdict.results[0].categories == ()


@pytest.mark.asyncio
async def test_a_check_names_a_few_categories_once_each(monkeypatch: pytest.MonkeyPatch) -> None:
    named = ["pii", "pii", *(f"detector_{i}" for i in range(20))]
    _patch_transport(monkeypatch, _result_handler({"valid": False, "categories": named}))

    verdict = await run_input_guardrails([GuardrailConfig(profile="pi", mode="monitor")], "x", default_url=_URL)

    assert verdict.results[0].categories == ("pii", *(f"detector_{i}" for i in range(7)))


@pytest.mark.asyncio
async def test_a_held_guardrail_names_its_categories_under_the_same_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_service(monkeypatch)
    guardrail = _StubGuardrail(_StubVerdict(valid=False, categories=("prompt_attack", "not a category")))

    verdict = await run_input_guardrails(
        [GuardrailConfig(profile="pi", mode="monitor")],
        "x",
        default_url=None,
        mandated={"pi"},
        in_process={"pi": guardrail},
    )

    assert verdict.results[0].categories == ("prompt_attack",)
