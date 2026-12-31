"""Unit tests for the guardrail catalog (``fetch_guardrail_catalog``).

Stubs the guardrails service ``GET /profiles`` contract with an
``httpx.MockTransport``. The parameter half is not stubbed: it comes from the
installed ``any_guardrail`` registry, which is the point of the join, so these
assert against real entries in it rather than against a fixture that could agree
with a schema nobody ships.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import Callable, Iterator

import httpx
import pytest
from any_guardrail.base import GuardrailName
from any_guardrail.parameters import ParameterType as UpstreamParameterType
from any_guardrail.registry import GUARDRAIL_METADATA
from any_guardrail.taxonomy import BackendType, OutputShape
from any_guardrail.taxonomy import GuardrailCategory as UpstreamCategory
from any_guardrail.taxonomy import GuardrailStage as UpstreamStage

from gateway.log_config import logger as gateway_logger
from gateway.services import guardrail_catalog
from gateway.services.guardrail_catalog import (
    _KNOWN_TYPES,
    GUARDRAIL_CATALOG_TTL_S,
    BuiltInGuardrailCatalog,
    BuiltInGuardrailSpec,
    GuardrailCatalog,
    GuardrailParameterSpec,
    GuardrailProfileSpec,
    build_builtin_guardrail_catalog,
    builtin_guardrail_spec,
    cached_guardrail_catalog,
    clear_guardrail_catalog_cache,
    definable_by_an_organization,
    fetch_guardrail_catalog,
    held_arguments,
    reaches_service,
    refused_arguments,
    tenant_arguments,
)

_URL = "http://anyguardrails:8000"


def _patch_transport(monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]) -> None:
    """Replace the module's ``httpx.AsyncClient`` with one backed by ``handler``."""
    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient  # captured before patching, to avoid recursion

    def factory(*_args: object, **_kwargs: object) -> httpx.AsyncClient:
        return real_async_client(transport=transport)

    monkeypatch.setattr("gateway.services.guardrail_catalog.httpx.AsyncClient", factory)


def _profiles_handler(rows: object, status_code: int = 200) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/profiles"
        return httpx.Response(status_code, json=rows)

    return handler


@pytest.mark.asyncio
async def test_lists_the_services_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_transport(
        monkeypatch,
        _profiles_handler(
            [
                {"name": "prompt-injection", "guardrail_name": "injec_guard", "model_id": "leolee99/InjecGuard"},
                {"name": "house-policy", "guardrail_name": "any_llm", "model_id": None},
            ]
        ),
    )

    catalog = await fetch_guardrail_catalog(_URL)

    assert catalog.available is True
    assert catalog.reason is None
    # Sorted by profile, so the picker's order does not depend on a dict's.
    assert [profile.profile for profile in catalog.profiles] == ["house-policy", "prompt-injection"]
    assert catalog.profiles[1].model_id == "leolee99/InjecGuard"


@pytest.mark.asyncio
async def test_types_the_validate_kwargs_a_profile_accepts(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_transport(monkeypatch, _profiles_handler([{"name": "house-policy", "guardrail_name": "any_llm"}]))

    catalog = await fetch_guardrail_catalog(_URL)

    parameters = {parameter.name: parameter for parameter in catalog.profiles[0].parameters}
    assert catalog.profiles[0].parameters_known is True
    # any_llm judges against a policy the caller supplies, and refuses without
    # one, which is exactly the guardrail a free-text profile box cannot set up.
    assert parameters["policy"].required is True
    assert parameters["policy"].type == "string"
    assert parameters["policy"].description is not None
    # An enum arrives with the choices a picker needs rather than as free text.
    assert parameters["prompt_version"].type == "enum"
    assert parameters["prompt_version"].choices


@pytest.mark.asyncio
async def test_omits_the_constructor_stage_the_operators_yaml_owns(monkeypatch: pytest.MonkeyPatch) -> None:
    """``create`` kwargs are the sidecar's own boot config and have no target here."""
    _patch_transport(monkeypatch, _profiles_handler([{"name": "policy", "guardrail_name": "any_llm"}]))

    catalog = await fetch_guardrail_catalog(_URL)

    # any_llm takes `provider`/`model_id` style constructor arguments upstream;
    # none of them may reach a form whose only write target is validate_kwargs.
    assert {parameter.name for parameter in catalog.profiles[0].parameters} == {
        "policy",
        "model_id",
        "system_prompt",
        "prompt_version",
    }


@pytest.mark.asyncio
async def test_keeps_a_profile_this_gateway_has_no_schema_for(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sidecar on a newer any-guardrail still gets a selectable profile."""
    _patch_transport(monkeypatch, _profiles_handler([{"name": "novel", "guardrail_name": "not_shipped_yet"}]))

    catalog = await fetch_guardrail_catalog(_URL)

    assert catalog.available is True
    assert catalog.profiles[0].parameters_known is False
    assert catalog.profiles[0].parameters == []


@pytest.mark.asyncio
async def test_drops_only_the_rows_it_cannot_read(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_transport(
        monkeypatch,
        _profiles_handler([{"name": "kept", "guardrail_name": "injec_guard"}, {"guardrail_name": "injec_guard"}, 7]),
    )

    catalog = await fetch_guardrail_catalog(_URL)

    assert catalog.available is True
    assert [profile.profile for profile in catalog.profiles] == ["kept"]


@pytest.mark.asyncio
async def test_no_service_configured_is_a_reason_not_an_error() -> None:
    catalog = await fetch_guardrail_catalog(None)

    assert catalog.available is False
    assert catalog.profiles == []
    assert catalog.reason is not None and "configured" in catalog.reason


@pytest.mark.asyncio
async def test_a_service_without_the_endpoint_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_transport(monkeypatch, _profiles_handler({"detail": "Not Found"}, status_code=404))

    catalog = await fetch_guardrail_catalog(_URL)

    assert catalog.available is False
    assert catalog.reason is not None and "/profiles" in catalog.reason


@pytest.mark.asyncio
async def test_an_unreachable_service_never_names_its_address(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("nope")

    _patch_transport(monkeypatch, handler)

    catalog = await fetch_guardrail_catalog("https://guardrails.internal.example")

    assert catalog.available is False
    assert catalog.reason is not None
    # The endpoint goes to the log, for the reason a 502 body keeps it out.
    assert "guardrails.internal.example" not in catalog.reason


@pytest.mark.asyncio
async def test_an_answer_nested_past_what_json_reads_is_malformed(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_transport(monkeypatch, lambda _request: httpx.Response(200, text="[" * 100_000))

    catalog = await fetch_guardrail_catalog(_URL)

    assert not catalog.available
    assert catalog.reason is not None


@pytest.mark.asyncio
async def test_a_non_list_answer_is_malformed_rather_than_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_transport(monkeypatch, _profiles_handler({"profiles": []}))

    catalog = await fetch_guardrail_catalog(_URL)

    assert catalog.available is False
    assert catalog.profiles == []


@pytest.mark.asyncio
async def test_trailing_slash_does_not_double_up(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, json=[])

    _patch_transport(monkeypatch, handler)
    await fetch_guardrail_catalog(f"{_URL}/")

    assert seen == ["/profiles"]


@pytest.mark.asyncio
async def test_the_log_line_masks_a_url_password(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """``guardrails_url`` may carry userinfo, which the settings endpoints already mask."""

    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("nope")

    _patch_transport(monkeypatch, handler)
    # The gateway logger does not propagate, so caplog has to be attached to it.
    gateway_logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="gateway")
    try:
        catalog = await fetch_guardrail_catalog("https://otari:hunter2@guardrails.example")
    finally:
        gateway_logger.removeHandler(caplog.handler)

    assert catalog.available is False
    assert "hunter2" not in caplog.text
    assert "guardrails.example" in caplog.text


@pytest.mark.asyncio
async def test_a_body_past_the_cap_is_not_held(monkeypatch: pytest.MonkeyPatch) -> None:
    """The five-second timeout bounds how long the answer takes, not its size."""
    oversized = b'[{"name": "x", "guardrail_name": "injec_guard"}]' + b" " * (2 * 1024 * 1024)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=oversized)

    _patch_transport(monkeypatch, handler)

    catalog = await fetch_guardrail_catalog(_URL)

    assert catalog.available is False
    assert catalog.profiles == []
    assert catalog.reason is not None


@pytest.mark.asyncio
async def test_more_profiles_than_a_picker_could_serve_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [{"name": f"p{index}", "guardrail_name": "injec_guard"} for index in range(501)]
    _patch_transport(monkeypatch, _profiles_handler(rows))

    catalog = await fetch_guardrail_catalog(_URL)

    assert catalog.available is False
    assert catalog.profiles == []


@pytest.mark.asyncio
async def test_an_unusable_configured_url_is_a_reason_not_a_500(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the dashboard PATCH validates ``guardrails_url``; env and YAML reach this raw.

    ``httpx.InvalidURL`` is not an ``HTTPError``, so it is named in the handler
    alongside one. Raised from the client here rather than reached through a
    malformed address, because the stub transport below is what would otherwise
    answer it: the real client refuses the protocol before any transport sees
    the request, which is the arm that catches it either way.
    """

    def factory(*_args: object, **_kwargs: object) -> httpx.AsyncClient:
        raise httpx.InvalidURL("no host")

    monkeypatch.setattr("gateway.services.guardrail_catalog.httpx.AsyncClient", factory)

    catalog = await fetch_guardrail_catalog("http://")

    assert catalog.available is False
    assert catalog.profiles == []
    assert catalog.reason is not None


# ---------------------------------------------------------------------------
# The cached read (``cached_guardrail_catalog``), which any API key reaches.
# ---------------------------------------------------------------------------


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Clock]:
    clock = _Clock()
    monkeypatch.setattr("gateway.services.guardrail_catalog.time.monotonic", clock)
    clear_guardrail_catalog_cache()
    yield clock
    clear_guardrail_catalog_cache()


def _counting_handler(calls: list[str]) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, json=[{"name": "prompt-injection", "guardrail_name": "injec_guard"}])

    return handler


@pytest.mark.asyncio
async def test_repeated_reads_dial_the_service_once(monkeypatch: pytest.MonkeyPatch, clock: _Clock) -> None:
    """A workspace key reaches this read, so repeated reads must reuse one answer."""
    calls: list[str] = []
    _patch_transport(monkeypatch, _counting_handler(calls))

    first = await cached_guardrail_catalog(_URL)
    clock.now += GUARDRAIL_CATALOG_TTL_S - 1
    second = await cached_guardrail_catalog(_URL)

    assert first == second
    assert first.available is True
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_concurrent_misses_dial_the_service_once(monkeypatch: pytest.MonkeyPatch, clock: _Clock) -> None:
    """A burst that arrives before the first answer must not become one request each."""
    calls: list[str] = []
    release = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        await release.wait()
        return httpx.Response(200, json=[{"name": "prompt-injection", "guardrail_name": "injec_guard"}])

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "gateway.services.guardrail_catalog.httpx.AsyncClient",
        lambda *_a, **_k: real_async_client(transport=transport),
    )

    reads = [asyncio.create_task(cached_guardrail_catalog(_URL)) for _ in range(5)]
    for _ in range(10):
        await asyncio.sleep(0)
    release.set()
    results = await asyncio.gather(*reads)

    assert len(calls) == 1
    assert all(result == results[0] for result in results)


@pytest.mark.asyncio
async def test_a_slow_answer_is_fresh_for_the_whole_period(monkeypatch: pytest.MonkeyPatch, clock: _Clock) -> None:
    """The period starts when the answer arrives, or a slow service would be asked again at once."""
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        clock.now += GUARDRAIL_CATALOG_TTL_S
        return httpx.Response(200, json=[{"name": "prompt-injection", "guardrail_name": "injec_guard"}])

    _patch_transport(monkeypatch, handler)

    await cached_guardrail_catalog(_URL)
    await cached_guardrail_catalog(_URL)

    assert len(calls) == 1


@pytest.mark.asyncio
async def test_a_stale_read_dials_the_service_again(monkeypatch: pytest.MonkeyPatch, clock: _Clock) -> None:
    calls: list[str] = []
    _patch_transport(monkeypatch, _counting_handler(calls))

    await cached_guardrail_catalog(_URL)
    clock.now += GUARDRAIL_CATALOG_TTL_S
    await cached_guardrail_catalog(_URL)

    assert len(calls) == 2


@pytest.mark.asyncio
async def test_a_changed_service_url_is_read_fresh(monkeypatch: pytest.MonkeyPatch, clock: _Clock) -> None:
    """An operator who points ``guardrails_url`` somewhere else sees the new service at once."""
    calls: list[str] = []
    _patch_transport(monkeypatch, _counting_handler(calls))

    await cached_guardrail_catalog(_URL)
    await cached_guardrail_catalog("http://other-guardrails:8000")

    assert calls == [f"{_URL}/profiles", "http://other-guardrails:8000/profiles"]


@pytest.mark.asyncio
async def test_an_unavailable_answer_is_cached_too(monkeypatch: pytest.MonkeyPatch, clock: _Clock) -> None:
    """An outage is when a burst of reads would cost the most, one timeout each."""
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        raise httpx.ConnectError("connection refused")

    _patch_transport(monkeypatch, handler)

    first = await cached_guardrail_catalog(_URL)
    second = await cached_guardrail_catalog(_URL)

    assert first.available is False
    assert second == first
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# The built-in catalog (``build_builtin_guardrail_catalog``).
#
# Reads the installed any-guardrail registry with nothing stubbed, for the reason
# the tests above leave the parameter half real: a fixture here could agree with a
# schema nobody ships.
# ---------------------------------------------------------------------------


def _spec(catalog: BuiltInGuardrailCatalog, guardrail_name: str) -> BuiltInGuardrailSpec:
    return next(spec for spec in catalog.guardrails if spec.guardrail_name == guardrail_name)


def test_lists_only_the_guardrails_a_hosted_api_reaches() -> None:
    """The set is derived from upstream's metadata, so an addition there reaches it."""
    listed = {spec.guardrail_name for spec in build_builtin_guardrail_catalog().guardrails}

    assert listed == {
        name.value for name, metadata in GUARDRAIL_METADATA.items() if metadata.backend is BackendType.HOSTED_API
    }


def test_omits_a_guardrail_that_would_load_model_weights() -> None:
    """The whole point. Otari builds none of these, so offering them is offering nothing."""
    listed = {spec.guardrail_name for spec in build_builtin_guardrail_catalog().guardrails}

    assert not listed & {"llama_guard", "prompt_guard", "injec_guard", "lettuce_detect"}


def test_omits_a_local_guardrail_that_also_declares_a_hosted_path() -> None:
    """SusFactor declares one, and the rule still reads `backend` alone.

    Upstream's hosted path is selected by `provider=`, an argument of
    `AnyGuardrail.create` rather than a registered parameter, so a stored row
    cannot ask for it and would build the local encoder this catalog exists to
    keep out of the gateway process. Nothing here is a judgment on 0DIN's
    guardrail itself; #568 is where that lives.
    """
    metadata = GUARDRAIL_METADATA[GuardrailName.SUSFACTOR]
    assert BackendType.HOSTED_API in metadata.alternate_backends
    assert metadata.backend is not BackendType.HOSTED_API

    listed = {spec.guardrail_name for spec in build_builtin_guardrail_catalog().guardrails}

    assert "susfactor" not in listed


def test_orders_the_catalog_for_a_picker() -> None:
    catalog = build_builtin_guardrail_catalog()

    names = [spec.display_name for spec in catalog.guardrails]
    assert names == sorted(names, key=str.casefold)


def test_publishes_the_constructor_stage_a_stored_guardrail_owns() -> None:
    """The create stage is the point: it is where a vendor API key lives."""
    api_key = next(
        parameter
        for parameter in _spec(build_builtin_guardrail_catalog(), "lakera_guard").create_parameters
        if parameter.name == "api_key"
    )

    assert api_key.secret
    assert api_key.storable
    # Optional in the signature and read from LAKERA_API_KEY, so only upstream's
    # effectively-required flag stops the form rendering it as skippable.
    assert api_key.required


def test_publishes_both_stages_of_one_guardrail() -> None:
    spec = _spec(build_builtin_guardrail_catalog(), "any_llm")

    assert {parameter.name for parameter in spec.validate_parameters} == {
        "policy",
        "model_id",
        "system_prompt",
        "prompt_version",
    }
    # any_llm is the one hosted guardrail taking no constructor arguments, which
    # is why the two stages are published as separate lists rather than merged.
    assert spec.create_parameters == []


def test_marks_a_live_object_secret_as_unstorable() -> None:
    """A json-typed secret is an authenticated client, not a value to write down."""
    session = next(
        parameter
        for parameter in _spec(build_builtin_guardrail_catalog(), "bedrock_guardrails").create_parameters
        if parameter.name == "boto3_session"
    )

    assert session.secret
    assert session.type == "json"
    assert not session.storable


def test_a_plain_secret_stays_storable() -> None:
    key = next(
        parameter
        for parameter in _spec(build_builtin_guardrail_catalog(), "watsonx_guardian").create_parameters
        if parameter.name == "api_key"
    )

    assert key.secret
    assert key.storable


# Every non-secret json parameter a listed guardrail declares, classified by hand
# as configuration somebody types into a form. ``storable`` cannot make this call:
# it is derived as ``not (secret and json)``, so it catches a live SDK object only
# where upstream also marked that object secret, and reads "storable" otherwise.
# The two tests below are what makes the classification a decision rather than an
# assumption, so a live object upstream adds fails here instead of much later as a
# TypeError inside a vendor SDK. Both stages, because both maps are stored.
_CONFIGURATION_JSON_PARAMETERS = frozenset(
    {
        ("alinia", "create", "detection_config"),
        ("alinia", "create", "metadata"),
        ("alinia", "create", "blocked_response"),
        ("alinia", "validate", "context_documents"),
        ("azure_content_safety", "create", "blocklist_names"),
        ("azure_prompt_shields", "validate", "documents"),
        ("lakera_guard", "create", "metadata"),
        ("patronus", "create", "evaluators"),
        ("patronus", "create", "tags"),
        ("patronus", "validate", "retrieved_context"),
        ("watsonx_guardian", "create", "detectors"),
    }
)


def _declared_json_parameters(catalog: BuiltInGuardrailCatalog) -> set[tuple[str, str, str]]:
    """Every non-secret json parameter ``catalog`` publishes, as (guardrail, stage, name)."""
    return {
        (spec.guardrail_name, stage, parameter.name)
        for spec in catalog.guardrails
        for stage, parameters in (("create", spec.create_parameters), ("validate", spec.validate_parameters))
        for parameter in parameters
        if parameter.type == "json" and not parameter.secret
    }


def test_classifies_every_json_parameter_a_listed_guardrail_declares() -> None:
    """A json parameter is either configuration or a live object, and only a person can say which."""
    declared = _declared_json_parameters(build_builtin_guardrail_catalog())

    assert declared - _CONFIGURATION_JSON_PARAMETERS == set(), "not classified: configuration, or unstorable?"
    assert _CONFIGURATION_JSON_PARAMETERS - declared == set(), "classified, but no listed guardrail declares it"


def test_notices_a_json_parameter_nobody_has_classified() -> None:
    """The guard above is worth having only if it fails, so here it is failing.

    A plain string field for an ``onnxruntime.InferenceSession`` is the shape of
    the mistake: nothing upstream publishes marks it as a live object.
    """
    spec = _spec(build_builtin_guardrail_catalog(), "lakera_guard")
    planted = spec.model_copy(
        update={
            "create_parameters": [
                *spec.create_parameters,
                GuardrailParameterSpec(name="session", type="json", required=False),
            ]
        }
    )

    declared = _declared_json_parameters(BuiltInGuardrailCatalog(guardrails=[planted]))

    assert declared - _CONFIGURATION_JSON_PARAMETERS == {("lakera_guard", "create", "session")}


def test_carries_the_metadata_a_picker_groups_by() -> None:
    spec = _spec(build_builtin_guardrail_catalog(), "lakera_guard")

    assert spec.backend == "hosted_api"
    assert spec.primary_category == "prompt_injection"
    assert spec.requires_api_key
    assert spec.display_name
    assert spec.description
    assert spec.vendor
    assert spec.default_license
    assert spec.stages


def test_names_the_environment_variable_that_fills_a_parameter() -> None:
    """So a form can offer "or set this" rather than demanding a key the host already has."""
    spec = _spec(build_builtin_guardrail_catalog(), "openai_moderation")

    api_key = next(parameter for parameter in spec.create_parameters if parameter.name == "api_key")

    assert api_key.env_var == "OPENAI_API_KEY"
    assert api_key.secret


def test_does_not_report_whether_a_backend_is_installed() -> None:
    """Every listed guardrail is an API call, so there is no backend to have installed.

    Stated rather than merely absent: the fields were published once, and a probe
    over a hand-maintained package table is the thing not to bring back.
    """
    published = set(BuiltInGuardrailSpec.model_fields)

    assert not published & {"runnable", "missing_extra"}


def test_does_not_say_whether_that_environment_variable_is_set() -> None:
    """The catalog is readable by any dashboard session, so it names the variable and stops there."""
    published = set(GuardrailParameterSpec.model_fields)

    assert "env_var" in published
    assert not published & {"env_var_set", "env_var_value", "value"}


def test_publishes_a_one_of_requirement_no_single_parameter_can_express() -> None:
    """Watsonx needs a project or a space, which every parameter alone reads as optional."""
    spec = _spec(build_builtin_guardrail_catalog(), "watsonx_guardian")

    project_or_space = next(group for group in spec.requirement_groups if "project_id" in group.parameters)

    assert set(project_or_space.parameters) == {"project_id", "space_id", "api_client"}
    assert set(project_or_space.env_vars) == {"WATSONX_PROJECT_ID", "WATSONX_SPACE_ID"}
    assert project_or_space.description
    # Each member reads optional on its own, which is the whole reason the group exists.
    for name in ("project_id", "space_id"):
        assert not next(p for p in spec.create_parameters if p.name == name).required


def test_leaves_requirement_groups_empty_for_a_guardrail_without_one() -> None:
    """The majority. An empty list must not read as "constraints unknown"."""
    assert _spec(build_builtin_guardrail_catalog(), "lakera_guard").requirement_groups == []


def test_looks_up_exactly_what_the_catalog_lists() -> None:
    """One derivation, read by the form through the catalog and by a write path through this.

    Two of them could disagree about which guardrails exist, and the disagreement
    would surface as a saved row nothing can build.
    """
    catalog = build_builtin_guardrail_catalog()

    for spec in catalog.guardrails:
        assert builtin_guardrail_spec(spec.guardrail_name) == spec

    unlisted = {name.value for name in GuardrailName} - {spec.guardrail_name for spec in catalog.guardrails}
    assert unlisted
    for name in unlisted:
        assert builtin_guardrail_spec(name) is None


def test_does_not_look_up_a_name_the_registry_has_never_heard_of() -> None:
    """A write path reads the name out of a request, so an unknown one is an answer, not a traceback."""
    assert builtin_guardrail_spec("not_a_guardrail") is None
    assert builtin_guardrail_spec("") is None


def test_lists_any_llm_and_still_denies_it_to_an_organizations_own_store() -> None:
    """The catalog and the organization store disagree about `any_llm`, on purpose.

    It is a real hosted-API guardrail, so the catalog is right to list it, and it
    takes no constructor arguments, so it judges text on whatever LLM key the
    *process* holds. An organization storing one would spend the operator's key
    with nothing metering it. A deployment-wide store may allow exactly that,
    which is why the catalog keeps listing it and the payer decides.
    """
    listed = {spec.guardrail_name for spec in build_builtin_guardrail_catalog().guardrails}

    assert "any_llm" in listed
    assert builtin_guardrail_spec("any_llm") is not None
    assert not definable_by_an_organization("any_llm")


def test_offers_an_organization_every_other_guardrail_the_catalog_lists() -> None:
    """One denial and no more, so the rule cannot quietly grow into a second filter."""
    listed = {spec.guardrail_name for spec in build_builtin_guardrail_catalog().guardrails}

    refused = {name for name in listed if not definable_by_an_organization(name)}
    assert refused == {"any_llm"}


def test_answers_about_a_guardrail_the_catalog_does_not_list() -> None:
    """A name only, so the two checks compose rather than one standing in for the other.

    A store asks this *after* the spec lookup, and something unbuildable is that
    lookup's refusal to give. Answering true here would be the wrong answer to
    the wrong question.
    """
    assert definable_by_an_organization("susfactor")
    assert definable_by_an_organization("not_a_guardrail")


def test_listing_the_catalog_never_loads_a_model_backend() -> None:
    """The whole point of reading the registry rather than constructing anything."""
    build_builtin_guardrail_catalog()

    assert "torch" not in sys.modules
    assert "transformers" not in sys.modules


def test_publishes_every_taxonomy_value_upstream_can_report() -> None:
    """The taxonomy fields are upstream's enums, so a member it adds is carried, not dropped."""
    published = BuiltInGuardrailSpec.model_json_schema()["$defs"]

    assert set(published["BackendType"]["enum"]) == {member.value for member in BackendType}
    assert set(published["GuardrailCategory"]["enum"]) == {member.value for member in UpstreamCategory}
    assert set(published["GuardrailStage"]["enum"]) == {member.value for member in UpstreamStage}
    assert set(published["OutputShape"]["enum"]) == {member.value for member in OutputShape}


def test_names_every_parameter_type_upstream_can_report() -> None:
    """The one taxonomy still spelled out here, so an upstream addition fails loudly.

    Unlike the four above it degrades rather than widening, to "json", so nothing
    else would report a member this gateway has never seen.
    """
    assert {member.value for member in UpstreamParameterType} <= _KNOWN_TYPES


def test_taxonomy_values_serialize_as_their_wire_strings() -> None:
    """An enum field must reach a client as the same string a Literal did."""
    spec = next(
        spec
        for spec in build_builtin_guardrail_catalog().guardrails
        if spec.guardrail_name == GuardrailName.LAKERA_GUARD
    )

    dumped = spec.model_dump(mode="json")

    assert dumped["backend"] == "hosted_api"
    assert dumped["primary_category"] == "prompt_injection"
    assert all(isinstance(stage, str) for stage in dumped["stages"])


def test_orders_the_taxonomy_lists_deterministically() -> None:
    """Upstream holds these as frozensets, whose iteration order a JSON artifact cannot inherit.

    Subclassing its model is what makes them sorted: the serializers doing it are
    upstream's, so nothing here sorts anything.
    """
    for spec in build_builtin_guardrail_catalog().guardrails:
        dumped = spec.model_dump(mode="json")

        for field in ("categories", "stages", "output_shapes", "alternate_backends"):
            assert dumped[field] == sorted(dumped[field]), field
        assert dumped["variant_licenses"] == sorted(dumped["variant_licenses"], key=lambda v: v["model_id"])


@pytest.mark.asyncio
async def test_tenant_arguments_are_what_the_catalog_declares_less_the_operators_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail closed: a profile the catalog cannot describe admits nothing."""

    def profile(name: str, *, known: bool = True) -> GuardrailProfileSpec:
        return GuardrailProfileSpec(
            profile=name,
            guardrail="any_llm",
            parameters=[
                GuardrailParameterSpec(name=parameter, type="string", required=False)
                for parameter in ("policy", "model_id", "system_prompt", "prompt_version")
            ],
            parameters_known=known,
        )

    answers = {
        "described": GuardrailCatalog(available=True, profiles=[profile("judge")]),
        "unknown-class": GuardrailCatalog(available=True, profiles=[profile("judge", known=False)]),
        "unlisted": GuardrailCatalog(available=True, profiles=[profile("other")]),
        "unreachable": GuardrailCatalog(available=False, reason="down"),
    }

    for case, catalog in answers.items():

        async def cached(_base_url: str | None, catalog: GuardrailCatalog = catalog) -> GuardrailCatalog:
            return catalog

        monkeypatch.setattr(guardrail_catalog, "cached_guardrail_catalog", cached)
        allowed = await tenant_arguments("http://anyguardrails:8000", "judge")
        expected = frozenset({"policy", "prompt_version"}) if case == "described" else None
        assert allowed == expected, case

    assert refused_arguments({"policy": 1, "api_base": 2, "model_id": 3}, frozenset({"policy"})) == [
        "api_base",
        "model_id",
    ]
    assert refused_arguments(None, frozenset()) == []
    assert refused_arguments({"policy": 1}, None) == ["policy"], "nothing described admits nothing"


def test_held_arguments_keep_numbers_and_switches_only_while_the_catalog_cannot_say() -> None:
    stored = {"threshold": 0.9, "strict": True, "retries": 2, "policy": "p", "api_base": "https://a.example"}
    # Only the settings a guardrail declares: a threshold, and no token budget or switch it never names.
    assert held_arguments({**stored, "n": 128, "max_tokens": 100000}, None) == {"threshold": 0.9}
    assert held_arguments(stored, frozenset({"policy", "threshold"})) == {"threshold": 0.9, "policy": "p"}


@pytest.mark.parametrize(
    ("url", "reaches"),
    [
        (None, True),
        ("https://guard.example", True),
        ("https://GUARD.example.:443/other/path", True),
        ("https://guard.example/./validate", True),
        ("https://someone@guard.example", True),
        # httpx dials each of these Unicode full stops as a dot.
        ("https://guard。example", True),
        ("https://guard．example", True),
        ("https://guard｡example", True),
        # The same host on another scheme or port may be the same service.
        ("http://guard.example", True),
        ("https://guard.example:8443", True),
        ("https://elsewhere.example", False),
        ("https://guard.example.elsewhere.example", False),
        ("https://elsewhere.example/guard.example", False),
        ("https://guard.example@elsewhere.example", False),
        # httpx cannot read this one, so it is dialed nowhere.
        ("https://guard.example:port", False),
    ],
)
def test_an_entry_reaches_the_service_by_its_host(url: str | None, reaches: bool) -> None:
    assert reaches_service(url, "https://guard.example/") is reaches


@pytest.mark.parametrize(
    ("url", "service", "reaches"),
    [
        ("https://xn--bcher-kva.example", "https://bücher.example", True),
        ("https://bücher.example", "https://xn--bcher-kva.example", True),
        ("http://[::ffff:203.0.113.7]:8000", "http://203.0.113.7:8000", True),
        ("http://[::ffff:cb00:7107]", "http://203.0.113.7:8000", True),
        ("http://203.0.113.7", "http://[::ffff:203.0.113.7]:8000", True),
        ("http://[2001:0db8:0000::0001]", "http://[2001:db8::1]:8000", True),
        ("http://203.0.113.8:8000", "http://203.0.113.7:8000", False),
        ("http://[::203.0.113.7]:8000", "http://203.0.113.7:8000", False),
    ],
)
def test_a_host_is_compared_as_it_is_dialed(url: str, service: str, reaches: bool) -> None:
    assert reaches_service(url, service) is reaches
