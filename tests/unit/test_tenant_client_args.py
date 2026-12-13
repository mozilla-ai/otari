"""A tenant's ``client_args`` may name where its provider calls go, but not carry the address.

Vertex AI and Vertex Anthropic authenticate with Application Default Credentials,
the deployment's own, and build their request URL from the place name
(``https://{place}-aiplatform.googleapis.com``). A place holding ``/`` reads as
another host. Bedrock's region and Azure Anthropic's resource name reach an
endpoint the same way. The name is held to the shape the SDK puts in it.
"""

import uuid

import pytest

from gateway.exceptions import TenancyValidationError
from gateway.models.provider_keys import OrgProviderKey
from gateway.services.secret_box import encrypt_mapping, encrypt_secret, generate_secret_key
from gateway.services.tenancy import org_provider_key_service as store

_PLACES = [
    ("vertexai", "location"),
    ("vertexaianthropic", "region"),
    ("azureanthropic", "resource"),
    ("bedrock", "region_name"),
]
# Values that read as another host once the SDK puts them in the URL.
_BREAKOUTS = [
    "evil.example/",
    "us-central1/../evil.example",
    "us east 1",
    "http://evil.example",
    "",
    None,
    1,
    ["us-central1"],
]


@pytest.mark.parametrize(("provider", "name"), _PLACES)
@pytest.mark.parametrize("value", _BREAKOUTS)
def test_a_tenant_place_that_is_not_a_place_is_refused(provider: str, name: str, value: object) -> None:
    with pytest.raises(TenancyValidationError):
        store._check_client_args(provider, {name: value})


@pytest.mark.parametrize(
    ("provider", "name", "value"),
    [
        ("vertexai", "location", "us-central1"),
        ("vertexaianthropic", "region", "europe-west4"),
        ("bedrock", "region_name", "us-gov-west-1"),
        ("vertexai", "location", "us-central1-x"),
        ("azureanthropic", "resource", "my.resource.example"),
        ("azureanthropic", "resource", "my-resource"),
    ],
)
def test_a_tenant_place_that_is_a_place_is_kept(provider: str, name: str, value: str) -> None:
    assert store._check_client_args(provider, {name: value}) == {name: value}


def _stored(provider: str, client_args: dict[str, object], monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """The overlay entry dispatch reads for a key stored with these extras."""
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    row = OrgProviderKey(organization_id=uuid.uuid4(), provider=provider, name="k")
    row.encrypted_client_args = encrypt_mapping(client_args)
    return store._row_to_entry(row)


@pytest.mark.parametrize("place", ["evil.example/", "us-central1/../evil.example"])
@pytest.mark.parametrize(("provider", "name"), _PLACES)
def test_a_stored_key_is_not_served_a_place_outside_its_provider(
    provider: str, name: str, place: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(store.UnservableEndpointError):
        _stored(provider, {name: place}, monkeypatch)


def test_a_stored_bedrock_key_is_served_its_place(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _stored("bedrock", {"region_name": "us-east-1"}, monkeypatch) == {
        "client_args": {"region_name": "us-east-1"}
    }


@pytest.mark.parametrize(
    ("provider", "client_args"),
    [
        ("vertexai", {"project": "tenant-project", "location": "us-central1"}),
        ("vertexaianthropic", {"project_id": "tenant-project", "region": "us-east5"}),
    ],
)
def test_a_stored_vertex_key_is_never_served_on_the_deployments_google_identity(
    provider: str, client_args: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both Vertex SDKs ignore an API key and authenticate with Application
    Default Credentials, which are the deployment's. Nothing an organization's
    key stores reaches them, so serving the key would bill whatever project it
    names to the deployment's service account."""
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    row = OrgProviderKey(organization_id=uuid.uuid4(), provider=provider, name="k")
    row.encrypted_api_key = encrypt_secret("not-a-google-credential")
    row.encrypted_client_args = encrypt_mapping(client_args)

    with pytest.raises(store.UnservableEndpointError):
        store._row_to_entry(row)
    assert store.key_is_usable(row) is False


def test_a_deployment_vertex_entry_still_resolves_on_its_own_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``providers:`` entry is the operator's, so it keeps dialing on the
    deployment's Application Default Credentials."""
    from any_llm import LLMProvider

    from gateway.core.config import GatewayConfig
    from gateway.services.provider_kwargs import get_provider_kwargs, missing_declared_credential

    config = GatewayConfig(providers={"vertexai": {"project": "operator-project", "location": "us-central1"}})

    kwargs = get_provider_kwargs(config, LLMProvider.VERTEXAI, workspace_id=uuid.uuid4())

    assert kwargs["client_args"]["project"] == "operator-project"
    assert "credentials" not in kwargs["client_args"]
    assert missing_declared_credential(config, "vertexai", LLMProvider.VERTEXAI, kwargs) is None


# A provider's own project id is not the other's: an OpenAI key names
# ``proj_`` and its own alphabet (uppercase included), and a GCP key names a
# project id or number, bare or domain-scoped. Each is kept under its provider,
# and only there.
_PROJECT_IDS = [
    ("openai", "project", "proj_CtAAZWY9TEr3VbFvQ9CSTmMO"),
    ("vertexai", "project", "example.com:my-project"),
    ("vertexai", "project", "123456789012"),
    ("vertexai", "project", "my-project-123"),
    ("vertexaianthropic", "project_id", "example.com:my-project"),
    ("vertexaianthropic", "project_id", "123456789012"),
]


@pytest.mark.parametrize(("provider", "name", "value"), _PROJECT_IDS)
def test_a_providers_own_project_id_is_kept(provider: str, name: str, value: str) -> None:
    assert store._check_client_args(provider, {name: value}) == {name: value}


@pytest.mark.parametrize(
    ("provider", "name", "value"),
    [
        ("openai", "project", "my-project"),
        ("openai", "project", "proj_"),
        ("openai", "project", "proj_a/b"),
        ("vertexai", "project", "proj_CtAAZWY9TEr3VbFvQ9CSTmMO"),
        ("vertexai", "project", "example.com/"),
        ("vertexai", "project", "a@b"),
        ("vertexai", "project", "x/../y"),
        ("vertexai", "project", "my·project"),
        ("vertexaianthropic", "project_id", "evil.example/"),
        ("vertexaianthropic", "project_id", "a@b"),
        ("vertexaianthropic", "project_id", "my project"),
    ],
)
def test_a_project_that_is_not_this_providers_project_is_refused(provider: str, name: str, value: str) -> None:
    with pytest.raises(TenancyValidationError):
        store._check_client_args(provider, {name: value})


@pytest.mark.parametrize(
    ("provider", "value"),
    [
        ("openai", "proj_CtAAZWY9TEr3VbFvQ9CSTmMO"),
    ],
)
def test_a_stored_openai_project_is_served(provider: str, value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _stored(provider, {"project": value}, monkeypatch) == {"client_args": {"project": value}}


def test_a_stored_openai_key_with_a_project_id_is_dispatch_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The entry dispatch reads from the overlay is what the SDK gets, so a key
    stored with a ``proj_`` id keeps being served."""
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    row = OrgProviderKey(organization_id=uuid.uuid4(), provider="openai", name="k")
    row.encrypted_api_key = encrypt_secret("sk-live-1234")
    row.encrypted_client_args = encrypt_mapping({"project": "proj_CtAAZWY9TEr3VbFvQ9CSTmMO"})

    entry = store._row_to_entry(row)

    assert entry["client_args"] == {"project": "proj_CtAAZWY9TEr3VbFvQ9CSTmMO"}
    assert entry["api_key"] == "sk-live-1234"


@pytest.mark.parametrize("place", ["evil.example/", "a@b", "x/../y", "my·project"])
@pytest.mark.parametrize(("provider", "name"), [("openai", "project"), ("vertexai", "project")])
def test_a_stored_project_is_not_served_a_host(
    provider: str, name: str, place: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(store.UnservableEndpointError):
        _stored(provider, {name: place}, monkeypatch)


@pytest.mark.parametrize(
    ("provider", "name", "expected"),
    [
        ("openai", "project", "an OpenAI project id, 'proj_' followed by letters and digits"),
        ("vertexai", "project", "a GCP project id of 6 to 30"),
        ("vertexaianthropic", "project_id", "a GCP project id of 6 to 30"),
        ("vertexai", "location", "letters and digits separated by single '-'"),
        ("azureanthropic", "resource", "letters, digits, '_' '.' and '-'"),
    ],
)
def test_each_refusal_names_its_own_shape(provider: str, name: str, expected: str) -> None:
    with pytest.raises(TenancyValidationError) as raised:
        store._check_client_args(provider, {name: "evil.example/"})

    assert expected in str(raised.value)
