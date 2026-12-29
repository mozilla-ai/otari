"""Which web search and fetch keys a workspace uses, how they reach its calls, and which keys may be written."""

from __future__ import annotations

import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast

import pytest

import any_search
from gateway.core.config import GatewayConfig
from gateway.core.settings.tools import ToolKind
from gateway.exceptions.tools_exceptions import (
    WebSearchCredentialRefusedError,
    WebSearchKeyIncompleteError,
    WebSearchKeyOptionsSealedError,
    WebSearchKeyOptionsUnreadableError,
    WebSearchKeySettingRefusedError,
    WebSearchKeyUnknownProviderError,
)
from gateway.models.tools import (
    OrgWebSearchKey,
    ResolvedWebSearchConfig,
    WebFetchCredential,
    WebSearchCredential,
    WebTool,
    WebToolCredentialSource,
    WorkspaceWebSearchKeyOverride,
)
from gateway.schemas.tools import OrgWebSearchKeyUpdateRequest
from gateway.services.secret_box import encrypt_mapping, encrypt_secret, generate_secret_key
from gateway.services.tools import (
    _web_search_keys,
    apply_web_access_policy,
    resolve_search,
)
from gateway.services.tools._web_search_keys import resolve_web_search_key

_START = datetime(2026, 1, 1, tzinfo=UTC)
_ORG = WebToolCredentialSource.ORG
_NO_POLICY = ResolvedWebSearchConfig(
    enabled=True,
    max_results=None,
    purpose_hint=None,
    allowed_domains=None,
    blocked_domains=None,
    provider_options=None,
    authorized_tools=None,
)


def _key(
    name: str, *, provider: str = "tavily", default: bool = False, age: int = 0, kind: str = "search"
) -> OrgWebSearchKey:
    """A key created ``age`` days after the first, so a smaller age is older."""
    return OrgWebSearchKey(
        id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        kind=kind,
        provider=provider,
        name=name,
        encrypted_api_key="ciphertext",
        is_org_default=default,
        created_at=_START + timedelta(days=age),
    )


def _override(key: OrgWebSearchKey, *, pinned: bool = False, disabled: bool = False) -> WorkspaceWebSearchKeyOverride:
    return WorkspaceWebSearchKeyOverride(
        workspace_id=uuid.uuid4(),
        organization_id=key.organization_id,
        org_web_search_key_id=key.id,
        is_default=pinned,
        disabled=disabled,
    )


def _chosen(
    *candidates: tuple[OrgWebSearchKey, WorkspaceWebSearchKeyOverride | None], unusable: str = ""
) -> str | None:
    chosen = resolve_web_search_key(candidates, lambda key: key.name != unusable)
    return chosen.name if chosen is not None else None


def test_a_workspace_pin_wins_over_every_default() -> None:
    old_default = _key("default", default=True)
    pinned = _key("pinned", provider="brave", age=1)

    assert _chosen((old_default, None), (pinned, _override(pinned, pinned=True))) == "pinned"


def test_without_a_pin_the_default_wins_over_an_older_key() -> None:
    oldest = _key("oldest")
    default = _key("default", provider="brave", default=True, age=1)

    assert _chosen((oldest, None), (default, None)) == "default"


def test_without_a_pin_or_default_the_deployments_search() -> None:
    assert _chosen((_key("oldest"), None), (_key("newer", age=1), None)) is None


def test_a_default_the_workspace_turned_off_is_passed_over() -> None:
    default = _key("default", default=True)
    other = _key("other", age=1)

    assert _chosen((default, _override(default, disabled=True)), (other, None)) is None
    assert _chosen((default, _override(default, disabled=True)), (other, _override(other, pinned=True))) == "other"


def test_a_key_this_deployment_cannot_decrypt_is_passed_over() -> None:
    pinned = _key("pinned")
    default = _key("default", default=True, age=1)

    assert _chosen((pinned, _override(pinned, pinned=True)), (default, None), unusable="pinned") == "default"
    assert _chosen((pinned, _override(pinned, pinned=True)), (default, None), unusable="default") == "pinned"


def test_no_usable_key_means_the_deployments_search() -> None:
    only = _key("only")

    assert _chosen((only, _override(only, disabled=True))) is None
    assert _chosen() is None


def test_a_credential_never_prints_its_key_endpoint_or_options() -> None:
    credential = WebSearchCredential(
        provider="tavily",
        source=_ORG,
        api_key="tvly-secret",
        api_base="https://user:pass@search.internal",
        options={"topic": "news-secret"},
    )

    for printed in (repr(credential), str(credential)):
        assert "tvly-secret" not in printed
        assert "search.internal" not in printed
        assert "news-secret" not in printed


def test_an_organization_key_is_a_credential_from_the_organization(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    key = _key("ours", provider="brave")
    key.encrypted_api_key = encrypt_secret("brv-own")

    assert _web_search_keys.key_credential(key) == WebSearchCredential(
        provider="brave", source=WebToolCredentialSource.ORG, api_key="brv-own"
    )


def test_a_fetch_key_is_a_fetch_credential_with_its_endpoint_and_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    key = _key("pages", provider="tabstack", kind="fetch")
    key.encrypted_api_key = encrypt_secret("tbs-own")
    key.api_base = "https://tabstack.example/v1"
    key.encrypted_options = encrypt_mapping({"effort": "standard"})

    assert _web_search_keys.key_credential(key) == WebFetchCredential(
        provider="tabstack",
        source=WebToolCredentialSource.ORG,
        api_key="tbs-own",
        api_base="https://tabstack.example/v1",
        options={"effort": "standard"},
    )


def test_the_workspace_key_wins_over_the_deployments_tool() -> None:
    config = GatewayConfig(search_tools={"tavily": {"api_key": "deployment-key"}})
    policy = replace(_NO_POLICY, credential=WebSearchCredential(provider="exa", source=_ORG, api_key="workspace-key"))

    resolved = resolve_search(config, policy, requested=None, request_options=None)

    assert resolved is not None
    assert (resolved.provider, resolved.api_key) == ("exa", "workspace-key")


def test_without_a_workspace_key_the_deployments_tool_is_used() -> None:
    config = GatewayConfig(search_tools={"tavily": {"api_key": "deployment-key"}})

    resolved = resolve_search(config, None, requested=None, request_options=None)

    assert resolved is not None
    assert (resolved.provider, resolved.api_key) == ("tavily", "deployment-key")


@pytest.mark.parametrize(
    ("api_key", "sendable"),
    [("tvly-abc", True), ("", False), ("tvly abc", False), ("tvly\nabc", False), ("tvly\x7fabc", False)],
)
def test_only_a_key_with_no_whitespace_or_control_character_is_sendable(api_key: str, sendable: bool) -> None:
    """A key the HTTP client refuses is refused here first, since its own error quotes the header."""
    assert _web_search_keys._is_sendable_api_key(api_key) is sendable


def test_a_key_stored_without_a_key_is_never_completed_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXA_API_KEY", "the-deployments-own-key")
    key = _key("keyless", provider="exa")
    key.encrypted_api_key = None
    credential = _web_search_keys.key_credential(key)
    assert isinstance(credential, WebSearchCredential)
    assert credential.api_key is None
    policy = replace(_NO_POLICY, credential=credential)

    with pytest.raises(WebSearchCredentialRefusedError, match="carries no API key"):
        resolve_search(GatewayConfig(), policy, requested=None, request_options=None)


@pytest.mark.parametrize(
    ("search_entry", "carried"),
    [({"type": "otari_web_search"}, True), (None, False)],
    ids=["search-declared", "fetch-only"],
)
def test_admission_carries_the_key_only_for_a_declared_search(
    search_entry: dict[str, str] | None, carried: bool
) -> None:
    credential = WebSearchCredential(provider="tavily", source=_ORG, api_key="k")
    policy = ResolvedWebSearchConfig(
        enabled=True,
        max_results=None,
        purpose_hint=None,
        allowed_domains=None,
        blocked_domains=None,
        provider_options=None,
        authorized_tools=None,
        credential=credential,
    )
    tools = [WebTool.SEARCH] if search_entry is not None else [WebTool.FETCH]

    grant = apply_web_access_policy(
        policy, requested_tools=tools, search_tool_entry=search_entry, config=GatewayConfig()
    )

    assert grant.search_credential is (credential if carried else None)


def test_the_choice_decrypts_only_until_a_usable_key() -> None:
    pinned, default, oldest = _key("pinned", age=2), _key("default", default=True, age=1), _key("oldest")
    asked: list[str] = []

    def usable(key: OrgWebSearchKey) -> bool:
        asked.append(key.name)
        return key.name != "pinned"

    chosen = resolve_web_search_key([(oldest, None), (default, None), (pinned, _override(pinned, pinned=True))], usable)

    assert chosen is default
    assert asked == ["pinned", "default"]


class _Overrides:
    """Serves a fixed set of keys as the repository would, recording each read."""

    def __init__(self, keys: list[OrgWebSearchKey]) -> None:
        self.keys = keys
        self.reads: list[str] = []

    def _of(self, kind: str | None) -> list[OrgWebSearchKey]:
        return [key for key in self.keys if kind is None or key.kind == kind]

    async def preferred_candidates(self, *, kind: str | None, **_kwargs: Any) -> list[tuple[OrgWebSearchKey, None]]:
        self.reads.append(f"preferred {kind or 'every kind'}")
        return [(key, None) for key in self._of(kind) if key.is_org_default]


@pytest.mark.asyncio
@pytest.mark.parametrize(("usable_name", "chosen_name"), [("default", "default"), ("k3", None)])
async def test_the_choice_reads_only_the_pins_and_defaults(
    monkeypatch: pytest.MonkeyPatch, usable_name: str, chosen_name: str | None
) -> None:
    keys = [_key(f"k{index}", age=index) for index in range(50)]
    keys.append(_key("default", default=True, age=60))

    def credential(key: OrgWebSearchKey) -> WebSearchCredential | None:
        return WebSearchCredential(provider=key.provider, source=_ORG, api_key="k") if key.name == usable_name else None

    monkeypatch.setattr(_web_search_keys, "key_credential", credential)
    overrides = _Overrides(keys)

    chosen = (
        await _web_search_keys._choose_keys(
            cast(Any, overrides), uuid.uuid4(), uuid.uuid4(), ["search"], _web_search_keys._Decrypted()
        )
    )["search"]

    assert (chosen.name if chosen is not None else None) == chosen_name
    assert overrides.reads == ["preferred search"]


@pytest.mark.parametrize(
    ("kind", "provider"),
    [
        ("search", "exa"),
        ("search", "mojeek"),
        ("search", "tavily"),
        ("search", "brave"),
        ("fetch", "exa"),
        ("fetch", "tabstack"),
    ],
)
def test_a_key_may_name_a_provider_the_libraries_serve_for_its_kind(kind: ToolKind, provider: str) -> None:
    assert _web_search_keys._validated_provider(kind, f" {provider.upper()} ") == provider


@pytest.mark.parametrize(
    ("kind", "provider"),
    [
        ("search", "fake"),
        ("fetch", "fake"),
        ("fetch", "builtin"),
        ("search", "tabstack"),
        ("fetch", "mojeek"),
        ("fetch", "tavily"),
        ("fetch", "searxng"),
        ("search", "nowhere"),
    ],
)
def test_a_key_may_not_name_a_provider_its_kind_does_not_offer(kind: ToolKind, provider: str) -> None:
    with pytest.raises(WebSearchKeyUnknownProviderError) as refused:
        _web_search_keys._validated_provider(kind, provider)

    offered = refused.value.message.split("Use one of: ")[1].split(", ")
    assert provider not in offered
    assert not {"fake", "builtin"} & set(offered)


@pytest.mark.asyncio
@pytest.mark.parametrize(("kind", "provider"), [("search", "exa"), ("search", "tavily"), ("fetch", "tabstack")])
async def test_a_keyed_provider_needs_a_key(kind: ToolKind, provider: str) -> None:
    with pytest.raises(WebSearchKeyIncompleteError, match="needs an API key"):
        await _web_search_keys._check_settings(kind, provider, has_key=False, api_base=None, options=None)


@pytest.mark.asyncio
async def test_a_searxng_key_needs_its_own_endpoint_and_no_api_key() -> None:
    assert _web_search_keys._validated_provider("search", "searxng") == "searxng"
    with pytest.raises(WebSearchKeyIncompleteError, match="api_base"):
        await _web_search_keys._check_settings("search", "searxng", has_key=False, api_base=None, options=None)

    await _web_search_keys._check_settings(
        "search", "searxng", has_key=False, api_base="https://1.1.1.1/searx", options={"engines": "wikinews"}
    )


@pytest.mark.asyncio
async def test_a_key_on_a_public_address_needs_an_api_key_its_provider_does_not_require(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provider at a public address of its own whose key is optional: the key brings the organization's account."""
    brave = any_search.AnySearch.get_provider_class("brave")
    monkeypatch.setattr(brave, "METADATA", brave.METADATA.model_copy(update={"requires_api_key": False}))

    with pytest.raises(WebSearchKeyIncompleteError, match="needs an API key"):
        await _web_search_keys._check_settings("search", "brave", has_key=False, api_base=None, options=None)
    await _web_search_keys._check_settings("search", "brave", has_key=True, api_base=None, options=None)


@pytest.mark.asyncio
async def test_an_endpoint_takes_a_key_only_over_https() -> None:
    with pytest.raises(WebSearchKeySettingRefusedError, match="must use https"):
        await _web_search_keys._check_settings(
            "search", "exa", has_key=True, api_base="http://exa.example", options=None
        )
    with pytest.raises(WebSearchKeySettingRefusedError, match="http or https"):
        await _web_search_keys._check_settings("search", "exa", has_key=True, api_base="exa.example", options=None)

    await _web_search_keys._check_settings("search", "exa", has_key=True, api_base="https://1.1.1.1/exa", options=None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "internal", ["https://10.0.0.7/exa", "https://127.0.0.1/exa", "https://169.254.169.254/exa", "https://[::1]/exa"]
)
async def test_an_internal_endpoint_is_refused_whatever_the_deployment_allows(
    monkeypatch: pytest.MonkeyPatch, internal: str
) -> None:
    monkeypatch.setenv("OTARI_PROVIDER_ALLOW_PRIVATE_HOSTS", "true")
    with pytest.raises(WebSearchKeySettingRefusedError, match="public address"):
        await _web_search_keys._check_settings("search", "exa", has_key=True, api_base=internal, options=None)


@pytest.mark.asyncio
async def test_a_keys_options_are_checked_against_its_provider() -> None:
    await _web_search_keys._check_settings("search", "exa", has_key=True, api_base=None, options={"type": "fast"})
    await _web_search_keys._check_settings("search", "brave", has_key=True, api_base=None, options={"country": "DE"})
    await _web_search_keys._check_settings("search", "tavily", has_key=True, api_base=None, options={"topic": "news"})
    await _web_search_keys._check_settings("fetch", "tabstack", has_key=True, api_base=None, options={"effort": "max"})

    with pytest.raises(WebSearchKeySettingRefusedError, match="not one the provider knows"):
        await _web_search_keys._check_settings("search", "exa", has_key=True, api_base=None, options={"effort": "max"})
    with pytest.raises(WebSearchKeySettingRefusedError, match="a value the provider refuses"):
        await _web_search_keys._check_settings("search", "exa", has_key=True, api_base=None, options={"type": "neural"})


@pytest.mark.asyncio
@pytest.mark.parametrize("defaults", [{"search", "fetch"}, {"search"}, set()], ids=["both", "search", "none"])
async def test_both_kinds_are_chosen_from_one_read_of_the_pins_and_defaults(
    monkeypatch: pytest.MonkeyPatch, defaults: set[str]
) -> None:
    keys = [
        _key(f"{kind}-key", provider=provider, kind=kind, default=kind in defaults)
        for kind, provider in (("search", "exa"), ("fetch", "tabstack"))
    ]
    monkeypatch.setattr(
        _web_search_keys, "key_credential", lambda key: WebSearchCredential(provider=key.provider, source=_ORG)
    )
    overrides = _Overrides(keys)

    chosen = await _web_search_keys._choose_keys(
        cast(Any, overrides), uuid.uuid4(), uuid.uuid4(), ["search", "fetch"], _web_search_keys._Decrypted()
    )

    assert {kind: key.name if key else None for kind, key in chosen.items()} == {
        "search": "search-key" if "search" in defaults else None,
        "fetch": "fetch-key" if "fetch" in defaults else None,
    }
    assert overrides.reads == ["preferred every kind"]


class _UnitOfWork:
    async def __aenter__(self) -> "_UnitOfWork":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


class _Keys:
    def __init__(self, row: OrgWebSearchKey) -> None:
        self.row = row

    async def get_in_organization(self, key_id: uuid.UUID, organization_id: uuid.UUID) -> OrgWebSearchKey | None:
        return self.row if (key_id, organization_id) == (self.row.id, self.row.organization_id) else None

    async def get_for_update(self, key_id: uuid.UUID) -> OrgWebSearchKey | None:
        return self.row if key_id == self.row.id else None

    async def get(self, key_id: uuid.UUID) -> OrgWebSearchKey | None:
        return self.row if key_id == self.row.id else None

    async def update_key(self, key: OrgWebSearchKey, values: dict[str, object]) -> OrgWebSearchKey:
        for name, value in values.items():
            setattr(key, name, value)
        return key


class _Organizations:
    async def get_active_organization_for_user(self, user: Any) -> Any:
        return SimpleNamespace(id=user.active_organization_id)

    async def require_active_organization_management_access(self, *, user: Any, organization: Any) -> None:
        return None


def _service(row: OrgWebSearchKey) -> _web_search_keys.WebSearchKeyService:
    return _web_search_keys.WebSearchKeyService(
        _UnitOfWork(),  # type: ignore[arg-type]
        keys=_Keys(row),  # type: ignore[arg-type]
        overrides=SimpleNamespace(),  # type: ignore[arg-type]
        organizations=_Organizations(),  # type: ignore[arg-type]
        workspaces=SimpleNamespace(),  # type: ignore[arg-type]
        lock_workspace=SimpleNamespace(),  # type: ignore[arg-type]
        config=GatewayConfig(),
    )


@pytest.fixture
def _secret_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())


def _key_with_options(encrypted_options: str | None) -> OrgWebSearchKey:
    return OrgWebSearchKey(
        id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        kind="search",
        provider="exa",
        name="ours",
        api_base=None,
        encrypted_api_key=None,
        encrypted_options=encrypted_options,
        last4=None,
        is_org_default=False,
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("encrypted_options", "request_body", "refusal"),
    [
        (
            "ciphertext-no-configured-key-opens",
            {"api_base": "https://8.8.8.8/v1"},
            WebSearchKeyOptionsSealedError,
        ),
        (
            "ciphertext-no-configured-key-opens",
            {"api_base": "https://8.8.8.8/v1", "options": {"effort": "standard"}},
            WebSearchKeyOptionsSealedError,
        ),
        ("ciphertext-no-configured-key-opens", {"options": {"effort": "standard"}}, WebSearchKeyOptionsSealedError),
        (None, {"options": {"effort": "***"}}, WebSearchKeyOptionsUnreadableError),
    ],
    ids=["move", "move-with-full-options", "options-only", "mask-with-nothing-stored"],
)
async def test_unreadable_options_are_refused_with_a_reason_the_caller_can_act_on(
    _secret_key: None,
    encrypted_options: str | None,
    request_body: dict[str, Any],
    refusal: type[Exception],
) -> None:
    row = _key_with_options(encrypted_options)
    user = SimpleNamespace(id=uuid.uuid4(), active_organization_id=row.organization_id)

    with pytest.raises(refusal) as refused:
        await _service(row).update_key(
            user=user,  # type: ignore[arg-type]
            key_id=row.id,
            request=OrgWebSearchKeyUpdateRequest(**request_body),
        )
    assert type(refused.value) is refusal
    assert row.api_base is None
    assert row.encrypted_options == encrypted_options
