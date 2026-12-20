"""Gateway settings shared by LangChain adapters."""

from __future__ import annotations

import os
from ipaddress import ip_address
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

import httpx
from langchain_openai.chat_models import base as chat_base
from openai import DEFAULT_CONNECTION_LIMITS
from pydantic import BaseModel, ConfigDict, Field, SecretStr

if TYPE_CHECKING:
    from . import ChatOtari

_Endpoint = TypeVar("_Endpoint", bound="_GatewayEndpoint")

DEFAULT_BASE_URL = "https://api.otari.ai/api/v1"


def is_loopback_http(url: httpx.URL) -> bool:
    if url.scheme != "http":
        return False
    if url.host == "localhost":
        return True
    try:
        return ip_address(url.host).is_loopback
    except ValueError:
        return False


def _validate_gateway_url(value: str) -> None:
    try:
        url = httpx.URL(value)
    except (httpx.InvalidURL, TypeError):
        raise ValueError("Invalid Otari gateway URL.") from None
    if not url.host or url.userinfo or url.scheme not in {"https", "http"}:
        raise ValueError("Use an HTTP or HTTPS Otari gateway URL without embedded credentials.")
    if url.scheme == "https" or is_loopback_http(url):
        return
    if str(value) not in os.getenv("OTARI_TRUSTED_HTTP_BASE_URL", "").split():
        raise ValueError("Use HTTPS or explicitly trust this gateway with OTARI_TRUSTED_HTTP_BASE_URL.")


def gateway_settings(values: dict[str, Any]) -> dict[str, Any]:
    """Resolve Otari credentials before the parent model can read OpenAI defaults."""
    settings = values.copy()
    alias = settings.pop("openai_api_base", None)
    root = settings.get("base_url") or alias or os.getenv("OTARI_BASE_URL") or DEFAULT_BASE_URL
    _validate_gateway_url(root)
    settings["base_url"] = root
    if "api_key" not in settings and "openai_api_key" not in settings:
        settings["api_key"] = os.getenv("OTARI_API_KEY")
    api_key = settings.get("api_key", settings.get("openai_api_key"))
    if not api_key or (isinstance(api_key, str) and not api_key.strip()):
        raise ValueError("Set the `OTARI_API_KEY` environment variable or pass a nonempty `api_key`.")
    return settings


def _chat_socket_options(settings: dict[str, Any]) -> Any:
    # Older LangChain versions have no socket profile. Use the installed version's platform and proxy rules.
    options = settings.get("http_socket_options")
    resolve = getattr(chat_base, "_resolve_socket_options", None)
    bypass = getattr(chat_base, "_should_bypass_socket_options_for_proxy_env", None)
    if bypass and bypass(
        http_socket_options=options,
        http_client=settings.get("http_client"),
        http_async_client=settings.get("http_async_client"),
        openai_proxy=settings.get("openai_proxy"),
    ):
        return ()
    return resolve(options) if resolve else options


def model_settings(values: dict[str, Any], *, chat: bool = False) -> dict[str, Any]:
    """The OpenAI SDK follows redirects by default, including POSTs across origins."""
    if not chat and values.get("client") and values.get("async_client"):
        # Prebuilt embedding clients own both destinations. Ignore only the unused environment fallback.
        if not (values.get("base_url") or values.get("openai_api_base")):
            values = {**values, "base_url": DEFAULT_BASE_URL}
    settings = gateway_settings(values)
    for field in ("http_client", "http_async_client"):
        if getattr(settings.get(field), "follow_redirects", False):
            raise ValueError("Otari HTTP clients must disable automatic redirects.")
    # LangChain builds its own non-redirecting clients for explicit proxies.
    if chat:
        settings.setdefault("openai_proxy", os.getenv("OPENAI_PROXY"))
    if not settings.get("openai_proxy"):
        local = is_loopback_http(httpx.URL(settings["base_url"]))
        limits = httpx.Limits(
            max_connections=DEFAULT_CONNECTION_LIMITS.max_connections,
            max_keepalive_connections=DEFAULT_CONNECTION_LIMITS.max_keepalive_connections,
            keepalive_expiry=DEFAULT_CONNECTION_LIMITS.keepalive_expiry,
        )
        # An explicit transport bypasses HTTPX environment proxy discovery.
        sockets = _chat_socket_options(settings) if chat else None
        if settings.get("http_client") is None and not settings.get("client"):
            transport = httpx.HTTPTransport(socket_options=sockets, limits=limits) if sockets else None
            settings["http_client"] = httpx.Client(
                follow_redirects=False, trust_env=not local, limits=limits, transport=transport
            )
        if settings.get("http_async_client") is None and not settings.get("async_client"):
            async_transport = httpx.AsyncHTTPTransport(socket_options=sockets, limits=limits) if sockets else None
            settings["http_async_client"] = httpx.AsyncClient(
                follow_redirects=False, trust_env=not local, limits=limits, transport=async_transport
            )
    return settings


class _GatewayEndpoint(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    api_key: SecretStr = Field(exclude=True, repr=False)
    base_url: str = Field(exclude=True, repr=False)
    user: str | None = Field(
        default=None, min_length=1, max_length=256, strict=True, exclude=True, repr=False, frozen=True
    )
    end_user_budget_id: str | None = Field(
        default=None, pattern=r"^[!-~]+$", strict=True, exclude=True, repr=False, frozen=True
    )
    _endpoint: ClassVar[str]

    def __init__(self, **kwargs: Any) -> None:
        if kwargs.get("end_user_budget_id") is not None and kwargs.get("user") is None:
            raise ValueError("end_user_budget_id requires a user.")
        super().__init__(**gateway_settings(kwargs))

    @classmethod
    def from_chat(cls: type[_Endpoint], chat: ChatOtari, **kwargs: Any) -> _Endpoint:
        """Use the chat model's resolved Otari key and API root without rereading the environment."""
        if {"api_key", "base_url", "openai_api_key", "openai_api_base"}.intersection(kwargs):
            raise ValueError("Configure the gateway on ChatOtari when using from_chat().")
        if not chat.openai_api_base or not isinstance(chat.openai_api_key, SecretStr):
            raise ValueError("from_chat() requires a resolved API root and a static Otari key.")
        return cls(api_key=chat.openai_api_key, base_url=chat.openai_api_base, **kwargs)

    def _request(self, client: httpx.Client | httpx.AsyncClient, body: dict[str, Any]) -> httpx.Request:
        headers = {"Authorization": f"Bearer {self.api_key.get_secret_value()}"}
        if self.end_user_budget_id is not None:
            headers["Otari-End-User-Budget"] = self.end_user_budget_id
        if self.user is not None:
            body["user"] = self.user
        return client.build_request(
            "POST",
            f"{self.base_url.rstrip('/')}/{self._endpoint}",
            headers=headers,
            json=body,
        )
