"""Every URL is a remote party's word: validated, dialed through the owned-endpoint transport, and
redirects are never followed.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import math
import re
import secrets
import zlib
from contextvars import ContextVar
from dataclasses import dataclass
from email.utils import unquote
from typing import Any
from urllib.parse import quote_plus, urlencode, urljoin, urlsplit
from urllib.request import parse_http_list

import httpx
from mcp.types import LATEST_PROTOCOL_VERSION

from gateway.log_config import logger
from gateway.services.providers import OwnedEndpointTransport
from gateway.services.url_safety import UnsafeURLError, mcp_private_hosts, validate_mcp_url

_DISCOVERY_TIMEOUT = httpx.Timeout(10.0, connect=5.0)
_TOKEN_TIMEOUT = httpx.Timeout(15.0, connect=5.0)
_MAX_RESPONSE_BYTES = 1024 * 1024
# What one request may take in all: the timeouts above bound each read, not the whole answer.
_REQUEST_DEADLINE_SECONDS = 20.0
_OPERATION_DEADLINE_SECONDS = 30.0
_operation_ends: ContextVar[float | None] = ContextVar("mcp_oauth_operation_ends", default=None)
_CLIENT_NAME = "Otari"
_MAX_SECONDS = 2**32

AUTH_METHOD_NONE = "none"
AUTH_METHOD_POST = "client_secret_post"
AUTH_METHOD_BASIC = "client_secret_basic"


class McpOAuthError(Exception):
    """The message is safe to show: it never repeats what a remote party sent."""


class McpOAuthDiscoveryError(McpOAuthError): ...


class McpOAuthPkceUnsupportedError(McpOAuthDiscoveryError): ...


class McpOAuthRegistrationError(McpOAuthDiscoveryError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        takes_client_metadata: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.takes_client_metadata = takes_client_metadata


class McpOAuthTokenError(McpOAuthError):
    def __init__(self, message: str, *, status_code: int | None = None, error_code: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code

    @property
    def is_permanent(self) -> bool:
        """Only ``invalid_grant`` means the grant is gone (RFC 6749 section 5.2); every other
        failure may still succeed with the same token.
        """
        return self.error_code == "invalid_grant"

    @property
    def refuses_client(self) -> bool:
        """``invalid_client`` or ``unauthorized_client``. A bare 401 is not read as one: a proxy in
        front of the token endpoint answers the same way.
        """
        return self.error_code in ("invalid_client", "unauthorized_client")


_DIGITS = re.compile(r"[0-9]{1,64}")
_OAUTH_ERROR_CODE = re.compile(r"[\x20-\x21\x23-\x5b\x5d-\x7e]{1,64}")


@dataclass(frozen=True, slots=True)
class McpOAuthMetadata:
    authorization_endpoint: str
    token_endpoint: str
    registration_endpoint: str | None = None
    revocation_endpoint: str | None = None
    scope: str | None = None
    resource: str | None = None
    token_auth_methods: tuple[str, ...] = ()
    issuer: str | None = None
    sends_iss: bool = False
    takes_client_metadata: bool = False


@dataclass(frozen=True, slots=True)
class McpOAuthClient:
    client_id: str
    client_secret: str | None = None
    auth_method: str = AUTH_METHOD_NONE
    # When a registered client's secret stops working, as an epoch second; None when it does not expire.
    secret_expires_at: int | None = None


@dataclass(frozen=True, slots=True)
class McpOAuthTokens:
    access_token: str
    refresh_token: str | None = None
    expires_in: int | None = None
    scope: str | None = None


def _http_client(timeout: httpx.Timeout) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=OwnedEndpointTransport(private_hosts=mcp_private_hosts()),
        timeout=timeout,
        follow_redirects=False,
        trust_env=False,
    )


async def _checked(url: str, label: str) -> str:
    try:
        await validate_mcp_url(url, has_authorization_token=True, label=label, private_hosts=mcp_private_hosts())
    except UnsafeURLError as exc:
        logger.warning("MCP OAuth URL refused label=%s reason=%s", label, exc)
        raise McpOAuthDiscoveryError(f"The {label} URL failed its safety check") from None
    return url


async def _send(
    method: str,
    url: str,
    *,
    label: str,
    timeout: httpx.Timeout,
    headers: dict[str, str] | None = None,
    json: dict[str, Any] | None = None,
    data: dict[str, str] | None = None,
    auth: httpx.Auth | None = None,
    deadline: float | None = None,
) -> tuple[httpx.Response, dict[str, Any] | None]:
    """``deadline`` covers nothing after the body is read, so an arrived answer is always returned
    and a rotated refresh token is not lost.
    """
    body = bytearray()
    client = _http_client(timeout)
    response: httpx.Response | None = None
    allowed = _REQUEST_DEADLINE_SECONDS if deadline is None else deadline
    ends = _operation_ends.get()
    if ends is not None:
        allowed = min(allowed, max(0.0, ends - asyncio.get_running_loop().time()))
    try:
        async with asyncio.timeout(allowed):
            # Inside the deadline: the check resolves the host, and a renewal holds a row lock meanwhile.
            await _checked(url, label)
            # Identity, so the raw stream is the body: httpx's decoded iterator closes the response
            # when it ends, which would put closing inside the deadline.
            request = client.build_request(
                method, url, headers={**(headers or {}), "Accept-Encoding": "identity"}, json=json, data=data
            )
            response = await client.send(request, auth=auth, stream=True)
            stream = response.stream
            assert isinstance(stream, httpx.AsyncByteStream)
            async for chunk in stream:
                body.extend(chunk)
                if len(body) > _MAX_RESPONSE_BYTES:
                    raise McpOAuthDiscoveryError(f"The {label} answered with more than the gateway reads")
    except TimeoutError:
        logger.info("MCP OAuth request timed out label=%s", label)
        raise McpOAuthDiscoveryError(f"The {label} did not answer in time") from None
    except httpx.HTTPError as exc:
        logger.info("MCP OAuth request failed label=%s error=%s", label, type(exc).__name__)
        raise McpOAuthDiscoveryError(f"The {label} could not be reached") from None
    finally:
        # Shielded: closing is not allowed to undo an answer already read.
        await asyncio.shield(_close(client, response))
    content = _decoded(bytes(body), response.headers.get("content-encoding"), label)
    try:
        payload = httpx.Response(200, content=content).json()
    except ValueError:
        payload = None
    return response, payload if isinstance(payload, dict) else None


def _decoded(body: bytes, encoding: str | None, label: str) -> bytes:
    """A server may apply ``Content-Encoding`` though identity was asked. Any encoding other than
    gzip and deflate is a failure, leaving a refresh's old token in place.
    """
    encoding = (encoding or "identity").strip().lower()
    if encoding in ("", "identity"):
        return body
    if encoding in ("gzip", "x-gzip"):
        wbits_options = [16 + zlib.MAX_WBITS]
    elif encoding == "deflate":
        # RFC 9110 means zlib-wrapped; some servers send it raw.
        wbits_options = [zlib.MAX_WBITS, -zlib.MAX_WBITS]
    else:
        raise McpOAuthDiscoveryError(f"The {label} answered in an encoding the gateway does not read")
    for wbits in wbits_options:
        inflater = zlib.decompressobj(wbits)
        try:
            content = inflater.decompress(body, _MAX_RESPONSE_BYTES + 1)
        except zlib.error:
            continue
        if len(content) > _MAX_RESPONSE_BYTES or inflater.unconsumed_tail:
            raise McpOAuthDiscoveryError(f"The {label} answered with more than the gateway reads")
        return content
    raise McpOAuthDiscoveryError(f"The {label} answered with a body that does not decode")


async def _close(client: httpx.AsyncClient, response: httpx.Response | None) -> None:
    if response is not None:
        await response.aclose()
    await client.aclose()


_TOKEN = r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+"
_AUTH_PARAM = re.compile(rf"^({_TOKEN})\s*=\s*(.+)$")
_CHALLENGE = re.compile(rf"^({_TOKEN})(?:\s+(.+))?$")


def _auth_param(value: str) -> tuple[str, str] | None:
    match = _AUTH_PARAM.fullmatch(value.strip())
    return (match.group(1).lower(), unquote(match.group(2).strip())) if match else None


def parse_bearer_challenge(www_authenticate: str) -> tuple[str | None, str | None]:
    """A header can hold several challenges, so each parameter is grouped with its own before one is
    chosen.
    """
    challenges: list[tuple[str, dict[str, str]]] = []
    current: dict[str, str] | None = None
    for item in parse_http_list(www_authenticate):
        param = _auth_param(item)
        if param is not None and current is not None:
            current.setdefault(*param)
            continue
        match = _CHALLENGE.fullmatch(item.strip())
        if not match:
            current = None
            continue
        scheme, first = match.groups()
        current = {}
        challenges.append((scheme.lower(), current))
        if first:
            param = _auth_param(first)
            if param is not None:
                current[param[0]] = param[1]
    for scheme, params in challenges:
        if scheme == "bearer" and ("resource_metadata" in params or "scope" in params):
            return params.get("resource_metadata"), params.get("scope")
    return None, None


async def _challenge(server_url: str) -> tuple[str | None, str | None]:
    response, _ = await _send(
        "POST",
        server_url,
        label="MCP server",
        timeout=_DISCOVERY_TIMEOUT,
        headers={"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": LATEST_PROTOCOL_VERSION},
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": LATEST_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": _CLIENT_NAME, "version": "1"},
            },
        },
    )
    if response.status_code != 401:
        return None, None
    return parse_bearer_challenge(response.headers.get("WWW-Authenticate", ""))


def _origin(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme.lower()}://{parts.netloc.lower()}"


def protected_resource_urls(hinted: str | None, server_url: str) -> list[str]:
    origin, path = _origin(server_url), urlsplit(server_url).path
    urls = [hinted] if hinted else []
    if path and path != "/":
        urls.append(urljoin(origin, f"/.well-known/oauth-protected-resource{path}"))
    urls.append(urljoin(origin, "/.well-known/oauth-protected-resource"))
    return list(dict.fromkeys(urls))


def authorization_server_urls(authorization_server: str) -> list[str]:
    origin, path = _origin(authorization_server), urlsplit(authorization_server).path.rstrip("/")
    if not path:
        return [
            urljoin(origin, "/.well-known/oauth-authorization-server"),
            urljoin(origin, "/.well-known/openid-configuration"),
        ]
    return [
        urljoin(origin, f"/.well-known/oauth-authorization-server{path}"),
        urljoin(origin, f"/.well-known/openid-configuration{path}"),
        urljoin(origin, f"{path}/.well-known/openid-configuration"),
    ]


def _covers(resource: str, server_url: str) -> bool:
    if _origin(resource) != _origin(server_url):
        return False
    resource_path = urlsplit(resource).path.rstrip("/") + "/"
    return (urlsplit(server_url).path.rstrip("/") + "/").startswith(resource_path)


async def _document(url: str, label: str) -> tuple[int, dict[str, Any] | None]:
    response, payload = await _send(
        "GET", url, label=label, timeout=_DISCOVERY_TIMEOUT, headers={"MCP-Protocol-Version": LATEST_PROTOCOL_VERSION}
    )
    return response.status_code, payload if response.status_code == 200 else None


def _string(document: dict[str, Any], field: str) -> str | None:
    value = document.get(field)
    return value if isinstance(value, str) and value else None


def _strings(document: dict[str, Any], field: str) -> list[str]:
    value = document.get(field)
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


async def discover(server_url: str) -> McpOAuthMetadata:
    token = _operation_ends.set(asyncio.get_running_loop().time() + _OPERATION_DEADLINE_SECONDS)
    try:
        return await _discover(server_url)
    except ValueError:
        raise McpOAuthDiscoveryError("The server's OAuth metadata holds a URL that is not valid") from None
    finally:
        _operation_ends.reset(token)


async def _discover(server_url: str) -> McpOAuthMetadata:
    """A server with no protected-resource metadata (2025-03-26 revision) is its own authorization
    server, so the metadata's ``issuer`` must be the server's origin.
    """
    hinted, challenge_scope = await _challenge(server_url)
    resource_document: dict[str, Any] | None = None
    unavailable = False
    for url in protected_resource_urls(hinted, server_url):
        status, resource_document = await _document(url, "protected resource metadata")
        if resource_document is not None:
            break
        unavailable = unavailable or status >= 500 or status == 429

    if resource_document is None:
        # A 5xx or a 429 says nothing about whether the document exists, so nothing is guessed past it.
        if hinted is not None or unavailable:
            raise McpOAuthDiscoveryError("The server's protected resource metadata could not be read")
        origin = _origin(server_url)
        _, document = await _document(
            urljoin(origin, "/.well-known/oauth-authorization-server"), "authorization server metadata"
        )
        if document is None:
            raise McpOAuthDiscoveryError("The server publishes no OAuth metadata")
        if document.get("issuer") not in (origin, f"{origin}/"):
            raise McpOAuthDiscoveryError("The server's OAuth metadata names another origin as its issuer")
        return await _metadata(document, scope=challenge_scope, resource=None, issuer=_string(document, "issuer"))

    resource = _string(resource_document, "resource")
    if resource is not None and not _covers(resource, server_url):
        raise McpOAuthDiscoveryError("The server's protected resource metadata describes another resource")
    servers = _strings(resource_document, "authorization_servers")
    if not servers:
        raise McpOAuthDiscoveryError("The server's protected resource metadata names no authorization server")
    document = None
    for url in authorization_server_urls(servers[0]):
        _, document = await _document(url, "authorization server metadata")
        if document is not None:
            break
    if document is None:
        raise McpOAuthDiscoveryError("The authorization server's metadata could not be read")
    issuer = _string(document, "issuer")
    if issuer is None or issuer.rstrip("/") != servers[0].rstrip("/"):
        # RFC 8414 section 3.3: the metadata must name the issuer it was fetched for, as the fallback path requires.
        raise McpOAuthDiscoveryError("The authorization server's metadata does not name its own issuer")
    scope = challenge_scope or " ".join(_strings(resource_document, "scopes_supported")) or None
    return await _metadata(document, scope=scope, resource=resource or server_url, issuer=issuer)


async def _metadata(
    document: dict[str, Any], *, scope: str | None, resource: str | None, issuer: str | None
) -> McpOAuthMetadata:
    authorization_endpoint = _string(document, "authorization_endpoint")
    token_endpoint = _string(document, "token_endpoint")
    if authorization_endpoint is None or token_endpoint is None:
        raise McpOAuthDiscoveryError("The authorization server's metadata lacks an endpoint")
    # The MCP authorization specification: a client refuses an authorization server that does not
    # say it supports S256, including one that says nothing.
    if "S256" not in _strings(document, "code_challenge_methods_supported"):
        raise McpOAuthPkceUnsupportedError(
            "The authorization server does not say it supports S256 PKCE, which signing in requires"
        )
    registration_endpoint = _string(document, "registration_endpoint")
    revocation_endpoint = _string(document, "revocation_endpoint")
    await _checked(authorization_endpoint, "authorization endpoint")
    await _checked(token_endpoint, "token endpoint")
    if registration_endpoint is not None:
        await _checked(registration_endpoint, "registration endpoint")
    if revocation_endpoint is not None:
        await _checked(revocation_endpoint, "revocation endpoint")
    return McpOAuthMetadata(
        authorization_endpoint=authorization_endpoint,
        token_endpoint=token_endpoint,
        registration_endpoint=registration_endpoint,
        revocation_endpoint=revocation_endpoint,
        scope=scope,
        resource=resource,
        token_auth_methods=tuple(_strings(document, "token_endpoint_auth_methods_supported")),
        issuer=issuer,
        sends_iss=document.get("authorization_response_iss_parameter_supported") is True,
        takes_client_metadata=document.get("client_id_metadata_document_supported") is True,
    )


def auth_method_for(client_secret: str | None, metadata: McpOAuthMetadata) -> str:
    """Metadata that lists no methods means ``client_secret_basic`` alone (RFC 8414 section 2)."""
    if not client_secret:
        return AUTH_METHOD_NONE
    methods = metadata.token_auth_methods or (AUTH_METHOD_BASIC,)
    if AUTH_METHOD_POST not in methods and AUTH_METHOD_BASIC in methods:
        return AUTH_METHOD_BASIC
    return AUTH_METHOD_POST


async def register_client(registration_endpoint: str, redirect_uri: str) -> McpOAuthClient:
    """Some servers answer 400 to a confidential client request, so a public PKCE client is tried
    once after.
    """
    token = _operation_ends.set(asyncio.get_running_loop().time() + _OPERATION_DEADLINE_SECONDS)
    try:
        return await _register(registration_endpoint, redirect_uri)
    finally:
        _operation_ends.reset(token)


async def _register(registration_endpoint: str, redirect_uri: str) -> McpOAuthClient:
    response, payload = None, None
    for auth_method in (AUTH_METHOD_POST, AUTH_METHOD_NONE):
        response, payload = await _send(
            "POST",
            registration_endpoint,
            label="registration endpoint",
            timeout=_DISCOVERY_TIMEOUT,
            json={
                "client_name": _CLIENT_NAME,
                "redirect_uris": [redirect_uri],
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": auth_method,
            },
        )
        if response.status_code in (200, 201):
            client_id = _string(payload or {}, "client_id")
            if client_id is None:
                break
            secret = _string(payload or {}, "client_secret")
            method = _string(payload or {}, "token_endpoint_auth_method") or auth_method
            if secret is None:
                method = AUTH_METHOD_NONE
            elif method not in (AUTH_METHOD_POST, AUTH_METHOD_BASIC):
                method = AUTH_METHOD_POST
            expires = (payload or {}).get("client_secret_expires_at")
            return McpOAuthClient(
                client_id=client_id,
                client_secret=secret,
                auth_method=method,
                # RFC 7591 section 3.2.1: an epoch second, where zero means the secret does not expire.
                secret_expires_at=_lifetime(expires) if secret is not None else None,
            )
        logger.info("MCP OAuth client registration refused status=%s method=%s", response.status_code, auth_method)
        if response.status_code != 400 or _error_code(payload) == "invalid_redirect_uri":
            break
    raise McpOAuthRegistrationError(
        "The authorization server did not register the gateway as a client",
        status_code=response.status_code if response is not None else None,
        error_code=_error_code(payload),
    )


def client_metadata_document(client_id: str, redirect_uri: str) -> dict[str, Any]:
    """A public PKCE client, as the document is readable by anyone and so can hold no secret."""
    return {
        "client_id": client_id,
        "client_name": _CLIENT_NAME,
        "redirect_uris": [redirect_uri],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": AUTH_METHOD_NONE,
    }


def new_code_verifier() -> str:
    return secrets.token_urlsafe(32)


def code_challenge(verifier: str) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")


def authorization_url(
    metadata: McpOAuthMetadata, *, client_id: str, redirect_uri: str, state: str, verifier: str
) -> str:
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "state": state,
        "code_challenge": code_challenge(verifier),
        "code_challenge_method": "S256",
    }
    if metadata.scope:
        params["scope"] = metadata.scope
    if metadata.resource:
        params["resource"] = metadata.resource
    separator = "&" if urlsplit(metadata.authorization_endpoint).query else "?"
    return f"{metadata.authorization_endpoint}{separator}{urlencode(params)}"


def _error_code(payload: dict[str, Any] | None) -> str | None:
    code = (payload or {}).get("error")
    return code if isinstance(code, str) and _OAUTH_ERROR_CODE.fullmatch(code) else None


def _lifetime(value: object) -> int | None:
    if isinstance(value, str):
        # ASCII digits only: str.isdigit() also admits characters int() refuses, and int() refuses very long ones.
        digits = value.strip()
        value = int(digits) if _DIGITS.fullmatch(digits) else None
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        # Only a float can be infinite or NaN, and math.isfinite overflows on a huge int.
        or (isinstance(value, float) and not math.isfinite(value))
        or value <= 0
    ):
        return None
    return int(min(value, _MAX_SECONDS))


def _basic_auth(client_id: str, client_secret: str) -> httpx.BasicAuth:
    """Each half is form-encoded first, as RFC 6749 section 2.3.1 says."""
    return httpx.BasicAuth(quote_plus(client_id, safe=""), quote_plus(client_secret, safe=""))


async def _token_request(
    token_endpoint: str,
    client: McpOAuthClient,
    form: dict[str, str],
    *,
    resource: str | None,
    action: str,
    deadline: float | None = None,
) -> McpOAuthTokens:
    if resource:
        form["resource"] = resource
    auth: httpx.Auth | None = None
    if client.auth_method == AUTH_METHOD_BASIC and client.client_secret:
        auth = _basic_auth(client.client_id, client.client_secret)
    else:
        form["client_id"] = client.client_id
        if client.auth_method != AUTH_METHOD_NONE and client.client_secret:
            form["client_secret"] = client.client_secret
    try:
        response, payload = await _send(
            "POST",
            token_endpoint,
            label="token endpoint",
            timeout=_TOKEN_TIMEOUT,
            data=form,
            auth=auth,
            deadline=deadline,
        )
    except McpOAuthDiscoveryError as exc:
        raise McpOAuthTokenError(str(exc)) from None
    if response.status_code not in (200, 201):
        error_code = _error_code(payload)
        logger.info("MCP OAuth %s refused status=%s error=%s", action, response.status_code, error_code)
        raise McpOAuthTokenError(
            f"The authorization server refused the {action}", status_code=response.status_code, error_code=error_code
        )
    access_token = _string(payload or {}, "access_token")
    token_type = (payload or {}).get("token_type", "Bearer")
    if access_token is None or not isinstance(token_type, str) or token_type.lower() != "bearer":
        raise McpOAuthTokenError(f"The authorization server's answer to the {action} holds no bearer token")
    return McpOAuthTokens(
        access_token=access_token,
        refresh_token=_string(payload or {}, "refresh_token"),
        expires_in=_lifetime((payload or {}).get("expires_in")),
        scope=_string(payload or {}, "scope"),
    )


async def exchange_code(
    token_endpoint: str,
    client: McpOAuthClient,
    *,
    code: str,
    redirect_uri: str,
    verifier: str,
    resource: str | None,
) -> McpOAuthTokens:
    form = {"grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri, "code_verifier": verifier}
    return await _token_request(token_endpoint, client, form, resource=resource, action="code exchange")


async def refresh(
    token_endpoint: str,
    client: McpOAuthClient,
    *,
    refresh_token: str,
    resource: str | None,
    deadline: float | None = None,
) -> McpOAuthTokens:
    """The token sent is kept when the server issues no new one."""
    form = {"grant_type": "refresh_token", "refresh_token": refresh_token}
    tokens = await _token_request(token_endpoint, client, form, resource=resource, action="refresh", deadline=deadline)
    if tokens.refresh_token is None:
        return McpOAuthTokens(
            access_token=tokens.access_token,
            refresh_token=refresh_token,
            expires_in=tokens.expires_in,
            scope=tokens.scope,
        )
    return tokens


async def revoke(revocation_endpoint: str, client: McpOAuthClient, *, token: str) -> bool:
    form = {"token": token}
    auth: httpx.Auth | None = None
    if client.auth_method == AUTH_METHOD_BASIC and client.client_secret:
        auth = _basic_auth(client.client_id, client.client_secret)
    else:
        form["client_id"] = client.client_id
        if client.auth_method != AUTH_METHOD_NONE and client.client_secret:
            form["client_secret"] = client.client_secret
    try:
        response, _ = await _send(
            "POST", revocation_endpoint, label="revocation endpoint", timeout=_DISCOVERY_TIMEOUT, data=form, auth=auth
        )
    except McpOAuthError:
        return False
    return response.status_code == 200
