"""A route that declares no key scope refuses API keys, so a route added without ``key_scope(...)``
fails closed.
"""

from typing import TYPE_CHECKING, Any

from starlette.routing import BaseRoute

from gateway.types.key_scope import KeyScope

if TYPE_CHECKING:
    from gateway.models.api_keys import APIKey

# The x- prefix is OAS's: an OpenAPI extension is a different namespace from the Otari-* headers,
# and OAS still requires ^x- as of 3.2.1.
KEY_SCOPE_EXTENSION = "x-otari-key-scopes"


class UndeclaredKeyScope: ...


UNDECLARED = UndeclaredKeyScope()


def key_scope(scope: KeyScope | None, /, **openapi_extra: Any) -> dict[str, Any]:
    return {**openapi_extra, KEY_SCOPE_EXTENSION: [] if scope is None else [scope.value]}


def may_read_files(api_key: "APIKey | None") -> bool:
    """The same scope as reading it from the files routes, since anything handed the file can repeat
    it.
    """
    return api_key is None or KeyScope.FILES_READ in api_key.scopes


def declared_key_scope(route: BaseRoute | None) -> KeyScope | None | UndeclaredKeyScope:
    extra = getattr(route, "openapi_extra", None) or {}
    if KEY_SCOPE_EXTENSION not in extra:
        return UNDECLARED
    required = extra[KEY_SCOPE_EXTENSION]
    return KeyScope(required[0]) if required else None
