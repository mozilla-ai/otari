"""No error carries a response body, URL or key: a host logs and returns these, and the URL a fetch
is asked for is the user's content.
"""

import re
from typing import Any

_TAG = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def safe_tag(value: Any) -> str | None:
    return value if isinstance(value, str) and _TAG.fullmatch(value) else None


class AnyFetchError(Exception): ...


class ProviderError(AnyFetchError):
    def __init__(self, provider: str, status: int | None, tag: str) -> None:
        self.provider = provider
        self.status = status
        self.tag = tag
        detail = tag if status is None else f"{tag}, HTTP {status}"
        super().__init__(f"{provider} fetch failed ({detail})")


class MissingCredentialError(AnyFetchError):
    def __init__(self, provider: str, setting: str, env_var: str | None) -> None:
        self.provider = provider
        self.setting = setting
        self.env_var = env_var
        where = f"pass {setting}= or set {env_var}" if env_var else f"pass {setting}="
        super().__init__(f"{provider} needs {setting}: {where}")


class UnsupportedParameterError(AnyFetchError):
    def __init__(self, provider: str, parameter: str) -> None:
        self.provider = provider
        self.parameter = parameter
        super().__init__(f"{provider} does not take the option {parameter!r}")


class UnsupportedProviderError(AnyFetchError):
    def __init__(self, provider: str, supported: list[str]) -> None:
        self.provider = provider
        self.supported = supported
        super().__init__(f"unknown fetch provider {provider!r}; supported: {', '.join(supported)}")


class BuiltinNotRegisteredError(AnyFetchError):
    def __init__(self) -> None:
        super().__init__(
            "the builtin fetch provider has no implementation: the host registers one with "
            "AnyFetch.register_builtin(factory) before creating it"
        )
