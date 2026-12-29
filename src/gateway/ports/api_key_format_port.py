"""A key's shape never grants access (hash lookup decides); an unrecognized key is ``Local``, never
``Malformed``, since older keys exist.
"""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Local: ...


@dataclass(frozen=True)
class Misdirected:
    """Answered as ``421 Misdirected Request`` naming the host, before any lookup."""

    host: str


@dataclass(frozen=True)
class Malformed:
    """Answered as ``401`` before any lookup, since no API key row can match it."""


KeyRoute = Local | Misdirected | Malformed


class ApiKeyFormatPort(Protocol):
    def mint(self) -> str: ...

    def fingerprint(self, api_key: str) -> str:
        """Never gates auth and cannot be recovered from the stored hash."""
        ...

    def route(self, presented: str) -> KeyRoute: ...


__all__ = ["ApiKeyFormatPort", "KeyRoute", "Local", "Malformed", "Misdirected"]
