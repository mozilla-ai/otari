from dataclasses import dataclass


@dataclass(frozen=True)
class Surface:
    """Publishing a surface does not authorize a caller to use it."""

    name: str
