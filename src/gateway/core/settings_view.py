"""A field with no view annotation is an error, so a new setting must say where it belongs."""

from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

from pydantic import BaseModel
from pydantic.fields import FieldInfo


class SettingsGroup(StrEnum):
    SERVER = "Server & database"
    METERING = "Metering & budgets"
    MODELS = "Models & discovery"
    RATE_LIMITING = "Rate limiting & CORS"
    FILES = "Files"
    VISION = "Vision & file understanding"
    TOOLS = "Tools & network access"
    MAIL = "Email delivery"
    GENERAL = "General"


@dataclass(frozen=True)
class Shown:
    group: SettingsGroup


@dataclass(frozen=True)
class Omitted: ...


@dataclass(frozen=True)
class Secret: ...


SettingsView = Shown | Omitted | Secret

OMITTED = Omitted()
SECRET = Secret()


class SettingsViewLayout(NamedTuple):
    shown: tuple[tuple[str, tuple[str, ...]], ...]
    """Group label and the field names under it, in display order; empty groups are absent."""
    hidden: tuple[str, ...]
    """Every field kept out of the view, omitted and secret alike."""


def view_of(name: str, field: FieldInfo) -> SettingsView:
    views = [item for item in field.metadata if isinstance(item, Shown | Omitted | Secret)]
    if len(views) != 1:
        raise TypeError(
            f"setting {name!r} must carry exactly one settings view annotation "
            f"(Shown, OMITTED or SECRET), found {len(views)}"
        )
    return views[0]


def derive_view(model: type[BaseModel]) -> SettingsViewLayout:
    grouped: dict[SettingsGroup, list[str]] = {group: [] for group in SettingsGroup}
    hidden: list[str] = []
    for name, field in model.model_fields.items():
        match view_of(name, field):
            case Shown(group=group):
                grouped[group].append(name)
            case Omitted() | Secret():
                hidden.append(name)
    return SettingsViewLayout(
        shown=tuple((group.value, tuple(names)) for group, names in grouped.items() if names),
        hidden=tuple(hidden),
    )
