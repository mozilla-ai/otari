"""An undated name stands for a dated build only where exactly one offered id is that name plus a
date, and never where it is itself offered.
"""

import re
from collections.abc import Iterable
from datetime import date

_DATED = re.compile(r"^(?P<name>.+)-(?P<stamp>\d{8}|\d{4}-\d{2}-\d{2})$")


def undated_name(model_id: str) -> str | None:
    match = _DATED.match(model_id)
    if match is None:
        return None
    stamp = match["stamp"].replace("-", "")
    try:
        date(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:]))
    except ValueError:
        return None
    return match["name"]


def dated_builds(model_id: str, offered: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted({candidate for candidate in offered if undated_name(candidate) == model_id}))


def undated_spellings(selectors: Iterable[str]) -> dict[str, str]:
    offered = set(selectors)
    builds: dict[str, list[str]] = {}
    for selector in offered:
        instance, separator, model_id = selector.partition(":")
        name = undated_name(model_id) if separator else None
        if name is not None:
            builds.setdefault(f"{instance}:{name}", []).append(selector)
    return {
        spelling: candidates[0]
        for spelling, candidates in builds.items()
        if len(candidates) == 1 and spelling not in offered
    }
