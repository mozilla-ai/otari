"""Secondary text uses the terminal's own dim so it follows its theme; Click strips codes off a non-
terminal and `NO_COLOR` disables them.
"""

from __future__ import annotations

import os

import click

ACCENT = (0x00, 0x98, 0xA4)
SUCCESS = (0x2C, 0x9A, 0x50)
WARNING = (0xAD, 0x7F, 0x24)
DANGER = (0xF6, 0x45, 0x3F)

OK = "✓"
FAIL = "✗"
SKIP = "·"


def _on() -> bool:
    return not os.environ.get("NO_COLOR")


def _paint(text: str, **style: object) -> str:
    return click.style(text, **style) if _on() else text  # type: ignore[arg-type]


def title(text: str) -> str:
    return _paint(text, fg=ACCENT, bold=True)


def heading(text: str) -> str:
    return _paint(text, bold=True)


def accent(text: str) -> str:
    return _paint(text, fg=ACCENT)


def command(text: str) -> str:
    return _paint(text, fg=ACCENT, bold=True)


def link(text: str) -> str:
    return _paint(text, fg=ACCENT, underline=True)


def dim(text: str) -> str:
    return _paint(text, dim=True)


def good(text: str) -> str:
    return _paint(text, fg=SUCCESS)


def warn(text: str) -> str:
    return _paint(text, fg=WARNING)


def bad(text: str) -> str:
    return _paint(text, fg=DANGER)


def done(text: str) -> str:
    return f"{good(OK)} {text}"


def failed(text: str) -> str:
    return f"{bad(FAIL)} {text}"


def skipped(text: str) -> str:
    return f"{dim(SKIP)} {text}"
