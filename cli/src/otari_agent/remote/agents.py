"""The coding agents a runner can offer: the command each needs, how to install it, and whether
`otari setup` connected it to Otari. A client such as the macOS app reads this instead of knowing
each agent itself.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from typing import Any

from otari_agent._common import SetupError


@dataclass(frozen=True)
class AgentKind:
    name: str
    label: str
    command: str
    install: tuple[str, ...]
    """The upstream install command, run without a shell."""
    homepage: str
    needs_otari: bool
    """True when the runner refuses the agent until `otari setup` connected it."""


CATALOG: dict[str, AgentKind] = {
    "pi": AgentKind(
        name="pi",
        label="Pi",
        command="pi",
        install=("npm", "install", "-g", "@earendil-works/pi-coding-agent"),
        homepage="https://pi.dev",
        needs_otari=False,
    ),
    "codex": AgentKind(
        name="codex",
        label="Codex",
        command="codex",
        install=("npm", "install", "-g", "@openai/codex"),
        homepage="https://developers.openai.com/codex",
        needs_otari=True,
    ),
}


def agent_status(kind: AgentKind) -> dict[str, Any]:
    from otari_agent.setup import remote_agent_problem

    command = shutil.which(kind.command)
    try:
        problem = remote_agent_problem(kind.name) if command else None
    except SetupError as exc:
        problem = exc.format_message()
    return {
        "name": kind.name,
        "label": kind.label,
        "installed": command is not None,
        "command": command,
        "on_otari": command is not None and problem is None,
        "offered": command is not None and (problem is None or not kind.needs_otari),
        "problem": problem if command else f"{kind.command} is not installed",
        "install": list(kind.install),
        "can_install": shutil.which(kind.install[0]) is not None,
        "setup": ["otari", "setup", "--tool", kind.name],
        "homepage": kind.homepage,
    }
