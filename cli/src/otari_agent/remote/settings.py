"""What `otari runner configure` saved: the gateway a runner connects to and what it offers. The
runner's key is kept apart, in the macOS Keychain where there is one, and never in this file.
"""

from __future__ import annotations

import json
import urllib.parse
from dataclasses import asdict, dataclass, field
from pathlib import Path

from otari_agent._common import KeyStore, read_state, state_dir, tilde, write_private

KEYCHAIN_SERVICE = "Otari Remote runner"


class SettingsError(Exception):
    pass


@dataclass(frozen=True)
class RunnerSettings:
    url: str | None = None
    label: str | None = None
    agents: tuple[str, ...] = field(default_factory=tuple)
    allow_http: bool = False


def settings_path() -> Path:
    return state_dir() / "runner.json"


def load_settings() -> RunnerSettings:
    path = settings_path()
    if not path.exists():
        return RunnerSettings()
    stored = read_state(path)
    if stored is None:
        raise SettingsError(f"{path} is not a JSON object. Run `otari runner configure` again.")
    agents = stored.get("agents") or []
    if not isinstance(agents, list) or not all(isinstance(agent, str) for agent in agents):
        raise SettingsError(f"{path}: 'agents' is a list of agent names")
    url, label = stored.get("url"), stored.get("label")
    if not isinstance(url, str | None) or not isinstance(label, str | None):
        raise SettingsError(f"{path}: 'url' and 'label' are strings")
    return RunnerSettings(url=url, label=label, agents=tuple(agents), allow_http=stored.get("allow_http") is True)


def save_settings(settings: RunnerSettings) -> None:
    write_private(settings_path(), json.dumps(asdict(settings), indent=2) + "\n")


@dataclass(frozen=True)
class RunnerKeyStore(KeyStore):
    """The runner's ``remote:run`` key for one gateway, beside the key `otari setup` stores."""

    @property
    def _service(self) -> str:
        return KEYCHAIN_SERVICE

    @property
    def _file(self) -> Path:
        host = urllib.parse.urlparse(self.url).netloc.replace(":", "_") or "otari"
        return state_dir() / "keys" / f"runner-{host}.key"

    @property
    def where(self) -> str:
        return f"your macOS Keychain ({KEYCHAIN_SERVICE})" if self.uses_keychain else tilde(self._file)
