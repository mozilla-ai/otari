"""`CLAUDE_CONFIG_DIR` moves Claude Code's whole directory and is read on each call, since a Click
default is built at import.
"""

import os
from pathlib import Path

CLAUDE_CONFIG_DIR_ENV = "CLAUDE_CONFIG_DIR"


def claude_config_dir() -> Path:
    configured = os.environ.get(CLAUDE_CONFIG_DIR_ENV)
    return Path(configured) if configured else Path.home() / ".claude"


def claude_user_settings_path() -> Path:
    return claude_config_dir() / "settings.json"


def claude_transcripts_dir() -> Path:
    return claude_config_dir() / "projects"
