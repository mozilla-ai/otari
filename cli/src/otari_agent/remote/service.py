"""The runner as a macOS LaunchAgent: it runs in the background, starts again at login and after a
crash, and stops when asked. The agent's plist names no key: the runner reads it from the Keychain,
where `otari runner configure --key-stdin` stored it.
"""

from __future__ import annotations

import os
import plistlib
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from otari_agent._common import home_dir

LABEL = "ai.otari.runner"
# Read by the runner and the agents it starts, so a runner set up under another home keeps it.
PASSED_ENV = ("OTARI_SETUP_HOME", "OTARI_SETUP_NO_KEYCHAIN", "PI_CODING_AGENT_DIR", "CODEX_HOME")
RESTART_AFTER_S = 30
UNLOAD_WAIT_S = 10.0


class ServiceError(Exception):
    pass


def supported() -> bool:
    return sys.platform == "darwin"


def plist_path() -> Path:
    return home_dir() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def log_path() -> Path:
    return home_dir() / "Library" / "Logs" / "Otari" / "runner.log"


def _domain() -> str:
    return f"gui/{os.getuid()}"


def _launchctl(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["/bin/launchctl", *arguments], text=True, capture_output=True, check=False)  # noqa: S603


def definition(otari: str, path: str) -> dict[str, Any]:
    environment = {"PATH": path} | {name: os.environ[name] for name in PASSED_ENV if os.environ.get(name)}
    return {
        "Label": LABEL,
        "ProgramArguments": [otari, "runner", "start"],
        "EnvironmentVariables": environment,
        "RunAtLoad": True,
        # A runner that stops on its own, as on a refused key, waits for `service start` instead of looping.
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": RESTART_AFTER_S,
        "StandardOutPath": str(log_path()),
        "StandardErrorPath": str(log_path()),
        "ProcessType": "Background",
    }


def start(otari: str, path: str) -> None:
    if not supported():
        raise ServiceError("The runner runs as a service on macOS only. Run `otari runner start` instead.")
    log_path().parent.mkdir(parents=True, exist_ok=True)
    plist = plist_path()
    plist.parent.mkdir(parents=True, exist_ok=True)
    plist.write_bytes(plistlib.dumps(definition(otari, path)))
    _unload()
    done = _launchctl("bootstrap", _domain(), str(plist))
    if done.returncode:
        raise ServiceError(f"launchctl could not start the runner: {done.stderr.strip() or done.returncode}")


def stop() -> bool:
    """Stops the runner and removes its LaunchAgent, so it does not start again at login."""
    if not supported():
        raise ServiceError("The runner runs as a service on macOS only.")
    stopped = _unload()
    existed = plist_path().exists()
    plist_path().unlink(missing_ok=True)
    return stopped or existed


def _unload() -> bool:
    """launchctl answers bootout before the job is gone, and loading it again meanwhile fails."""
    if _launchctl("bootout", f"{_domain()}/{LABEL}").returncode:
        return False
    deadline = time.monotonic() + UNLOAD_WAIT_S
    while _launchctl("print", f"{_domain()}/{LABEL}").returncode == 0 and time.monotonic() < deadline:
        time.sleep(0.1)
    return True


def status() -> dict[str, Any]:
    report: dict[str, Any] = {
        "supported": supported(),
        "installed": plist_path().exists(),
        "running": False,
        "pid": None,
        "last_exit_code": None,
        "log_path": str(log_path()),
    }
    if not supported() or not report["installed"]:
        return report
    done = _launchctl("print", f"{_domain()}/{LABEL}")
    if done.returncode:
        return report
    pid = re.search(r"^\s*pid = (\d+)$", done.stdout, re.MULTILINE)
    state = re.search(r"^\s*state = (\w+)$", done.stdout, re.MULTILINE)
    last_exit = re.search(r"^\s*last exit code = (-?\d+)", done.stdout, re.MULTILINE)
    report["running"] = state is not None and state.group(1) == "running"
    report["pid"] = int(pid.group(1)) if pid else None
    report["last_exit_code"] = int(last_exit.group(1)) if last_exit else None
    return report
