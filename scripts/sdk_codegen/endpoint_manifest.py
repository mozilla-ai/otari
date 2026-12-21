"""``sdk-endpoints.txt`` is the canonical copy: the codegen workflow pushes it into each SDK repo,
so the copies there are generated.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gateway.core.config import API_ROOT

MANIFEST_PATH = Path(__file__).resolve().parent / "sdk-endpoints.txt"

# Verbs that denote an API operation; OpenAPI path items also carry keys like
# "parameters" and "summary", which are not endpoints.
HTTP_METHODS = frozenset({"get", "post", "put", "patch", "delete"})

_META_PREFIX = f"{API_ROOT}/health"


def parse_manifest(text: str) -> tuple[set[str], set[str]]:
    covered: set[str] = set()
    excluded: set[str] = set()
    section: set[str] | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line == "[covered]":
            section = covered
            continue
        if line == "[excluded]":
            section = excluded
            continue
        entry = line.split("#", 1)[0].strip()
        if not entry or section is None:
            continue
        method, path = entry.split(None, 1)
        section.add(f"{method.upper()} {path.strip()}")
    return covered, excluded


def spec_endpoints(spec: dict[str, Any]) -> set[str]:
    endpoints: set[str] = set()
    for path, operations in spec.get("paths", {}).items():
        if path == _META_PREFIX or path.startswith(f"{_META_PREFIX}/"):
            continue
        for method in operations:
            if method.lower() in HTTP_METHODS:
                endpoints.add(f"{method.upper()} {path}")
    return endpoints


def load_manifest(path: Path | None = None) -> tuple[set[str], set[str]]:
    return parse_manifest((path or MANIFEST_PATH).read_text(encoding="utf-8"))


def load_spec(path: Path) -> dict[str, Any]:
    spec: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return spec


def unaccounted(endpoints: set[str], covered: set[str], excluded: set[str]) -> list[str]:
    return sorted(endpoints - (covered | excluded))


def stale(endpoints: set[str], covered: set[str], excluded: set[str]) -> list[str]:
    return sorted((covered | excluded) - endpoints)
