import hashlib
import json
from collections.abc import Mapping


def declaration_digest(entry: Mapping[str, object]) -> str:
    canonical = json.dumps(entry, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()
