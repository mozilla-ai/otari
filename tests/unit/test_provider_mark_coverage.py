"""``_ORG_VENDORS`` and ``_KEY_VENDORS`` in ``services/model_identity.py`` are drawn by the
dashboard from a table keyed on ``vendor_slug`` (``web/src/shared/helpers/brandMarks.ts``).
Neither side imports the other, so a vendor added here shows as a lettermark tile with nothing
failing, and the assertion has to live here.
Vendors named by a models.dev canonical id, and providers, are not gated: they arrive with data
or an any-llm bump, often with no published mark.
"""

from __future__ import annotations

import re
from pathlib import Path

from gateway.services.model_identity import _KEY_VENDORS, _ORG_VENDORS, vendor_slug

MARKS = Path(__file__).resolve().parents[2] / "web" / "src" / "shared" / "helpers" / "brandMarks.ts"

TILED = {
    # Only a wordmark or a product's mark exists, and the row names the company.
    # Amazon has the aws wordmark and the Nova and Bedrock product marks;
    # Meituan's is its name in Chinese; inclusionAI's is the Ling family's.
    "amazon",
    "inclusionai",
    "meituan",
    "poolside",
    "arceeai",
    "sakanaai",
    "upstage",
    "aisingapore",
    "mixedbread",
    "sarvamai",
    "sdaia",
    "swissai",
    "thinkingmachines",
    "trendyol",
    "writer",
}


def _table_keys(table: str) -> set[str]:
    source = MARKS.read_text(encoding="utf-8")
    start = source.index(f"const {table}")
    body = source[start : source.index("\n}\n", start)]
    return set(re.findall(r'^\s+"?([A-Za-z0-9_-]+)"?:', body, re.M))


def _maker_keys() -> set[str]:
    return _table_keys("MAKER_MARKS")


def _vendor_slugs() -> set[str]:
    vendors = set(_ORG_VENDORS.values()) | {vendor for _, vendor in _KEY_VENDORS}
    return {vendor_slug(vendor) for vendor in vendors}


def test_every_maker_is_marked_or_deliberately_tiled() -> None:
    missing = _vendor_slugs() - _maker_keys() - TILED
    assert not missing, (
        f"{sorted(missing)} can be a model's vendor but has no mark in {MARKS.name} "
        "and is not in TILED. Add the mark, or add it to TILED with the reason."
    )


def test_no_exemption_outlives_its_reason() -> None:
    stale = TILED - _vendor_slugs()
    marked = TILED & _maker_keys()
    assert not stale, f"{sorted(stale)} is exempted here but is no longer a vendor"
    assert not marked, f"{sorted(marked)} has a mark in {MARKS.name} and is also in TILED"
