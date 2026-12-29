"""Per-call routing preferences for Otari."""

from typing import Literal


def routing_headers(
    *, router: Literal["off"] | None = None, region: Literal["us", "eu"] | None = None
) -> dict[str, str]:
    """Build extra_headers for one call. Region is a preference with cross-region fallback."""
    headers: dict[str, str] = {}
    if router is not None:
        if router != "off":
            raise ValueError("router must be 'off'")
        headers["Otari-Router"] = router
    if region is not None:
        if region not in ("us", "eu"):
            raise ValueError("region must be 'us' or 'eu'")
        headers["Otari-Region"] = region
    return headers
