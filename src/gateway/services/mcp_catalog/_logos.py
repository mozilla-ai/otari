import asyncio
import hashlib
import io
import ipaddress
import re
import xml.etree.ElementTree as ElementTree
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from typing import ClassVar, Literal, Self, cast
from urllib.parse import urlsplit

MAX_LOGO_BYTES = 256 * 1024
# The dashboard sends a 256 px PNG, so this is generous.
MAX_UPLOAD_BYTES = 512 * 1024
# Refused before decoding; a logo is shown small.
_MAX_PIXELS = 1024 * 1024

PublisherKind = Literal["vendor", "community"]
LogoTone = Literal["dark", "light", "tile"]
LogoTile = Literal["auto", "always", "never"]

_RASTER_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"\x00\x00\x01\x00", "image/x-icon"),
)

# A logo darker than this disappears on a dark background, and one lighter than ``LIGHT_LOGO_ABOVE``
# on a light one.
DARK_LOGO_BELOW = 0.35
LIGHT_LOGO_ABOVE = 0.85
_SAMPLE_SIZE = 64
# A raster whose edge is this opaque this much of the way round carries its own background.
_OPAQUE = 250
_FILLED_EDGE = 0.75
_FILL = re.compile(r"fill\s*:\s*(#[0-9a-f]{3,6}|none|white|black)\b", re.IGNORECASE)
_SHAPES = frozenset({"path", "rect", "circle", "ellipse", "polygon", "polyline", "line", "text"})


@dataclass(frozen=True)
class Logo:
    content: bytes
    content_type: str
    etag: str
    luminance: float | None

    MAX_UPLOAD_BYTES: ClassVar[int] = MAX_UPLOAD_BYTES

    @classmethod
    def of(cls, content: bytes, content_type: str) -> Self:
        return cls(content, content_type, etag_of(content), logo_luminance(content, content_type))

    @classmethod
    async def measured(cls, content: bytes, content_type: str) -> Self:
        """Run on a worker thread: measuring decodes a raster, which would hold the event loop."""
        return await asyncio.to_thread(cls.of, content, content_type)

    @staticmethod
    async def decodes(content: bytes) -> bool:
        return await asyncio.to_thread(_raster_decodes, content)

    @staticmethod
    def sniff(content: bytes) -> str | None:
        return sniff_image(content)

    @staticmethod
    def tone(luminance: float | None, tile: str = "auto") -> LogoTone | None:
        return logo_tone(luminance, tile)


def etag_of(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()[:16]


def _parse_svg(content: bytes) -> ElementTree.Element | None:
    """A document type is refused outright, so no entity is ever expanded."""
    head = content[:4096].lower()
    if b"<!doctype" in head or b"<!entity" in content.lower():
        return None
    try:
        root = ElementTree.fromstring(content)
    # An encoding the parser does not know, or a multi-byte one it does not take, is a LookupError or a ValueError.
    except (ElementTree.ParseError, LookupError, ValueError):
        return None
    return root if root.tag.rsplit("}", 1)[-1] == "svg" else None


def _raster_size_ok(content: bytes) -> bool:
    from PIL import Image, UnidentifiedImageError  # noqa: PLC0415 - only logo handling needs it

    try:
        with Image.open(io.BytesIO(content)) as image:
            width, height = image.size
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return False
    return 0 < width * height <= _MAX_PIXELS


def _raster_decodes(content: bytes) -> bool:
    from PIL import Image, UnidentifiedImageError  # noqa: PLC0415 - only logo handling needs it

    if not _raster_size_ok(content):
        return False
    try:
        with Image.open(io.BytesIO(content)) as image:
            image.load()
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return False
    return True


def sniff_image(content: bytes) -> str | None:
    """Never trusts a Content-Type header; an SVG counts only when it parses with no document type."""
    for signature, content_type in _RASTER_SIGNATURES:
        if content.startswith(signature):
            return content_type if _raster_size_ok(content) else None
    if content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return "image/webp" if _raster_size_ok(content) else None
    head = content[:512].lstrip().lower()
    if head.startswith((b"<?xml", b"<svg", b"<!--")) and _parse_svg(content) is not None:
        return "image/svg+xml"
    return None


def _channel_luminance(red: float, green: float, blue: float) -> float:
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _hex_luminance(color: str) -> float | None:
    value = color.lstrip("#").lower()
    if value == "white":
        return 1.0
    if value == "black":
        return 0.0
    if len(value) == 3:
        value = "".join(ch * 2 for ch in value)
    if len(value) != 6 or not re.fullmatch(r"[0-9a-f]{6}", value):
        return None
    red, green, blue = (int(value[i : i + 2], 16) / 255 for i in (0, 2, 4))
    return _channel_luminance(red, green, blue)


def _raster_luminance(content: bytes) -> float | None:
    from PIL import Image  # noqa: PLC0415 - only logo handling needs it

    with Image.open(io.BytesIO(content)) as image:
        image.thumbnail((_SAMPLE_SIZE, _SAMPLE_SIZE))
        rgba = image.convert("RGBA")
        width, height = rgba.size
        pixels = cast(list[tuple[int, int, int, int]], list(rgba.get_flattened_data()))
    # A logo drawn on its own filled square never fades into a background, whatever its colors.
    edge = [
        pixels[y * width + x]
        for y in range(height)
        for x in range(width)
        if x in (0, width - 1) or y in (0, height - 1)
    ]
    if edge and sum(alpha >= _OPAQUE for *_, alpha in edge) / len(edge) >= _FILLED_EDGE:
        return None
    weight = sum(alpha for *_, alpha in pixels)
    if weight == 0:
        return None
    # Transparent pixels show the background, not the logo, so each pixel counts by its opacity.
    return float(sum(_channel_luminance(r / 255, g / 255, b / 255) * alpha for r, g, b, alpha in pixels) / weight)


def _declared_fill(element: ElementTree.Element) -> str | None:
    style = element.attrib.get("style", "")
    for source in (style, f"fill:{element.attrib.get('fill', '')}"):
        match = _FILL.search(source)
        if match:
            return match.group(1)
    return None


def _svg_luminance(content: bytes) -> float | None:
    """A shape with no fill anywhere above it paints black; gradients and unreadable colors are
    skipped.
    """
    root = _parse_svg(content)
    if root is None:
        return None
    values: list[float] = []

    def visit(element: ElementTree.Element, inherited: str) -> None:
        fill = _declared_fill(element) or inherited
        if element.tag.rsplit("}", 1)[-1] in _SHAPES and fill.lower() != "none":
            luminance = _hex_luminance(fill)
            if luminance is not None:
                values.append(luminance)
        for child in element:
            visit(child, fill)

    visit(root, "black")
    return sum(values) / len(values) if values else None


def logo_luminance(content: bytes, content_type: str) -> float | None:
    try:
        if content_type == "image/svg+xml":
            return _svg_luminance(content)
        return _raster_luminance(content)
    except Exception:  # noqa: BLE001 - measuring is best effort, and a logo that cannot be measured gets no tile
        return None


def make_logo(content: bytes, content_type: str) -> Logo:
    return Logo.of(content, content_type)


def logo_tone(luminance: float | None, tile: str = "auto") -> LogoTone | None:
    if tile == "never":
        return None
    if tile == "always":
        return "tile"
    if luminance is None:
        return None
    if luminance < DARK_LOGO_BELOW:
        return "dark"
    if luminance > LIGHT_LOGO_ABOVE:
        return "light"
    return None


# Under a two-letter country suffix these are the registry's (co.uk, com.au): the label left of them is the owner.
_REGISTRY_LABELS = frozenset({"ac", "co", "com", "edu", "go", "gob", "gov", "gouv", "ne", "net", "or", "org"})
# Hosting suffixes under which anyone can take a name in minutes, so a name there proves nothing about its owner.
_HOSTING_SUFFIXES = frozenset(
    {
        "vercel.app",
        "workers.dev",
        "pages.dev",
        "netlify.app",
        "onrender.com",
        "herokuapp.com",
        "fly.dev",
        "railway.app",
        "up.railway.app",
        "github.io",
        "gitlab.io",
        "run.app",
        "deno.dev",
        "azurewebsites.net",
        "smithery.ai",
    }
)

# HAND-MAINTAINED: each entry needs evidence from the maker itself.
OFFICIAL_ENDPOINTS: frozenset[tuple[str, str]] = frozenset(
    {
        # GitHub serves it from a domain not named GitHub; its README gives this URL and the
        # registry lists it under GitHub's own organization.
        ("io.github.github/github-mcp-server", "api.githubcopilot.com"),
        # On atlassian.com under Atlassian's own namespace; only its title says more than the
        # domain's name.
        ("com.atlassian/atlassian-mcp-server", "mcp.atlassian.com"),
        # Popular entries published under a GitHub account or a domain other than their namespace's;
        # each endpoint is the one the maker's own page gives.
        ("io.github.getsentry/sentry-mcp", "mcp.sentry.dev"),
        ("io.github.upstash/context7", "mcp.context7.com"),
        ("io.github.grafana/mcp-grafana", "mcp.grafana.com"),
        ("io.github.PostHog/mcp", "mcp.posthog.com"),
        ("com.neon/mcp", "mcp.neon.tech"),
    }
)
# Words a title may add to the maker's name and still be the maker's name.
_GENERIC_TITLE_WORDS = frozenset({"mcp", "server", "remote", "official", "the"})


def _host(url_or_host: str | None) -> str:
    if not url_or_host:
        return ""
    host = urlsplit(url_or_host).hostname if "//" in url_or_host else url_or_host
    return (host or "").rstrip(".").lower()


def _is_address(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def _is_shared_suffix(labels: Sequence[str]) -> bool:
    if ".".join(labels) in _HOSTING_SUFFIXES:
        return True
    return len(labels) == 2 and len(labels[1]) == 2 and labels[0] in _REGISTRY_LABELS


def registrable_domain(url_or_host: str | None) -> str | None:
    host = _host(url_or_host)
    if _is_address(host):
        return None
    labels = [label for label in host.split(".") if label]
    for size in (3, 2):
        if len(labels) > size and _is_shared_suffix(labels[-size:]):
            return ".".join(labels[-size - 1 :])
    return ".".join(labels[-2:]) if len(labels) >= 2 else None


def _github_owner(name: str) -> str | None:
    labels = name.partition("/")[0].split(".")
    if len(labels) >= 3 and labels[:2] == ["io", "github"]:
        return labels[2]
    return None


def publisher_from_name(name: str) -> str:
    owner = _github_owner(name)
    if owner is not None:
        return f"github.com/{owner}"
    domain = list(reversed(name.partition("/")[0].split(".")))
    while len(domain) > 2 and domain[0] == "mcp":
        domain = domain[1:]
    return ".".join(domain)


def _letters(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def _is_named(title: str, domain: str) -> bool:
    label, *suffix = domain.split(".")
    words = [word for word in re.split(r"[^a-z0-9]+", title.lower()) if word and word not in _GENERIC_TITLE_WORDS]
    while len(words) > 1 and words[-1] in suffix:
        words.pop()
    return "".join(words) == _letters(label)


def publisher_kind(name: str, title: str, url: str) -> PublisherKind:
    """Only the registry namespace is verified, so it is the only field trusted; ``io.github``
    proves a GitHub account and no domain.
    """
    if (name, _host(url)) in OFFICIAL_ENDPOINTS:
        return "vendor"
    if _github_owner(name) is not None:
        return "community"
    domain = registrable_domain(url)
    if not domain or domain != registrable_domain(publisher_from_name(name)):
        return "community"
    label, _, suffix = domain.partition(".")
    if len(label) < 3 or suffix in _HOSTING_SUFFIXES:
        return "community"
    return "vendor" if _is_named(title, domain) else "community"


def _site_icons(host: str) -> list[str]:
    return [f"{_site_page(host)}apple-touch-icon.png", f"{_site_page(host)}favicon.ico"]


def _site_page(host: str) -> str:
    return f"https://[{host}]/" if ":" in host else f"https://{host}/"


def catalog_logo_sources(name: str, website_url: str | None, icon_url: str | None) -> list[str]:
    """A GitHub organization's avatar comes last: it is the publisher's, not always the server's
    (Context7 is published by upstash).
    """
    sources: list[str] = [icon_url] if icon_url else []
    publisher = publisher_from_name(name)
    github_owner = _github_owner(name)
    on_github = github_owner is not None
    if not on_github and "." in publisher:
        sources += _site_icons(publisher)
    website_host = _host(website_url)
    if website_host and website_host not in (publisher, "github.com", "www.github.com"):
        sources += _site_icons(website_host)
        domain = registrable_domain(website_host)
        if domain and domain != website_host and domain != publisher:
            sources += _site_icons(domain)
    if not on_github and "." in publisher:
        sources.append(_site_page(publisher))
    if github_owner is not None and re.fullmatch(r"[A-Za-z0-9-]{1,39}", github_owner):
        sources.append(f"https://github.com/{github_owner}.png?size=128")
    return list(dict.fromkeys(sources))


def _url_host(url: str) -> str:
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return ""
    if parts.scheme not in ("http", "https"):
        return ""
    return (parts.hostname or "").rstrip(".").lower()


def host_logo_sources(url: str) -> list[str]:
    host = _url_host(url)
    if not host:
        return []
    sources: list[str] = []
    domain = registrable_domain(host)
    if domain and domain != host:
        sources += _site_icons(domain)
    sources += _site_icons(host)
    sources.append(_site_page(domain or host))
    return list(dict.fromkeys(sources))


def host_key(url: str) -> str | None:
    host = _url_host(url)
    return f"host:{host}" if host else None


def catalog_key(name: str) -> str:
    return f"catalog:{name}"


# From Simple Icons (CC0-1.0); the marks stay their owners' trademarks.
_BUNDLED_FILES: dict[str, str] = {
    "com.stripe/mcp": "stripe.svg",
    "com.paypal.mcp/mcp": "paypal.svg",
    "com.zapier/mcp": "zapier.svg",
    "com.cloudflare.mcp/mcp": "cloudflare.svg",
    "com.supabase/mcp": "supabase.svg",
    "io.github.getsentry/sentry-mcp": "sentry.svg",
    "io.github.grafana/mcp-grafana": "grafana.svg",
}
_bundled_cache: dict[str, Logo] = {}


def bundled_logo(name: str) -> Logo | None:
    file_name = _BUNDLED_FILES.get(name)
    if file_name is None:
        return None
    cached = _bundled_cache.get(name)
    if cached is None:
        content = resources.files("gateway").joinpath("data", "mcp_logos", file_name).read_bytes()
        cached = make_logo(content, "image/svg+xml")
        _bundled_cache[name] = cached
    return cached
