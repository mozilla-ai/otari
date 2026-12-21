"""HAND-MAINTAINED: nothing generates this list; an entry the registry starts listing under the same
name or URL is dropped, so remove it here.
"""

from typing import NamedTuple


class ExtraServer(NamedTuple):
    name: str
    title: str
    description: str
    url: str
    website_url: str
    icon_url: str | None = None


EXTRA_SERVERS: tuple[ExtraServer, ...] = (
    # The registry listed only an unrelated local package under Granola's name; its docs give this
    # URL, which answers with an OAuth challenge.
    ExtraServer(
        name="ai.granola/mcp",
        title="Granola",
        description="Search and read your Granola meeting notes.",
        url="https://mcp.granola.ai/mcp",
        website_url="https://www.granola.ai",
        icon_url="https://www.granola.ai/favicon/apple-touch-icon.png",
    ),
)
