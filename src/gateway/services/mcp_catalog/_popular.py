"""HAND-MAINTAINED: an entry shows only while the catalog holds a server at its URL, so one whose
vendor moves it drops off the shelf.
"""

from typing import NamedTuple


class PopularServer(NamedTuple):
    name: str
    url: str


POPULAR_SERVERS: tuple[PopularServer, ...] = (
    PopularServer("io.github.github/github-mcp-server", "https://api.githubcopilot.com/mcp/"),
    PopularServer("com.notion/mcp", "https://mcp.notion.com/mcp"),
    PopularServer("app.linear/linear", "https://mcp.linear.app/mcp"),
    PopularServer("io.github.getsentry/sentry-mcp", "https://mcp.sentry.dev/mcp"),
    PopularServer("com.atlassian/atlassian-mcp-server", "https://mcp.atlassian.com/v2/mcp"),
    PopularServer("com.figma.mcp/mcp", "https://mcp.figma.com/mcp"),
    PopularServer("com.stripe/mcp", "https://mcp.stripe.com"),
    PopularServer("com.vercel/vercel-mcp", "https://mcp.vercel.com"),
    PopularServer("com.supabase/mcp", "https://mcp.supabase.com/mcp"),
    PopularServer("com.neon/mcp", "https://mcp.neon.tech/mcp"),
    PopularServer("com.gitlab/mcp", "https://gitlab.com/api/v4/mcp"),
    PopularServer("io.github.upstash/context7", "https://mcp.context7.com/mcp"),
    PopularServer("co.huggingface/hf-mcp-server", "https://huggingface.co/mcp?login"),
    PopularServer("com.cloudflare.mcp/mcp", "https://docs.mcp.cloudflare.com/mcp"),
    PopularServer("io.github.grafana/mcp-grafana", "https://mcp.grafana.com/mcp"),
    PopularServer("io.github.PostHog/mcp", "https://mcp.posthog.com/mcp"),
    PopularServer("com.canva.mcp/mcp", "https://mcp.canva.com/mcp"),
    PopularServer("com.monday/monday.com", "https://mcp.monday.com/mcp"),
    PopularServer("com.paypal.mcp/mcp", "https://mcp.paypal.com/mcp"),
    PopularServer("com.zapier/mcp", "https://mcp.zapier.com/api/v1/connect"),
    PopularServer("ai.granola/mcp", "https://mcp.granola.ai/mcp"),
)
