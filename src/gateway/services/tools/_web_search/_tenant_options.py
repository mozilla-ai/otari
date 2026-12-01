"""Native options a tenant may set on a deployment-paid tool with no reported cost.

The lists preserve options whose provider pricing does not change with their values. A new provider
or option is refused until it is reviewed and added. Shared parameters are governed separately.
Organization-owned credentials do not use these lists: their owners pay for their own calls.
"""

from gateway.core.settings.tools import ToolKind

_SEARCH_OPTIONS: dict[str, frozenset[str]] = {
    "brave": frozenset(
        {
            "country",
            "search_lang",
            "offset",
            "safesearch",
            "freshness",
            "spellcheck",
            "text_decorations",
            "extra_snippets",
            "result_filter",
            "goggles",
            "operators",
        }
    ),
    "deepseek": frozenset({"ori_question", "localization", "need_content"}),
    "fake": frozenset({"hits", "cost", "delay", "error", "error_status", "in_body_error", "leak_query"}),
    "firecrawl": frozenset(
        {
            "tbs",
            "categories",
            "includeDomains",
            "excludeDomains",
            "location",
            "country",
            "safe",
            "highlights",
            "ignoreInvalidURLs",
            "timeout",
        }
    ),
    "keenable": frozenset(
        {
            "mode",
            "site",
            "exclude_domains",
            "published_after",
            "published_before",
            "acquired_after",
            "acquired_before",
            "snippet_max_length",
            "disable_cards",
            "moderation",
            "query_time",
            "objective",
        }
    ),
    "mojeek": frozenset(
        {
            "qm",
            "s",
            "site",
            "since",
            "before",
            "rb",
            "rbb",
            "reg",
            "lb",
            "lbb",
            "lr",
            "clufmt",
            "si",
            "date",
            "cdate",
            "size",
            "datewr",
            "tlen",
            "dlen",
            "safe",
            "fi",
            "fe",
        }
    ),
    "perplexity": frozenset(
        {
            "search_recency_filter",
            "search_domain_filter",
            "country",
            "search_language_filter",
            "max_tokens_per_page",
            "max_tokens",
            "search_after_date_filter",
            "search_before_date_filter",
            "last_updated_after_filter",
            "last_updated_before_filter",
        }
    ),
    "searchapi": frozenset(
        {
            "gl",
            "hl",
            "location",
            "device",
            "safe",
            "page",
            "time_period",
            "time_period_min",
            "time_period_max",
            "lr",
            "cr",
            "nfpr",
            "filter",
        }
    ),
    "searxng": frozenset({"categories", "language", "safesearch", "pageno"}),
    "serply": frozenset({"gl", "start", "tbs", "tbm", "X-Proxy-Location", "X-User-Agent"}),
    "synthetic": frozenset(),
    "tavily": frozenset(
        {
            "include_raw_content",
            "topic",
            "chunks_per_source",
            "start_date",
            "end_date",
            "include_published_date",
            "include_domains",
            "exclude_domains",
            "country",
            "exact_match",
            "safe_search",
        }
    ),
    "youdotcom": frozenset(
        {
            "freshness",
            "offset",
            "country",
            "language",
            "safesearch",
            "knowledge",
            "include_domains",
            "exclude_domains",
            "boost_domains",
            "strict_operators",
            "crawl_timeout",
        }
    ),
}

_FETCH_OPTIONS: dict[str, frozenset[str]] = {
    "builtin": frozenset(),
    "deepseek": frozenset(),
    "fake": frozenset(
        {
            "text",
            "title",
            "content_type",
            "final_url",
            "source_truncated",
            "cost",
            "delay",
            "error",
            "error_status",
            "in_body_error",
            "leak_url",
        }
    ),
    "firecrawl": frozenset(
        {
            "onlyMainContent",
            "includeTags",
            "excludeTags",
            "maxAge",
            "waitFor",
            "mobile",
            "timeout",
            "location",
            "removeBase64Images",
            "blockAds",
            "storeInCache",
        }
    ),
    "tabstack": frozenset({"content", "effort", "geo_target", "nocache"}),
    "youdotcom": frozenset({"full_page", "extraction_source", "timeout"}),
}

# Native search options that can add a charge for each result a search returns. None is on the lists above, and a
# tool whose own options set one is priced for the most results a search on it returns.
_CHARGED_PER_RESULT: dict[str, frozenset[str]] = {
    "firecrawl": frozenset({"scrapeOptions"}),
    "youdotcom": frozenset({"extraction"}),
}


def tenant_options(kind: ToolKind, provider: str, *, reports_cost: bool) -> frozenset[str] | None:
    """The native options a tenant may set, or ``None`` when reported costs leave them unrestricted."""
    if reports_cost:
        return None
    options = _SEARCH_OPTIONS if kind == "search" else _FETCH_OPTIONS
    return options.get(provider, frozenset())


def charged_per_result(provider: str) -> frozenset[str]:
    """The search provider's native options that can add a charge for each result a search returns."""
    return _CHARGED_PER_RESULT.get(provider, frozenset())
