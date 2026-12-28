# any-search

One interface to web search providers, built the way
[any-llm](https://github.com/mozilla-ai/any-llm) is: import it, give it a key,
call it. otari is its first consumer, not its owner, so it runs without otari.

It depends on `httpx` and `pydantic` and nothing else. Providers are called over
HTTP directly, with no vendor SDKs.

## Calling a provider

```python
from any_search import AnySearch, asearch

result = await asearch("fake", "latest stable python release", max_results=5)

async with AnySearch.create("fake", timeout=15.0) as engine:
    result = await engine.search("latest stable python release", max_results=5, time_range="month")

AnySearch.get_supported_providers()
AnySearch.get_provider_metadata("fake")
```

`create` takes:

- `api_key`: the provider's key. When it is not passed, the environment variable the provider's
  metadata names (`env_key`) is read. A key passed as an empty string counts as passed and never
  falls back to the environment.
- `api_base`: overrides the provider's endpoint, which is how a test or a proxy redirects it. When
  it is not passed, the variable `env_api_base` names is read, then the provider's default.
- `timeout`: seconds per request, 15 by default.
- `client`: an `httpx.AsyncClient` you own. The provider sends every request to its API through it,
  with its own timeout and without following a redirect, and never closes it or changes its
  settings. Without one, the provider opens a client with httpx's defaults and closes it in
  `aclose()`, which `async with` calls.

Every request a provider sends carries `User-Agent: any-search/<version>`, the library's own
version (`any_search.__version__`, which a change to the library bumps in the same PR), so a
provider, or a proxy that allowlists outbound traffic, can tell the library's requests apart. A
`client` that sets a `User-Agent` of its own keeps it: httpx's default is replaced, and a client
that carries none is filled in.

`search` takes two shared parameters, which every provider maps onto its own: `max_results` and
`time_range` (`day`, `week`, `month` or `year`). Every other keyword is a native option, passed to
the provider under its own name. An option the provider's metadata does not list raises
`UnsupportedParameterError` rather than being dropped. Two adapters check a value before the
request: SearXNG's `method` and Perplexity's `search_type` raise `UnsupportedValueError`, a
`ValueError` too, whose message names the allowed values. Any other value is the provider's to
refuse, which comes back as a `ProviderError`, as the `fake` provider's does.
`SHARED_PARAMETERS` lists the shared parameters, so a host can tell them from native options, and
`shared_parameter_problems` says which values `search` refuses, so a host can check them before the
call.

## What comes back

A `SearchResult`: the provider's name, a list of `SearchHit`s (`url`, `title`, `snippet`, the page
`text` when the provider returned it, `published`, and the provider's own item as `raw`), the
`cost` in USD the provider reported with `cost_source` (`reported` or `none`), an `error` when the
provider signaled one inside a successful response, and the provider's whole response as `raw`.
`raw` is left out of `repr`.

A failed call raises `ProviderError` with the provider's name, a `tag` and the HTTP `status` when
there is one. A request to the provider's API follows no redirect, whatever `client` is set to, so
a key sent in a header never reaches another host: a redirect, or any other answer below 400 that
is not a success, raises it with the tag `http_error`. A successful answer that lacks a field the
provider documents, or carries one of the wrong type, raises it with the tag `unexpected_response`,
so a change on the provider's side fails the call rather than degrading it. A missing key raises
`MissingCredentialError`. All errors derive from `AnySearchError`, and none carries a response
body, a URL, the query or a key.

`ProviderMetadata` says what a host needs before calling: where the key comes from, whether the
query or the key travels in the URL, the provider's `tier` (`production` or `test`), its
`max_results`, whether it `reports_cost`, and its native options as `OptionSpec`s (`name`,
`type`, `enum`, `default`, `description`, `operator_only`, for an option only a deployment's
operator should set, and `cost_tier`, for the option whose values are the provider's cost tiers;
the library accepts both from anyone, and acting on them is the host's job).

A provider's cost tiers are the values of one option for which its pricing lists a price per call
of its own, such as a quick search and a thorough one. The option's `enum` lists them and its
`default` is the tier a call is billed at when the option is not passed: the provider's own,
unless the adapter sends another. The metadata records no
amount: each adapter's docstring has the provider's pricing, with the date it was read. A host
that bills searches at a price per call for a provider that does not report its cost can let only
whoever set that price choose the tier.

## Logging

The query is the user's content, and some providers put it, or the key, in the request URL, which
httpx logs at INFO. Every provider call runs with a context variable set, and a filter on the
`httpx` logger replaces the URL with `<redacted>` in records emitted during one. Over HTTP/2, hpack
logs each request header at DEBUG, the path with its query included, so the filter also redacts
the headers in hpack's records. Requests made by other code in the process are left alone.

Importing the package does not install the filter, so it never changes a process's logging on its
own. A host calls `install_log_filter()` once at startup; the command line installs it itself.

```python
from any_search import install_log_filter

install_log_filter()
```

## The command line

```bash
any-search fake "latest stable python release" --max-results 2
any-search fake "latest stable python release" --json
any-search fake "latest stable python release" -o cost=0.007 -o error=rate_limit
any-search --describe exa
```

Keys come from the environment. `-o NAME=VALUE` passes a native option, its value read as JSON
when it parses. `--json` prints the result as JSON without `raw`, `--raw` prints the provider's
own response, and both together print the result with `raw` kept. `--describe PROVIDER` prints the
provider's metadata and each native option with its type, allowed values, default and
description, then exits without searching.

## Brave

`brave` calls Brave's [Web Search API](https://api-dashboard.search.brave.com/api-reference/web/search/get),
`GET /res/v1/web/search`, with the key read from `BRAVE_API_KEY` when not passed. The key travels
in the `X-Subscription-Token` header; the query travels in the URL, which the log filter above
keeps out of httpx's log.

| `SearchHit` | From Brave |
|---|---|
| `url`, `title` | `url`, `title` of each item in `web.results` |
| `snippet` | `description`, or `""` when Brave sends none or null; Brave returns no page text, so `text` is always `None` |
| `published` | `page_age`, an ISO 8601 date, read as UTC when it has no zone; `None` when Brave sends none or one that does not parse, which stays in `raw` |

Brave reports no cost. `max_results` becomes `count`, at most 20. `time_range` becomes Brave's
`freshness`, `pd`, `pw`, `pm` or `py`, and wins over the `freshness` option; Brave ignores a
`freshness` value it does not know. The other native options are Brave's own query parameters,
such as `country`, `search_lang`, `offset` and `safesearch`; `--describe brave` lists them. An
option set to `None` is not sent. Two options trim the answer: `result_filter: web` leaves out the
videos, news and other sections Brave adds by default, which the adapter does not read, and
`text_decorations: false` leaves out the HTML, such as `<strong>`, that marks the query's words in
snippets.

Any status from 400 raises `ProviderError`, tagged with Brave's `error.code` in lower case, else
`http_error`: `subscription_token_invalid` for a refused key, which comes as a 422, and
`validation` for a parameter out of range. The rest of the body never reaches the error.

Every field read from a successful answer is checked. An answer without `web`, or with `web`
null, found nothing and has no hits. A `web` without a `results` list, a result whose `url` or `title` is missing or not a
string, or whose `description` or `page_age` is neither a string nor null, raises `ProviderError`
with the tag `unexpected_response`.

## DeepSeek

`deepseek` calls DeepSeek's [Search API](https://api-docs.deepseek.com/api/search),
`POST /v1/tools/search`, a search engine of DeepSeek's own, apart from its models, with the key in
a bearer header, read from `DEEPSEEK_API_KEY` when not passed. DeepSeek publishes no SDK for it, so
the adapter sends the query, and `count` when `max_results` is passed, and nothing else unless you
pass a native option.

| `SearchHit` | From DeepSeek |
|---|---|
| `url`, `title` | `url`, `title` |
| `snippet` | `snippet`, DeepSeek's short text; its longer `summary`, written for a model, stays in `raw` |
| `text` | `content`, which DeepSeek returns only with `need_content=True`; empty counts as none |
| `published` | `date`, RFC 3339 in UTC, or `null` when DeepSeek does not know it |

DeepSeek reports no cost. `max_results` becomes `count`, at most 50; without it DeepSeek returns
its default of 10. DeepSeek has no recency parameter, so `time_range` becomes its `after:` query
operator, the day the range starts on as `YYYY-MM-DD`, appended to the query. DeepSeek counts that
day in from midnight China Standard Time (UTC+8), so the range covers at least its span. The
operator counts toward DeepSeek's 128-character limit on the query, so a query within 17 characters of that limit is
refused with a 400 when a `time_range` is passed. The other native options are `ori_question`,
`localization` (an IP address) and `need_content`; an option set to `None` is not sent.

A failed call raises `ProviderError` with DeepSeek's HTTP status, tagged with the `error.type` of
its OpenAI-shaped body: `authentication_error` for a refused key, `invalid_request_error` for a bad
request. Its `error.code` is `invalid_request_error` for every failure, so it is the tag only when
there is no type. The message is never read, since for a refused key it quotes the key's last four
characters. A successful search carries no error of its own.

Every field read from a successful answer is checked: an answer without `results`, or an item
without `url`, `title`, `snippet`, `content` or `date`, all of which DeepSeek documents on every
result, or with any of them of the wrong type or a `date` that does not parse, raises
`ProviderError` with the tag `unexpected_response`. Fields the adapter does not read are ignored.

## Exa

`exa` calls Exa's [`POST /search`](https://exa.ai/docs/reference/search), with the key in the
`x-api-key` header, read from `EXA_API_KEY` when not passed.

It sends what Exa's own Python SDK sends by default, so moving from the SDK changes nothing:
`type` `auto`, and each page's text up to 10,000 characters when you pass no `contents`. That can
be a large answer, about 100,000 characters for ten hits at the cap. To get less, or something
else, pass `contents`, which is sent as given:

```python
await engine.search(query, contents={"text": {"maxCharacters": 2000}})  # less text per page
await engine.search(query, contents={"highlights": True})  # excerpts as snippets, no page text
await engine.search(query, contents=False)  # titles and URLs only
```

```bash
any-search exa "latest stable python release" -o 'contents={"highlights": true}'
```

| `SearchHit` | From Exa |
|---|---|
| `url`, `title` | `url`, `title` |
| `snippet` | `highlights`, joined; empty unless `contents` asks for highlights |
| `text` | `text` |
| `published` | `publishedDate`, a date or a date-time; UTC when it has no zone |

The cost is `costDollars.total`. `max_results` becomes `numResults`, at most 100; the `numResults`
option, capped the same way, applies only when `max_results` is not passed. `time_range` becomes
`startPublishedDate`, at the start of that day in UTC, since Exa often dates a page by its day
alone, and wins over that option. The other native options are `type`, `category`, `includeDomains`,
`excludeDomains`, `endPublishedDate`, `userLocation`, `moderation` and `additionalQueries`.

A failure raises `ProviderError` with Exa's HTTP status and its `tag`, such as `INVALID_API_KEY`
or `RATE_LIMIT_EXCEEDED`. Exa signals no error inside a successful search.

Every field read from a successful search is checked, so a change on Exa's side fails the call
rather than degrading it: an answer without `results` or an item's `url` or `title`, or with any
of these, `text`, `highlights`, `publishedDate` or `costDollars.total` of the wrong type, or a date
that does not parse, raises `ProviderError` with the tag `unexpected_response`. Exa documents its
cost as optional, so an answer without one reports none; the live tests check that it reports
one. Fields the adapter does not read are ignored, so a field Exa adds breaks nothing.

## Firecrawl

`firecrawl` calls Firecrawl's [Search API](https://docs.firecrawl.dev/api-reference/endpoint/search),
`POST /v2/search`, with the key as a Bearer token, read from `FIRECRAWL_API_KEY` when not passed.
The query travels in the JSON body. Its base URL is `https://api.firecrawl.dev`; `api_base` points
it at another Firecrawl deployment, such as a self-hosted one.

It sends the query and the native options passed. `max_results` becomes `limit`, sent only when
passed, as in Firecrawl's Python SDK;
Firecrawl's own default is 10 results. Firecrawl spends up to 60 seconds on a search unless the
`timeout` option says otherwise.

| `SearchHit` | From Firecrawl |
|---|---|
| `url`, `title` | `url`, `title` of each item in `data.web`; a result without an http or https `url` is dropped |
| `snippet` | `description`: query-relevant highlights of the page by default, the site's own description under `highlights=False` |
| `text` | `markdown`, the page as Markdown, only when `scrapeOptions` asks Firecrawl to scrape the results; `markdown` is always among their `formats` |
| `published` | always `None`: Firecrawl dates no web result |

Firecrawl reports Firecrawl credits (`creditsUsed`), not dollars, so it reports no cost; the figure
stays in `raw`. `max_results` is at most 100, and the hits are cut to it,
or to 10 when it is unset. `time_range` becomes `tbs` (`qdr:d`, `qdr:w`, `qdr:m` or `qdr:y`) and wins
over the `tbs` option. The other native options are Firecrawl's own: `categories`,
`includeDomains`, `excludeDomains`, `location`, `country`, `safe`, `highlights`,
`ignoreInvalidURLs`, `timeout` (milliseconds) and `scrapeOptions`; `--describe firecrawl` lists
them. Each page `scrapeOptions` scrapes adds a Firecrawl credit, and its
`formats` always include `markdown`: missing or empty `formats` become `["markdown"]`, because
Firecrawl scrapes nothing without one. A PDF adds a Firecrawl credit for each page parsed, so its
`parsers` are `[{"type": "pdf", "maxPages": 100}, "image"]` unless it passes its own: Firecrawl's
default with a ceiling. `scrapeOptions` is marked operator-only for hosts that enforce
that metadata, since its contents can add per-page charges. An option set to `None` is not sent.
`sources` is not offered: the adapter reads web results,
while news, images and [Firecrawl Alexandria](https://alexandria.firecrawl.dev/) data tools
come back in fields of their own.

Highlights can run to a few thousand characters a result, so pass `highlights=False` for the
shorter description, or `scrapeOptions` for each page's full text:

```python
await engine.search(query, highlights=False)
await engine.search(query, scrapeOptions={"formats": ["markdown"]})  # 1 more Firecrawl credit per page scraped
```

Any status from 400 raises `ProviderError`: `unauthorized` (401), `payment_required` (402) and
`rate_limited` (429) by status, since those bodies are a sentence; any other status takes the
body's `code` when it has one, such as `CATEGORY_REMOVED`, else `http_error`. The `error`
sentence, which can quote the request, never reaches the error. `success: false` in a 200 is
`SearchResult.error`, tagged with its `code`, else `unsuccessful`.

Every field read from a successful answer is checked: a `success` that is missing or not a boolean, an answer
without a `data` object, a `data.web` that is not a list, or an item whose `url` is missing or not
a string, whose `title` or `description` is not a string, or whose `markdown` is neither a string
nor null, raises `ProviderError` with the tag `unexpected_response`. Without `data.web` there are
no hits. Fields the adapter does not read are ignored.

## Keenable

`keenable` calls Keenable's [search API](https://docs.keenable.ai/api-reference/search) with or
without a key. With a key, passed or read from `KEENABLE_API_KEY`, it calls `POST /v1/search` with
the key in the `X-API-Key` header. Without one it calls `POST /v1/search/public`, which Keenable
limits to 1,000 searches an hour and 10 a second per IP address, shared with every other caller from
that address. The query travels in the JSON body. Keenable logs each query with the caller's IP
address and app name; see its [data privacy](https://docs.keenable.ai/data-privacy) page.

Every call carries the `X-Keenable-Title` header, which the keyless endpoint requires and Keenable
logs to tell apps apart: `any-search`, unless the `X-Keenable-Title` option names the app, its
surrounding spaces stripped. The option is marked operator-only, since its value can name whoever
runs the host.

| `SearchHit` | From Keenable |
|---|---|
| `url`, `title` | `url`, `title` of each item in `results` |
| `snippet` | `snippet`, Markdown cut from the page for the query, or `description` when `snippet` is blank; Keenable returns no page text, so `text` is always `None` |
| `published` | `published_at`, ISO 8601, read as UTC when it has no zone; `None` when Keenable knows no publish date |

Keenable reports a keyed call's cost in credits under `usage`, which the adapter does not read, so
the cost is `None`. `max_results` is sent as it is, 10 when unset, at most 50. `time_range` becomes
`published_after` as a span back from now (`1d`, `7d`, `30d` or `365d`) and wins over that option;
Keenable then leaves out the pages it knows no publish date for. The other native options are
Keenable's own fields, such as `mode` (`pro` or `realtime`, the same price), `site`,
`exclude_domains`, `snippet_max_length` and `disable_cards`; `--describe keenable` lists them. An
option set to `None` is not sent. `query_time` searches the index as it stood then, but
`time_range` and the spans in the other date options still count back from now. Snippets run to
a few thousand characters by default; `snippet_max_length` asks for less.

Any status from 400 raises `ProviderError`, tagged with Keenable's `code`: `invalid_api_key` for a
refused key, `insufficient_credits` for a 402, and for a 429 `public_rate_limit_hourly`,
`public_rate_limit_per_second` or `rate_limit_per_second`, `public_rate_limit_domain` (a limit on
some sites, shared by every keyless caller) or `public_domain_requires_api_key` (a site Keenable
serves only with a key, so a retry without one fails again). A body without a code is
`rate_limited` for a 429 and `http_error` for any other status. The rest of the body never reaches the error.

Every field read from a successful answer is checked. A `results` that is not a list, a result
whose `url` is missing, empty or not a string, whose `title` is missing or not a string, or whose
`snippet`, `description` or `published_at` is present and not a string, or a `published_at` that is
not ISO 8601, raises `ProviderError` with the tag `unexpected_response`. Unread fields are ignored.

## Mojeek

`mojeek` calls Mojeek's [Web Search API](https://www.mojeek.com/support/api/search/request_parameters.html),
`GET /search`, with the key read from `MOJEEK_API_KEY` when not passed. Mojeek takes everything in
the URL, the key and the query included, so the adapter never hands the URL to a logger, and the
log filter above keeps it out of httpx's log.

It always sends `fmt=json`, since Mojeek answers in XML otherwise, and `date=1`, unless you pass
`date=False`, so each hit is dated by the page's last-modified time.

| `SearchHit` | From Mojeek |
|---|---|
| `url`, `title` | `url`, `title` |
| `snippet` | `desc`; Mojeek returns no page text, so `text` is always `None` |
| `published` | `pdate`, else `timestamp`, both Unix times; 0, which Mojeek sends for a time it does not know, counts as none |

Mojeek reports no cost. `max_results` becomes `t`, at most 10, the most Mojeek's entry plan
returns; its higher plans return up to 40 or 100, but the adapter asks for no more than 10.
`time_range` becomes `since`: Mojeek's own `day`, `month` or `year`, and for a week the date it
starts on, as `YYYYMMDD`. It wins over the `since` option. The other native options are Mojeek's
request parameters under their own names, except those of its OrgSearch product; `--describe
mojeek` lists them. Booleans are sent as Mojeek's 0 and 1, and an option set to `None` is not sent.

Mojeek signals a refused key or a spent daily quota inside a 200, in `response.status`, so any
status but `OK` is returned as `SearchResult.error`, tagged `access_denied`, `daily_limit_reached`
or, for any other, `error`. A malformed parameter gets an HTTP 503 with a plain body; any status
from 400 raises `ProviderError` with the tag `http_error`.

Every field read from a successful answer is checked: an answer without `response` or its
`status`, or, when the status is `OK`, without `results` or an item's `url`, `title` or `desc`, or
with any of these of the wrong type, raises `ProviderError` with the tag `unexpected_response`.
Mojeek's documentation lists `pdate` and `timestamp` on every result, but they come only on
request (`timestamp` with `date=1`), so neither is required: the date is read from `pdate` when it
is present and not 0, else from `timestamp`, and the field read must be a Unix time. A `timestamp`
behind a usable `pdate` is not read. Fields the adapter does not read are ignored.

## Olostep

`olostep` calls Olostep's [Search API](https://docs.olostep.com/features/search),
`POST /v1/searches`, with the key as a Bearer token, read from `OLOSTEP_API_KEY` when not passed.
The query travels in the JSON body. Its base URL is `https://api.olostep.com`.

| `SearchHit` | From Olostep |
|---|---|
| `url`, `title` | `url`, `title` of each item in `result.links`; a result without an http or https `url` is dropped |
| `snippet` | `description`, passages of the page that can run to a few thousand characters |
| `text` | `markdown_content`, the page as Markdown, only when `scrape_options` asks Olostep to scrape the results |
| `published` | `published_at`, an ISO 8601 day or time, read as UTC when it has no zone; `None` when Olostep sends none or one that does not parse, which stays in `raw` |

`max_results` becomes `limit`, at most 25; without it the adapter sends Olostep's own default, 12.
Olostep takes no date filter, so `time_range` is applied to its answer: a hit dated before the
range's first day is dropped and an undated one is kept, so a search can return fewer hits than
asked for. The native options are Olostep's own: `include_domains`, `exclude_domains`, `fast_mode`,
`zero_data_retention` and `scrape_options`; `--describe olostep` lists them. An option set to `None`
is not sent. Olostep refuses `zero_data_retention` together with `scrape_options`; without it, Olostep
stores the results for 7 days. Each page `scrape_options` scrapes adds Olostep credits, so it is marked
operator-only for hosts that enforce that metadata. `category`, which searches people or companies
instead of pages, is not offered: those answers come back in fields of their own.

Olostep reports Olostep credits (`credits_consumed`), not dollars, so it reports no cost; the figure
stays in `raw`.

Any status from 400 raises `ProviderError`, tagged with the body's `code`, such as `invalid_api_key`
(401), `credits_exhausted` (402) or `validation_error` (400), else `http_error`. The `detail`
sentence, which can quote the request, never reaches the error.

Every field read from a successful answer is checked: an answer without `result.links`, or with an
item lacking `url` or `title`, or with any field in the table of the wrong type, raises
`ProviderError` with the tag `unexpected_response`. Fields the adapter does not read are ignored.

## Perplexity

`perplexity` calls Perplexity's [Search API](https://docs.perplexity.ai/api-reference/search-post),
`POST /search`, with the key read from `PERPLEXITY_API_KEY` and the base URL from
`PERPLEXITY_BASE_URL` when not passed, as Perplexity's SDK reads them. The key travels as a
Bearer token in the `Authorization` header, and the query in the JSON body.

| `SearchHit` | From Perplexity |
|---|---|
| `url`, `title` | `url`, `title` |
| `snippet` | always `""` |
| `text` | `snippet`: the passages Perplexity takes from the page, cut to `max_tokens_per_page`; none when it is empty |
| `published` | `date`, an ISO 8601 date, when Perplexity sends one; a date without a zone is UTC |

`max_results` is sent as Perplexity's `max_results`, at most 20; without it Perplexity returns 10.
`time_range` becomes `search_recency_filter`, and wins over that option when both are passed.
Native options, under Perplexity's own names: `search_type` (`web` or `fast`, the cost tier),
`search_recency_filter` (`hour` to `year`), `search_domain_filter`, `country`,
`search_language_filter`, `max_tokens_per_page`, `max_tokens`, and the date filters
`search_after_date_filter`, `search_before_date_filter`, `last_updated_after_filter` and
`last_updated_before_filter`, as `MM/DD/YYYY`. Perplexity refuses a recency filter, `time_range`
included, together with `search_after_date_filter` or `search_before_date_filter`. Its `people`
search type is not offered: Perplexity runs it, so the adapter refuses any `search_type` but `web`
and `fast` with `UnsupportedValueError`. An option passed as `None` is left out of the request, as if not
passed, so `search_type=None` searches at Perplexity's default, `web`. Perplexity reports no cost.

Perplexity signals every failure with an HTTP status and an `error` object. Any status from 400
raises `ProviderError`, tagged with `error.type` (`invalid_api_key`, `invalid_request`,
`invalid_country_code`), else `http_error`; the message never reaches the error.

Every field read from a successful answer is checked: an answer without `results`, or with an item
lacking `url`, `title` or `snippet`, or with one of them not a string, or with a `date` that is
neither a string nor null, or that does not parse, raises `ProviderError` with the tag
`unexpected_response`. Fields the adapter does not read, `last_updated` among them, are ignored.

## SearchApi

`searchapi` calls SearchApi's [Google Search API](https://www.searchapi.io/docs/google),
`GET /api/v1/search?engine=google`, with the key read from `SEARCHAPI_API_KEY` when not passed. The
key travels as a Bearer token in the `Authorization` header; the query travels in the URL, which
the log filter above keeps out of httpx's log.

| `SearchHit` | From SearchApi |
|---|---|
| `url`, `title` | `link`, `title`; a Google redirect `link`, `https://www.google.com/goto?url=...`, with a `link_token` beside it in `raw`, is unwrapped to its `url` when that is an http(s) URL and dropped when it is a token |
| `snippet` | `snippet`, or `""` when a result has none; SearchApi returns no page text, so `text` is always `None` |
| `published` | always `None`: SearchApi shows a result's date as display text in the language `hl` names, such as `Nov 11, 2026` or `7 days ago`, so it stays in `raw` |

SearchApi reports no cost. `max_results` becomes `num`, at most 10, one page of Google's results;
SearchApi's documentation calls `num` phased out, but a `num` below 10 was honored when the
adapter was written, and the hits are cut to the count as well, so either way the count holds.
`time_range` becomes `time_period`, `last_day`, `last_week`, `last_month` or `last_year`, and wins
over the `time_period` option, which also reaches the finer `last_hour` and below. The other
native options are `gl`, `hl`, `location`, `device`, `safe`, `page`, `time_period_min`,
`time_period_max`, `lr`, `cr`, `nfpr` and `filter`, sent as query parameters under those names;
`--describe searchapi` lists them. An option set to `None` is not sent.

SearchApi signals every failure with an HTTP status and an `error` sentence in the body, which can
quote the request. Any status from 400 raises `ProviderError`, tagged by the status:
`invalid_request` (400), `invalid_api_key` (401), `payment_required` (402), `rate_limited` (429),
else `http_error`; the sentence never reaches the error. A search that found nothing is a 200 with
no `organic_results`, with the sentence `Google didn't return any results.` in `error` or, when
Google answered only other sections such as `top_stories`, with no `error` at all: both are an
empty result, not an error. Any other sentence in `error` in a 200 without `organic_results` is
SearchApi reporting a failure inside a 200, and comes back as the result's `error`, tagged
`provider_error`. A `search_metadata.status` other than `Success`, which no call has returned yet,
becomes the result's `error`, tagged from the status.

Every field read from a successful answer is checked: an answer without `search_metadata` or its
`status`, or with `organic_results` that is not a list, or with an item lacking `link` or `title`,
or with any of these or `snippet` of the wrong type, raises `ProviderError` with the tag
`unexpected_response`. A `link` that is not an http or https URL with a host is dropped rather than
failing the search, and the count is filled from the items after it. Ads, the AI overview, the
knowledge graph, top stories and SearchApi's other SERP sections come in fields of their own,
which the adapter does not read, so a field SearchApi adds breaks nothing.

## SearXNG

`searxng` calls a [SearXNG](https://docs.searxng.org/dev/search_api.html) instance's search API,
`GET /search` with `format=json`, at the instance's root URL, passed as `api_base` or read from
`SEARXNG_BASE_URL`. It needs no key. The instance must list `json` under `search.formats` in its
`settings.yml`; otherwise it answers 403. The query travels in the URL, which the log filter above
keeps out of httpx's log; `method="post"` sends the same fields as form data, which keeps the
query out of the instance's access log too. Any other `method` is refused before a request.

| `SearchHit` | From SearXNG |
|---|---|
| `url` | `url`; a result without one is dropped |
| `title` | `title`, empty when absent |
| `snippet` | `content`, empty when absent; SearXNG returns no page text, so `text` is always `None` |
| `published` | `publishedDate`, ISO 8601, often `null`; without a zone, UTC; in another form, `None`, and the value stays in `raw` |

SearXNG reports no cost and has no count parameter: it answers one page of the merged results of
its engines, which the adapter cuts to `max_results`, at most 100. `time_range` is sent as it is,
since SearXNG takes `day`, `week`, `month` and `year`; an engine with no time filter is left out of
a search that sets one. The other native options are SearXNG's own parameters, `engines`,
`categories`, `language`, `safesearch` and `pageno`, and `method`; `--describe searxng` lists
them. `engines` and `method` are operator-only. An option set to `None` is not sent.

An engine that fails, by a timeout, a CAPTCHA or a suspension, is named in `unresponsive_engines`
inside a 200. A search that leaves no usable hit while at least one engine failed is returned as
`SearchResult.error`, tagged `engines_unresponsive`; with hits, the failures stay in `raw`. Any
status from 400 raises `ProviderError`: a 403 tagged `forbidden`, which SearXNG answers when
`json` is not enabled and which a proxy in front of it can answer too; a 400 whose `error` starts
`Invalid value` or `Empty` tagged `invalid_parameter`; any other `http_error`. SearXNG's sentence
never reaches the error.

SearXNG's documentation describes none of its answer's fields, so only `results`, without which
the adapter cannot answer, is required. `unresponsive_engines` must be a list when present. Each
item read before the count is reached must have a `url` that is a string, `null` or absent, a
`title` and a `content` that are strings or absent, and a `publishedDate` that, when it starts
like an ISO 8601 date, is one; anything else raises `ProviderError` with the tag
`unexpected_response`. A result whose `url` is `null`, absent, or not an http or https URL with a
host, such as a torrent engine's `magnet:` link, is dropped, and the count is filled from the
items after it. Infoboxes, answers and suggestions come in fields of their own, which the adapter
does not read.

## Serply

`serply` calls Serply's [Google Search API](https://serply.io/docs/resources/google-search),
`GET /v1/search`, with the key read from `SERPLY_API_KEY` when not passed. The key travels in the
`X-Api-Key` header; the query travels in the URL, which the log filter above keeps out of httpx's
log.

| `SearchHit` | From Serply |
|---|---|
| `url`, `title` | `link`, `title` |
| `snippet` | `description`; Serply returns no page text, so `text` is always `None` |
| `published` | always `None`: Serply shows a result's date as display text in the language of the region that served the search, such as `May 27, 2026`, `17 hours ago` or `27.05.2026`, so it stays in `raw` |

Serply reports no cost. `max_results` becomes `num`, at most 10, one page of Google's results;
a page can hold one more than asked for, so the hits are cut to the count as well. `time_range`
becomes Google's `tbs` window, `qdr:d`, `qdr:w`, `qdr:m` or `qdr:y`, and wins over the `tbs`
option. The other native options are `gl`, `start`, `tbs` and `tbm` (`nws` for Google News),
sent as query parameters, and `X-Proxy-Location` and `X-User-Agent`, sent as headers under those
names; `--describe serply` lists them. An option set to `None` is not sent.

Serply signals every failure with an HTTP status and a `detail` sentence in the body. Any status
from 400 raises `ProviderError`, tagged `invalid_api_key` or `missing_api_key` from how the detail
starts, else `http_error`; the detail itself never reaches the error.

Every field read from a successful answer is checked: an answer without `results`, or with an item
lacking `link`, `title` or `description`, or with any of these of the wrong type, raises
`ProviderError` with the tag `unexpected_response`. A `link` that is not an http or https URL
with a host, such as an opaque Google redirect token, which Serply sometimes returns in its place,
is dropped rather than failing the search, and the count is filled from the items after it. Ads, the
knowledge graph and Serply's other SERP features come in fields of their own, which the adapter
does not read, so a field Serply adds breaks nothing.

## SpecStream

`specstream` calls SpecStream's [Search API](https://specstream.ai/docs/search-api),
`POST /v1/web-search`, with the key read from `SPECSTREAM_API_KEY` when not passed. The key
travels as a Bearer token in the `Authorization` header, and the query in the JSON body:
SpecStream takes the same parameters as a GET's query string or a POST's body, and the adapter
sends the POST so neither reaches a URL.

| `SearchHit` | From SpecStream |
|---|---|
| `url`, `title`, `snippet` | `url`, `title`, `snippet` of each item in `data.sources` |
| `text` | `excerpt`, the page's text closest to the query, sent with `passages=true`; none when it is absent or empty |
| `published` | `published_at`, a news item's time, else `published`, the day the page states, both ISO 8601; a date without a zone is UTC |

SpecStream reports what each search was charged, `data.price_usd`, which becomes the result's
`cost`; a search that returns no results reports 0. `max_results` becomes `num`, at most 100, and
10 when it is not passed, since without `num` SpecStream returns every result its answer read and
charges by the results returned; the hits are cut to the count as well. SpecStream has no recency
parameter, so `time_range` adds its `after:` operator to the query, with the day the range starts
on in UTC; SpecStream leaves out a result shown to break it and keeps an undated one. Native
options, under SpecStream's own names: `speed` (`default` or `fast`, the cost tier), `news`,
`passages`, `pages_wait_ms`, `language`, `country`, `safe`, `engines` and `page`. The answer and
rows SpecStream composes with `speed=default` stay in `raw`, and image search is not offered. An
option set to `None` is not sent.

SpecStream signals every failure with an HTTP status and an `error` object. Any status from 400
raises `ProviderError`, tagged with `error.code` (`missing_api_key`, `invalid_token`,
`insufficient_balance`, `bad_request`, `rate_limited`), else `http_error`; the message never
reaches the error.

Every field read from a successful answer is checked: an answer without `data`, `data.sources` or
a `data.price_usd` that is a number of at least 0, or with an item lacking `url`, `title` or
`snippet`, or with one of them not a string, or with an `excerpt`, `published` or `published_at`
that is neither a string nor null, or a date that does not parse, raises `ProviderError` with the
tag `unexpected_response`. Fields the adapter does not read are ignored.

## Synthetic

`synthetic` calls Synthetic's [search API](https://dev.synthetic.new/docs/synthetic/search),
`POST /v2/search`, with the key read from `SYNTHETIC_API_KEY` when not passed. The key travels as
a Bearer token in the `Authorization` header, and the query in the JSON body.

| `SearchHit` | From Synthetic |
|---|---|
| `url`, `title` | `url`, `title` |
| `snippet` | always `""`: Synthetic returns page text and no snippet |
| `text` | `text`, when present and not empty |
| `published` | `published`, an ISO 8601 date-time; one without a zone is UTC |

Synthetic reports no cost and takes nothing but the query: it has no native options, no result
count and no recency filter. `max_results` cuts the hits it returns, at most 10, and `time_range`
drops the hits dated before the range's first day, in UTC; a hit without a date is kept.

Synthetic signals every failure with an HTTP status and an `error` sentence in the body. Any
status from 400 raises `ProviderError`, tagged `invalid_api_key`, `missing_api_key` or, for a key whose
account has no subscription, `subscription_required`, from how the sentence starts, else `http_error`; the sentence itself never reaches the error.

Every field read from a successful answer is checked: an answer without `results`, or with an item
lacking `url` or `title`, or with either of the wrong type, or with a `text` or `published` that is
neither a string nor null, or a `published` that does not parse, raises `ProviderError` with the
tag `unexpected_response`. Fields the adapter does not read are ignored.

## Tavily

`tavily` calls Tavily's [Search API](https://docs.tavily.com/documentation/api-reference/endpoint/search),
`POST /search`, with the key read from `TAVILY_API_KEY` when not passed. The key travels as a
Bearer token.

| `SearchHit` | From Tavily |
|---|---|
| `url`, `title` | `url`, `title` of each item in `results` |
| `snippet` | `content`, the passages of the page relevant to the query |
| `text` | `raw_content`, the page's full text, which Tavily returns only when `include_raw_content` asks for it; else `None` |
| `published` | `published_date`, an RFC 1123 date such as `Thu, 15 Oct 2026 00:00:00 GMT`; `None` when Tavily sends none or one that does not parse, which stays in `raw` |

Tavily reports credits, not dollars, so it reports no cost. `search_depth` is its cost tier:
`basic`, `fast` and `ultra-fast` cost 1 credit a search, `advanced` 2. `auto_parameters` is not
offered, since it always costs 2 credits. `max_results` is sent at most 20, and only when passed;
`time_range` is Tavily's own parameter of that name. The other native options are Tavily's own,
such as `topic`, `include_domains` and `include_published_date`; `--describe tavily` lists them.
An option set to `None` is not sent.

Tavily signals every failure with an HTTP status and a sentence, which never reaches the error.
Any status from 400 raises `ProviderError`, tagged by its status: `unauthorized` (401),
`rate_limited` (429), `plan_limit_exceeded` (432), `pay_as_you_go_limit_exceeded` (433), else
`http_error`.

Every field read from a successful answer is checked. An answer without a `results` list, a
result whose `url`, `title` or `content` is missing or not a string, or whose `raw_content` or
`published_date` is neither a string nor null, raises `ProviderError` with the tag
`unexpected_response`.

## You.com

`youdotcom` calls You.com's [Search API](https://you.com/docs/api-reference/search/v1-search),
`POST /v1/search`, with the key in the `X-API-Key` header, read from `YDC_API_KEY` when not
passed. The query travels in the JSON body.

It sends what You.com's SDK sends unless told otherwise: `language` `EN`, `knowledge` `core` and
highlights extraction. `None` is not sent, so `knowledge=None` or `extraction=None` turns that
default off. Highlights share 8,192 tokens across the results, so few results come back long; pass
`extraction` to ask for less, for the whole page, or for none:

```python
await engine.search(query, extraction={"extraction_mode": "highlights", "highlights": {"total_max_tokens": 1024}})
await engine.search(query, extraction={"extraction_mode": "full_page"})  # Markdown, billed per page crawled live
await engine.search(query, extraction=None)  # each result's joined snippets, or its description
```

| `SearchHit` | From You.com |
|---|---|
| `url`, `title` | `url`, `title`; a result without an http or https `url` is dropped |
| `snippet` | `contents.highlights`, joined; then joined `snippets`, then `description` when the preceding fields have no nonblank text |
| `text` | `contents.markdown`, only when `extraction_mode` is `full_page`; `markdown` is added to the `full_page.extraction_formats` array by default and an HTML copy, when listed there, is available in `raw` |
| `published` | `page_age` when it is ISO 8601, taken as UTC; another form stays in `raw` |

You.com reports no cost. `max_results` becomes `count`, 10 when unset, at most 100, and at most 50
under highlights. `time_range` becomes `freshness` and wins over that option. The other native
options are `offset`, `country`, `safesearch`, `include_domains`, `exclude_domains`,
`boost_domains`, `strict_operators` and `crawl_timeout`; `--describe youdotcom` lists them.
Knowledge results stay in `raw`.

Any status from 400 raises `ProviderError`: `unauthorized`, `forbidden` (a refused key) and
`invalid_request` by status, since those bodies are not a code. A 402 takes the code in `error`,
else `payment_required`. Any other status is `http_error`.

`results` must be an object when present; without it there are no hits. `web` must be a list
when present. Each item read must have `url` and `page_age` as a string or null, `title` and
`description` as strings, `snippets` as a list of strings when present, and, when present,
`contents` whose `highlights` is a list of strings and whose `markdown` is a string. A `page_age`
that looks like ISO 8601 but does not parse fails too. Anything else raises `ProviderError` with
the tag `unexpected_response`. Unread fields are ignored.

## The fake provider

`fake` is a provider like any other, in the `test` tier. It answers from canned data and takes its
behavior from native options, so tests can drive every path a real provider takes without a
network or a monkeypatch:

| Option | Effect |
|---|---|
| `hits` | The hits to answer with, each an object with `url` and optionally `title`, `snippet`, `text` and `published`. An item without `url` is dropped. Three canned hits when unset. |
| `cost` | A cost in USD to report. |
| `delay` | Seconds to wait before answering, to hold a call open. |
| `error` | Fail the call with a `ProviderError` of this tag. |
| `error_status` | The HTTP status of either error. |
| `in_body_error` | Answer with no hits and this tag as `SearchResult.error`. |
| `leak_query` | Raise a `RuntimeError` whose message carries the query, as a careless adapter might, so a host can prove it never passes exception text on. |
| `account` | Echoed in `raw`. Operator-only, so a host can exercise that rule. |
| `depth` | `basic` or `advanced`, echoed in `raw`. A cost tier, so a host can exercise its rule for cost tiers. |

`raw` echoes the request, the query left out, so a test can see what reached the provider.

## Tests

From the repository root, `make test-libs` runs this package's tests and any-fetch's.
`tests/conformance/` holds the checks every provider must pass; a provider joins them by adding
its scenarios there. `scripts/record_fixture.py` records a provider's live answer as a fixture
under `tests/fixtures/<provider>/`, with the key redacted.

`tests/test_live.py` calls every production provider whose key is in the environment, and is
skipped unless `ANY_SEARCH_LIVE=1`:

```bash
ANY_SEARCH_LIVE=1 uv run pytest any-search/tests/test_live.py
```

It checks the data as well as the call, against what its `EXPECTED` table says each provider must
return, which a production provider joins as it joins the conformance scenarios. CI runs it weekly,
on demand, and on a pull request that changes either library
(`.github/workflows/otari-libs-live.yml`), with the keys from repository secrets.
