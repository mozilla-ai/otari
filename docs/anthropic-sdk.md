# Anthropic SDK

An application built on Anthropic's SDK can move to Otari with only its base
URL and key changed, because Otari serves the Anthropic Messages API at
`/v1/messages`. This guide covers that change, and the settings worth checking
when the application makes long requests, retries, or reads errors and request
ids.

## Point the SDK at Otari

Create a key on the dashboard's **API keys** page, then pass Otari's base URL
and the key to the client:

```python
from anthropic import Anthropic

client = Anthropic(
    base_url="https://api.otari.ai/api",
    api_key="<your-otari-key>",
)

message = client.messages.create(
    model="anthropic:claude-sonnet-4-6",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Hello"}],
)
print(message.content[0].text)
```

The TypeScript SDK takes the same two settings:

```typescript
import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic({
  baseURL: "https://api.otari.ai/api",
  apiKey: "<your-otari-key>",
});
```

The base URL ends in `/api`, not `/api/v1`, because the SDK appends
`/v1/messages` itself. Use the URL for where Otari runs:

| Where Otari runs | Base URL |
| --- | --- |
| otari.ai, an account in the United States | `https://api.otari.ai/api` |
| otari.ai, an account in the European Union | `https://eu.api.otari.ai/api` |
| A gateway you run | its own URL plus `/api`, such as `http://localhost:8000/api` |

Do not use `https://otari.ai/api`: the CDN in front of the dashboard ends a
response after about 30 seconds, while the gateway finishes the request and
bills it. See [Base URL](api-reference.md#base-url).

- The SDK reads `ANTHROPIC_BASE_URL` and `ANTHROPIC_API_KEY` when the client is
  created without them, so setting those two variables is enough.
- The SDK sends the key as `x-api-key`, which Otari accepts beside
  `Authorization: Bearer`; see [Authentication](api-reference.md#authentication).
- `client.files` works against Otari too; see
  [Using the OpenAI or Anthropic SDK](files.md#using-the-openai-or-anthropic-sdk).
- A workload on Google Cloud, or behind another OpenID Connect issuer, can use
  the SDK's workload identity instead of a key; see
  [Claude Code and the Anthropic SDKs](workload-identity.md#claude-code-and-the-anthropic-sdks).

## Choosing a model

Name the model the way Otari's catalog does, not the way Anthropic does:

- `anthropic:claude-sonnet-4-6` asks the `anthropic` provider for that model.
- `anthropic/claude-sonnet-4-6`, the catalog id, lets Otari pick the provider
  serving it, such as Bedrock or Vertex AI where your organization has a key for
  one.
- A bare name such as `claude-sonnet-4-6` is read as the catalog id when
  exactly one catalog id ends in it; a name two catalog ids end in resolves to
  neither. An alias of the same name in your workspace wins.
- A non-Claude model, such as `z-ai/glm-5.3`, works through the same Messages
  API, though it may not support Anthropic-specific features such as extended
  thinking or prompt caching.

See [Model format](models.md#model-format). `GET /api/v1/models` lists the
models your key can use.

## Long requests

Anthropic's SDK refuses a non-streaming request whose `max_tokens` could take
longer than 10 minutes to answer (above about 21,000 tokens), before sending it:

```text
ValueError: Streaming is required for operations that may take longer than 10 minutes.
```

This is the SDK's own rule, and it applies the same way with Otari. Stream the
request, which suits long answers best, or pass a `timeout` to the client or to
the call:

```python
with client.messages.stream(
    model="anthropic:claude-sonnet-4-6",
    max_tokens=64000,
    messages=[{"role": "user", "content": "Describe every item on this menu."}],
) as stream:
    message = stream.get_final_message()
```

On a gateway you run, `provider_request_timeout_seconds` (600 by default) caps
how long Otari waits for a non-streaming provider call, so a client timeout
longer than that does not help; raise both together. See
[Configuration](configuration.md).

## Retries

The SDK retries a `429`, a `5xx` and a lost connection on its own, twice by
default. Otari works with that rule:

- A `5xx` that resending cannot fix, such as a provider account out of credit,
  carries `x-should-retry: false`, so the SDK stops after one attempt.
- A request the provider or Otari refused is not billed, except for the rounds
  of a gateway tool loop the provider already answered. A retry runs those
  rounds again and bills them again.
- A non-streaming request whose response was lost after it succeeded is billed
  again on a retry, unless both carry the same `Idempotency-Key` header. Otari
  then replays the stored response instead of calling the provider again. That
  needs the response stored and still kept: a gateway without
  `OTARI_SECRET_KEY` ignores the header, and a response over 8 MiB or past its
  retention is not kept.

```python
import uuid

message = client.messages.create(
    model="anthropic:claude-sonnet-4-6",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Hello"}],
    extra_headers={"Idempotency-Key": str(uuid.uuid4())},
)
```

The SDK sends the same headers on each of its own retries, so one key covers
them. See [Retrying safely](api-reference.md#retrying-safely).

## Errors

Otari answers every Messages error in Anthropic's envelope, so the SDK raises
the same exception classes it raises against Anthropic, with Anthropic's error
type and message. A refusal from Otari itself, such as a spent budget or a model
the key may not use, also carries a stable `code`, in the body and as an
`Otari-Error-Code` header:

```python
import anthropic

try:
    client.messages.create(
        model="anthropic:claude-sonnet-4-6",
        max_tokens=1024,
        messages=[{"role": "user", "content": "Hello"}],
    )
except anthropic.APIStatusError as error:
    code = error.response.headers.get("otari-error-code")  # such as "budget_exceeded"
    print(error.status_code, code, error.message)
```

Map refusals by that code, which keeps its meaning across releases, rather than
by the message text. See [Error codes](api-reference.md#error-codes).

## Log Otari's request id

A Messages response carries an `Otari-Request-ID` header, streaming or not,
and so do Otari's own refusals. A failed authentication, a request body that
does not validate, and an answer from a proxy in front of the gateway (such as a
`504` page) carry none. Log the id beside your own records when it is present,
so a failure or a cost can be looked up in Otari by the same id. Read it from
the raw response:

```python
import anthropic

try:
    raw = client.messages.with_raw_response.create(
        model="anthropic:claude-sonnet-4-6",
        max_tokens=1024,
        messages=[{"role": "user", "content": "Hello"}],
    )
except anthropic.APIStatusError as error:
    # A refusal raises before a raw response is returned, so log its id here.
    print("refused:", error.response.headers.get("otari-request-id"))
    raise
otari_request_id = raw.headers.get("otari-request-id")
message = raw.parse()
```

A stream exposes the same headers before its first event:

```python
with client.messages.stream(
    model="anthropic:claude-sonnet-4-6",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Hello"}],
) as stream:
    otari_request_id = stream.response.headers.get("otari-request-id")
    message = stream.get_final_message()
```

[`GET /api/v1/usage/requests/{request_id}`](api-reference.md#cost-of-a-failed-or-interrupted-request)
returns a request's cost by that id. A priced response also carries it inline as
`usage.cost_usd`; see [Request ID and inline cost](api-reference.md#request-id-and-inline-cost).

## Tag requests

Send `Otari-Tags` to split one key's spend by feature, customer or run. Set it
on the client for every request, or per call with `extra_headers`:

```python
client = Anthropic(
    base_url="https://api.otari.ai/api",
    api_key="<your-otari-key>",
    default_headers={"Otari-Tags": "app=menu-editor,env=production"},
)
```

Usage can then be filtered and grouped by those tags. Percent-encode a `,` or
`=` inside a value. See [Request tags](api-reference.md#request-tags).

## Tools, caching and budgets

- Anthropic's own server tools, such as `code_execution_<date>` and
  `web_search_<date>`, need no change. By default Otari has the provider run
  them where it can, and its own sandbox or search otherwise. The
  `Otari-Code-Execution`, `Otari-Web-Search` and `Otari-Web-Fetch` headers pin
  the choice; see [Who runs a built-in tool](api-reference.md#who-runs-a-built-in-tool).
- `cache_control` works as it does against Anthropic, and cache reads and
  writes are billed at the model's cache prices; see
  [Prompt caching](models.md#prompt-caching).
- When a budget applies, Otari holds a request's worst-case cost before it
  runs, counting its whole `max_tokens`. A large `max_tokens` can therefore be
  refused while some budget is left; set it no higher than the answer needs. See
  [Budgets](budgets.md).

## See also

- [Quickstart](quickstart.md)
- [API reference](api-reference.md)
- [Model providers](model-providers.md)
- [Claude Code](claude-code.md), which uses the same Messages API
