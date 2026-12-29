# Budget enforcement

How Otari enforces a budget: the forms, the limits, how holds are taken and
settled, and what a refusal carries. 

[Budgets](budgets.md) explains scopes and
periods, and [Set a budget and ceiling](set-a-budget-and-ceiling.md) sets one up
in the dashboard.

Otari checks budgets before dispatch and reconciles actual cost afterwards.

## Budget forms

- A **per-user budget** limits each attached user independently.
- A **scoped budget** (a spend ceiling) limits an organization, workspace,
  membership or API key, optionally for one provider only.

A request must fit every budget that applies to it. A routing fallback to
another provider must also pass that provider's budgets; see
[Routing](routing.md#what-is-billed-and-what-the-caller-sees).

## What a budget limits

Each field is optional and unlimited when unset:

| Field | Limits | Over |
| --- | --- | --- |
| `max_budget` | Spend in USD | The budget's period |
| `token_limit` | Total tokens | The budget's period |
| `request_limit` | Requests | The budget's period |
| `rpm_limit` | Requests, per user | One minute |
| `tpm_limit` | Tokens, per user | One minute |

A request must have room on every axis the budget caps. It counts as one request
when admitted. A model priced at zero spends no dollars, so it is admitted when
no dollars are left, but it still spends tokens and one request, and a priced
tool it calls must fit the dollar cap.

## Holds and settlement

Spend and tokens are held at an upper bound before dispatch and settled to the
measured figures afterwards. Only the unused part of an over-estimate is
released.

The hold is what the provider can bill the request at most:

- **Input:** everything the request sends that the provider bills as input, at
  roughly four characters per token. That is the messages (`input` on
  Responses) and also the system prompt or `instructions`, the tool definitions,
  `tool_choice`, and a response schema (`response_format`, Responses' `text`,
  Messages' `output_format` or `output_config`). An image sent inline as base64
  counts as 6,000 characters (about 1,500 tokens) however long its encoding,
  since providers bill an image by its size in pixels rather than its bytes. An
  audio clip counts at its encoded length, because providers bill it by its
  duration rather than by a per-clip cost, and so does a file such as a PDF.
- **Output:** the request's output token limit (`max_tokens` or
  `max_completion_tokens` on Chat Completions, `max_output_tokens` on Responses,
  `max_tokens` on Messages), capped at the model's own output limit. A request
  that sets none can be written up to the model's own limit, so that is what it
  holds, as models.dev lists it for the model. Otari does not send that limit
  upstream, so the answer is not cut short. Only where the catalog does not know
  the model's limit does the hold fall back to
  `budget_estimate_default_output_tokens` (1024 by default), an estimate the
  model can write past.
- **Stored context:** a Responses turn that continues state the provider
  stored (`previous_response_id`, `conversation`, or a stored `prompt`) is billed
  that state as input, though the request does not carry it. Such a turn holds
  the model's whole context window as input, or
  `budget_estimate_stored_context_tokens` (128,000 by default) where the catalog
  does not know the window.

A Chat Completions request with `n` above 1 holds that output limit once for
each choice, and its input once. A request with `max_tokens: 8192` holds the
price of 8192 output tokens however few the model writes, so a user near the cap
is refused once that hold no longer fits. A client that sends a realistic output
limit keeps more of its allowance usable near the cap: a request that sets none
holds the model's whole output limit, which on a large model can be more than a
small budget has left, and the refusal names the output tokens it assumed.

The input side is an estimate, so a request can settle a little past its hold
(and its budget past the cap) when the input tokenizes heavier than assumed.
Tool definitions an MCP server contributes are not known when the request is
admitted, so the first round's hold leaves them out; every later round holds
them, as below.

A request that runs Otari's tools is a loop of model calls, each billed, and each
resending the whole conversation so far. The hold above covers the loop's first
round and its output limit. Every later round grows the hold by its own prompt
before it is sent: the whole request it carries (the conversation, a system
prompt or instructions, and the tools), at the same four characters per token,
with inline images and audio at the same allowance and in the same positions:
only a content block's payload takes the allowance, so a data URL's header, an
image inside a tool call's input and a tool's schema keep their length.
It grows it by what the round before wrote too, at the output rate, so the hold
is always the output written so far plus one output limit for the round being
sent. A round whose provider reported no usage is held at the output allowance
admission holds: the request's own limit, or the model's when it sets none. A round on a free or unpriced model holds its tokens alone. A round the budget
cannot hold is sent as the loop's last: it offers none of Otari's tools and asks
the model to answer from what it already has, and it may settle past the budget.
The model can answer from those results; if it calls one of Otari's tools in
that round anyway, the request fails as one past `max_tool_iterations` does.

Holds are priced at the rules of the model's price the request meets before the
call: estimated context, requested tier, image size, video resolution and start
time. Settlement prices the call at the rules it actually met, including the
tier the provider reports, so a request served at a dearer tier can settle above
its hold; see [Overrides and multipliers](configuration.md#overrides-and-multipliers).

### Endpoints without a token estimate

Embeddings, rerank and the other pass-through routes hold no tokens. They are
refused once a token cap is exhausted, so requests already in flight can pass
it. In dollars each holds what it can measure before the call:

| Endpoint | Dollar hold |
| --- | --- |
| Image generation | The images asked for, at the `size` asked for |
| Speech | The characters of its input |
| Moderations | One request |
| Transcription | Nothing (the audio's length is not read) |

See [Each endpoint in its unit](configuration.md#each-endpoint-in-its-unit).

### Concurrent requests

Each admitted request keeps its hold until it settles. A new request is admitted
only while recorded spend, every hold in flight and its own hold together fit
under the cap, checked in one conditional update so two requests cannot both
take the last of it. Scoped ceilings hold the same way, so a key's ceiling bounds
all of its end users' in-flight requests together.

A hold left by a crashed request is returned after `budget_reservation_ttl_sec`
(15 minutes by default); see [Budget enforcement](configuration.md#budget-enforcement).

### A stream the client leaves

What a stream the client leaves is billed depends on the model, as models.dev
describes it:

- **A reasoning model, or a model models.dev does not describe.** The provider
  bills reasoning it never streams, and reports what it billed only in the
  stream's last chunk. So Otari keeps reading the stream after the client
  leaves, for up to `stream_abandoned_usage_wait_seconds` (60 by default),
  sends nothing it reads anywhere, and bills the usage the provider reports.
  Stopping such a stream therefore costs the whole answer the provider wrote,
  not just the part the client saw. When that usage does not arrive in time,
  the request settles at its hold under the `estimate` and `fail` policies: its
  prompt and its whole output limit, priced as admission priced it, or what the
  provider reported where that costs more. The usage row records only the
  tokens the provider reported. Until it settles, the request keeps its hold
  and its concurrency slot.
- **A model that does not reason.** Otari closes the stream at once and bills
  the provider's reported usage or an estimate from the prompt and the text
  already streamed.
- **A request that runs Otari's tools.** The stream is closed at once, since
  reading on would run tools for a client that has gone, and under `estimate`
  and `fail` the request settles at its hold, or at the rounds the provider
  answered where they cost more.

A model priced per request is charged its rate in every case. See
[Cost of a failed or interrupted request](api-reference.md#cost-of-a-failed-or-interrupted-request).

## Per-minute limits

`rpm_limit` and `tpm_limit` count what each request used: a request is admitted
while the user's current minute is under the limit. They apply to a user's own
budget on chat completions, messages, responses and search, not to a scoped
ceiling. A refusal is a 429 naming the rule `budget`. A self-hosted deployment
chooses where they are counted; see
[Budget enforcement](configuration.md#budget-enforcement).

## Periods and exemptions

Scoped budgets use either a UTC calendar boundary (daily, weekly from Monday,
monthly from the first) or a rolling duration. A key marked **Exempt from
budget** (`exclude_from_budget`) logs its cost without enforcement. A self-hosted
deployment can turn enforcement off entirely; see
[Budget enforcement](configuration.md#budget-enforcement).

## Imported usage, batches and video

These are settled after the fact, so do not treat them as a hard real-time cap:

- **Imported usage** never counts toward a budget; see
  [Import usage from outside Otari](external-usage.md).
- **Batches** settle dollars only. A batch counts as the one request that created
  it and adds no tokens to a token cap, however many prompts it carried. Cap
  batch-heavy workloads in dollars, not tokens. Because a batch is priced only
  when its results are read, one whose model has no price is refused at
  creation with a 402 (`pricing_required`) while `require_pricing` is on.
- **Attachment descriptions** (the vision side-call for an attachment) settle
  dollars only.
- **Calls to a memory provider** Otari does not run settle dollars only, on the
  user's budget and every ceiling that caps all providers, when the call's usage
  row is written. They hold nothing first, so a caller can pass a cap by the
  calls in flight when it ran out; after that the provider is not called for it
  until the budget resets. See
  [Agent memory](memory.md#what-calls-to-a-provider-cost).
- **Video jobs** reserve the video's length at the model's per-second price when
  the job starts, and settle in dollars once the provider reports the job
  complete.

## Refusals

A refusal is a 403 with `Otari-Error-Code: budget_exceeded`.
`Otari-Budget-Scope` names the budget that refused: `user`, or the ceiling's
scope. The `detail` distinguishes two cases:

- A spent budget: `... has exceeded budget limit`.
- A hold larger than what remains, even if nothing is spent yet:
  `User 'alice' has $0.0015 of budget remaining, less than this request's
  estimated cost of $0.01025`. Where the model charges for output, the detail
  names the output limit it priced, so a lower limit may let the request fit.

On a service key, a refusal by the end user's own budget names the end user as
the request did (`End user 'alice'`), not by Otari's internal id, and carries it
as `end_user` in the body; see [End users](end-users.md).

### `Retry-After`

When the refusing budget resets, the refusal carries `Retry-After`: the whole
seconds, rounded up, until its current window ends (the next UTC midnight, ISO
week or month for a calendar budget, or the end of the rolling period). Where
several budgets apply, it is the window of the one that refused.

A budget with no period sends no `Retry-After`, and neither does a refusal of a
hold larger than the whole cap, since a fresh window would refuse it too.

See [Error codes](api-reference.md#error-codes).
