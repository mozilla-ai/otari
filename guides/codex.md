# Codex

Codex can use Otari as a custom model provider over the Responses API.

## Quickest way

Install the CLI and run `otari setup`:

```bash
brew install mozilla-ai/tap/otari
otari setup --tool codex
```

Your browser opens. Sign in or sign up, then click **Allow access** to approve a
key. Setup stores the key, writes a Codex profile for Otari to
`~/.codex/otari.config.toml`, and sends one test request. Then start it through
Otari:

```bash
otari codex
```

Anything after `otari codex` goes to Codex unchanged, so `otari codex exec "fix
the tests"` works, and a plain `codex` behaves as before. On Windows, or without
Homebrew, see [Set up coding tools with one command](setup-coding-tools.md).
Leave out `--tool` to connect every supported tool on the machine.

## Set it up by hand

These steps do the same without the CLI.

Otari's settings go in a profile file of their own, so your `~/.codex/config.toml`
stays as it is. Started with `--profile <name>`, Codex layers `<name>.config.toml`
from its home directory (`~/.codex` by default) over your user config.

1. Create a key on the dashboard's **API keys** page.
2. Save this as `~/.codex/otari.config.toml` (a new file, not your `config.toml`):

   ```toml
   model_provider = "otari"
   model = "openai:gpt-5.4"

   [model_providers.otari]
   name = "Otari"
   base_url = "https://api.otari.ai/api/v1"
   wire_api = "responses"
   env_key = "OTARI_API_KEY"
   ```

3. Export the key and start Codex with the profile:

   ```bash
   export OTARI_API_KEY="<your-otari-key>"
   codex --profile otari
   ```

A plain `codex` keeps your own provider and model.

- If `otari setup` already wrote `~/.codex/otari.config.toml`, that file holds a
  command that supplies the key, not `OTARI_API_KEY`, and `otari codex` starts
  Codex on it. Saving this snippet over the file replaces the command with
  `env_key`, which `otari codex` does not set, so keep the file and use
  `otari codex`, or save this snippet as `~/.codex/otari-env.config.toml` and
  start Codex with `--profile otari-env`.
- The `export` lasts for the shell you run it in. For later sessions, add that
  line to your shell profile, such as `~/.zshrc`, or export the key in each new
  shell before starting Codex.
- `base_url` must end in `/api/v1`, because Codex adds `/responses`. EU accounts
  use `https://eu.api.otari.ai/api/v1`, and a gateway you run uses its URL plus
  `/api/v1`. See [Base URL](https://docs.otari.ai/reference#base-url).
- `model_provider` must select the custom provider, or Codex keeps using its
  built-in OpenAI provider.

The [Codex configuration reference](https://learn.chatgpt.com/docs/config-file/config-reference)
lists every custom-provider option.

## Make Otari your default provider

To route every Codex session through Otari without `--profile`, copy the two
top-level keys and the `[model_providers.otari]` table from the profile file
above into `~/.codex/config.toml`. Edit that file carefully, because TOML is
strict about where keys go:

- Put `model_provider` and `model` above the first `[table]` header in the file. A
  key written after a header such as `[mcp_servers.foo]` belongs to that table, so
  Codex would not select Otari.
- If the file already sets `model` or `model_provider`, change that line instead of
  adding a second one. A repeated key is a TOML error, and Codex will not start.
- Add the `[model_providers.otari]` table anywhere after the top-level keys. If
  the file already has one, from an earlier version of this guide, change the
  keys inside that table instead: a second table of that name is a TOML error.
- `model` there is the default for every session, so every Codex session then uses
  an Otari model.

To go back, restore your previous `model_provider` and `model` lines.

## Choosing a model

Codex sends `model` unchanged, so write it as Otari spells it, such as
`openai:gpt-5.4` ([Model format](https://docs.otari.ai/reference/gateway/models#model-format)).
[Listing available models](https://docs.otari.ai/reference/gateway/models#listing-available-models) shows which
models your key can use.

Codex works best on a provider with its own Responses API. Other providers are
served by translating each request to a chat completion, which refuses some
features Codex may use, such as tool types other than `function`; see
[Responses on providers without a Responses API](https://docs.otari.ai/reference#responses-on-providers-without-a-responses-api).

To list only the open-weight models, ask the catalog for
`GET /api/v1/catalog/models?capability=open_weights`. Each entry's `selectors`
are the names to configure.

With a Codex version that supports `codex debug models --bundled`, `otari codex`
refreshes the Otari profile's [model picker](setup-coding-tools.md#manage-the-model-picker)
at launch. It reads the installed binary's built-in instructions and hidden
models and supplies Otari IDs, context windows, input types and reasoning
levels. For a CLI without a readable bundled catalog the launcher keeps the
native picker. Use `otari models` and pass `-m <id>` to select a model.

## Web search

Codex sends a search tool even for a prompt that needs no search. When Otari
has a [search backend](https://docs.otari.ai/reference/gateway/tools#web-search), it defaults to automatic routing
for Codex on the Responses API. This works with a hand-written profile and
with `otari codex`.

- With `web_search = "cached"`, a provider that supports the tool receives
  the cached-only request. When Otari would handle it, Otari omits the
  optional tool because its backends run live searches. A required cached
  search fails on that attempt.
- With `web_search = "live"`, each attempt uses native search where supported
  and Otari search otherwise. If `tool_choice` excludes search, Otari skips
  its search backend. If the workspace blocks Otari search, attempts that
  need it are refused even when the prompt could be answered without search.
- With no search backend, Otari forwards the declaration unchanged. If the
  provider rejects it, set `web_search = "disabled"`.

Set `web_search` above the first table in your Codex profile. To enable
live search for a single session, run `codex --profile otari -c 'web_search="live"'`.

Otari recognizes Codex from its `originator` or `User-Agent` header. If a
wrapper replaces both, request automatic routing explicitly inside the existing
`[model_providers.otari]` table. Use this with live search, since Otari cannot
omit a cached-only tool for an unidentified client.

```toml
http_headers = { "Otari-Web-Search" = "auto" }
```

Use `"provider"` to keep search with the upstream provider or `"otari"` to
run it on Otari. [Workspace pins and deployment interception](https://docs.otari.ai/reference/gateway/tools#web-search-interception)
still apply.

## Troubleshooting

- Start Codex with `--profile otari`, or set `model_provider = "otari"` in your
  user-level config. Codex ignores `model_provider` in a project-level config.
- Codex does not start, or still uses its own provider, after an edit to
  `config.toml`: look for a second `model`, `model_provider` or
  `[model_providers.otari]` entry, or a key written below a `[table]` header. See
  [Make Otari your default provider](#make-otari-your-default-provider).
- Include `/api/v1` in `base_url`.
- Start a new Codex session after changing the provider.
- Set provider credentials and pricing in Otari, not in Codex.
- If the provider rejects hosted `web_search`, freeform `apply_patch`, or
  `reasoning_effort`, try `OTARI_CODEX_CHAT_ONLY=1 otari codex`. This disables
  hosted search and removes freeform tools and reasoning presets from the
  launch profile, including hidden models selected with `-m`. Codex can
  still edit files through shell commands. This requires a Codex version with
  a readable model catalog. For search alone, use
  `otari codex -c 'web_search="disabled"'`.
- Codex Plan mode sets its own reasoning effort. In chat-only mode the launcher
  sends `Otari-Omit-Reasoning-Effort: true`, so Otari removes the effort before
  calling the provider, including any effort set explicitly in Codex. For a
  manual profile, add `http_headers = { "Otari-Omit-Reasoning-Effort" = "true" }`
  under `[model_providers.otari]` or add that key to the existing headers.
  If you run multiple gateway instances with shared idempotency records,
  upgrade them all before enabling the header. A retry sent to a different
  version can return HTTP 422 because older versions ignore the header.
  During a rollback, keep an upgraded gateway available for retries with
  the original header and key until those records expire. A new key can
  cause another provider call and charge.
- Otari translates namespaced functions for Chat Completions providers.
  For custom tools or other unsupported Responses features, choose a provider
  with native support.

## Import Codex usage without routing

Codex can export the usage of sessions that go straight to OpenAI. This needs an
[import key](external-usage.md#create-an-import-key), budget-exempt and holding
`telemetry:write`, which only a deployment's operator can create, so it works on
a gateway you run, not on otari.ai today. See
[Enforcement boundary](https://docs.otari.ai/reference/gateway/external-usage-reference#enforcement-boundary).

Add the logs exporter to `~/.codex/config.toml`, with your gateway's URL and the
full logs path:

```toml
[otel]
environment = "otari"
log_user_prompt = false
exporter = { otlp-http = { endpoint = "http://localhost:8000/otlp/v1/logs", protocol = "binary", headers = { "Authorization" = "Bearer tk-your-import-key" } } }
```

If the file already has an `[otel]` table, merge these keys into it instead of
adding a second one.

- `binary` sends protobuf; `json` also works. gRPC does not.
- `log_user_prompt = false` keeps prompts out of the export. Otari does not
  store them either way.

Imported usage never counts toward budgets. Do not export a session you also
route, or its cost appears twice. See
[Import usage from outside Otari](external-usage.md).

## See also

- [Models](https://docs.otari.ai/reference/gateway/models)
- [Use with a ChatGPT subscription](https://docs.otari.ai/self-hosting/providers/chatgpt-subscription)
