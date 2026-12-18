# opencode

[opencode](https://opencode.ai) can use any OpenAI-compatible backend as a
provider, including Otari.

## Quickest way

Install the CLI and run `otari setup`:

```bash
brew install mozilla-ai/tap/otari
otari setup --tool opencode
```

Your browser opens. Sign in or sign up, then click **Allow access** to approve a
key. Setup stores the key, writes OpenCode's configuration for Otari to
`~/.config/otari/opencode.json`, and sends one test request. Then start it
through Otari:

```bash
otari opencode
```

On Windows, or without Homebrew, see [Set up coding tools with one
command](setup-coding-tools.md). Leave out `--tool` to connect every supported
tool on the machine.

## How new models appear

Each time you run `otari opencode`, Otari asks `GET /api/v1/models` what your
key can use and refreshes the Otari provider file. Restart through Otari to
pick up a new model. No plugin or repeat setup is needed. To check the list,
run `otari opencode models` and look for names starting with `otari/`.

The picker includes all [coding models](setup-coding-tools.md#manage-the-model-picker).
Run `otari models search TEXT` and `otari models add ID` to include another
model, or `otari models --all` for the full eligible catalog. Your setup default
stays first while available. Pass `--model otari/<id>` to choose another model
for one session.

When the gateway supplies them, the file includes context and output limits,
tool and reasoning support, input and output types, and token prices including
cache rates. OpenCode's cost display is an estimate. It can represent a
200,000-token price threshold. Otari omits prices for other tier schedules
and non-token units. Check Usage in Otari for actual charges.

If the gateway is temporarily unreachable, the launcher warns you and can
reuse the last complete file for the same gateway and key. A rejected key or
an empty chat catalog stops the launch. Each session reads a separate copy
of its configuration, so a one-time model choice stays in that session.
`otari logout` removes the generated files.

On OpenCode 2, the launcher uses `--standalone` for local sessions so an
already running service cannot reuse an old configuration. An explicit
`--server` selects that server's settings. A plain `opencode` uses your own
settings and does not refresh the Otari file.

## Moving from a discovery plugin

If extra models reappear, check whether `opencode-models-discovery` also
loads the Otari catalog. To let Otari manage its own picker, set the following
value to `false` in your OpenCode configuration. Keep discovery enabled for
other providers that use it.

- OpenCode 1 uses `provider.otari.options.modelsDiscovery.enabled`.
- OpenCode 2 uses `providers.otari.settings.modelsDiscovery.enabled`.

If you installed `otari-metadata.js` to fill in missing prices and limits,
review it and move it outside the plugin directory if it duplicates Otari's
metadata. Check any manually added Otari models you want to keep and use
`otari models add ID` to include them in the managed picker.

Setup and launch check your OpenCode user settings and custom
`OPENCODE_CONFIG_DIR` for these conflicts. They leave your files unchanged.
Check project settings separately. Restart with `otari opencode models` to
verify the result.

## Set it up by hand

The dashboard generates a snapshot for OpenCode 2. Choose **Use OpenCode 1 config**
if you use version 1 so the picker hides unsupported reasoning levels.
A restricted key may have access to fewer models. Copy the block again when
the catalog changes, or maintain a short list yourself.

1. Create a key on the dashboard's **API keys** page.
2. Add Otari as a provider in your `opencode.jsonc`:

   ```jsonc
   {
     "provider": {
       "otari": {
         "npm": "@ai-sdk/openai-compatible",
         "name": "Otari",
         "options": {
           "baseURL": "https://api.otari.ai/api/v1",
           "apiKey": "{env:OTARI_API_KEY}"
         },
         "models": {
           "z-ai/glm-5.3": {}
         }
       }
     }
   }
   ```

3. Export the key and run opencode with a model:

   ```bash
   export OTARI_API_KEY=<your-otari-key>
   opencode --model otari/z-ai/glm-5.3
   ```

On OpenCode 2, use `opencode --standalone --model otari/z-ai/glm-5.3` so
the session picks up the exported key.

`models` lists the models opencode offers from this provider, keyed by the name
after `otari/`. A provider with none is not loaded, and opencode answers
`Provider not found: otari`. `baseURL` ends in `/api/v1`; opencode adds
`/chat/completions` itself. EU
accounts use `https://eu.api.otari.ai/api/v1`, and a gateway you run uses its
URL plus `/api/v1`. See [Base URL](https://docs.otari.ai/reference#base-url).

## Choosing a model

opencode names a model `<provider id>/<model>`, and everything after `otari/`
goes to Otari unchanged, so write it as Otari spells it. For manual setup,
add that part as a key under `models` before using it.

- On otari.ai, a catalog id such as `otari/deepseek/deepseek-v4.1-flash` lets
  Otari choose the provider, and
  `otari/anthropic:claude-sonnet-4-6` pins one.
- On your own gateway, use `provider:model` for a provider it has, such as
  `otari/openai:gpt-4o`.

See [Model format](https://docs.otari.ai/reference/gateway/models#model-format) and
[Listing available models](https://docs.otari.ai/reference/gateway/models#listing-available-models).

To list only the open-weight models a key can use, ask the catalog for them:
`GET /api/v1/catalog/models?capability=open_weights`. Each entry's `selectors`
are the names to configure.

## See also

- [Claude Code](claude-code.md)
- [Codex](codex.md)
