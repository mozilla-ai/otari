# Hermes Agent

[Hermes Agent](https://github.com/NousResearch/hermes-agent) is Nous Research's
agent. The [Otari provider plugin](https://github.com/mozilla-ai/hermes-provider-otari)
adds Otari as a model provider, so one Otari key reaches every model your
workspace serves.

## Start through Otari

Use Hermes Agent 0.22.5 or later. Setup installs the Otari provider plugin
if absent. It leaves an existing installation in place.

```bash
otari setup --tool hermes
otari hermes
```

The launcher supplies the key and gateway to this process. It passes
[coding models and personal additions](setup-coding-tools.md#manage-the-model-picker)
to the plugin in `OTARI_MODELS`. Use `otari hermes -m <id>` to choose a model
for one session.

Picker filtering requires **Otari provider plugin 0.2.0 or later**. Setup and
launch warn if the installed version is older or cannot be verified. You can
still start Hermes, but its picker may show the full catalog. Run
`hermes plugins update otari` once the catalog offers a compatible release,
or update a local checkout yourself. Use `otari hermes --list-models` to see
the selection Otari passes to Hermes.

## Set it up by hand

You need Hermes Agent 0.22.5 or later and an Otari API key.

1. Install the plugin:

   ```bash
   hermes plugins install otari
   ```

2. Set your key, replacing `YOUR_OTARI_KEY`, and chat through Otari:

   ```bash
   hermes config set OTARI_API_KEY YOUR_OTARI_KEY
   hermes chat --provider otari -m anthropic:claude-sonnet-4-6
   ```

`hermes model` lists Otari too, with the models your key can use.

## Which gateway

| Gateway | `OTARI_BASE_URL` |
| --- | --- |
| otari.ai | Not needed |
| otari.ai, EU region | `https://eu.api.otari.ai/api/v1` |
| A gateway you run | Its URL plus `/api/v1`, for example `http://localhost:8000/api/v1` |

An EU key sent to the default host gets `421 Misdirected Request`; set the EU
URL.

## Choosing a model

`-m` takes any model your workspace's catalog lists: a `provider:model` id, a
routed id, or the name of a [routing policy](https://docs.otari.ai/reference/gateway/routing). See
[Model format](https://docs.otari.ai/reference/gateway/models#model-format).

Hermes's `--reasoning` level is sent as `reasoning_effort`, with `max` sent as
`xhigh`.

## Sessions

The plugin sends no session id, so each of Hermes's requests is a
[session](sessions.md) of its own. Hermes sends its conversation id only to a
provider you declare yourself with `session_affinity_header`; to group runs into
sessions, declare Otari that way instead, as in
[Agents that send a session id when asked](https://docs.otari.ai/reference/gateway/sessions-reference#agents-that-send-a-session-id-when-asked).

## See also

- [Pydantic AI](pydantic-ai.md)
- [LangChain](langchain.md)
