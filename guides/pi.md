# pi

[pi](https://pi.dev) is a minimal terminal coding agent. The
[pi-otari](https://github.com/mozilla-ai/pi-otari) extension adds Otari as a
provider, so pi can use every model your workspace serves, with its budgets,
routing and usage tracking.

Launch with `otari pi` for [all coding models](setup-coding-tools.md#manage-the-model-picker)
and personal additions. The launcher sets `OTARI_MODELS_ONLY=1` for the
pi-otari extension to limit picker visibility without trimming the discovery
cache. An explicit `OTARI_MODELS` overrides the launcher's selection.

Filtering requires pi-otari 0.11.0 or later. Run `otari setup --tool pi` to
update an older unpinned npm installation. If you pinned a version or manage
the extension yourself, update it in Pi. Older copies can still show the
full catalog. Launching `otari pi` never updates packages.

## Quickest way

pi must already be installed; setup skips it otherwise. Install the CLI and run `otari setup`:

```bash
brew install mozilla-ai/tap/otari
otari setup --tool pi
```

Your browser opens. Sign in or sign up, then click **Allow access** to approve a
key. Setup stores the key, installs the pi-otari extension in pi if it is
missing, and sends one test request. Then start it through Otari:

```bash
otari pi
```

`otari pi` hands pi this machine's key but does not choose a model, so in pi run
`/model` and pick an `otari` model. A key you saved in pi with `/login otari`
takes precedence and Pi handles discovery for that login. Run `/logout otari` to use the machine's key and Otari picker. On the EU region
or your own gateway, pass `--url` to `otari setup`; see
[Set up coding tools with one command](setup-coding-tools.md). On Windows, or without Homebrew, see
[Set up coding tools with one command](setup-coding-tools.md). Leave out
`--tool` to connect every supported tool on the machine.

## Set it up by hand

These steps do the same without the CLI.

You need pi 0.81.0 or newer, pi-otari 0.7.0 or newer for region selection at
login, and an Otari API key.

1. Install the extension:

   ```bash
   pi install npm:@mozilla-ai/pi-otari
   ```

2. Start `pi` and run `/login otari`. Pick where your workspace lives, either
   otari.ai, otari.ai's EU region, or a gateway you run, then paste your API key
   at the prompt, which is kept out of the chat. The extension checks the key
   against that deployment before saving it, so a wrong key fails at login
   instead of on the first request, and a key that belongs to the other otari.ai
   region switches to it.
3. Run `/scoped-models`, search for `otari`, enable the models you want, and press
   Ctrl+S.
4. Run `/model` and pick an `otari` model. The status line shows
   `Otari → <model-id>`, and you prompt as usual.

The model list comes from your workspace and is cached; opening `/model` refreshes
it after you change models in Otari.

## On a gateway you run

Point the extension at your gateway's URL plus `/api/v1` before starting pi, then
log in as above and pick **Your own gateway…**:

```bash
export OTARI_BASE_URL=http://localhost:8000/api/v1
pi
```

An otari.ai workspace needs no `OTARI_BASE_URL`: pick its region at login and the
extension keeps it with the key ([Base URL](https://docs.otari.ai/reference#base-url)). For CI
and containers, set `OTARI_API_KEY`, and `OTARI_BASE_URL` too unless the
deployment is otari.ai in the United States: the EU region's URL, or the one
your gateway serves.

## What else it does

- **Sessions.** Each request carries pi's session id, so a run shows as one
  [session](sessions.md).
- **Web search and fetch.** Otari's [built-in tools](https://docs.otari.ai/reference/gateway/tools) are offered to the
  model where the deployment runs them. `OTARI_WEB_SEARCH=off` and
  `OTARI_WEB_FETCH=off` turn them off.
- **Private inference.** A model your workspace serves through
  [Tinfoil](private-inference-with-tinfoil.md) appears in `/model` as a model of
  its own, such as `tinfoil:gpt-oss-120b`, marked `TEE` in the list and the
  status line. Picking it has the extension verify the enclave and encrypt each
  request for it, so Otari budgets and meters the request without reading it;
  pi's own tools work as with any model, and their results travel encrypted. A
  gateway that does not list private offerings still takes one in
  `OTARI_MODELS`, such as `OTARI_MODELS=tinfoil:gpt-oss-120b`. See
  [Private inference](https://github.com/mozilla-ai/pi-otari#private-inference)
  in the pi-otari README. It needs pi-otari 0.8.0 or newer, which reaches a
  model named in `OTARI_MODELS`, and 0.9.0 or newer to list them in `/model`;
  Tinfoil's SDK needs Node.js 22.23.4 or a later 22.x, 24.22.1 or a later
  24.x, or 26.12.1 or newer.
- **Subagent routing.** With [pi-subagents](https://github.com/nicobailon/pi-subagents)
  installed, Otari can pick the model each new subagent runs on; see
  [Subagent routers](https://docs.otari.ai/reference/gateway/routing#subagent-routers). It needs pi 0.99.0 or newer
  and a gateway with a subagent router configured, and is off until you turn it
  on in pi's settings, where you also name the candidate models, at least two,
  by the ids `/model` shows in pi. When a routed subagent ends, the extension reports the
  tokens it consumed, and the **Savings** tab of the dashboard's Routing page
  counts what the recommendation saved. That needs a pi-otari release newer
  than 0.8.0: an older one reports nothing, so its routed subagents show a cost
  and no saving. A subagent started in the background is
  reported when its run ends, unless pi closed first. One that would have
  started on a model outside Otari is counted with no saving, unless Otari
  lists a model by that same id.
- **Guardrails.** With the `otari` CLI on `PATH`, pi checks the rules in the
  repository's `.otari/guardrails.yml` before each `bash`, `read`, `edit` and
  `write` call, and when the agent is about to stop. An edit or read outside
  the session's repository is checked against the target's repository, and one
  reached through a symlinked directory against the repository holding the link. If
  `otari` cannot run or times out, the call is allowed with a warning; see
  [Guardrails](https://github.com/mozilla-ai/pi-otari#guardrails) in the
  extension's README.
- **Read your usage.** pi can also answer questions about your spend, requests
  and budgets through Otari's MCP server; see
  [Read Otari from your agent](read-otari-from-your-agent.md).

Every setting and the troubleshooting list are in the
[pi-otari README](https://github.com/mozilla-ai/pi-otari#readme).

## See also

- [oh-my-pi](oh-my-pi.md)
- [Claude Code](claude-code.md)
- [opencode](opencode.md)
