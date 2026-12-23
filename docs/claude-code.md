# Claude Code

Claude Code speaks the Anthropic Messages API, which Otari serves. Point it at
Otari to put its requests under your budgets, usage tracking and traces.

## Quickest way

Install the CLI and run `otari setup`:

```bash
brew install mozilla-ai/tap/otari
otari setup --tool claude-code
```

Your browser opens. Sign in or sign up, then click **Allow access** to approve a
key. Setup stores the key, writes Claude Code's settings for Otari to
`~/.claude/otari.json`, and sends one test request. Then start it through Otari:

```bash
otari claude
```

Each launch refreshes `/model` with [all coding models](setup-coding-tools.md#manage-the-model-picker)
and your personal additions. Use `otari models search <text>` to find more.

Anything after `otari claude` goes to Claude Code unchanged, and a plain
`claude` behaves as before. On Windows, or without Homebrew, see [Set up coding
tools with one command](setup-coding-tools.md). Leave out `--tool` to connect
every supported tool on the machine.

## Set it up by hand

These steps do the same without the CLI.

### Route Claude Code through Otari

1. On the dashboard's **API keys** page, create a key. Under **More options**, set
   **Mismatched `user` field** to **Always accept**. Claude Code puts its own
   telemetry value in that field, and a key left on the default refuses its
   requests with `403`. Spend still goes to the key's user; see
   [Mismatched `user` fields](api-keys.md#mismatched-user-fields).
2. Set the environment and start Claude Code:

   ```bash
   export ANTHROPIC_BASE_URL="https://api.otari.ai/api"
   export ANTHROPIC_AUTH_TOKEN="<your-otari-key>"
   claude
   ```

   Claude Code keeps the model you already use (`/model`, or `model` in its
   settings file). To pick a different one, see
   [Choosing a model](#choosing-a-model).

`ANTHROPIC_BASE_URL` ends in `/api`, not `/api/v1`, because Claude Code adds
`/v1/messages` itself. Accounts in otari.ai's EU region use
`https://eu.api.otari.ai/api`, and a gateway you run uses its own URL plus
`/api`, such as `http://localhost:8000/api`; see
[Base URL](api-reference.md#base-url).

- The same variables can go in the `env` block of Claude Code's settings file.
- `ANTHROPIC_API_KEY` works in place of `ANTHROPIC_AUTH_TOKEN`.
- A workload on Google Cloud, or behind another OpenID Connect issuer, can use
  Claude Code's workload identity instead of a key; see
  [Let a workload use a key without its secret](use-a-key-without-its-secret.md).

## Tag Claude Code traffic

Claude Code can add headers to every request through
`ANTHROPIC_CUSTOM_HEADERS`. Use it to tag a session's spend with `Otari-Tags`,
so one key can split its cost by agent, run or requester:

```bash
nl=$'\n'
ANTHROPIC_CUSTOM_HEADERS="${ANTHROPIC_CUSTOM_HEADERS:+$ANTHROPIC_CUSTOM_HEADERS$nl}Otari-Tags: agent=bug-fix,run=1234" claude
```

The variable holds every custom header, one per line, and a new value replaces
the old one. You may already send headers through it, for a company proxy or
an auth layer, so the command above keeps any value already set and adds the
Otari header on a line of its own, for this one run of `claude`. Exporting
`ANTHROPIC_CUSTOM_HEADERS="Otari-Tags: ..."` instead drops those headers, and
requests can then fail or bypass the proxy. If the existing value comes from
the `env` block of a Claude Code settings file, add the Otari header to that
value after a `\n` escape (the JSON newline), so it reads
`"X-Proxy: 1\nOtari-Tags: agent=bug-fix,run=1234"`, rather than setting the
variable in the shell.

Usage can then be filtered and grouped by those tags. Percent-encode a `,` or
`=` inside a value. See [Request tags](api-reference.md#request-tags).

Two more headers are useful:

- `Otari-Conversation-Id` makes a headless run its own session in the
  dashboard's **Sessions** list, in place of Claude Code's own session id. See
  [Sessions from your own agent](sessions.md#collect-sessions).
- `Otari-Trace-Content: keep` keeps each turn's prompt, tool arguments and, where
  allowed, tool output, if the deployment and the workspace keep content. See
  [Keeping what a span was about](sessions.md#keep-what-a-session-was-about).

To send several, put them in the same value, one per line:

```bash
nl=$'\n'
ANTHROPIC_CUSTOM_HEADERS="${ANTHROPIC_CUSTOM_HEADERS:+$ANTHROPIC_CUSTOM_HEADERS$nl}Otari-Conversation-Id: bug-fix-1234${nl}Otari-Tags: agent=bug-fix,run=1234" claude
```

## Budgets

Claude Code prefixes every `403` with "Failed to authenticate", so a spent
budget reads:

```text
Failed to authenticate. API Error: 403 User 'alice' has exceeded budget limit
```

The key is fine; the text after the prefix is the reason. Claude Code does not
retry it.

Otari holds a request's worst-case cost against the budget before it runs, so a
call can be refused while some budget is left. Claude Code asks for up to 32,000
output tokens on a model it does not know, which is a large hold on an expensive
model. When budgets are small, set `CLAUDE_CODE_MAX_OUTPUT_TOKENS` lower. See
[Budgets](budgets.md).

## Use your workspace's MCP servers

Claude Code does not name Otari's MCP servers in its requests, so Otari adds
them itself: a server a workspace manager has set to
[attach to every request](mcp.md#attached-to-every-request) is offered to Claude
Code beside its own tools, and Otari runs that server's tools for it. Your key
needs the [`mcp:execute` scope](api-keys.md#scopes); nothing else changes in
your Claude Code setup.

When the server uses each person's own account and you have not signed in yet:

1. Ask, for example "check my open Jira tasks".
2. Claude answers with a sign-in link. Check that it starts with your
   deployment's `public_base_url` exactly, without a trailing `/` if it has
   one, followed by `/api/v1/mcp-connections/sign-in#ticket=`, then open it
   within 30 minutes. It works once: if the sign-in does not finish, ask again
   for a new one.
   That address can differ from the one you send requests to; ask your operator
   if you do not know it. The page names the Otari user your account will
   be attached to: check that it is you, continue, and sign in with your own
   account. Keep the link to yourself, and never open one someone else sent you:
   whoever continues through a link connects their account to the user it was
   made for.
3. A page says you are signed in. Go back to Claude Code and ask again.

The second ask runs against your own account. The key you set in
`ANTHROPIC_AUTH_TOKEN` must belong to you for this to work: a key created
without a user gets no link. See
[Connect your account to an MCP server](connect-your-account-to-an-mcp-server.md#connect-from-your-coding-agent-instead).

## Choosing a model

Claude Code names its models bare (`claude-opus-5-5`), and Otari reads such a
name as the model's [catalog id](models.md#catalog-spellings), whether the
catalog writes its version `5-5` or `5.5`, so no alias is needed. An alias of the same name wins, which is how to send it elsewhere.

Setting `ANTHROPIC_MODEL` is optional. Every session that sees the variable
starts on that model instead of the one saved with `/model` or in a settings
file; `/model` still switches it within a session. Put it in a shell profile or
a user-level `env` block only if that is what you want, and if an earlier
version of this guide had you export it, `unset` it and remove it from your
profile to get your saved model back. Use a bare id there too: Claude Code does
not recognize a `provider:model` name such as `anthropic:claude-opus-5-5`, and
on a model it does not know it asks for up to 32,000 output tokens, which Otari
holds against the budget (see [Budgets](#budgets)).

Otari can also serve Claude Code from non-Anthropic models. Keep that setup in a
settings file of its own, such as `~/.claude/otari.json`, so a plain `claude`
keeps yours, in a shell without the variables exported
[above](#route-claude-code-through-otari) (`unset` them first). Use your
region's or your gateway's base URL; see [Base URL](api-reference.md#base-url).

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "https://api.otari.ai/api",
    "ANTHROPIC_MODEL": "z-ai/glm-5.3",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "z-ai/glm-5.3",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "z-ai/glm-5.3",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "z-ai/glm-5.3"
  },
  "modelPicker": {
    "replaceBuiltInOptions": true,
    "options": [
      { "model": "z-ai/glm-5.3", "label": "GLM 5.3" },
      { "model": "moonshotai/kimi-k3.1-pro", "label": "Kimi K3.1 Pro" }
    ]
  }
}
```

Then start Claude Code with it, the key set for that command only, so a later
plain `claude` does not send it to Anthropic:

```bash
ANTHROPIC_AUTH_TOKEN="<your-otari-key>" claude --settings ~/.claude/otari.json
```

- The Opus, Sonnet and Haiku variables name the models that background calls
  and subagents get when they ask for those tiers.
- `modelPicker` lists models in `/model` by the labels you give them.
  `replaceBuiltInOptions` hides Opus, Sonnet and Haiku, which would otherwise
  name whichever model they point at. It needs Claude Code 2.1.242 or later,
  which reads it from user or managed settings or `--settings`, never from a
  project.
- Claude Code cannot list Otari's models itself: its gateway model discovery
  keeps only ids that contain `claude` or `anthropic`. Add a model to
  `modelPicker`, or start a session on it with `--model <id>`.
- Picking a model with Enter in `/model`, or with `/model <id>`, saves it as
  your Claude Code default, which a plain `claude` then sends to Anthropic.
  Press `s` in the picker to keep the pick to the session.

A non-Claude model may lose Anthropic-specific behavior such as extended
thinking, prompt caching or tool semantics. Anthropic's server-side context
editing and auto-mode safeguards do not run there (Claude Code's own compaction
and classifier still do). Test your actual workflow before making one a default.

To list only the open-weight models a key can use, ask the catalog for them:
`GET /api/v1/catalog/models?capability=open_weights`. Each entry's `selectors`
are the names to configure.

Otari serves OpenAI's models through OpenAI's Responses API, so a reasoning
model can call Claude Code's tools with its reasoning on, its reasoning carries
over between turns, and the codex and pro models are reachable; see
[Messages through the Responses API](configuration.md#messages-through-the-responses-api).

## Let Otari choose a subagent's model

The `otari-router` plugin has Otari pick the model of each new Claude Code
subagent that was not given one. A new subagent has no prompt cache yet, so
starting it on a cheaper model costs nothing in cache misses. The plugin works
even when Claude Code's own requests go straight to Anthropic.

Each recommendation is one decision call billed to your key. On otari.ai a
managed router answers. On a gateway you run, an operator sets one up on the
**Subagent router** page; see [Subagent routers](routing.md#subagent-routers).
How Otari decides is in
[Agent model recommendations](routing.md#agent-model-recommendations).

### Install the plugin

In a Claude Code session:

```
/plugin marketplace add mozilla-ai/otari
/plugin install otari-router@otari
```

The install asks for the gateway URL and an API key. The key goes to Claude
Code's secure storage. The URL must be `https` unless the gateway runs on the
same machine. The plugin stays active in every session after that; its
[README](../plugins/otari-router/README.md) has the options and how to update.

Each spawn sent to Otari then leaves a dim line in the transcript naming the
model Otari chose and why. If Otari does not answer, the subagent starts on the
model it would have had anyway, and the line says so. Forks always inherit
their parent's model. A subagent whose spawn request already carries a model
keeps that model and Otari is not asked; this needs plugin version 0.3.0 or
later.

When a subagent Otari chose the model of finishes, the plugin (from version
0.2.0) also sends Otari the models it ran on and its token counts, and no
content. Otari prices those tokens at the model the subagent would have started
on without the recommendation, which is how it works out what the
recommendation saved; see
[Agent model recommendations](routing.md#agent-model-recommendations).

## Send Claude Code sessions to Otari

Otari can record each Claude Code session without routing its model traffic:
every prompt as a turn, with its model requests, tool calls and cost. Claude
Code exports this over OpenTelemetry.

This works on a gateway you run, not on otari.ai today. It needs a
budget-exempt API key holding `telemetry:write`, which only the deployment's
operator can create (see [Create an import key](external-usage.md#create-an-import-key)). To see Claude Code
sessions on otari.ai, [route them through Otari](#route-claude-code-through-otari)
instead.

1. Have the operator create an import key. Traces must be on
   (`OTARI_TRACE_CAPTURE_ENABLED`, the default).
2. Save the variables in a JSON file that Claude Code reads only when you ask
   it to, outside any repository, such as `~/.claude/otari-telemetry.json`,
   with your gateway's URL:

   ```json
   {
     "env": {
       "CLAUDE_CODE_ENABLE_TELEMETRY": "1",
       "CLAUDE_CODE_ENHANCED_TELEMETRY_BETA": "1",
       "OTEL_TRACES_EXPORTER": "otlp",
       "OTEL_LOGS_EXPORTER": "otlp",
       "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf",
       "OTEL_EXPORTER_OTLP_ENDPOINT": "http://localhost:8000/otlp",
       "OTEL_EXPORTER_OTLP_HEADERS": "Authorization=Bearer tk-your-import-key"
     }
   }
   ```

3. Start Claude Code in a project that should report to Otari with
   `claude --settings ~/.claude/otari-telemetry.json`, or add the flag to the
   alias or wrapper you start `claude` with in that project. These variables
   reach Claude Code from managed settings, user settings, a `--settings` file
   or the shell that launches it; it [ignores them in a repository's
   `.claude/settings.json` and
   `.claude/settings.local.json`](https://code.claude.com/docs/en/monitoring-usage),
   because a cloned repository could otherwise turn telemetry on. Passing the
   file is what limits reporting to that project.

4. Run Claude Code, ask for something that uses a tool or two, and open
   **Traces** in the dashboard. A short `claude -p` run can exit before its
   last spans are sent.

| Variables | What they send |
| --- | --- |
| `CLAUDE_CODE_ENABLE_TELEMETRY`, `CLAUDE_CODE_ENHANCED_TELEMETRY_BETA`, `OTEL_TRACES_EXPORTER` | Turns, model requests and tool calls (a Claude Code beta) |
| `OTEL_LOGS_EXPORTER` | Each request's usage, which prices the session; without it there is no cost |
| `OTEL_EXPORTER_OTLP_*` | Where both go: your Otari URL plus `/otlp`, over HTTP (not gRPC), with the key |

These variables override any OpenTelemetry exporter Claude Code already has,
such as one your company uses to monitor Claude Code usage, and for the
sessions you start this way that backend stops receiving data without any
error. Managed settings outrank the `--settings` file, so an `OTEL_` value
your administrator set there wins and this file cannot change it; ask which
exporter applies before you start Claude Code this way. Claude Code merges
`env` across settings files one variable at a time, so a value that only your
user-level file sets still applies. Check the `env` block of
`~/.claude/settings.json` and your shell for `OTEL_` variables first. To send
to both, point Claude Code at an
[OpenTelemetry Collector](https://opentelemetry.io/docs/collector/) that
exports to each backend, with Otari's endpoint and key on its Otari exporter.

If an earlier version of this guide had you put these variables in the `env`
block of `~/.claude/settings.json`, delete the Otari entries from it and keep
any `OTEL_` settings your own exporter needs. A value in that file applies to
every project on the machine, and only the variables the `--settings` file
sets are overridden for one run.

To keep the key out of the settings file, Claude Code's `otelHeadersHelper`
(see its [monitoring docs](https://code.claude.com/docs/en/monitoring-usage))
can replace `OTEL_EXPORTER_OTLP_HEADERS`, in the same file.

By default no span records what it was about (no prompt, command or file path).
To keep that, the deployment needs `OTARI_TRACE_CONTENT_ENABLED=true` and
`OTARI_SECRET_KEY`, and Claude Code must send it, by adding these to the
`env` block of the file from step 2 (project settings ignore them too):

```json
{
  "OTEL_LOG_USER_PROMPTS": "1",
  "OTEL_LOG_TOOL_DETAILS": "1"
}
```

See [Keeping what a span was about](sessions.md#keep-what-a-session-was-about).

Do not both route and export the same session: each turn and its cost would
appear twice.

## Import Claude Code usage without routing

To record only usage and cost, without turns and tools, export just the logs.
The same limit applies: it needs an
[import key](external-usage.md#create-an-import-key), so it works on a gateway
you run, not on otari.ai today.

```bash
export CLAUDE_CODE_ENABLE_TELEMETRY=1
export OTEL_LOGS_EXPORTER=otlp
export OTEL_METRICS_EXPORTER=otlp
export OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf
export OTEL_EXPORTER_OTLP_ENDPOINT="http://localhost:8000/otlp"
export OTEL_EXPORTER_OTLP_HEADERS="Authorization=Bearer tk-your-import-key"
claude
```

The metrics exporter is optional and adds content-free outcome counters.
Imported usage is priced for analytics and never counts toward budgets. Do not
export a session you also route. See
[Import usage from outside Otari](external-usage.md).

## Backfill history from local transcripts

Claude Code keeps one transcript per session under `~/.claude/projects` (or
under `CLAUDE_CONFIG_DIR`, if set). `otari import claude-code` imports them, so
history from before you started routing or exporting gets in too, with
`--before` leaving out the sessions Otari already recorded. It needs an
[import key](external-usage.md#create-an-import-key) (budget-exempt, with
`usage:write`) or the master key, so it works on a gateway you run, not on
otari.ai today.

Install the command on its own with `brew install mozilla-ai/tap/otari`, then:

```bash
export OTARI_URL="http://localhost:8000"   # your gateway's URL

# Preview what is on disk. No credential needed: a dry run sends nothing.
otari import claude-code --dry-run

# Then import it, with the import key. Usage binds to that key's own
# user, so do not pass --user-id here.
export OTARI_API_KEY="tk-your-import-key"
otari import claude-code
```

- `--since 7d` (or an ISO date) reads only recently modified transcripts.
- `--before <date>` imports only calls made before that date, by each call's own
  timestamp. A bare date means midnight UTC.
- Re-running imports only what is new.
- Only token counts and identifiers are read, never prompts, completions or tool
  payloads.
- Usage is read in Anthropic's shape, or in OpenAI's (`prompt_tokens`,
  `completion_tokens`) when a backend behind `ANTHROPIC_BASE_URL` writes that
  instead. A line with no token counts the command can read is skipped, and the
  run prints how many were.
- Each session is labeled `<hostname>:<project>`, so the usage APIs can filter
  usage per repository by session label.
- The first event is sent on its own, so a rejection (an unknown user, a key that
  is not budget-exempt) shows before the rest is uploaded.

To import on someone else's behalf, use the master key with `--user-id`. The
user must already exist. An ordinary API key always imports for its own user.

```bash
export OTARI_MASTER_KEY="your-master-key"
otari import claude-code --user-id alice
```

### Leave out sessions Otari already recorded

A session routed through Otari, or exported to it over OTLP, is already recorded.
An imported copy carries the transcript's own response id, which cannot be
matched to the routed or exported row, so importing it would count the cost
twice. Two filters leave those sessions out:

- `--before <date>`: if you started routing or exporting on a date, pass it. A
  bare date is midnight UTC, so add a time and offset when the switch happened
  during the day. `--since` does not help here: it reads file modification time,
  not when each call was made.

  ```bash
  # Midnight UTC on that date.
  otari import claude-code --before 2026-07-15
  # The exact moment routing started, in a local offset.
  otari import claude-code --before 2026-07-15T08:00:00+09:00
  ```

- `--exclude-project <name or path>`: if you route only some projects, preview
  the scan to list them, then exclude each one. The flag is repeatable, and it
  accepts a directory path too, such as `~/work/acme`.

  ```bash
  otari import claude-code --dry-run
  otari import claude-code --exclude-project work-acme --exclude-project Projects-otari
  ```

  Use each name exactly as `--dry-run` prints it: a bare `otari` matches nothing
  and is ignored, and the run says so. An excluded project suppresses a response
  everywhere: if a reply also appears in a kept project, no copy of it is sent,
  so the result does not depend on which project directory sorts first. That
  holds with `--since` too: an excluded project's transcript it skips is still
  read for its response ids, which is what keeps the suppression independent of
  file modification times. Because those ids are what the guarantee rests on, an
  excluded project's transcript the scan cannot read stops the run before
  anything is sent, naming the file: an unreadable one could hold a response id
  that a kept project's copy would otherwise import as new usage. The same holds
  for an excluded project's directory that the scan cannot list, since every
  transcript under it goes unseen, and for an entry there whose type the scan
  cannot read, since whatever is under such an entry goes unseen too. An entry
  directly under the projects root cannot be named as a project, so while any
  `--exclude-project` is set an unreadable one there stops the run as well: it
  could be the excluded project itself.

A session started from a subdirectory or a workspace worktree is its own
project, so name it separately. The match is exact, because a dash in an encoded
project name is indistinguishable from a path separator.
