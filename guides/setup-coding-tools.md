# Set up coding tools with one command

`otari setup` connects the coding tools on a machine to Otari. It works with
Claude Code, Codex, OpenCode, pi and Hermes. You sign in or sign up in the browser and
approve a key, and the command does the rest: it stores the key, writes a
settings file for each tool it finds, and sends one test request.

It works on a gateway whose operator has
[registered the otari CLI](https://docs.otari.ai/self-hosting/oauth-apps#register-the-otari-cli). On otari.ai
that is already done.

## Install and run it

On macOS and Linux, install the CLI with Homebrew and run setup:

```bash
brew install mozilla-ai/tap/otari
otari setup
```

Windows has no Homebrew, and neither does every Linux machine. Install the CLI
from PyPI with [uv](https://docs.astral.sh/uv/) and run setup:

```powershell
uv tool install otari-cli
otari setup
```

[pipx](https://pipx.pypa.io/) works too, with `pipx install otari-cli`; it needs
Python 3.13 or newer, which uv fetches for you. Both also work on macOS and
Linux. To install a release other than the latest, name it, as in
`uv tool install otari-cli==X.Y.Z`. If you installed the CLI from the git
address or a release archive before, run `uv tool uninstall otari-agent` first.

`otari --version` confirms the install. Run `otari` with no command to see
whether this machine is connected.

On otari.ai's EU region, or on a gateway you host yourself, name its address:

```bash
otari setup --url https://eu.api.otari.ai
otari setup --url https://your-gateway.example
```

The dashboard's first-request page shows the same command, with the right
`--url` already in it, under **Connect your coding agent**.

## What setup does

1. **Opens your browser.** Sign in or sign up, review the key's spending limit
   and lifetime, and click **Allow access**. Setup waits up to 15 minutes for
   you. Nothing is created until you approve.
2. **Asks which tools to configure.** In a terminal, it shows a checklist of the
   coding tools it found, all on. Turn off the ones you do not want (arrows to
   move, space to toggle, enter to confirm); only the ones left on are changed.
   Canceling keeps your working key and tool settings. On a first connection,
   Otari saves the approved key so you can run `otari setup` again without
   another approval.
   To skip the checklist, name the tools with `--tool`, for example
   `otari setup --tool claude-code --tool codex`.
3. **Checks which models the key can use.** Normally, a replacement key
   takes effect when setup saves its matching tool settings. If the stored key
   is invalid and you cancel the checklist after approving its replacement,
   Otari saves the new key and leaves the tool settings unchanged.
4. **Writes the tool files.** One settings file for each of Claude Code, Codex
   and OpenCode. It installs the pi-otari extension for pi and the Otari
   provider plugin for [Hermes](hermes.md).
5. **Installs the Set up Otari skill** in Claude Code, Codex, OpenCode and pi, so an agent there can run
   these commands next time you ask about Otari. Setup saves the key in the
   macOS Keychain or an owner-only file (see [The files it writes](#the-files-it-writes)).
6. **Sends one test request** to the model the tools start on, and prints the
   reply and its cost.

If a limit increase or routing approval replaces your key, launch each tool
through Otari while online to save a fresh model list for that key. In pi,
first run `/logout otari` if you have a separate Otari login saved there.

The key has no spending limit unless you set one, and it expires in 30 days.
`--limit` and `--expiration` only suggest values: you can change both on the
approval page. To suggest a limit up front, run `otari setup --limit 20` (in
USD).

Your own settings for those tools are not changed, so a plain `claude` or `codex`
behaves as before. Pi and Hermes load Otari through plugins. Setup installs
missing plugins. No settings file holds the key.

Running `otari setup` again keeps a stored key that still works and says it checked it just now,
then rewrites the tool files and sends the test request again. It asks for
nothing in the browser.

## Start a tool

```bash
otari claude
otari codex
otari opencode
otari pi
otari hermes
```

Each starts the tool through Otari. Anything after the command name goes to the
tool unchanged, so `otari codex exec "fix the tests"` works, and so does
`otari claude --model anthropic:claude-sonnet-4-6`.

A launcher refuses to start when the key's limit is used up, exiting with 7 and
"Raise it: otari limit <usd>".

## Manage the model picker

Each launch through Otari refreshes the coding models your key can use.
The picker includes every matching release and variant in catalog order.
Your saved starting model stays first while it is selected and available, with
one exception under [Choose the model](#choose-the-model).
A running session keeps its list.

Otari recognizes DeepSeek V4, GLM 5, Kimi K3 and MiniMax M3, plus model
names with a `code`, `coder`, `codex`, `codestral` or `devstral` segment.
New versions in these lines appear automatically. Other chat models, including
new families and custom aliases, are available through `otari models`.
Private-only offerings and non-chat models stay out of these pickers.

```bash
otari models                         # Show your selection
otari models search gpt-oss           # Search all eligible IDs
otari models add openai/gpt-oss-120b
otari models remove openai/gpt-oss-120b
otari models --browse                # Inspect all eligible IDs
otari models --all                   # Show all eligible chat models
otari models --coding                # Return to coding models and additions
```

Changes apply on the next launch. An addition stays on this machine for this
gateway, even when you repeat setup. Removing an addition leaves a coding
model visible. Switching gateways or logging out clears these preferences.
If you upgrade from a version without picker preferences, your previous
starting model stays selected as a personal addition if it needs one.
A key restriction always wins.

If your key serves only other chat models, none of them on your own provider key, run `otari models --browse` after
connecting, then `otari setup --model <id>` to finish configuring your tools.
Choosing a model this way also adds it to your picker.

If discovery is temporarily unavailable, Otari can reuse the last selection
verified for this gateway and key. After an upgrade, run setup or launch
online once to establish that fallback. An empty or denied list clears it.
The tools still need a working gateway for requests.

If Codex cannot report its picker format, Otari can reuse verified Codex
settings to rebuild the picker from the models your key can access now.
If there are no compatible saved settings, retry when Codex responds.

If pi has its own saved Otari login, it uses that login and skips Otari's
model selection and subagent routing candidates. This leaves the machine
key's saved list unchanged. Run `/logout otari` in pi, then restart with
`otari pi` to use the machine key. With that key, an explicit `OTARI_MODELS`
overrides the selection. Otherwise Otari includes configured subagent
routing candidates.

Hermes needs the Otari provider
plugin version 0.2.0 or later for picker filtering. To upgrade an older
installation, run `hermes plugins update otari`. A dashboard snippet is a snapshot of
the workspace. A restricted key can have fewer models. Use `otari setup`
for automatic updates and personal additions.

## Run it from a coding agent

When `otari setup` runs with standard output that is not a terminal, as in a
coding agent's shell, it prints the approval link at once and returns with exit
code 0. The line after the link says: "Approve this in the browser. Setup
finishes in the background; run `otari status` to see when it is done (the link
works for 15 minutes)." The rest of setup finishes in a detached process.

Approve the link, then run `otari status` to see the result. While an approval is
pending it shows the same link, and afterwards it shows whether setup finished,
or why it did not and which command to run next. In `--json`, a pending approval
is `{"ok": false, "reason": "pending"}`. `otari status` exits 1 while it is pending,
so a script should keep polling while the reason is `pending`, not test the exit
code. `--wait` waits in
the foreground, which is the default when standard output is a terminal;
`--no-wait` prints the link and returns, which is the default when it is not.

The dashboard's first-request page has an **Agent** tab beside **Terminal**. It
copies a prompt that has your agent run the same command, show you the approval
link and wait until `otari status` says connected.

## Choose the model

```bash
otari setup --model z-ai/glm-5.3
```

sets the model the tools start on. Without it, a first setup starts them on a
model your organization's [own provider key](model-providers.md) serves, when it
has one, so they work without funds or a plan. If the test request is refused for
insufficient funds and you did not pass `--model`, setup switches the tools to
such a model and tests again. Without a provider key of your own, the tools
start on the newest DeepSeek V4 Flash your workspace serves, a low-cost open-weight
model, or else on another coding model. To change the starting model later, pass `--model` to a
launcher, or run `otari setup --model <id>` again. The dashboard's Models page
lists every model your workspace serves. `otari opencode models` refreshes the
catalog for your key and lists the selected models. Look for the `otari/`
prefix. [OpenCode](opencode.md#how-new-models-appear) also picks up changes
to prices, token limits and capabilities each time you start it through Otari.

If an earlier setup started your tools on `alibaba/qwen3-coder-30b-a3b-instruct`
and you did not choose it, the next launch or setup moves them to the default
above and says so once. To stay on it, run
`otari setup --model alibaba/qwen3-coder-30b-a3b-instruct`.

## Check the connection

```bash
otari status
otari status --json
```

shows whether you are connected, the key's limit, what is left on it, what it
spent and when it expires. It makes no paid request. It exits with 1 when you are
not connected, including while an approval is pending or a background setup is
still running, 5 when Otari is unreachable, and 7 when the limit is used up or
the last setup or limit change failed for insufficient funds, so a script can
test it. Status does not check the current balance, so an account that runs out
of funds later can still exit 0. A background setup or limit
raise that ended badly also makes it fail, with that run's code (3 when the
approval was denied, 4 when it timed out), until the next setup or limit change
succeeds.

A new account without credit or a plan gets a
[free first turn](billing.md#your-free-first-turn): one request, and up to 2
follow-ups that send back a tool's result within 5 minutes. Otari answers it
with a model of its own choosing, so the test request can be answered by a
different model than the one your tools start on. The gateway marks that answer
with an `Otari-Sponsored: true` response header, and when setup sees it, it says
so and that your account needs funds or a plan before your tools' own model
works. A gateway that does not send the header gets no such notice. Setup still
succeeds. An account that already used its free first turn connects, then
fails its test request for insufficient funds: `otari status` still says
Connected and shows where to add funds, and its next step is to add funds and
run `otari setup` again.

## Set a limit

```bash
otari limit
otari limit 20
```

With no amount, `otari limit` prints the limit and what is left. With an amount
it sets or lowers the key's limit, in USD, straight away, with no browser.
Raising it needs your approval in the browser. It prints first:
"Raising the limit creates a new key with the new limit and revokes this one.
Approve it in the browser." With standard output that is not a terminal, it then
prints the approval link and returns; the line after it says: "Approve this in
the browser. The new limit applies once you approve; run `otari status` to see it
(the link works for 15 minutes)." Approve the link, then run `otari status` to
follow the result. `--wait` waits in the foreground instead. The new key starts
with the full new limit: what the old one spent does not carry over. A key that
may not change its own limit lowers it the same way, through the browser.

When the limit is a budget the key shares with other keys or members, `otari limit`
refuses and exits 8 with "This key's spending limit is a budget it shares with
other keys or members, so only an admin can change it in the dashboard. Nothing
was changed." An admin changes it on the [Budgets](budgets.md) page.

One approval waits at a time. While `otari setup` waits for one, `otari limit`
refuses and prints that approval's link, and the other way round: approve it,
then run the command again.

## Let Otari pick each subagent's model

```bash
otari routing on
otari routing off
```

turns on the [subagent router](https://docs.otari.ai/reference/gateway/routing#subagent-routers) in Claude Code and
pi, whichever are installed (`--tool` picks one). It first asks Otari for one
recommendation, so nothing is installed when no router would answer.

- **Claude Code** gets the `otari-router` plugin, with the key handed to Claude
  Code's secure storage. The plugin runs in every session, plain `claude` too,
  and Otari picks among haiku, sonnet and opus. It pays off most in plain
  `claude`, where those are the real Haiku, Sonnet and Opus on your Claude
  subscription. Under `otari claude`, `otari setup` points each of them at the
  newest model of that Claude family your workspace serves, so the pick runs
  real Claude through Otari, billed to your Otari wallet. A family your
  workspace does not serve names your default model instead, and when it serves
  none of them the pick has no effect there. See the
  [Claude Code guide](claude-code.md#let-otari-choose-a-subagents-model).
- **pi** gets pi-otari and pi-subagents if they are missing, and the models to
  choose among in `~/.pi/agent/settings.json`: by default the cheapest, a
  middle and the dearest model your workspace serves, or the ones you name with
  `--models`: three for simple, moderate and hard tasks, or two for simple and
  hard, in that order. `routing on` prints which model takes which kind of
  task, and the command to change them. Start pi with `otari pi`, which hands
  it this machine's key.

Each pick is one decision call billed to the key. A key approved before routing
existed is replaced, after your approval in the browser, by one that may ask.
`routing off` and `otari logout` remove only what `routing on` added.

## See what each branch cost

```bash
otari receipts on
otari receipts off
```

`otari receipts on` lets Otari add up what each Git branch cost. It is off until you turn it on,
because a session then reports the name of its repository (`owner/name` from the
`origin` remote, else the directory's name) and of the branch checked out.
Nothing else about the repository is sent: no path, no file name, no commit.

- **Claude Code** reports from sessions started with `otari claude`. The report
  is a hook in `~/.claude/otari.json`, so plain `claude` sends none. It reads no
  guardrail: a repository's [Agent Guardrails](https://github.com/mozilla-ai/otari/blob/aa7901f049496975e849900fa73ff53ff23cbc26/cli/docs/agent-guardrails.md)
  run only where `otari hook setup` registered them.
- **pi** reports from sessions started with `otari pi`, once the pi-otari
  extension sends pi's session id to the hook.

A report goes to the server and key `otari setup` stored. The hook reads the
branch from Git's files and queues the report, and a background process sends
it, so a tool call never waits on the network. `otari receipts status` says
whether it is on.
[See what each branch cost](receipts.md) says how to read the result.
With receipts on, `otari task budget <usd>` gives the branch checked out a budget. Claude Code started with `otari claude` is
told it; pi is not. See [Give a task a budget](task-budgets.md).

## Use a key you already have

```bash
printf '%s' "$KEY" | otari setup --key
```

adopts an existing key read from standard input instead of opening the browser.

## The files it writes

`otari setup --verbose` lists every file it wrote. Paths are under your home
folder.

| File | What it is |
| --- | --- |
| `~/.claude/otari.json` | Claude Code's settings for Otari, read by `otari claude`. It sits in `$CLAUDE_CONFIG_DIR` when that is set. |
| `~/.codex/otari.config.toml` | Codex's profile for Otari, read by `otari codex`. It sits in `$CODEX_HOME` when that is set. |
| `~/.config/otari/codex-models.json` | Codex picker on versions with a readable bundled catalog |
| `~/.config/otari/opencode.json` | OpenCode's configuration for Otari, read by `otari opencode` |
| `~/.config/otari/setup.json` | What setup did, so `otari status` and `otari logout` can undo it |
| `~/.config/otari/profile-recovery.json` | Temporary copy of verified settings while Otari replaces them. After an interrupted write, Otari checks the key and saved state before restoring any files. |
| `~/.config/otari/keys/<host>.key` | The key, only where there is no macOS Keychain. Owner-only. |

When replacing a key for the same gateway, Otari temporarily keeps the old
key in the macOS Keychain or in an owner-only `~/.config/otari/keys/<host>.previous`
file. Otari removes this copy after saving the new settings or recovering from
an interrupted update.

`otari codex` saves a copy of the profile in `$CODEX_HOME` (normally `~/.codex`).
When Codex supports a custom picker, Otari also saves its matching catalog in
`~/.config/otari/codex-launch/`. Separate launches can use different models
without changing each other's files. Identical launches reuse these copies,
and `otari logout` removes them.

On Windows, `~` is your user folder, and the key is kept in the same kind of
file. The key is never in a tool's settings file. pi has no settings file of
its own here: setup adds the pi-otari extension to pi.

The Set up Otari skill goes to each tool's own skills folder:
`~/.claude/skills/otari-setup`, `~/.codex/skills/otari-setup`,
`~/.config/opencode/skills/otari-setup` and `~/.pi/agent/skills/otari-setup`.
Where a tool's configuration folder is set by an environment variable
(`CLAUDE_CONFIG_DIR`, `CODEX_HOME`, `XDG_CONFIG_HOME`, `PI_CODING_AGENT_DIR`),
the skill goes there instead. Setup keeps a skill of that name it did not write,
and one you edited.

## Let a coding agent set it up

`otari setup` installs the Set up Otari skill for you, in Claude Code, Codex,
OpenCode and pi, so an agent session there can do the whole setup when you say
"set me up on Otari", "remove Otari", "how much did I spend" or "switch model".
To install the skill yourself, or into another agent, copy it from the
repository into that agent's skills folder from the list above. This example is
for Claude Code; for Codex use `~/.codex/skills/otari-setup`, for OpenCode
`~/.config/opencode/skills/otari-setup`, and for pi `~/.pi/agent/skills/otari-setup`:

```bash
mkdir -p ~/.claude/skills/otari-setup
curl -fsSL https://raw.githubusercontent.com/mozilla-ai/otari/main/skills/otari-setup/SKILL.md \
  -o ~/.claude/skills/otari-setup/SKILL.md
```

The agent installs the CLI with Homebrew, or with uv or pipx where Homebrew is missing, runs `otari setup`, relays the approval
link and polls `otari status` until it finishes. The one step left to you is
signing in and clicking approve in the browser: the agent cannot create your
account. It never reads or prints the key.

Without the skill, paste this into your coding agent:

> Set me up on Otari: install the otari CLI with `brew install mozilla-ai/tap/otari`
> (on Windows, `uv tool install otari-cli`),
> run `otari setup`, relay the approval link, and poll `otari status` until it finishes.

An agent that can run commands as you can read anything you can, a stored key
included. The limit and expiry bound what that key can spend, and the API keys
page revokes it.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Done, or approval pending |
| 1 | Other failure, including not set up |
| 2 | Usage error |
| 3 | Approval denied |
| 4 | Approval timed out |
| 5 | Otari unreachable |
| 6 | Test request failed |
| 7 | The key cannot pay for a request (limit used up, or no funds) |
| 8 | Otari refused the change |
| 130 | You canceled the tool checklist |

With `--json`, a failure prints an object such as
`{"ok": false, "reason": "unreachable", "message": "Otari did not answer.", "next": "otari status"}`.
`otari limit` uses the same codes except 6, 7 and 130: 1 is not set up or another
failure, and a raise adds 3 and 4.

## Options

| Option | What it does |
| --- | --- |
| `--url` | The gateway's API address. Defaults to the last one used, else otari.ai in the US; pass the EU region's address for an EU account (see [Base URL](https://docs.otari.ai/reference#base-url)), or your own gateway's address. Also read from `OTARI_URL`. |
| `--limit` | Suggest a spending limit in USD for the new key. You can change it on the approval page. |
| `--expiration` | Suggest the key's lifetime, from `1-hour` to `never`. Defaults to `30-days`. You can change it on the approval page. |
| `--model` | The model the tools start on. Defaults to one your organization's own provider key serves, or else the newest DeepSeek V4 Flash your workspace serves, or another coding model. |
| `--tool` | Configure only this tool: `claude-code`, `codex`, `opencode`, `pi` or `hermes`. Repeat for several. |
| `--key` | Adopt an existing key from standard input. |
| `--new-key` | Ask for a new key even when a working one is stored. |
| `--no-browser` | Print the approval link without opening it. |
| `--no-test` | Skip the test request. |
| `--yes` | Accepted and has no effect. To skip the tool checklist, name the tools with `--tool`. |
| `--json` | Print one JSON object when done. It never contains the key. |
| `--verbose` | Also list every file setup wrote. |
| `--wait` | Wait here for the approval. Default when stdout is a terminal. |
| `--no-wait` | Print the approval link and return; setup finishes in the background. Default when stdout is not a terminal. |

Run `otari setup --help` for the full list. `otari status` takes `--url` and
`--json`. `otari limit` takes `--url`, `--no-browser`, `--expiration`, `--wait`,
`--no-wait` and `--json`.

## Undo it

```bash
otari logout
```

revokes the key, removes it from this machine, turns subagent routing off and
deletes the settings files the command wrote, listing each one. It stops an
approval still waiting in the background, and removes the Set up Otari skill
copies it wrote and you did not edit, leaving any you changed, and the routing
plugin's marketplace. It removes pi-otari from pi only when `otari setup`
installed it. The Hermes provider plugin stays installed without the Otari key.

It prints the command that uninstalls the CLI, without running it. That is
`uv tool uninstall otari-cli`, `brew uninstall otari`,
`pipx uninstall otari-cli` or `sudo snap remove otari`, judged from how this copy was installed, or
"remove it the way you installed it" when it cannot tell.

If the revoke did not reach Otari, `otari logout` says the key may still work
and names the API keys page, where you can revoke it by hand.

## Troubleshooting

**Approval timed out.** Setup waits 15 minutes, then stops with exit code 4 and
creates nothing. For a background setup, `otari status` reports the same code. Run `otari setup` again, and if the browser did
not open, add `--no-browser` and open the printed link yourself.

**Approval denied or canceled.** Clicking deny in the browser ends setup with
exit code 3, and nothing was created. Canceling the tool checklist exits 130 and
keeps the key, so `otari setup` again only asks which tools to configure.

**Not enough credit.** A new account without funds connects, then the test
request fails with exit code 7. `otari status` still says Connected. Add funds on
the dashboard's Billing page, then run `otari setup` again. See
[Billing](billing.md).

**"does not accept `otari setup` yet".** The gateway has not registered the CLI
as the `otari-cli` app. Its operator adds it as
[Register the otari CLI](https://docs.otari.ai/self-hosting/oauth-apps#register-the-otari-cli) describes.
otari.ai has it already.

**Another approval is already waiting.** Only one approval waits at a time. Open
the link that was printed, or the one `otari status` shows, then run the command
again.

**The test request failed (exit 6).** The tools are configured and the key is
stored, so `otari claude` may still work. Run `otari status` to check the
connection, and `otari setup` again to retry the test. `--no-test` skips it.

**`otari: command not found`.** The install folder is not on your `PATH`. After
`uv tool install`, run `uv tool update-shell` and open a new terminal.

**It put the key in a file, not the Keychain.** That is the case on Linux and
Windows, and on macOS when `OTARI_SETUP_NO_KEYCHAIN=1` is set. The file is
owner-only, and `otari logout` deletes it.
