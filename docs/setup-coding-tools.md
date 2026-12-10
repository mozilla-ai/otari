# Set up coding tools with one command

`otari setup` connects the coding tools on a machine to Otari. You sign in or
sign up in the browser and approve a key, and the command does the rest: it
stores the key, writes a settings file for each tool it finds, and sends one test
request.

It works on a gateway whose operator has
[registered the otari CLI](oauth-apps.md#register-the-otari-cli).

## Install and run it

```bash
brew install mozilla-ai/tap/otari
otari setup
```

The command opens your browser. Sign in or sign up, then approve the key. It
waits up to 15 minutes for you. In a terminal, it then shows a checklist of the
coding tools it found, all on. Turn off the ones you do not want (arrows to move,
space to toggle, enter to confirm); only the ones left on are changed. If you
cancel the checklist, the key is already stored and nothing is configured; run
`otari setup` again to choose tools without a new approval. To skip the checklist,
name the tools with `--tool` (for example `otari setup --tool claude-code --tool codex`).
The key has no spending limit unless you set one,
and it expires in 30 days. To set a limit up front, run `otari setup --limit 20`
(in USD). On a gateway you host yourself, add `--url https://your-gateway.example`.

When it finishes it has:

- stored the key in the macOS Keychain, or in an owner-only file under
  `~/.config/otari/keys` where there is no Keychain;
- written a settings file for each of Claude Code, Codex and OpenCode that is
  installed;
- installed the pi-otari extension in pi, if pi is installed and lacks it, and
  updated one older than 0.9.0;
- installed the Set up Otari skill in Claude Code, Codex, OpenCode and pi, so an
  agent there can run these commands next time you ask about Otari. It keeps a
  skill of that name it did not write, and one you edited;
- sent one request to the model the tools start on, and printed the reply and
  its cost.

Your own settings for those tools are not changed, so a plain `claude` or `codex`
behaves as before. pi is the exception: it takes Otari as a provider only through
an extension, so pi-otari is added to pi's own extensions. No settings file holds
the key.

Running `otari setup` again keeps the stored key and says it checked it just now,
then rewrites the tool files and sends the test request again. It asks for
nothing in the browser.

## Run it from a coding agent

When `otari setup` runs with standard output that is not a terminal, as in a
coding agent's shell, it prints the approval link at once and returns with exit
code 0. The line after the link says: "Approve this in the browser. Setup
finishes in the background; run `otari status` to see when it is done (the link
works for 15 minutes)." The rest of setup finishes in a detached process.

Approve the link, then run `otari status` to see the result. While an approval is
pending it shows the same link, and afterwards it shows whether setup finished,
or why it did not and which command to run next. In `--json`, a pending approval
is `{"ok": false, "reason": "pending"}`, which is not a failure. `--wait` waits in
the foreground, which is the default when standard output is a terminal;
`--no-wait` prints the link and returns, which is the default when it is not.

## Start a tool

```bash
otari claude
otari codex
otari opencode
otari pi
```

Each starts the tool through Otari. Anything after the command name goes to the
tool unchanged, so `otari codex exec "fix the tests"` works, and so does
`otari claude --model anthropic:claude-sonnet-4-6`.

A launcher refuses to start when the key's limit is used up, exiting with 7 and
"Raise it: otari limit <usd>".

`otari pi` offers every model your workspace serves, plus the subagent routing
models when routing is on. Set `OTARI_MODELS` to a comma-separated list to offer
only those.

## Choose the model

```bash
otari setup --model z-ai/glm-5.3
```

sets the model the tools start on. To change it later, pass `--model` to a
launcher, or run `otari setup --model <id>` again. The dashboard's Models page
lists every model your workspace serves, and `otari opencode models` prints them
from a terminal.

## Check the connection

```bash
otari status
otari status --json
```

shows whether you are connected, the key's limit, what is left on it, what it
spent and when it expires. It exits with 1 when you are not connected, including
while an approval is pending or a background setup is still running, 5 when
Otari is unreachable, and 7 when the limit is used up or the account has no
funds, so a script can test it. A background setup or limit raise that ended
badly also makes it fail, with that run's code (3 when the approval was denied,
4 when it timed out), until the next setup or limit change succeeds.

A new account without credit connects, then fails its test request for
insufficient funds: `otari status` still says Connected and shows where to add
funds, and its next step is to add funds and run `otari setup` again.

## Set a limit

```bash
otari limit 20
```

sets or lowers the key's limit, in USD, straight away. When the limit is a budget
the key shares with other keys or members, it is refused (exit 8) and an admin
changes it in the dashboard. Raising it prints first:
"Raising the limit creates a new key with the new limit and revokes this one.
Approve it in the browser." With standard output that is not a terminal, it then
prints the approval link and returns; the line after it says: "Approve this in
the browser. The new limit applies once you approve; run `otari status` to see it
(the link works for 15 minutes)." Approve the link, then run `otari status` to
follow the result. `--wait` waits in the foreground instead. A key that may not
change its own limit lowers it the same way, through the browser.

One approval waits at a time. While `otari setup` waits for one, `otari limit`
refuses and prints that approval's link, and the other way round: approve it,
then run the command again.

## Let Otari pick each subagent's model

```bash
otari routing on
otari routing off
```

turns on the [subagent router](routing.md#subagent-routers) in Claude Code and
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

## Use a key you already have

```bash
printf '%s' "$KEY" | otari setup --key
```

adopts an existing key read from standard input instead of opening the browser.

## Let a coding agent set it up

`otari setup` installs the Set up Otari skill for you, in Claude Code, Codex,
OpenCode and pi, so an agent session there can do the whole setup when you say
"set me up on Otari", "remove Otari", "how much did I spend" or "switch model".
It keeps a skill of that name it did not write, and one you edited. To install
the skill yourself, or into another agent, copy it from the repository:

```bash
mkdir -p ~/.claude/skills/otari-setup
curl -fsSL https://raw.githubusercontent.com/mozilla-ai/otari/main/skills/otari-setup/SKILL.md \
  -o ~/.claude/skills/otari-setup/SKILL.md
```

The agent installs the CLI with Homebrew, runs `otari setup`, relays the approval
link and polls `otari status` until it finishes. The one step left to you is
signing in and clicking approve in the browser: the agent cannot create your
account. It never reads or prints the key.

Without the skill, paste this into your coding agent:

> Set me up on Otari: install the otari CLI with brew, run `otari setup`, relay
> the approval link, and poll `otari status` until it finishes.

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

With `--json`, a failure prints `{"ok": false, "reason", "message", "next"}`.
`otari limit` uses the same codes except 6 and 7: 1 is not set up or another
failure, and a raise adds 3 and 4.

## Options

| Option | What it does |
| --- | --- |
| `--url` | The gateway's API address. Defaults to otari.ai in the US; pass `https://eu.api.otari.ai` for an EU account, or your own gateway's address. Also read from `OTARI_URL`. |
| `--limit` | Set a spending limit in USD on the new key. |
| `--expiration` | The key's lifetime, from `1-hour` to `never`. Defaults to `30-days`. |
| `--model` | The model the tools start on. Defaults to the first coding model your workspace serves. |
| `--tool` | Configure only this tool: `claude-code`, `codex`, `opencode` or `pi`. Repeat for several. |
| `--key` | Adopt an existing key from standard input. |
| `--new-key` | Ask for a new key even when a working one is stored. |
| `--no-browser` | Print the approval link without opening it. |
| `--no-test` | Skip the test request. |
| `--yes` | Accepted for scripts and agents. The command never asks a question. |
| `--json` | Print one JSON object when done. It never contains the key. |
| `--wait` | Wait here for the approval. Default when stdout is a terminal. |
| `--no-wait` | Print the approval link and return; setup finishes in the background. Default when stdout is not a terminal. |

Run `otari setup --help` for the full list.

## Undo it

```bash
otari logout
```

revokes the key, removes it from this machine, turns subagent routing off and
deletes the settings files the command wrote, listing each one. It stops an
approval still waiting in the background, and removes the Set up Otari skill
copies it wrote and you did not edit, leaving any you changed, and the routing
plugin's marketplace. It removes pi-otari from pi only when `otari setup`
installed it.

It prints the command that uninstalls the CLI, without running it. That is
`uv tool uninstall otari-agent`, `brew uninstall otari` or
`pipx uninstall otari-agent`, judged from how this copy was installed, or
"remove it the way you installed it" when it cannot tell.
