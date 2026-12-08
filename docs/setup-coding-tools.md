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
waits up to 5 minutes for you. The key has no spending limit unless you set one,
and it expires in 30 days. To set a limit up front, run `otari setup --limit 20`
(in USD). On a gateway you host yourself, add `--url https://your-gateway.example`.

When it finishes it has:

- stored the key in the macOS Keychain;
- written a settings file for each of Claude Code, Codex and OpenCode that is
  installed;
- installed the pi-otari extension in pi, if pi is installed and lacks it, and
  updated one older than 0.9.0;
- sent one request to the model the tools start on, and printed the reply and
  its cost.

Your own settings for those tools are not changed, so a plain `claude` or `codex`
behaves as before. pi is the exception: it takes Otari as a provider only through
an extension, so pi-otari is added to pi's own extensions. No settings file holds
the key.

Running `otari setup` again says "Already connected" and changes nothing.

## Start a tool

```bash
otari claude
otari codex
otari opencode
otari pi
```

Each starts the tool through Otari. Anything after the command name goes to the
tool unchanged, so `otari codex exec "fix the tests"` works.

`otari pi` offers every model your workspace serves, plus the subagent routing
models when routing is on. Set `OTARI_MODELS` to a comma-separated list to offer
only those.

## Check the connection

```bash
otari status
otari status --json
```

shows whether you are connected, the key's limit, what is left on it and when it
expires. It exits with 1 when you are not connected, so a script can test it.

## Set a limit

```bash
otari limit 20
```

sets or lowers the key's limit, in USD, straight away. Raising it needs your
approval in the browser.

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

Install the Set up Otari skill once, and any Claude Code session can do the
whole setup when you say "set me up on Otari":

```bash
mkdir -p ~/.claude/skills/otari-setup
curl -fsSL https://raw.githubusercontent.com/mozilla-ai/otari/main/skills/otari-setup/SKILL.md \
  -o ~/.claude/skills/otari-setup/SKILL.md
```

The agent installs the CLI with Homebrew, runs `otari setup` and waits. The one
step left to you is signing in and clicking approve in the browser: the agent
cannot create your account. It never reads or prints the key.

Without the skill, paste this into your coding agent:

> Set me up on Otari: install the otari CLI with brew, run `otari setup`, and
> wait while I approve in the browser.

An agent that can run commands as you can read anything you can, a stored key
included. The limit and expiry bound what that key can spend, and the API keys
page revokes it.

## Options

| Option | What it does |
| --- | --- |
| `--url` | The gateway's API address. Defaults to otari.ai in the US; pass `https://eu.api.otari.ai` for an EU account, or your own gateway's address. Also read from `OTARI_URL`. |
| `--limit` | Set a spending limit in USD on the new key. |
| `--tool` | Configure only this tool: `claude-code`, `codex`, `opencode` or `pi`. Repeat for several. |
| `--key` | Adopt an existing key from standard input. |

Run `otari setup --help` for the full list.

## Undo it

```bash
otari logout
```

revokes the key, removes it from this machine, turns subagent routing off and deletes the settings files the command wrote, listing each one. It removes pi-otari from pi only when `otari setup` installed it.
