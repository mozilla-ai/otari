---
name: otari-setup
description: Connect this machine to Otari and manage it with the `otari` CLI. Use whenever the user mentions Otari: setting up or connecting Claude Code, Codex, OpenCode, pi or Hermes; checking spend, balance or the spending limit; changing the limit or the model; turning routing on or off; running a project through Otari; `otari claude` failing; or removing Otari from the machine.
---

# Otari

`otari` connects this machine's coding tools to Otari and manages the key. You
cannot create the account or approve the key: the user does both in the browser.

## Never

- Read, print, copy or ask for the API key. The CLI stores it itself.
- Read the key to call the API by hand.
- Edit the user's Claude Code, Codex, OpenCode, pi or Hermes settings.
- Delete files or folders because their name contains "otari".
- Change the limit or routing unless the user asks.

## Set up

1. Check for the CLI: `otari --version`. If it is missing, run
   `brew install mozilla-ai/tap/otari`. On Windows, or where `brew` is missing,
   run `uv tool install otari-cli` if `uv` is installed, or `pipx install otari-cli`
   if `pipx` is (it needs Python 3.13 or newer). Otherwise point the user to
   https://brew.sh (macOS, Linux) or https://docs.astral.sh/uv/ (Windows) and
   stop. If uv says an `otari` executable already exists, an older install owns it:
   run `uv tool uninstall otari-agent` and install again. Never `pip install otari`:
   that is the Otari client SDK, not the CLI.
2. Ask the user which of Claude Code, Codex, OpenCode, pi and Hermes to set up. Run
   `otari setup` with `--tool <id>` for each one they pick (`claude-code`,
   `codex`, `opencode`, `pi`, `hermes`), or with no `--tool` for all. Run by a person in a terminal, it asks for the browser approval first, then shows a checklist with every tool on to turn off. With no terminal it returns at once with an approval link.
   If it is already connected it says it checked the key just now, then rewrites
   the tool files and sends the test request again. Running it again while an
   approval is pending prints the same link.
3. Write the link to the user in your reply, verbatim, before you start
   polling, and say they must sign in and click Approve. You cannot do that
   part.
4. Run `otari status --json` every 10 seconds, for up to 15 minutes. Keep
   polling while `reason` is `pending`, which is not a failure. Stop on
   `ok: true` or any other reason, then relay that reason's `message` and
   `next`. After a success, run `otari status` and report the test request and
   the tools configured.
5. Never wait on setup in the foreground, so do not pass `--wait`. Do not pass
   `--no-browser` unless the machine has no browser. Add `--url <gateway>` only
   if the user names a self-hosted gateway.

The key is stored in the Keychain, or in a file under `~/.config/otari/keys`
when there is none. Never read, print or copy it.

## Spend and limit

- `otari status` shows the key's limit, what is left, what it spent and when it
  expires. It does not show the organization's balance: for that, point to the
  dashboard.
- `otari limit` with no amount shows the limit. `otari limit <usd>` sets or
  lowers it, which is instant.
- Raising it prints "Raising the limit creates a new key with the new limit and
  revokes this one. Approve it in the browser." then, with no terminal, the
  link and "the new limit applies once you approve". Relay the link the same way
  and poll `otari status --json` for up to 15 minutes.
- One approval waits at a time. If a command answers with reason
  `other_approval_pending`, its `next` is the link already waiting: relay it,
  and run the command again once the user has approved it.
- No funds: a new account without credit fails the test request with reason
  `no_funds`. `otari status` still says Connected and names where to add funds.
  Relay that URL, then run `otari setup` again once they have.

## Models

- `otari setup --model <id>` sets the model the tools start on.
- A launcher passes `--model` through to the tool, so `otari claude --model
  <id>` starts Claude Code on that model. The same works for `otari codex`,
  `otari opencode`, `otari pi` and `otari hermes`.
- Run `otari models` for coding models and personal additions or `otari models search TEXT`
  for other eligible IDs. With the user's permission, `otari models add ID` and
  `otari models remove ID` manage personal additions. Use `--browse` to inspect
  the catalog. `--all` and `--coding` change the saved mode.
- Never read the key to call the API.

## If `otari claude` fails or hangs

Run `otari status`. If the limit is used up, a launcher refuses to start with
exit 7 and "Raise it: otari limit <usd>", so offer `otari limit <usd>`. If it is
not connected, run `otari setup`. If Otari is unreachable, check the address.

## Routing

Only if the user asks: `otari routing on` or `otari routing off`. It installs a
Claude Code plugin and pi extensions, so say that first.

## Run a project

If asked to get the project running, start it through Otari with `otari claude`,
`otari codex`, `otari opencode`, `otari pi` or `otari hermes`, or run the project's own start
command when it does not need Otari. Anything after the launcher goes to the
tool, for example `otari codex exec "fix the tests"`.

## Remove Otari

1. Run `otari logout`. It revokes the key, removes every file setup wrote,
   including the routing plugin and its marketplace, removes the otari-setup
   skill copies it wrote and you did not edit, and stops an approval still
   waiting in the background. It prints the command that uninstalls the CLI.
2. Run that command only if the user wants the CLI gone too.
3. Never delete files or folders because their name contains "otari".
4. Never run `brew autoremove`, and never uninstall anything else.

## Exit codes

0 done or approval pending, 1 failure or not set up, 2 usage error, 3 approval
denied, 4 approval timed out, 5 Otari unreachable, 6 test request failed, 7 the
key cannot pay (limit used up or no funds), 8 Otari refused the change.
`otari status` exits 1 when not connected or while an approval is pending, 5 when
Otari is unreachable, and 7 when the limit is used up or there are no funds. A
background setup or raise that ended badly makes it exit with that run's code
until the next one succeeds. With
`--json`, a failure prints `{"ok": false, "reason", "message", "next"}`.
