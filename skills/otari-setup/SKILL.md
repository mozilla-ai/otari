---
name: otari-setup
description: Set the user up on Otari and get their project running through it. Use when asked to "set me up on Otari", connect Claude Code, Codex or OpenCode to Otari, or run the project through Otari. Installs the otari CLI, runs `otari setup`, and waits while the user approves a key in the browser.
---

# Set up Otari

Connect this machine's coding tools to Otari with the `otari` CLI. You cannot
create the account or approve the key: the user does both in the browser.

## Never

- Read, print, copy or ask for the API key. `otari setup` stores it in the
  Keychain itself. Do not open `~/.config/otari/` or the tools' settings files.
- Edit the user's Claude Code, Codex or OpenCode settings by hand.
- Set a spending limit unless the user asks for one.

## Steps

1. Check for the CLI: `otari --version`. If it is missing, install it with
   `brew install mozilla-ai/tap/otari`. If `brew` is missing too, tell the user
   to install Homebrew from https://brew.sh and stop. Do not use uvx or pip.
2. Tell the user, before you run anything: "A browser window will open. Sign up
   or sign in to Otari and click Approve. I can't do that part for you."
3. Run `otari setup`. It waits up to 5 minutes for the approval, so give the
   command a shell timeout of at least 6 minutes, or run it in the background
   and poll `otari status --json` every 10 seconds until it reports connected.
   Add `--url <gateway>` only if the user names a self-hosted gateway.
4. Confirm with `otari status`. Report to the user: connected, the test
   request's reply and cost, and the tools that were configured.
5. Only if the user asks for a spending limit, run `otari limit <usd>`.
   Lowering or setting a limit is immediate. Raising one needs the user to
   approve it again in the browser.
6. Only if the user asks for subagent routing (Otari picking each subagent's
   model), run `otari routing on`. It installs a Claude Code plugin and pi
   extensions, so say that first.
7. Tell the user how to start a tool through Otari: `otari claude`,
   `otari codex` or `otari opencode`. Anything after the name goes to the tool,
   for example `otari codex exec "fix the tests"`. A plain `claude` or `codex`
   is unchanged.
8. If asked to get the project running, start it with the tool through Otari,
   or run the project's own start command if it does not need Otari.

## If something goes wrong

- Already connected: `otari setup` says "Already connected". Run
  `otari status`, report it, and carry on. Do not set up again.
- Approval timed out: nobody approved within 5 minutes. Ask the user whether
  they are ready, then run `otari setup` again.
- Not connected: `otari status` exits with 1. Run `otari setup`. If the user
  already has a key they want to use, they can run `otari setup --key` and
  paste it on stdin themselves. Never handle the key yourself.
- Limit reached: requests fail with a spending limit error, and `otari status`
  shows nothing remaining. Tell the user. They can raise the limit with
  `otari limit <usd>` and approve in the browser.
- Key expired (30 days): `otari status` shows it. Run `otari setup` again so the user can approve a new key.
- Undo everything: `otari logout` removes the key and the files setup wrote.
  Run it only if the user asks.
