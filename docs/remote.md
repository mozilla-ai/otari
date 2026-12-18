# Otari Remote

Otari Remote runs a coding agent on your own machine and lets you follow and
drive the same session from a terminal, the dashboard, or your phone. Start a
session at your desk, step away, approve the agent's next change from your
phone, and pick the conversation up again in the terminal.

Three parts take part in a session:

- **The runner** is `otari runner start`, on the machine where your code lives.
  It starts the agent (pi or Codex) in a project folder you allowed, and it
  only makes outgoing requests to the gateway, so it needs no open port.
- **The gateway** is an Otari you run, with Remote turned on. It records each
  session's events, sealed, and passes commands to the runner.
- **Clients** are the dashboard's **Remote** page, `otari remote` in a
  terminal, and the Otari Remote extension for VS Code. Each one shows the
  whole session from its start and stays in step with the others.

Only you can see or drive your sessions. Another member of the same workspace,
an operator, or the master key cannot.

## Turn it on

Remote is off by default. On a gateway you run, set `remote_enabled` and
restart:

```yaml
remote_enabled: true
```

or `OTARI_REMOTE_ENABLED=true`. While it is off, the Remote API answers `404`
and the dashboard does not show the Remote page.

Remote stores a session's messages and events only sealed, under the same
content key as [agent traces](trace-storage.md#how-content-is-sealed):
`OTARI_SECRET_KEY` by default, or [AWS KMS](trace-storage.md#sealing-content-with-aws-kms).
On SQLite, Otari generates that key on first start. On PostgreSQL, set
`OTARI_SECRET_KEY` first: without a content key, Remote stores nothing and
answers `503` with `remote_content_unavailable`.

## Connect a runner

On the machine where the agent will work you need the `otari` CLI, `git`, and
the agent itself: [pi](pi.md), [Codex](codex.md), or both.

### List the projects an agent may work in

A runner offers only the folders you list in `~/.config/otari/remote.yml`. Each
entry names a project id, which clients see, and its folder, which never
leaves the machine:

```yaml
projects:
  my-app: ~/src/my-app
  docs-site: ~/src/docs-site
```

An id is letters, digits, `_` or `-`, up to 64 characters. Each folder must
exist. A symlink is resolved when the runner starts, so the agent works in the
folder the link pointed to then. Check the list with:

```bash
otari runner projects
```

Or edit it from the command line. Rewriting the file this way drops its
comments, and a running runner offers the change once it restarts:

```bash
otari runner projects add my-app ~/src/my-app
otari runner projects remove docs-site
```

### Make a runner key

The runner signs in with one of your API keys that has the `remote:run` scope.
In the dashboard, select **Create API key**, open **Advanced scopes**, and
choose **Run as an Otari Remote runner**. Through the API, name the scope when
you create the key; see [Scopes](api-keys.md#scopes).

Give this key only `remote:run`. It receives the prompts you send to your
sessions, and it cannot start, read or drive sessions itself.

### Start the runner

```bash
export OTARI_RUNNER_KEY=<your remote:run key>
otari runner start --url https://otari.example.com --agent pi --agent codex
```

| Option | What it does |
| --- | --- |
| `--url` | The gateway's base URL. Defaults to `OTARI_URL`, then the saved one, then `http://localhost:8000`. |
| `--agent` | An agent to offer: `pi`, `codex`, or `fake`. Repeat it to offer several. Defaults to the saved ones, then `pi`. |
| `--label` | The name clients show for this runner. Defaults to the saved one, then the machine's name. |
| `--allow-http` | Send the key over plain HTTP to a gateway on another machine. Without it, the runner refuses `http://` unless the gateway is on this machine. |

Leave it running. It reconnects by itself when the gateway restarts or the
network drops, and it keeps the same runner id across restarts. Ctrl-C stops it.

To start it without options, save them once. `--key-stdin` asks for the key
without showing it, or reads it from a pipe, and stores it in your macOS
Keychain (in a private file on other systems):

```bash
otari runner configure --url https://otari.example.com --agent pi --agent codex --key-stdin
otari runner start
```

An option given to `otari runner start`, or `OTARI_RUNNER_KEY`, still wins over
what was saved.

### Run it in the background on macOS

Once its settings and key are saved, the runner can run as a LaunchAgent: it
keeps running after you close the terminal, starts again at login, and restarts
after a crash.

```bash
otari runner service start
otari runner service stop
```

`service start` first checks that a key is stored, that projects are listed
and that each saved agent is ready, and says what is missing otherwise. It
gives the runner this shell's `PATH`, so it finds the agents and `git` you
have; pass `--path` to give another one. The LaunchAgent names no key: the
runner reads it from your Keychain. Its log is `~/Library/Logs/Otari/runner.log`.
`service stop` stops the runner, so its sessions fail with `runner_stopped`,
and keeps it from starting at login.

### Check and install agents

`otari runner status` shows the gateway, whether a key is stored, the projects,
and each agent: whether it is installed, whether it uses Otari, and what is
missing. `--json` prints the same as one object, for scripts and apps.

To install an agent with its upstream installer (npm), then connect it to Otari:

```bash
otari runner agents install codex
otari setup --tool codex
```

Each agent has its own rules:

- **pi** uses Otari when [`otari setup --tool pi`](pi.md#quickest-way) connected
  it on this machine, and shows as **Pi on Otari**. Otherwise it uses pi's own
  providers and shows as **Pi (its own providers)**.
- **Codex** runs only through Otari, with your Otari key, never your own
  Codex or ChatGPT sign-in. Run [`otari setup --tool codex`](codex.md#quickest-way)
  first: without it, the runner refuses to offer Codex. The runner gives Codex
  a Codex home of its own that holds only that Otari profile. Codex works best
  with a model whose provider has its own Responses API; see
  [Choosing a model](codex.md#choosing-a-model).
- **fake** answers each message with `You said: <your text>`, and pretends to
  run a command when a message starts with `change:`. Use it to try Remote
  without a model.

To check an agent and a project on this machine before connecting anything, run
one turn with no gateway:

```bash
otari runner try my-app "List the files in this project" --agent pi --mode plan
```

Nobody is there to approve a call, so `try` runs every call (`--mode auto`, the
default) or refuses each one that changes something (`--mode plan`).

## Start and drive a session

### From the dashboard

Open **Remote**. It lists your sessions and your runners, and whether each
runner is online. Select **Start session**, then choose the runner, the
project, the agent, the [mode](#choose-what-runs-without-asking) and,
optionally, a model in the agent's own naming.

The session page shows the conversation as it streams. Type in the box at the
bottom and press Enter to send. While a turn runs, the send button becomes
**Interrupt**, which stops the turn. A tool call waiting for your decision shows
**Approve** and **Deny**. **Review changes** shows what changed in the project
(see [Review what changed](#review-what-changed)), and **Close session** stops
the agent.

The page works the same on a phone.

### From a terminal

The terminal client signs in with an API key that has the `remote:control`
scope (**Drive your Otari Remote sessions** in the dashboard). It can be on any
machine, not only the runner's:

```bash
export OTARI_REMOTE_KEY=<your remote:control key>
export OTARI_URL=https://otari.example.com
otari remote start my-app
```

`start` picks the one online runner that offers the project. Name one with
`--runner`, and choose the agent, model and mode with `--agent`, `--model` and
`--mode`. It then attaches: type a message and press Enter. These lines are
commands:

| Line | What it does |
| --- | --- |
| `/approve`, `/deny` | Answer the tool call that waits for a decision |
| `/mode approval`, `/mode plan`, `/mode auto` | Switch the [mode](#choose-what-runs-without-asking) |
| `/review` | Show what changed in the project |
| `/interrupt` | Stop the running turn. Ctrl-C does the same, and detaches when no turn runs |
| `/close` | End the session |
| `/detach` | Leave; the session keeps running |
| `/help` | List these |

The other commands are `otari remote runners`, `otari remote sessions`,
`otari remote attach <session id>` and `otari remote close <session id>`.

### From VS Code

The Otari Remote extension lives in
[`integrations/vscode-remote`](https://github.com/mozilla-ai/otari/tree/main/integrations/vscode-remote).
It is not on the Marketplace yet, so build and install it from a checkout:

```bash
cd integrations/vscode-remote
pnpm install
pnpm package
code --install-extension build/otari-remote.vsix
```

Run **Otari Remote: Connect to Gateway**. It asks for the gateway's URL and a
`remote:control` key, checks them against the gateway, and keeps the key in VS
Code's secret storage. As in the terminal, the key goes over plain HTTP only to
the same machine: for a plain HTTP gateway elsewhere, Connect to Gateway asks
before it turns on **Otari Remote: Allow Http**. Prefer https.

The Otari icon in the activity bar lists your sessions. **Start Session** asks
for the runner, project, agent, mode and model, and puts a project named like
the open folder first. Each session opens in an editor tab with the
conversation, **Approve** and **Deny** on a waiting tool call, the mode,
**Review changes**, **Interrupt** and **Close session**. **Open diff** shows a
review's diff in a read-only editor. When a session waits for your approval,
the status bar says so.

The extension is a client of the gateway like the dashboard. The agent still
runs on the runner, and the extension does not read or continue other
extensions' chat sessions.

### Move between clients

Every client shows the same session. Attach from the terminal, open the same
session on your phone, and both show the whole conversation, then each event as
it arrives. A decision or a message from one shows on the others. A client
that loses its connection catches up from the last event it showed, with
nothing missed or shown twice.

An agent takes one message at a time: a message sent while a turn runs is
refused until the turn ends. A message can be up to 64,000 characters.

## Choose what runs without asking

Each session has a mode, which you choose when you start it and can switch at
any time. The runner enforces it, not the client.

| Mode | A tool call that changes something |
| --- | --- |
| `approval` | Waits until you approve or deny it |
| `plan` | Is refused, so the agent can only read and answer |
| `auto` | Runs without asking |

A new session starts in `approval` unless you choose otherwise. Switching to
`auto` approves a call that is waiting, and switching to `plan` denies it.

What counts as a change depends on the agent:

- **pi**: every tool call except its reading tools `read`, `grep`, `find` and
  `ls`.
- **Codex**: every command, including ones that only read, such as `ls`, and
  every file change. Codex's requests for extra permissions are always
  refused.

One call waits at a time. A call nobody answers within 10 minutes is denied,
and so is one still waiting when its turn is interrupted or the session ends.
A decision is taken once: approving a call that was already denied, or that
expired, is refused.

## Review what changed

**Review changes** in the dashboard or VS Code, or `/review` in the terminal,
asks the runner what changed in the session's project. The answer shows in the
conversation:

- the branch and the last commit;
- each changed file, with its status (modified, added, deleted, renamed,
  untracked and so on) and the lines added and removed;
- the diff against the last commit, staged and unstaged changes together.

The review only reads. The runner runs `git status` and `git diff` with every
program the repository could configure turned off: filters, external diff
tools, an fsmonitor hook. It writes nothing, not even Git's index, and fetches
nothing. It shows only the project's own folder, even when that folder is
inside a larger repository. A symlink shows the path it points to, never the
file there. Untracked files are listed without their content.

A review lists up to 200 files and up to 64,000 characters of diff, and says
when it left something out. A project that is not a Git repository answers
`not_a_repository`. One review of a session runs at a time.

Control characters and right-to-left overrides can make a file name or a line
of code read as something else. The dashboard and VS Code show each one as a
visible mark, and the terminal leaves them out.

## When something drops

- **A client disconnects.** Nothing is lost. The session keeps running, and the
  client catches up when it reconnects.
- **The runner stops reporting.** Clients show the runner as stale after a
  minute without a request from it, and offline after five. Commands sent
  meanwhile wait, and the runner picks them up when it reconnects. A session
  in the middle of a turn when its runner goes offline shows **Runner lost**,
  since nobody can tell whether its agent is still working, and a tool call
  waiting for a decision there expires. The session settles again as soon as
  the runner reports how the turn went.
- **The runner stops with Ctrl-C.** It stops each agent, and their sessions
  fail with `runner_stopped`.
- **The runner's machine crashes or the runner is killed.** When the runner
  starts again, the sessions it ran fail with `session_lost`: their agents are
  gone, and Remote does not restart them. A decision or message still waiting
  for those sessions fails too. Start a new session.
- **The gateway restarts.** Runners and clients reconnect by themselves.

## Security

- **Owner only.** A session belongs to the member who started it. Anyone else,
  in the same workspace or not, gets `404` for it. The master key and access
  tokens are refused.
- **Separate keys.** A `remote:run` key can only act as a runner, and a
  `remote:control` key can only drive sessions. Neither carries any other
  scope unless you add it.
- **Your machine decides where agents work.** A client names a project by id
  only. The runner starts agents only in the folders in `remote.yml`, and no
  folder path is sent to the gateway.
- **Sealed at rest.** Messages, agent output, tool summaries and reviews are
  sealed under the session's key, so the database alone does not show them.
  Remote keeps a session for `remote_retention_days` after its last event, 30
  by default, then deletes it with everything it recorded.
- **Agent output is untrusted.** Clients show agent text, tool summaries, file
  names and diffs as plain text, never as markup.
- **A project folder is not a sandbox.** The agent runs as your user, with
  your permissions. In `auto` mode it can run any command your user can. Use
  `approval` or `plan` for work you want to check first, and keep secrets out
  of the projects you list.

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `remote_enabled` | `false` | Offer Otari Remote. Off removes its routes and its worker. Requires a restart. |
| `remote_retention_days` | `30` | Days a session is kept after its last event, with everything it recorded. |

Each is also an environment variable: `OTARI_REMOTE_ENABLED`,
`OTARI_REMOTE_RETENTION_DAYS`.

## See also

- [API keys](api-keys.md#scopes) for the `remote:run` and `remote:control`
  scopes
- [pi](pi.md) and [Codex](codex.md) to connect the agents to Otari
- The Remote endpoints in the [API reference](api-reference.md)
