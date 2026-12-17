# See what each branch cost

A receipt adds up what your coding agent spent on one Git branch: "branch
`fix/login` in `mozilla-ai/otari` cost $4.12, in 3 sessions." This guide turns
receipts on and reads them.

## Before you start

- Run `otari setup` once, so the machine has your Otari server and a key with
  **Coding agent** access. See [Set up your coding tools](setup-coding-tools.md).
- Send the agent's requests through Otari. A receipt counts only what this
  gateway served.

## Turn receipts on

```bash
otari receipts on
```

Run it once per machine. It covers every repository. From then on, a session
reports the name of its repository and of the branch checked out, and reports
again when you change branch. Nothing else about the repository is sent: no
path, no file name, no commit.

Then work as usual. Start Claude Code with `otari claude`; plain `claude` sends
no report. There is no command per branch.

Claude Code is the one tool that reports today. pi reports once its pi-otari
extension sends pi's session id to the hook. Codex and OpenCode sessions send
no report, so they are in no receipt.

`otari receipts status` says whether receipts are on, and `otari receipts off`
stops the reports, also from a session that is already running. A report that
was already waiting to be sent can still arrive after that.

## Read the receipts

Open **Activity** in the dashboard. Under **Where it went**, select **Tasks**.
Each row is one task: one branch of one repository, with what it cost, how many
sessions spent on it, and when it was last worked on. The dearest task is first.

Select a row to open the task's cost **By model** and **By session**.
**Open in Traces** on a session shows that session's steps. The link appears only
where trace capture is on.

The period picker at the top of the page sets the window.

For what a receipt counts, how long reports are kept and who sees which tasks,
see [Receipts](https://docs.otari.ai/reference/gateway/sessions-reference#receipts) in the sessions reference.

To tell your agent what a branch may cost, see
[Give a task a budget](task-budgets.md).
