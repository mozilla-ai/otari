# Give a task a budget

A task budget is what you mean to spend on one Git branch. Your coding agent is
told the budget and what the branch has cost so far, so it can plan its work and
ask you before it goes past. This guide sets a budget and reads it.

A task budget is advice. Otari refuses no request for it. The spending limit of
your key (`otari limit`) stays the only hard limit.

## Before you start

- Turn receipts on with `otari receipts on`. A budget counts the spend that
  receipts add up. See [See what each branch cost](receipts.md).
- Start Claude Code with `otari claude`. It is the one tool that is told the
  budget today.

## Set a budget

Check out the branch, then run:

```bash
otari task budget 3
```

This sets a budget of $3 for the branch checked out in this directory. You can
set it before the work starts. To change it, run the command again with another
amount. A running agent sees the new budget at your next prompt.

## Let your past branches set it

With no budget set, Otari reads one from your past work: what three of four of
your other branches in the same repository cost at most. This needs five other
branches with a cost. Below that, the agent is told the spend and no budget.

```bash
otari task budget --clear   # remove the budget you set, so past branches decide again
otari task auto off         # on this machine, never take a budget from past branches
otari task auto on
```

## Read it

```bash
otari task
```

```text
Task: fix/login in mozilla-ai/otari
Spent: $1.20
Budget: $3.00 (set by you)
```

`otari task --json` prints Otari's raw answer as one JSON object. With `otari task auto off`, it can still show a budget read from past branches, which the agent is not told.

In the dashboard, open **Activity**, and under **Where it went** select
**Tasks**. A task that you worked on shows **Your budget** beside what it cost.
Select the task to change your budget there.

## What the agent is told

On every prompt, the agent reads one line: the budget, where it comes from, and
about how much is spent. It is told to plan the work to fit, never to skip tests
or checks to save money, and to ask you when the budget cannot cover the work.

After each tool call, it hears once each time the spend passes 50%, 80% and
100% of the budget.

When the budget runs out in the middle of a turn, Otari holds back the agent's
next tool call one time. The agent is told to stop, say what is left to do, and
ask you whether to continue. Answer "continue" and it carries on: the next call
is not held back. Raise the budget with `otari task budget <usd>` and the new
budget can pause it again.

The same pause comes earlier when the spend grows fast. Otari remembers how much
the spend last grew between two reads. When that much again would pass the
budget, it holds back the next tool call before the budget is spent, so one
costly step does not carry the task far over it.

The spend it reads can be about ten seconds old, so the line says "about".

If you turned receipts on before task budgets existed, run `otari receipts on`
again. It rewrites the hook so that it runs around every tool call.

For what a budget counts and how long it is kept, see
[Task budgets](https://docs.otari.ai/reference/gateway/sessions-reference#task-budgets) in the sessions reference.
