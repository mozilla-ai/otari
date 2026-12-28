# Opening an automation PR

How the scheduled review workflows open their pull request. The task prompt
that sent you here says what to change; this says how to propose it.

## Before you start

Run `gh pr list --label automation --state all --limit 50 --json number,title,state,labels,headRefName,closedAt`.
`<window start>` in the task prompt is the time the workflow gave you: when
this workflow last succeeded, or 7 days ago if that was longer ago. Changes
before it were an earlier run's to review. An earlier run may still have
proposed what you find; the 50 most recent automation PRs are the history
you check, deliberately, and anything older is fair to propose again:

- Do not redo a fix that an open automation PR already makes, and avoid a
  change that would conflict with one still waiting for review.
- Do not propose again what a closed, unmerged automation PR proposed: treat
  it as declined, since a maintainer often closes without a comment. One
  closure is not a decline: a comment pointing to a replacement PR means it
  was superseded. Read its comments with `gh pr view <number>
  --comments` when you need to tell which.

## The change

- Work on a new branch off `main` named `automation/<task>-<short-slug>`,
  where `<task>` is the name the workflow gave you.
- Before writing the PR files, check the change narrowly, and fix or drop
  whatever fails. Run the test files you added or changed, and those that
  directly cover the code you touched, with `uv run pytest <files>` or
  `pnpm --dir web test <files>`, plus `uv run ruff check` and
  `uv run ruff format` on the Python files you touched, and `make typecheck`,
  which takes about a minute and catches callers the tests miss. Do not run a
  whole test suite, another `make` target, or anything that needs Docker: CI
  runs them on the PR. If no test covers the change, run no tests.
- If a change affects a generated artifact, regenerate it as
  [AGENTS.md](../../AGENTS.md#generated-artifacts) describes and commit it.
- Commit messages follow Conventional Commits. Do not add a `Co-Authored-By`
  trailer or a "Generated with" line.
- Commit on the branch and leave it checked out. Do not push it, and do not
  open the PR: you hold no token that can, and the workflow does both after
  you exit.

If nothing is worth proposing, say so and exit without writing the PR files.

## The pull request

Describe it in two files under `.automation/pr/`, which git ignores: the
workflow opens the PR from them, labeled `automation`.

- **`title`**: one line, in Conventional Commits, which `otari-pr-title.yml`
  enforces: `type(scope): summary`, all lower case, no trailing period, with
  the type taken from that workflow's list by what the change is.
- **`body.md`**: two sections.
  - `## Description`: what was wrong and why the change fixes it, in plain
    English for a reviewer with no context.
  - `## How to test it locally`: the commands you ran and what they reported.

The workflow ends the body with the model that wrote the PR and the run link,
so do not add either.

Write in the house style AGENTS.md sets: US English, and no em dashes or `--`
used as separators.
