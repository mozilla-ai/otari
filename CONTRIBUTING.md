# Contributing to Otari

## Before you start

- Search [existing issues](https://github.com/mozilla-ai/otari/issues) and [open PRs](https://github.com/mozilla-ai/otari/pulls) to avoid duplicates.
- For significant changes (new endpoints, auth changes, breaking config changes, new dependencies), open an issue first to align on approach.
- All contributors must follow Mozilla's [Community Participation Guidelines](https://www.mozilla.org/about/governance/policies/participation/).

## Is this an Otari change or an any-llm change?

Otari dispatches every provider call through
[any-llm](https://github.com/mozilla-ai/any-llm). Much of what looks like an
Otari bug is a provider integration bug, and fixing it here means patching
around the SDK instead of fixing it for every any-llm user. Work out which repo
owns the change before writing code.

**The seam:** any-llm owns talking to a provider. Otari owns deciding whether a
call happens, with which credentials, and what it cost.

**The test:** reproduce it without Otari. If a direct any-llm call shows the same
behavior, it belongs upstream.

```python
# pip install "any-llm-sdk[all]"
import asyncio
from any_llm import acompletion

print(
    asyncio.run(
        acompletion(
            model="openai:gpt-4o-mini",  # your provider:model
            messages=[{"role": "user", "content": "hi"}],
            # plus the param or option you think Otari is mishandling
        )
    )
)
```

**File it in [any-llm](https://github.com/mozilla-ai/any-llm/issues) if:**

- a provider is unsupported, or needs a new implementation
- a request param is dropped or mistranslated on the way to a provider SDK
- a provider's response or stream chunks are not normalized to the OpenAI shape
- `list_models` behavior, a provider capability flag, a credential env var name, or a default base URL is wrong
- a provider SDK upgrade breaks the call itself

**File it here if it touches:**

- keys, users, orgs, workspaces, budgets, usage records, or pricing
- route schemas, the OpenAPI spec, or the Anthropic and Responses envelopes
- routing, or fallback across attempts
- `config.yml` layering, the `providers:` block, or provider instances and aliases
- the dashboard, built-in tools, the MCP loop, or guardrails

Two things that look upstream but are ours: the per-provider setup guides in
`docs/providers/`, and how a provider error becomes a status code and a
sanitized message.

### When the fix is upstream but Otari cannot wait

Otari sometimes has to carry a workaround while any-llm catches up. That is a
legitimate PR here, with conditions: keep the shim as small as the problem
allows, comment it with a link to the any-llm issue, and open an Otari issue to
remove it once the SDK pin moves. The worked example is `service_tier` on chat
completions: [#561](https://github.com/mozilla-ai/otari/pull/561) declared it by
hand while any-llm's `CompletionParams` lacked it, and
[#565](https://github.com/mozilla-ai/otari/issues/565) removed the declaration
once the pin moved. File the upstream issue first; a shim with no upstream issue
is permanent by accident.

## Does this change belong in Otari?

Decide where a change goes before writing it. There are four answers.

| The change | Where it goes |
| --- | --- |
| A feature most deployments want, that the project will maintain | A pull request to Otari |
| A different implementation of something Otari already has, such as a search backend, a telemetry store or an identity policy | Configuration, or an adapter for a port Otari already has. Where Otari has no port for it yet, the port itself is a pull request to Otari |
| Something only one deployment wants, or that the project will not maintain | That deployment's overlay |
| Code loaded into a running gateway at runtime, from an installed package, a directory or a download | Not supported |

**For a change proposed to core**, maintainers weigh three things:

- whether most deployments want it
- whether the project can maintain it
- whether it is secure, and respects the terms of any third-party service it calls

A change that most deployments do not want, or that the project cannot
maintain, still has a home in its deployment's overlay, maintained by the
people who run that deployment.

Code in the gateway's process has the gateway's access to credentials, the
database and every request, so it is chosen when a deployment is built and
never installed into a running gateway. That is why the last row is not
supported, and why the boundary check refuses package discovery in Otari's
code.

[Where new code goes](ARCHITECTURE.md#where-new-code-goes) maps each kind of
change to its mechanism, and
[How a port is resolved](ARCHITECTURE.md#how-a-port-is-resolved) explains ports
and overlays. If no row fits, open an issue and ask.

## Dev setup

**Prerequisites:** Python 3.13+, `uv` 0.13.7, the floor of `required-version` in `pyproject.toml` and the release CI and the Docker images install (uv refuses every command outside that range, and `make check-uv`, also a pre-commit hook, refuses any other release inside it; `uv self update <version>` moves an installer-managed uv), Docker (for integration tests).

```bash
git clone https://github.com/mozilla-ai/otari
cd otari
uv venv && source .venv/bin/activate
uv sync --dev
cp config.example.yml config.yml
# Set master_key and at least one provider. If you don't have a local Postgres,
# change database_url to: sqlite+aiosqlite:///./otari.db
uv run otari serve --config config.yml
```

For hot reload: `make dev`. Where Docker is running, it also starts the
development mail sink that `.env.example` points at, so signup verification, a
password reset and an invitation can be followed through its inbox at
`http://localhost:8025` (see [Mail](docs/configuration.md#mail)).

The `otari` command itself is owned by the workspace member at `cli/` (the
`otari-agent` distribution), which holds the laptop-side commands (`hook`,
`import`) and none of the server. `uv sync` installs it next to the gateway, and
the gateway attaches `serve` and the other server commands to it, so the one
`otari` in your venv has both sets. See [cli/README.md](cli/README.md) for
building it alone.

## Making changes

Branch naming: `feature/`, `fix/`, `docs/`, `refactor/`.

```bash
git checkout -b fix/your-description
```

After making changes:

```bash
make lint        # Python pre-commit hooks + dashboard Biome, fixing what they can
make typecheck   # mypy --strict + dashboard tsc
make test        # unit + integration
```

Run a single test: `uv run pytest tests/unit/test_gateway_cli.py -v`

If you changed any API routes or schemas, regenerate the generated artifact and commit it:

```bash
uv run python scripts/generate_openapi.py
make openapi-check
```

## Dependencies

Most dependencies are floored (`>=`) rather than pinned, and `uv.lock` is committed
because CI and the Docker image both install from it with `--frozen`. Three mechanisms
keep it current, and they cover different things:

- **Dependabot** (`.github/dependabot.yml`) opens monthly version-update PRs for the
  `uv`, `github-actions`, `docker` and dashboard (`npm`, which covers pnpm)
  ecosystems. Security updates are separate, need no config, and cover every
  ecosystem here but the dashboard: they follow alerts, and the dependency graph
  reads only the first of the two YAML documents pnpm 11+ writes to
  `web/pnpm-lock.yaml`, the one pinning pnpm itself, so it raises none for the
  dashboard's packages.
- **`.github/workflows/otari-dashboard-audit.yml`** stands in for those
  security alerts on the dashboard. It runs `pnpm audit` against `web/pnpm-lock.yaml`
  on every PR that changes the dashboard's dependencies and weekly, failing on a
  high or critical advisory, and keeps a tracking issue open while one remains.
  Run it locally with `pnpm --dir web audit`.
- **`.github/workflows/otari-osv-scanner.yml`** fails on any known advisory in
  `uv.lock` or `integrations/e2e/uv.lock`. It runs on every PR that changes either,
  on `main` and weekly, and it also catches a version that an override in
  `pyproject.toml` holds where a security update cannot move it. An advisory that
  cannot be fixed yet goes in `osv-scanner.toml` with a reason and an
  `effectiveUntil` at most 60 days out. Run it locally with
  `osv-scanner scan --config=osv-scanner.toml -L uv.lock -L integrations/e2e/uv.lock`.

Dependabot moves a direct dependency by raising its floor, and an indirect one only
when an advisory names it. An indirect dependency with no advisory stays at the
version it was first locked at until the lock is refreshed by hand:

```bash
uv lock --upgrade --dry-run                    # what would move, and to where
uv lock --upgrade-package httpx                # refresh one package
uv lock --upgrade                              # refresh everything
```

Neither ecosystem resolves a release younger than 7 days (`exclude-newer` in
`pyproject.toml`, `minimumReleaseAge` in `web/pnpm-workspace.yaml`), and Dependabot
waits as long before a version update. Dependabot's security updates skip that wait
but uv and pnpm do not, so a fix published today fails to resolve. Exempt that one
package for the bump, then remove the entry once the release is a week old:

- Python: add `name = false` to `exclude-newer-package` in `pyproject.toml`, then
  `uv lock --upgrade-package name`.
- Dashboard: add the package to `minimumReleaseAgeExclude` in
  `web/pnpm-workspace.yaml`, then update it.

A change to dependency resolution also owes the OSS-edition smoke gate, which boots
the packaged CLI with no dev dependencies:

```bash
uv run --frozen --no-dev python scripts/oss_edition_smoke.py
```

## Tests

- New features need tests covering the happy path and error cases.
- Unit tests for pure logic (`tests/unit/`), integration tests for route or database behavior (`tests/integration/`).
- Integration tests require PostgreSQL. They start Testcontainers by default;
  without Docker, set `TEST_DATABASE_URL` to a test server where workers may
  create and drop databases. Never use production, and do not run concurrent
  suites against the same server URL because their worker database names collide.

## Writing docs

`docs/` is the one source for [docs.otari.ai](https://docs.otari.ai), for otari.ai and for
your own gateway alike, and it publishes with each release. The pages are flat files in
`docs/`; [`docs/SUMMARY.md`](docs/SUMMARY.md) places each one in the site.

Each `#` heading of `SUMMARY.md` is one entry of the site's top bar, and its `##` headings
are the sidebar groups under it:

| Top bar | For |
| --- | --- |
| Otari | What Otari is, a first request, and the otari.ai guide: concepts, dashboard how-tos, workspace tools, integrations, the playground |
| Guides | Doing one thing with Otari: access, the dashboard, agents and frameworks, guardrails, observability |
| Self-Hosting | Deploying, configuring and operating your own gateway |
| Reference | Lookup material: the API, models, routing, tools, file formats, protocols |

Write each page as one [Diátaxis](https://diataxis.fr) kind: a tutorial, a how-to guide,
reference, or explanation. A section of another kind goes on a page of that kind, linked.

Say otari.ai or your own gateway only where it changes something:

1. **Write for the product, not the deployment.** If a sentence is true on both, mention
   neither.
2. **Base URLs live in one place.** The API reference's [Base URL](docs/api-reference.md#base-url)
   section gives them, with the form each SDK expects; elsewhere, use one in a command, or
   link there.
3. **A procedure for running a gateway belongs in Self-Hosting**, and what only the service
   has, such as billing, says so in its title.

A new page owes an entry in `docs/SUMMARY.md`, and `tests/unit/test_gitbook_site.py` fails
without one. A page's URL comes from its top-bar entry, its sidebar group and its file name,
so moving or renaming a page changes its URL. Images go in `docs/assets/`. Spell in US
English and avoid em dashes, as [AGENTS.md](AGENTS.md#writing-style) says.

## Pull requests

- PR titles must follow [Conventional Commits](https://www.conventionalcommits.org/); CI enforces this.
- PRs are squash-merged, so the title is what ends up in the changelog.
- Mark a breaking change with `!` in the title, for example `feat(api)!: ...`. See [Breaking changes](RELEASE.md#breaking-changes).
- Keep diffs focused; avoid unrelated refactors in the same PR.
- Do not hand-edit `CHANGELOG.md`; it is regenerated from commit history at release time.
- Until one of your PRs has been approved or merged, keep only one open at a time. CI closes any extra PRs from a first-time contributor (keeping the oldest open); reopen them once the first PR is approved. A maintainer can exempt a PR with the `skip-pr-limit` label.
- Before opening a PR for an issue, check whether an open PR is already linked to it, and keep no more than four PRs open at a time. CI comments on a PR that duplicates another, and closes a newly opened or reopened PR that would take you past four (unless it carries the `skip-pr-limit` label).

## Questions?

- [GitHub Discussions](https://github.com/mozilla-ai/otari/discussions) for design questions.
- [Discord](https://discord.gg/ZfZPfTdtSe) for quick questions.
- Tag `@maintainers` in an issue if you need guidance.

**License:** By contributing, you agree your contributions will be licensed under Apache 2.0 (see [LICENSE](LICENSE)).
