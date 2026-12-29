# AGENTS.md

Operational reference for coding agents in this repository.
Root `CLAUDE.md` is a `@AGENTS.md` import; always edit `AGENTS.md`, never `CLAUDE.md`.

## Workspace & Package Boundaries
- **Gateway (`src/gateway/`)**: Python package is named `gateway` (PyPI `otari` is the client SDK). User-facing CLI, env vars, and docs use `otari`.
- **Laptop CLI (`cli/`, package `otari_agent`)**: Agent guardrails evaluator, hook CLI, and transcript parser. Gateway depends on `otari_agent`; `otari_agent` must never import `gateway` or server dependencies (`fastapi`, `sqlalchemy`, `pydantic`, `any-llm`, `uvicorn`), except `otari_agent/cli.py` importing `gateway.cli` behind a `find_spec` guard to register server commands when installed.
- **Search, Fetch & Vector (`any-search/`, `any-fetch/`, `any-vector/`)**: Standalone `httpx` + `pydantic` libraries (`any_search`, `any_fetch`, `any_vector`). Must not import `gateway`, server packages, or each other.
- **Memory (`any-memory/`)**: Built the same way (`any_memory`), wrapped as a `MemoryBackend` by `gateway.adapters.external_memory_adapter`. The wire contract a third party implements is `docs/memory-provider-protocol.md` with the hand-maintained `docs/public/memory-provider-openapi.yaml`; `tests/unit/test_memory_provider_contract.py` fails when they disagree.
- **LLM Dispatch**: Provider calls go through `any-llm` (`any_llm`), not custom HTTP clients. Check `CONTRIBUTING.md` when deciding whether a provider fix belongs upstream.
- **Plugins & Integrations**: Claude Code plugins live in `plugins/` (listed in `.claude-plugin/marketplace.json`; bump manifest `version` on change). `integrations/` holds `pydantic-ai-otari` and `langchain-otari` (locked in `integrations/e2e/uv.lock`, not root `uv.lock`).
- **Architecture & Domains**: Read `ARCHITECTURE.md` before adding a port/adapter or crossing the OSS/overlay boundary, and `DOMAINS.md` before adding or moving backend domain modules.

## Commands & Checks
- Check `make help` first and prefer `make` targets over bare tools:
  - `make lint` runs `lint-python` (`.pre-commit-config.yaml`: `check_architecture.py`, `check_alembic_heads.py`, `check-uv-version`, `ruff check`, `ruff format`) and `lint-web` (Biome, including `web/src/` layer import rules: `design-system` -> `shared` -> `features` -> `app`).
  - `make typecheck` runs `mypy` and `tsc`.
  - `make lint-workflows` runs `zizmor` when touching `.github/workflows/` or `.github/actions/`.
- **Tests**:
  - `make test-unit` / `make test-integration` / `make test-libs` / `make test-frameworks`.
  - Dashboard tests: `pnpm --dir web test` (use `pnpm`, never `npm`).
  - Dashboard screens: read `web/design/DESIGN.md` before you add or change anything a person sees, and follow its four steps. The last is to look: `LOOK=/people pnpm --dir web run e2e:look` saves pictures of that route.
  - Dashboard lines: a page never draws its own; the shared components do (`web/design/lines.md`). After a dashboard change, build and run `pnpm --dir web run e2e:lines`, which measures every route. `-g "/budgets"` narrows it.
  - Integration tests require PostgreSQL (`TEST_DATABASE_URL` server URL with `CREATE DATABASE` privileges, or Docker Testcontainers `postgres:17`). Each xdist worker creates/drops its own `postgres_gw*` database; never share one `TEST_DATABASE_URL` across concurrent runs.
  - OSS standalone smoke test (stdlib-only, `--no-dev`): `uv run --frozen --no-dev python scripts/oss_edition_smoke.py`.
  - Never add global pytest `reruns`; mark genuinely flaky tests with `@pytest.mark.flaky(reruns=...)` and a reason.

## Generated Artifacts & Manifests
- **OpenAPI spec (`docs/public/openapi.json`)**: Regenerate with `uv run python scripts/generate_openapi.py` whenever routes, schemas, or route docstrings change (`make openapi-check` validates). Note: `docs/public/code-execution-openapi.yaml` is hand-maintained alongside `docs/code-execution-protocol.md`.
- **SDK endpoint manifest (`scripts/sdk_codegen/sdk-endpoints.txt`)**: Classify every new `METHOD path` as `[covered]` or `[excluded]` (`tests/unit/test_sdk_endpoint_coverage.py`).
- **Dashboard generated files**: `web/src/client/schema.ts` and `web/src/routeTree.gen.ts` are generated and committed (drift-checked in CI). `src/gateway/static/dashboard/` is not committed.
- **Docs (`docs/`)**: Every new `docs/` page requires an entry in `docs/SUMMARY.md` (`tests/unit/test_gitbook_site.py`). `README.md` structural changes (headings, code blocks, links) must be mirrored in `README.zh-CN.md` (`tests/unit/test_readme_translations.py`).
- **Releases & PR titles**: PRs squash-merge and `git-cliff` generates `CHANGELOG.md` at release time (do not hand-edit `CHANGELOG.md`). PR titles must follow Conventional Commits (`!` for breaking changes).

## Code & Style Conventions
- Keep changes minimal and idiomatic. Fix root causes in types and boundaries rather than adding source-grepping/AST unit tests or shrinking exemption lists.
- Comment only what the code cannot show and a reader would otherwise get wrong: external behavior (library, browser, jsdom quirks), cross-boundary contracts, races, security invariants. One or two lines, stated as fact. Never explain or justify the code, restate a test name, or narrate PR history, issue numbers, or what the code used to do; delete such comments when you touch them.
- Otari's custom HTTP headers use `Otari-*`, never `X-*` (`tests/unit/test_header_naming.py`).
- Never log secrets, tokens, or raw API keys, and never leak internal details in public error responses.
- Prose uses US English without em dashes or `--` separators.
- Never file a GitHub issue directly; draft it for a human to file.
