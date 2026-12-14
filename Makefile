.PHONY: help dev dashboard test test-unit test-integration test-libs test-frameworks lint lint-python lint-web lint-workflows check-architecture check-baselines check-uv typecheck typecheck-python typecheck-web openapi-check changelog check-migrations

help:
	@printf "Available targets:\n"
	@printf "  dev  Run Otari with uvicorn --reload using .env, and the mail sink beside it\n"
	@printf "  dashboard Build the admin dashboard into src/gateway/static/dashboard\n"
	@printf "  test Run full test suite (unit + integration), across PYTEST_WORKERS workers\n"
	@printf "  test-unit Run unit tests, across PYTEST_WORKERS workers\n"
	@printf "  test-integration Run integration tests, across PYTEST_WORKERS workers\n"
	@printf "       PYTEST_WORKERS defaults to $(PYTEST_WORKERS). One PostgreSQL server serves them all,\n"
	@printf "       so run only one of these three at a time.\n"
	@printf "  test-libs Run the any-search, any-fetch and any-vector tests\n"
	@printf "  test-frameworks Run the agent-framework packages and docs pages against a real Otari\n"
	@printf "  lint Run every linter, fixing what it can (lint-python + lint-web)\n"
	@printf "  lint-python Run the pre-commit hooks: architecture, migrations, Ruff lint and format\n"
	@printf "  lint-web Run Biome over the dashboard\n"
	@printf "  lint-workflows Run zizmor over the GitHub workflows and actions\n"
	@printf "  check-architecture Enforce gateway layer rules (also run by lint)\n"
	@printf "  check-baselines Check no architecture baseline gains room since the branch point\n"
	@printf "  check-uv Check the installed uv is the release pyproject.toml pins (also run by lint)\n"
	@printf "  typecheck Run every type checker (typecheck-python + typecheck-web)\n"
	@printf "  typecheck-python Run mypy\n"
	@printf "  typecheck-web Run tsc over the dashboard\n"
	@printf "  openapi-check Verify the OpenAPI spec is up to date\n"
	@printf "  changelog Preview the generated CHANGELOG.md locally (git-cliff)\n"

# Starts the mail sink first, because a deployment that cannot deliver a link
# cannot prove a mailbox, and signup, verification, a password reset and an
# invitation all need one. Not fatal when Docker is absent: the rest of Otari
# runs without mail, so this says what is unavailable and carries on.
#
# Compose resolves its own settings and reports the address it published, so
# this target neither loads them for it nor derives that address a second time.
dev:
	@if docker info >/dev/null 2>&1; then \
		if started=$$(docker compose --profile mail up -d mailpit 2>&1); then \
			printf "mail sink on http://%s\n" "$$(docker compose --profile mail port mailpit 8025)"; \
		else \
			printf "mail sink did not start: link-bearing flows are unavailable\n%s\n" "$$started"; \
		fi; \
	else \
		printf "Docker is not running, so there is no mail sink: link-bearing flows are unavailable\n"; \
	fi
	@set -a; \
	if [ -f .env ]; then . ./.env; fi; \
	set +a; \
	uv run --env-file .env uvicorn gateway.dev:create_dev_app --factory --app-dir src --reload --host "$${OTARI_HOST:-0.0.0.0}" --port "$${OTARI_PORT:-8000}" --reload-dir src

# Build the dashboard bundle the gateway serves at "/". Not committed, so run
# this to see the dashboard from a source checkout (without it the gateway
# degrades to the tutorial page) and before building a wheel. The Docker image
# builds it in its own web stage and needs no local Node.
dashboard: web/node_modules/.install-stamp
	pnpm --dir web run build

# Reinstalling on every rebuild is the wrong price to pay now that the READMEs
# send developers to `make dashboard` to see the dashboard locally. Gate it on a
# stamp of our own rather than on one of pnpm's metadata files: pnpm writes both
# `.modules.yaml` and `.pnpm/lock.yaml`, but it leaves their mtimes alone when
# an install turns out to be a no-op, so either one can sit older than the
# lockfile forever and the gate would never close. Touching the stamp ourselves
# records what the rule actually cares about, which is that an install ran
# against this lockfile. `--frozen-lockfile` is the `npm ci` of pnpm: it
# installs exactly the lockfile and fails rather than rewriting it when
# package.json has moved on.
web/node_modules/.install-stamp: web/pnpm-lock.yaml web/package.json web/pnpm-workspace.yaml
	pnpm --dir web install --frozen-lockfile
	@touch $@

# Parallel here rather than in pytest.ini, so running one test stays serial and
# pays no worker startup. Each worker creates a PostgreSQL database of its own
# and drops it, so two of these targets must not run at once against one server.
#
# NOTE: A fixed count rather than `auto`. One server serves every worker, and at
# twelve the teardown that drops a database exceeds pytest's 120s timeout, which
# fails a test that passed. Four is measured clean on the whole suite. Raise it
# with `make test PYTEST_WORKERS=8` where the server can take it.
PYTEST_WORKERS ?= 4

test:
	uv run pytest -v -n $(PYTEST_WORKERS) tests/unit tests/integration

test-unit:
	uv run pytest -v -n $(PYTEST_WORKERS) tests/unit

test-integration:
	uv run pytest -v -n $(PYTEST_WORKERS) tests/integration

# One run per library: they have test files of the same names, and the
# repository's pytest imports a test module by its file name (the default
# import mode), so one run would fail to collect all but the first of each name.
test-libs:
	uv run pytest -v any-search/tests
	uv run pytest -v any-fetch/tests
	uv run pytest -v any-vector/tests

# Its own environment and lock (integrations/e2e/README.md), so the frameworks never enter uv.lock.
test-frameworks:
	cd integrations/e2e && uv run --locked pytest -v -c pyproject.toml --rootdir . . ../pydantic-ai-otari/tests ../langchain-otari/tests

# NOTE: The linters fix what they can in place, so a run can leave changes to commit.
lint: lint-python lint-web

lint-python:
	uv run pre-commit run --all-files --show-diff-on-failure

lint-web: web/node_modules/.install-stamp
	pnpm --dir web run lint:fix

# Audit the GitHub workflows for unsafe patterns; otari-zizmor.yml runs it. It
# is offline unless GH_TOKEN is set, which adds the audits that ask GitHub about
# each pinned action.
lint-workflows:
	uvx zizmor@1.33.1 .github/workflows .github/actions

# Enforce gateway layer rules with the standard library only.
# `make lint-python` runs it, and otari-lint.yml runs it as its own step instead, so a failure is named on the PR.
check-architecture:
	uv run python scripts/check_architecture.py

# Check that no baseline of the architecture check records more room than it did
# at the branch point. The check itself reads the number and the code it measures
# from one tree, so a change that adds a builder and raises the number to match
# passes it, and this is the half it cannot reach. The script refuses an empty
# earlier revision, so a git show that fails here is reported rather than read
# as an empty comparison. otari-baseline-regression.yml runs the same comparison on
# a pull request.
#
# The branch point is resolved on its own line because `git show ":path"` reads
# the staged copy, so folding a failed `git merge-base` into the argument would
# compare the change with itself and pass.
check-baselines:
	@branch_point=$$(git merge-base origin/main HEAD) && \
	[ -n "$$branch_point" ] && \
	git show "$$branch_point:scripts/check_architecture.py" | \
	uv run python scripts/check_no_baseline_regression.py --base - --head scripts/check_architecture.py

# uv refuses a version outside required-version, but any release inside the range
# can still rewrite the lock, so this holds the installed uv to the floor CI and the
# images install. --no-project: a check of the toolchain should not sync the project.
# --no-config: uv would otherwise refuse a release outside the range before this can
# name the pinned one; the script needs tomllib, hence the Python floor.
check-uv:
	uv run --no-project --no-config --python ">=3.11" python scripts/check_uv_version.py

# Refuse a branched revision graph. Cheap, and it runs before the suites so a
# rebase-away-from-correct branch says so in one line instead of failing every
# test that builds a schema.
check-migrations:
	uv run python scripts/check_alembic_heads.py

typecheck: typecheck-python typecheck-web

# The libraries' tests and scripts get a run each, for the same reason as
# test-libs: one mypy run refuses two modules of the same name. Those runs skip
# the unused-config note, since the gateway's per-module overrides name modules
# they never import.
typecheck-python:
	uv run mypy
	uv run mypy --no-warn-unused-configs any-search/tests any-search/scripts
	uv run mypy --no-warn-unused-configs any-fetch/tests any-fetch/scripts
	uv run mypy --no-warn-unused-configs any-vector/tests

typecheck-web: web/node_modules/.install-stamp
	pnpm --dir web run typecheck

openapi-check:
	uv run python scripts/generate_openapi.py --check

# Local preview only. CHANGELOG.md is generated at release time by the
# otari-release / otari-tag-release workflows; this target is for eyeballing
# what the next release notes will look like. Set GITHUB_TOKEN to resolve PR
# and author links. Pin git-cliff so local output matches CI.
changelog:
	uvx git-cliff@2.13.1 --config cliff.toml

# Local preview of the Homebrew formula otari-homebrew.yml renders at release,
# from the committed lock and a freshly built sdist. The tap's copy is never
# edited by hand; change packaging/homebrew/otari.rb.tmpl instead.
homebrew-formula:
	rm -rf build/homebrew
	uv build --package otari-cli --sdist -o build/homebrew
# A preview, so the version shown is the built file's own, known only after the
# build. The download URL only has to be right in otari-homebrew.yml, which
# passes the release tag; reading that tag here (git describe --exact-match)
# would instead fail on every checkout that is not sitting on one.
	uv run python scripts/homebrew_formula.py --version "$$(ls build/homebrew/otari_cli-*.tar.gz | sed -E 's|.*/otari_cli-(.*)\.tar\.gz|\1|')" --sdist "$$(ls build/homebrew/otari_cli-*.tar.gz)" --output build/homebrew/otari.rb
	@echo "Rendered build/homebrew/otari.rb"
