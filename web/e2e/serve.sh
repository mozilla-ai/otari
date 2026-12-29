#!/usr/bin/env bash
# Boot a gateway for the Playwright E2E suite: a fresh SQLite DB, migrated to
# head, serving the built dashboard bundle. `pnpm run e2e`
# builds it first, so the suite always runs against fresh output. Invoked by
# Playwright's webServer (see web/playwright.config.ts).
set -euo pipefail

# Run from the repo root regardless of Playwright's working directory (web/).
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

config="web/e2e/otari.yml"

# A throwaway Fernet key so provider credentials can be stored during the run;
# not a secret (E2E-only, on an ephemeral DB).
export OTARI_SECRET_KEY="${OTARI_SECRET_KEY:-wdhWKyd1gwpMjxj9h4EbpW9B6pilzfrNTe0wTnwqPHg=}"
# Provider copies are on by default, and the gateway will not start without a
# pepper of its own. Also not a secret, for the same reason.
export OTARI_PROVIDER_ACCOUNT_PEPPER="${OTARI_PROVIDER_ACCOUNT_PEPPER:-e2e-provider-account-pepper-not-a-secret}"

# Start each run from an empty database so onboarding and the seeded flows are
# deterministic.
rm -f web/e2e/e2e.db web/e2e/e2e.db-wal web/e2e/e2e.db-shm

# In memory where Linux offers it. Migrating an empty SQLite file waits on over
# 3,000 disk syncs, which on a slow disk outlast Playwright's wait for the server.
if [[ -z "${OTARI_DATABASE_URL:-}" && -w /dev/shm ]]; then
  dir="/dev/shm/otari-e2e-$(id -u)-$(pwd -P | cksum | cut -d' ' -f1)"
  rm -rf "$dir"
  mkdir -m 700 "$dir"
  export OTARI_DATABASE_URL="sqlite:///$dir/e2e.db"
fi

uv run otari migrate --config "$config"
exec uv run otari serve --config "$config"
