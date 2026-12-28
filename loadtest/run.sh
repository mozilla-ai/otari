#!/usr/bin/env bash
# Compare two Otari images under load on this machine (README.md):
#
#   ./run.sh BASE_IMAGE HEAD_IMAGE
#
# Starts the stack, lets the two images take turns, runs the checks in
# comparison.py (pytest: one line per check), prints the report and removes the
# stack. Exits non-zero when a check fails.
set -euo pipefail
cd "$(dirname "$0")"
base=${1:?usage: ./run.sh BASE_IMAGE HEAD_IMAGE}
head=${2:?usage: ./run.sh BASE_IMAGE HEAD_IMAGE}
dir="results/ab-$(date +%Y%m%d-%H%M%S)"

dc() { docker compose "$@"; }
# tool [NAME=VALUE ...] -- COMMAND ...: COMMAND in the tools container, on the stack's network.
tool() {
  local env=()
  while [[ $1 != -- ]]; do env+=(-e "$1"); shift; done
  shift
  dc exec -T ${env[@]+"${env[@]}"} tools uv run --quiet --frozen --only-group loadtest "$@"
}
# use VARIANT IMAGE: IMAGE as the replica under test, on database ab_VARIANT, freshly started.
use() {
  echo ">>> $1: $2"
  OTARI_IMAGE=$2 LOADTEST_DATABASE_URL="postgresql://otari:otari@postgres:5432/ab_$1" \
    dc up -d --no-deps --force-recreate --wait otari >/dev/null 2>&1 || { dc logs --tail 50 otari; return 1; }
}

# The kernel's page cache, for the whole machine (Docker Desktop's VM on a Mac):
# a cold read must find nothing a previous Postgres container left cached.
drop_caches() {
  docker run --rm --privileged --entrypoint sh postgres:17-alpine -c 'sync && echo 3 > /proc/sys/vm/drop_caches'
}

trap 'dc down -v >/dev/null 2>&1' EXIT
docker volume create otari-loadtest-uv-cache >/dev/null
dc up -d --wait postgres redis fakeprovider tools >/dev/null 2>&1
# A database per build: a migration in head would break base on a shared one.
for variant in base head; do
  dc exec -T postgres psql -U otari -q -c "CREATE DATABASE ab_$variant" >/dev/null
done

order=$(tool "BASE_REF=${BASE_REF:-$base}" "HEAD_REF=${HEAD_REF:-$head}" \
  "BASE_ID=$(docker image inspect -f '{{.Id}}' "$base")" "HEAD_ID=$(docker image inspect -f '{{.Id}}' "$head")" \
  -- python ab.py prepare --dir "$dir")
image_of() { if [[ $1 == base ]]; then echo "$base"; else echo "$head"; fi; }
# Each build's month of usage, and its hourly rollup built over it as the worker's
# backfill would have by then, before any turn is timed.
for variant in base head; do
  { use "$variant" "$(image_of "$variant")" \
    && tool -- python ab.py seed --dir "$dir" --variant "$variant" \
    && dc exec -T otari python - <build_rollup.py \
    && has_rollup=$(dc exec -T postgres psql -U otari -d "ab_$variant" -v ON_ERROR_STOP=1 -tAc \
      "SELECT to_regclass('usage_hourly') IS NOT NULL") \
    && { [[ $has_rollup != t ]] || dc exec -T postgres psql -U otari -d "ab_$variant" -v ON_ERROR_STOP=1 -q -c "VACUUM ANALYZE usage_hourly"; }; } \
    || { echo "!!! seeding $variant failed"; exit 1; }
done
# The database seeded last is still in Postgres' buffer cache and the other is not, which
# alone can move a full scan by a quarter on every turn. A restart empties it for both.
dc up -d --no-deps --force-recreate --wait postgres >/dev/null 2>&1 \
  || { echo "!!! restarting Postgres after seeding failed"; exit 1; }
turn=0
for variant in $order; do
  turn=$((turn + 1))
  if [[ $variant == base ]]; then last_base=$turn; else last_head=$turn; fi
done
# A turn that fails leaves its runs missing, which a check then reports. A build's
# statements are counted on its last turn's replica, which saves starting another.
turn=0
for variant in $order; do
  turn=$((turn + 1))
  if ! use "$variant" "$(image_of "$variant")"; then
    echo "!!! turn $turn failed"
    continue
  fi
  tool -- python ab.py turn --dir "$dir" --variant "$variant" --turn "$turn" || echo "!!! turn $turn failed"
  last=$last_head
  if [[ $variant == base ]]; then last=$last_base; fi
  if [[ $turn == "$last" ]]; then
    tool -- python ab.py statements --dir "$dir" --variant "$variant" || echo "!!! statements for $variant failed"
  fi
done

# Cold reads, last because they restart Postgres: with a buffer cache far smaller
# than the seeded rows, and the page cache dropped before each read. Reported, not
# judged, so a failure here skips them rather than the checks below.
cold_variants="base head"
LOADTEST_PG_SHARED_BUFFERS=16MB dc up -d --no-deps --force-recreate --wait postgres >/dev/null 2>&1 \
  || { echo "!!! restarting Postgres for the cold reads failed"; cold_variants=; }
for variant in $cold_variants; do
  use "$variant" "$(image_of "$variant")" && tool -- python ab.py warm \
    || { echo "!!! cold reads for $variant failed"; continue; }
  for read in $(tool -- python ab.py cold-reads); do
    for rep in 1 2; do
      drop_caches || { echo "!!! dropping the page cache failed, cold $read for $variant skipped"; continue; }
      tool -- python ab.py cold --dir "$dir" --variant "$variant" --read "$read" --rep "$rep" \
        || echo "!!! cold $read for $variant failed"
    done
  done
done

status=0
tool "LOADTEST_AB_DIR=$dir" "LOADTEST_ACCEPT_REGRESSION=${LOADTEST_ACCEPT_REGRESSION:-0}" -- \
  pytest comparison.py || status=$?
cat "$dir/report.md" 2>/dev/null || true
echo "report: loadtest/$dir/report.md, figures: loadtest/$dir/perf.json"
exit $status
