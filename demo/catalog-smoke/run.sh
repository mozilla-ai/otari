#!/usr/bin/env bash
# Run the gateway on this machine with three people to sign in as, for a smoke
# test on the LAN. Bring your own provider keys.
#
#   demo/catalog-smoke/run.sh [--port 8000] [--no-build] [--reset]
#
# Builds the dashboard, writes a config from config.template.yml, starts the
# gateway on 0.0.0.0, seeds three people to sign in as (seed.py), and prints
# who they are. State lives in demo/catalog-smoke/.state and survives runs;
# --reset starts the database over, --no-build skips the dashboard build.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
STATE="$HERE/.state"
PORT=8000
BUILD=1
RESET=0

while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --no-build) BUILD=0; shift ;;
    --reset) RESET=1; shift ;;
    -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

for tool in uv pnpm python3; do
  command -v "$tool" >/dev/null || { echo "$tool is required (see AGENTS.md)" >&2; exit 1; }
done

mkdir -p "$STATE"
[ -f "$STATE/.gitignore" ] || echo '*' > "$STATE/.gitignore"
if [ "$RESET" = 1 ]; then
  rm -f "$STATE/otari.db" "$STATE/otari.db-wal" "$STATE/otari.db-shm" "$STATE/seeded" "$STATE/config.yml" \
    "$STATE/password" "$STATE/mail.txt"
fi

# One master key and one credential-encryption key per state directory, so a
# phone that signed in yesterday still can, and a provider key stored through
# the dashboard still decrypts.
if [ ! -f "$STATE/master-key" ]; then
  python3 -c 'import secrets; print("otari-mk-" + secrets.token_urlsafe(32))' > "$STATE/master-key"
fi
if [ ! -f "$STATE/secret-key" ]; then
  (cd "$ROOT" && uv run otari gen-secret-key) > "$STATE/secret-key"
fi
if [ ! -f "$STATE/provider-account-pepper" ]; then
  (cd "$ROOT" && uv run otari gen-provider-account-pepper) > "$STATE/provider-account-pepper"
fi
MASTER_KEY="$(cat "$STATE/master-key")"
export OTARI_SECRET_KEY="$(cat "$STATE/secret-key")"
export OTARI_PROVIDER_ACCOUNT_PEPPER="$(cat "$STATE/provider-account-pepper")"

LAN_IP="$( (ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || hostname -I 2>/dev/null | awk '{print $1}') || true)"
PUBLIC_BASE_URL="http://${LAN_IP:-localhost}:$PORT"
MAIL_PORT=8026

# The config is written once and then left alone, so a provider key you put in
# it stays put across runs. --reset writes it fresh.
if [ ! -f "$STATE/config.yml" ]; then
  sed "s|__MASTER_KEY__|$MASTER_KEY|; s|__DB__|$STATE/otari.db|; s|__PUBLIC_BASE_URL__|$PUBLIC_BASE_URL|; s|__MAIL_PORT__|$MAIL_PORT|" \
    "$HERE/config.template.yml" > "$STATE/config.yml"
elif grep -q 'mail_transport: console' "$STATE/config.yml"; then
  echo "$STATE/config.yml has no working mail transport; copy your provider keys out of it and run with --reset" >&2
  exit 1
fi

if [ "$BUILD" = 1 ]; then
  echo "Building the dashboard (pnpm install + vite build)…"
  (cd "$ROOT" && make dashboard >/dev/null)
fi

cd "$ROOT"
touch "$STATE/mail.txt"
: > "$STATE/mail.log"
python3 "$HERE/mail_sink.py" "$MAIL_PORT" "$STATE/mail.txt" >> "$STATE/mail.log" 2>&1 &
MAIL_SINK=$!
GATEWAY=
trap 'kill $GATEWAY "$MAIL_SINK" 2>/dev/null; wait $GATEWAY "$MAIL_SINK" 2>/dev/null' EXIT INT TERM
# Another process may own the port, so the sink itself has to say it is listening.
until grep -q '^listening' "$STATE/mail.log"; do
  if ! kill -0 "$MAIL_SINK" 2>/dev/null; then
    echo "the mail sink did not start; see $STATE/mail.log" >&2
    exit 1
  fi
  sleep 0.2
done
uv run otari serve --config "$STATE/config.yml" --host 0.0.0.0 --port "$PORT" > "$STATE/gateway.log" 2>&1 &
GATEWAY=$!
echo "$GATEWAY" > "$STATE/gateway.pid"

READY=0
for _ in $(seq 1 90); do
  if curl -sf "http://127.0.0.1:$PORT/api/v1/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  if ! kill -0 "$GATEWAY" 2>/dev/null; then
    echo "the gateway exited before answering; see $STATE/gateway.log" >&2
    exit 1
  fi
  sleep 1
done
if [ "$READY" != 1 ]; then
  echo "the gateway did not answer /health within 90 seconds; see $STATE/gateway.log" >&2
  exit 1
fi

# One random password per state directory rather than a fixed one: this binds
# to 0.0.0.0, so a known password would hand platform-admin access to anyone on
# the network. OTARI_SMOKE_PASSWORD overrides it, and --reset draws a new one.
if [ -n "${OTARI_SMOKE_PASSWORD:-}" ]; then
  PASSWORD="$OTARI_SMOKE_PASSWORD"
else
  if [ ! -f "$STATE/password" ]; then
    python3 -c 'import secrets; print(secrets.token_urlsafe(12))' > "$STATE/password"
    chmod 600 "$STATE/password"
  fi
  PASSWORD="$(cat "$STATE/password")"
fi
if [ ! -f "$STATE/seeded" ]; then
  OTARI_BASE="http://127.0.0.1:$PORT" OTARI_MASTER_KEY="$MASTER_KEY" OTARI_MAIL="$STATE/mail.txt" \
    OTARI_SMOKE_PASSWORD="$PASSWORD" python3 "$HERE/seed.py"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$STATE/seeded"
fi

cat <<EOF

  Otari catalog smoke
  ───────────────────
  Dashboard   http://localhost:$PORT/            ${LAN_IP:+(LAN: http://$LAN_IP:$PORT/)}
  Public      http://localhost:$PORT/#/models    (signed out)
  Master key  $MASTER_KEY                        (the API credential; header Authorization: Bearer)
  Config      $STATE/config.yml                  (put provider keys here and restart, or add them on Providers)
  Log         $STATE/gateway.log
  Mail        $STATE/mail.txt                    (invitation and verification links land here)

  Sign in as                      password: $PASSWORD
  ───────────────────────────────────────────────────────
  Platform admin   operator@otari.local   owns the deployment: Settings, the catalog and price
                                          controls on Providers, Accounts, every provider and org
  Org admin        admin@acme.local       admin of Acme: its rate overrides, provider keys, members,
                                          budgets; sees the deployment's prices, cannot change them
  Member           member@acme.local      member of Acme: browses the catalog at Acme's rates,
                                          makes their own API keys, sees their own usage

  Ctrl-C stops the gateway.

EOF
wait "$GATEWAY"
