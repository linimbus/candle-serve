#!/usr/bin/env bash
# Start the HTTP server.
#   ./scripts/run.sh
#   ./scripts/run.sh --port 9000 --device cpu
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -f scripts/proxy.env ]]; then
  # shellcheck disable=SC1091
  source scripts/proxy.env
fi

BIN="$ROOT/target/release/candle-serve"
if [[ ! -x "$BIN" ]]; then
  "$ROOT/scripts/build.sh"
fi

exec "$BIN" serve --config "${CANDLE_SERVE_CONFIG:-$ROOT/config/config.toml}" "$@"
