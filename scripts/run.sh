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

# Release packages ship bin/candle-serve; a source checkout builds target/release.
if [[ -x "$ROOT/bin/candle-serve" ]]; then
  BIN="$ROOT/bin/candle-serve"
elif [[ -x "$ROOT/target/release/candle-serve" ]]; then
  BIN="$ROOT/target/release/candle-serve"
else
  "$ROOT/scripts/build.sh"
  BIN="$ROOT/target/release/candle-serve"
fi

exec "$BIN" serve --config "${CANDLE_SERVE_CONFIG:-$ROOT/config/config.toml}" "$@"
