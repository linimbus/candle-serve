#!/usr/bin/env bash
# Download all bundled models (BGE-M3, XLM-R base, Qwen2.5-0.5B-Instruct, SmolLM2-360M-Instruct).
#
# Examples:
#   ./scripts/download.sh
#   ./scripts/download.sh --models bge-m3,smollm2-360m-instruct
#   ./scripts/download.sh --endpoint https://hf-mirror.com
#   ./scripts/download.sh --repo Qwen/Qwen2.5-1.5B-Instruct --dir qwen2.5-1.5b-instruct
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -f scripts/proxy.env ]]; then
  # shellcheck disable=SC1091
  source scripts/proxy.env
fi
if [[ "${CANDLE_NO_PROXY:-0}" == "1" ]]; then
  unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy
fi

if [[ -x "$ROOT/bin/candle-serve" ]]; then
  BIN="$ROOT/bin/candle-serve"
elif [[ -x "$ROOT/target/release/candle-serve" ]]; then
  BIN="$ROOT/target/release/candle-serve"
else
  echo "Building candle-serve first..."
  "$ROOT/scripts/build.sh"
  BIN="$ROOT/target/release/candle-serve"
fi

exec "$BIN" download --output "${CANDLE_MODELS_DIR:-$ROOT/models}" "$@"
