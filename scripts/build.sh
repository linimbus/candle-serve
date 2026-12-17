#!/usr/bin/env bash
# Build candle-serve in release mode.
#
# Environment:
#   CANDLE_FEATURES="metal,accelerate"  extra Cargo features
#   CANDLE_METAL=1                      enable the Metal backend on macOS
#   CANDLE_CUDA=1                       enable the CUDA backend on Linux
#   CANDLE_NATIVE=0                     disable -C target-cpu=native
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -f scripts/proxy.env ]]; then
  # shellcheck disable=SC1091
  source scripts/proxy.env
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "cargo not found, running scripts/install_rust.sh"
  "$ROOT/scripts/install_rust.sh"
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi

FEATURES="${CANDLE_FEATURES:-}"
if [[ "${CANDLE_METAL:-0}" == "1" && "$(uname -s)" == "Darwin" ]]; then
  FEATURES="${FEATURES:+$FEATURES,}metal"
fi
if [[ "${CANDLE_CUDA:-0}" == "1" ]]; then
  FEATURES="${FEATURES:+$FEATURES,}cuda"
fi

if [[ "${CANDLE_NATIVE:-1}" == "1" ]]; then
  export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native"
fi

echo "Building candle-serve${FEATURES:+ (features: $FEATURES)}..."
if [[ -n "$FEATURES" ]]; then
  cargo build --release --features "$FEATURES"
else
  cargo build --release
fi
echo "Binary: $ROOT/target/release/candle-serve"
