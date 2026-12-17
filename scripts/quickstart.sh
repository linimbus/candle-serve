#!/usr/bin/env bash
# One-shot local deployment: install Rust, download models, build, and start.
#
#   ./scripts/quickstart.sh                 # download models if needed, then serve
#   ./scripts/quickstart.sh --skip-download # serve with existing models
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -f scripts/proxy.env ]]; then
  # shellcheck disable=SC1091
  source scripts/proxy.env
fi

if ! command -v cargo >/dev/null 2>&1; then
  "$ROOT/scripts/install_rust.sh"
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi

SKIP_DOWNLOAD=0
if [[ "${1:-}" == "--skip-download" ]]; then
  SKIP_DOWNLOAD=1
  shift
fi

if [[ "$SKIP_DOWNLOAD" != "1" ]]; then
  "$ROOT/scripts/download.sh"
fi
"$ROOT/scripts/build.sh"
exec "$ROOT/scripts/run.sh" "$@"
