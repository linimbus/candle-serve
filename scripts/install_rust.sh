#!/usr/bin/env bash
# Install the Rust toolchain (uses scripts/proxy.env when present).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$ROOT/scripts/proxy.env" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/scripts/proxy.env"
fi

if command -v cargo >/dev/null 2>&1; then
  echo "cargo is already installed: $(cargo --version)"
  exit 0
fi

echo "Installing Rust via rustup..."
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o /tmp/rustup-init.sh
sh /tmp/rustup-init.sh -y --default-toolchain stable --profile default
# shellcheck disable=SC1091
source "$HOME/.cargo/env"
echo "Installed: $(cargo --version)"
