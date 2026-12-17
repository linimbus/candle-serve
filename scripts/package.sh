#!/usr/bin/env bash
# Build a self-contained candle-serve release archive for Linux or macOS.
#
# Usage:
#   ./scripts/package.sh
#   ./scripts/package.sh --target x86_64-apple-darwin
#   ./scripts/package.sh --version 1.0.0 --output dist
#
# Environment:
#   FEATURES="metal"     extra Cargo features (e.g. metal on macOS)
#   SKIP_BUILD=1         package an already built binary
#
# The archive layout is:
#   candle-serve-<version>-<target>/
#     bin/candle-serve
#     config/config.toml      (models_dir = ../models)
#     models/                 (empty; populated by scripts/download.sh)
#     scripts/                (run/download + proxy helpers)
#     deploy/                 (systemd unit, launchd plist)
#     README.md LICENSE VERSION
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VERSION="${VERSION:-$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)}"
TARGET="${TARGET:-}"
OUTPUT="${OUTPUT:-$ROOT/dist}"
FEATURES="${FEATURES:-}"
SKIP_BUILD="${SKIP_BUILD:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target) TARGET="$2"; shift 2 ;;
    --version) VERSION="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --features) FEATURES="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if ! command -v cargo >/dev/null 2>&1; then
  echo "error: cargo not found. Run scripts/install_rust.sh first." >&2
  exit 1
fi

HOST="$(rustc -vV | awk '/^host:/ {print $2}')"
TARGET="${TARGET:-$HOST}"

if [[ "$TARGET" == *windows* ]]; then
  echo "error: use scripts/package.ps1 to build the Windows .zip package" >&2
  exit 1
fi
if [[ -z "$VERSION" ]]; then
  echo "error: could not determine version from Cargo.toml" >&2
  exit 1
fi

mkdir -p "$OUTPUT"
OUTPUT="$(cd "$OUTPUT" && pwd)"

if [[ "$SKIP_BUILD" != "1" ]]; then
  echo ">> building candle-serve $VERSION for $TARGET${FEATURES:+ (features: $FEATURES)}"
  if [[ "$TARGET" == "$HOST" ]]; then
    if [[ -n "$FEATURES" ]]; then
      cargo build --release --locked --features "$FEATURES"
    else
      cargo build --release --locked
    fi
    BUILT="$ROOT/target/release/candle-serve"
  else
    if [[ -n "$FEATURES" ]]; then
      cargo build --release --locked --target "$TARGET" --features "$FEATURES"
    else
      cargo build --release --locked --target "$TARGET"
    fi
    BUILT="$ROOT/target/$TARGET/release/candle-serve"
  fi
else
  if [[ "$TARGET" == "$HOST" ]]; then
    BUILT="$ROOT/target/release/candle-serve"
  else
    BUILT="$ROOT/target/$TARGET/release/candle-serve"
  fi
fi

if [[ ! -x "$BUILT" ]]; then
  echo "error: binary not found: $BUILT" >&2
  exit 1
fi

NAME="candle-serve-${VERSION}-${TARGET}"
STAGE="$OUTPUT/$NAME"
rm -rf "$STAGE" "$OUTPUT/$NAME.tar.gz" "$OUTPUT/$NAME.tar.gz.sha256"
mkdir -p "$STAGE"/bin "$STAGE"/config "$STAGE"/models "$STAGE"/scripts "$STAGE"/deploy

install -m 0755 "$BUILT" "$STAGE/bin/candle-serve"
install -m 0644 config/config.toml "$STAGE/config/config.toml"
install -m 0644 README.md LICENSE "$STAGE/"
printf '%s\n' "$VERSION" > "$STAGE/VERSION"
cat > "$STAGE/models/README.txt" <<'EOF'
Models are not bundled with the candle-serve binary package.

Download them on the target machine:
  Linux/macOS:  ./scripts/download.sh
  Windows:      .\scripts\download.ps1

Or copy an existing models/ directory here. Expected sub-directories:
  bge-m3/  xlm-roberta-base/  qwen2.5-0.5b-instruct/  smollm2-360m-instruct/
EOF

for f in run.sh download.sh proxy.env run.ps1 download.ps1 proxy.ps1; do
  install -m 0644 "scripts/$f" "$STAGE/scripts/$f"
done
chmod 0755 "$STAGE/scripts/"*.sh
install -m 0644 deploy/candle-serve.service deploy/com.candle-serve.plist "$STAGE/deploy/"

# Ad-hoc signature helps Apple Silicon launch downloaded binaries.
if [[ "$(uname -s)" == "Darwin" ]] && command -v codesign >/dev/null 2>&1; then
  codesign --force --sign - "$STAGE/bin/candle-serve" >/dev/null 2>&1 || true
fi

echo ">> packaging $OUTPUT/$NAME.tar.gz"
tar -C "$OUTPUT" -czf "$OUTPUT/$NAME.tar.gz" "$NAME"

if command -v sha256sum >/dev/null 2>&1; then
  (cd "$OUTPUT" && sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256")
elif command -v shasum >/dev/null 2>&1; then
  (cd "$OUTPUT" && shasum -a 256 "$NAME.tar.gz" > "$NAME.tar.gz.sha256")
else
  echo "warning: sha256sum/shasum not found, skipping checksum" >&2
fi

echo ">> done"
ls -lh "$OUTPUT/$NAME.tar.gz" "$OUTPUT/$NAME.tar.gz.sha256" 2>/dev/null || true
