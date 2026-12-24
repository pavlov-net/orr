#!/usr/bin/env bash
# Regenerates each crate's private Windows bindings with the windows-bindgen version pinned in
# tools/windows-bindings/Cargo.toml, from the filters in tools/windows-bindings/filters. Builds
# the generator in target/windows-bindings.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
CARGO_TARGET_DIR="$root/target/windows-bindings" cargo run --quiet --locked --release \
  --manifest-path "$root/tools/windows-bindings/Cargo.toml" -- "$root"
