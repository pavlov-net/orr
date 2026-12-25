#!/usr/bin/env bash
# Finishes a change to the Slang version in MODULE.bazel, or to the bindgen version in
# tools/gen-slang-bindings.sh: sets the sha256 of each archive MODULE.bazel names, and regenerates
# orr_shaders' bindings. finish-updates.yml runs it on Renovate's pull requests.
set -euo pipefail

cd "$(dirname "$0")/.."

pins="$(sed -n '/^slang(/,/^)/p' MODULE.bazel | tr -d '":,')"
version="$(awk '$1 == "version" { print $3 }' <<< "$pins")"

downloads="$(mktemp -d)"
trap 'rm -rf "$downloads"' EXIT

while read -r platform old; do
  archive="$downloads/$platform.tar.gz"
  curl -sSfL --retry 3 -o "$archive" \
    "https://github.com/shader-slang/slang/releases/download/v$version/slang-$version-$platform.tar.gz"
  new="$(shasum -a 256 < "$archive" | cut -d ' ' -f 1)"
  sed "s/$old/$new/" MODULE.bazel > "$downloads/MODULE.bazel"
  cat "$downloads/MODULE.bazel" > MODULE.bazel
done < <(awk '$2 ~ /^[0-9a-f]+$/ && length($2) == 64' <<< "$pins")

# Every platform's archive has the same headers.
mkdir "$downloads/slang"
tar xzf "$archive" -C "$downloads/slang"
SLANG_DIR="$downloads/slang" bash tools/gen-slang-bindings.sh
