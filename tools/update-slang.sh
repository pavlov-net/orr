#!/usr/bin/env bash
# Finishes a change to the Slang version in MODULE.bazel, or to the bindgen version in
# tools/gen-slang-bindings.sh: sets the sha256 of each archive MODULE.bazel names, gives mise.toml the
# same version and sha256s, and regenerates orr_shaders' bindings.
set -euo pipefail

cd "$(dirname "$0")/.."

pins="$(sed -n '/^slang(/,/^)/p' MODULE.bazel | tr -d '":,')"
version="$(awk '$1 == "version" { print $3 }' <<< "$pins")"

downloads="$(mktemp -d)"
trap 'rm -rf "$downloads"' EXIT

# Edits a file in place, which GNU's and BSD's sed each spell their own way.
edit() {
  sed "$1" "$2" > "$downloads/edited"
  cat "$downloads/edited" > "$2"
}

edit "s/^version = .*/version = \"$version\"/" mise.toml
while read -r platform old; do
  archive="$downloads/$platform.tar.gz"
  curl -sSfL --retry 3 -o "$archive" \
    "https://github.com/shader-slang/slang/releases/download/v$version/slang-$version-$platform.tar.gz"
  new="$(sha256sum < "$archive" | cut -d ' ' -f 1)"
  edit "s/$old/$new/" MODULE.bazel
  edit "/-$platform\.tar\.gz/{n;s/sha256:[0-9a-f]*/sha256:$new/;}" mise.toml
done < <(grep -E ' [0-9a-f]{64}$' <<< "$pins")

# Every platform's archive has the same headers.
mkdir "$downloads/slang"
tar xzf "$archive" -C "$downloads/slang"
SLANG_DIR="$downloads/slang" bash tools/gen-slang-bindings.sh
