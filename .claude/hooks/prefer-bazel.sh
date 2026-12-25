#!/bin/sh
# Claude Code runs this before its shell commands. It refuses to build or test with Cargo what Bazel
# can, and to run Bazel in Git Bash, and tells Claude what to run instead.

input=$(cat)
# Still escaped as JSON, because Windows has no jq.
command=$(printf '%s\n' "$input" | sed -E 's/.*"command":"(([^"\\]|\\.)*)".*/\1/')

has() { printf '%s\n' "$command" | grep -qE -e "$1"; }
# Whether a command in it starts with $1. Quotes aren't parsed, so a line of quoted text can match.
runs() { has '(^|[;&|(]|\\n) *(([^ ]+=[^ ]*|timeout|[0-9]+[smh]?|time|if|!|do|then) +)*'"$1"; }

if runs 'cargo +(\+[^ ]+ +)?(build|test|nextest|clippy)' &&
    ! has ' -F |--[a-z-]*features|--target[ =]|# Cargo:'; then
    cat >&2 <<'EOM'
Build, test and lint orr with Bazel, which reuses what every worktree built:
  bazelisk build //crates/orr_cook/...
  bazelisk test //crates/orr_cook/... --test_arg=NAME
  bazelisk build --config=clippy //crates/orr_cook/...
Cargo is for what Bazel can't do. Commands with --features or --target pass. For anything else that
needs Cargo, such as another repository, end the command with a comment: # Cargo: REASON
EOM
    exit 2
fi

case "$(uname) $input" in
MINGW*'"tool_name":"Bash"'* | MSYS*'"tool_name":"Bash"'*)
    if runs 'bazelisk '; then
        cat >&2 <<'EOM'
Run bazelisk with the PowerShell tool. Git Bash turns //tests:gpu_test into /tests:gpu_test, and
changing shells restarts Bazel's server and recompiles crates.
EOM
        exit 2
    fi
    ;;
esac
