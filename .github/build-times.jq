# Where a Bazel command's time went, from the profile it writes: the chain of steps it waited for, the
# steps that ran longest, and the repositories that took longest to set up. Steps have two times in
# seconds: how long they ran, and how long they waited for a free core before that.
def seconds: . / 1e6 * 10 | round / 10 | tostring | " " * (7 - length) + .;
def longest(n; time): sort_by(-time)[:n][];

[.traceEvents[] | select(.ph == "X")] as $events
# A wait is on its step's thread, and starts after it.
| ($events | map(select(.cat == "action processing" or .cat == "action resource lock")) | sort_by(.tid, .ts)
  | reduce .[] as $event ([];
    if $event.cat == "action processing" then . + [$event + {wait: 0}]
    elif . == [] then .
    else .[-1].wait += $event.dur end)) as $steps
| ($steps | map({key: .name, value: .wait}) | from_entries) as $waits
| "Steps that waited for each other:",
  ($events[] | select(.cat == "critical path component" and .dur >= 1e6)
    | (.name | ltrimstr("action '") | rtrimstr("'")) as $name
    | ($waits[$name] // 0) as $wait
    | "\(.dur - $wait | seconds)\($wait | seconds)  \($name)"),
  "Steps that ran longest:",
  ($steps | longest(40; .dur - .wait) | "\(.dur - .wait | seconds)\(.wait | seconds)  \(.name)"),
  "Repositories that took longest:",
  ($events | map(select(.cat == "Fetching repository" or (.name | startswith("evaluate module extension"))))
    | longest(20; .dur) | "\(.dur | seconds)  \(.name)")
