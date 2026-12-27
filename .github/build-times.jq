# Where a Bazel command's time went, from the profile it writes: the chain of steps it waited for, the
# steps that ran longest, and the repositories that took longest to set up. The times are in seconds:
# when each started, how long it ran, and for a step how long it had waited for a free core.
def seconds: . / 1e6 * 10 | round / 10 | tostring | " " * (7 - length) + .;
def longest(n; time): map(select(time >= 1e6)) | sort_by(-time)[:n][];
def step($wait): "\(.ts + $wait | seconds)\(.dur - $wait | seconds)\($wait | seconds)";

[.traceEvents[] | select(.ph == "X")] as $events
# A wait is on its step's thread, and starts after it.
| ($events | map(select(.cat == "action processing" or .cat == "action resource lock")) | sort_by(.tid, .ts)
  | reduce .[] as $event ([];
    if $event.cat == "action processing" then . + [$event + {wait: 0}]
    elif . == [] then .
    else .[-1].wait += $event.dur end)) as $steps
| ($steps | map({key: .name, value: .wait}) | from_entries) as $waits
| "Steps that waited for each other:", "  start    ran waited",
  ($events[] | select(.cat == "critical path component" and .dur >= 1e6)
    | (.name | ltrimstr("action '") | rtrimstr("'")) as $name
    | "\(step($waits[$name] // 0))  \($name)"),
  "Steps that ran longest:", "  start    ran waited",
  ($steps | longest(40; .dur - .wait) | "\(step(.wait))  \(.name)"),
  "Repositories that took longest:", "  start    ran",
  ($events | map(select(.cat == "Fetching repository" or (.name | startswith("evaluate module extension"))))
    | longest(20; .dur) | "\(.ts | seconds)\(.dur | seconds)  \(.name)")
