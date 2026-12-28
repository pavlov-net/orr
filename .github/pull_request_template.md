<!--
Write for a human reviewer and keep it short. Don't repeat what the diff already shows.
-->

## Problem

<!--
What goes wrong, or what people can't do, for those who use or work on this project.
Write it from their side, and don't mention the fix. It should be true of the code before the
change and make sense to someone who hasn't read the diff.

For a bug, slowness or upkeep, say what they see, run into, or have to work around.

Not: "There is no retry logic in the upload client."
But: "Uploads over a flaky connection fail outright, and the user has to start again from zero."

For a feature, say what the project does today, where that stops, and what the missing part is for.
One or two plain sentences are often enough. Something that was never there isn't a fault, so don't
make it sound like one: no list of everything people would have to build themselves, and no
workaround unless people really use it.

Not: "Anyone who wants to share a report has to export it, find somewhere to host it, upload it and
send the link around before a colleague can read it."
But: "Reports can be exported as files but not shared by link, which teams want for reviewing one
copy together."

If you can't say who is affected and how, say that plainly instead of inventing a problem.
-->

## Solution

<!--
How this change fixes that problem, and why this approach over the obvious alternatives.
Say where to look first, what is risky or non-obvious, what changes for existing users, and any
known shortcomings or open questions.
-->

## Testing

<!--
How you checked it works: tests run, manual steps, before/after screenshots for visual changes.
If the change could affect something you didn't check, say what.
-->

## Checklist

<!--
Check a box only if it's true. If it isn't, leave it unchecked and say why under it.
-->

- [ ] The problem says what goes wrong or what is missing, and for whom, without describing the fix
- [ ] The title says what the change does
- [ ] Tests covering this change were run and pass
- [ ] Docs are updated where behavior or usage changed
