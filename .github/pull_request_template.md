<!--
Write for a human reviewer and keep it short. Don't repeat what the diff already shows.
-->

## Problem

<!--
What goes wrong, or what people can't do, for those who use or work on this project.
Write it from their side: what they see, run into, or have to work around. Don't mention the fix.
It should be true of the code before the change and make sense to someone who hasn't read the diff.

Not: "There is no retry logic in the upload client."
But: "Uploads over a flaky connection fail outright, and the user has to start again from zero."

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

- [ ] The problem names who is affected and how, without describing the fix
- [ ] The title says what the change does
- [ ] Tests covering this change were run and pass
- [ ] Docs are updated where behavior or usage changed
