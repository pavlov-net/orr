# Docs review

The site is for people who build apps with orr. Each page tells them what they can do, how to do
it and what to expect. orr's internals, its history and how the team works belong in code,
commits and pull requests, not on the site.

These rules cover the pages in `src/content/docs/`. The generated `rust/` and `slang/` reference
pages come from doc comments, which the crates' rules cover, and the site's scripts and this
folder's README follow the root REVIEW.md.

- **Write for the user.** A page says what the reader does and what they get. Internals appear
  only where they change what the reader does or sees, such as a cost they pay or a limit they
  hit. Flag a kernel, pass, file or private type that the reader never touches.
- **No history or process.** Nothing that compares with an earlier or later orr, such as "now
  supports", "new in", "no longer", "used to" or "for now", no issue or pull request numbers, and
  no plans, reviews or the reasons behind a team decision. A page describes orr as it is in the
  version the site was built from.
- **Talk to the reader.** Say "you" and "your app", not "we", "our" or "let's".
- **Code they can copy.** Snippets use the paths and names an app uses, through the public API,
  and they exist in this version.
- **True to the code.** A page that tells users something the code doesn't do, such as a wrong
  default, a missing step or an API that isn't there, is wrong output for them: report it as
  Important.

Pages under `contributing/` are for people who work on orr. The same rules apply with that reader
in mind: what they run and why, not how the workflow came to be.
