# Docs review

The pages in `src/content/docs/` are for people who use orr. Flag text written for anyone else:

- Internals the reader never touches, such as kernels, passes, private types or source files.
  Internals that change what the reader does or sees, such as a cost or a limit, are fine.
- History: wording that compares with an earlier or later orr, such as "now supports",
  "no longer" or "for now".
- The team's process: issue or pull request numbers, plans, reviews, or the reasons behind a team
  decision.
- "We", "our" or "let's" where the page speaks to the reader.
- Snippets that use paths or names an app can't reach through the public API.

A page that tells users something the code doesn't do, such as a wrong default, a missing step or
an API that isn't there, is Important.

Pages under `contributing/` are for people who work on orr. Judge them against that reader.
