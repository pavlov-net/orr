---
paths:
  - "tests/**"
  - "crates/*/tests/**"
---

# GPU tests

- A test that deliberately loses or hangs the device is `#[ignore]` and calls
  `gpu_suite::fault_allowed()` first, so normal runs never fault on purpose.
- Render scene thresholds and budgets come from noise and from agreement with Karma on scenes that
  render correctly. Never loosen them to make a failing scene pass: file the failure as a bug.
