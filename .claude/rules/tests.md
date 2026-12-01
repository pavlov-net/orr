---
paths:
  - "tests/**"
  - "crates/*/tests/**"
---

# Tests

- A test that deliberately loses or hangs the device is `#[ignore]` and calls
  `gpu_suite::fault_allowed()` first, so normal runs never fault on purpose.
- Render scene tests: use the transport skill. Never loosen a threshold or budget to make a
  failing scene pass. A scene that fails because of a real renderer bug stays failing, and gets a
  Linear bug so the owner knows.
- Numeric tests: use the numerics skill. Test against a closed form or an independent reference,
  never a copy of the formula.
