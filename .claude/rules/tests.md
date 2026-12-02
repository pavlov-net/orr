---
paths:
  - "tests/**"
  - "crates/*/tests/**"
---

# Tests

- A test that deliberately loses or hangs the device is `#[ignore]` and calls
  `tests::gpu::fault_allowed()` first, so normal runs never fault on purpose.
- Render scene tests: use the transport skill. Never loosen a threshold or budget to make a
  failing scene pass. A scene that fails because of a real renderer bug stays failing, and gets a
  bug filed for the owner.
- Numeric tests: use the numerics skill. Test against a closed form or an independent reference,
  never a copy of the formula.
