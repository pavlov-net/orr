---
paths:
  - "crates/orr_gpu/**"
  - "crates/orr_memory/**"
  - "crates/orr_anr/**"
  - "crates/orr_dlss/**"
  - "crates/orr_metalfx/**"
  - "crates/orr_oidn/**"
---

Use the vulkan skill for the Vulkan backend, orr_anr and orr_dlss, the metal skill for the Metal
backend and orr_metalfx, and both for orr_memory, which both backends allocate through. A change to
orr_gpu's shared API needs both: the backends expose the same items and must behave alike.
