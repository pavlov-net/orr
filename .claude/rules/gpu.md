---
paths:
  - "crates/orr_gpu/**"
  - "crates/orr_memory/**"
  - "crates/orr_dlss/**"
  - "crates/orr_metalfx/**"
---

Use the vulkan skill for the Vulkan backend, orr_memory and orr_dlss, and the metal skill for the
Metal backend and orr_metalfx. A change to orr_gpu's shared API needs both: the backends expose
the same items and must behave alike.
