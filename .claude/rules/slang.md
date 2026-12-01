---
paths:
  - "**/*.slang"
---

# Slang kernels

- Use the kernel-cost skill when a change reaches a path stage, a support kernel, a surface
  evaluation or a hit resolve.
- Gate kernel code that not every scene uses with a direct `may()` or `may2()` test, and test it
  with the bit forced clear.
