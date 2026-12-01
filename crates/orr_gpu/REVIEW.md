# orr_gpu review

- **Both backends.** A change to what the API does lands in the Vulkan and the Metal backend, or the
  Metal side says why it differs. CI lints Metal but runs no GPU code on it.
- **Lifetimes.** A buffer, heap slot or pipeline stays alive until every command list that uses it
  resolves, and is freed on drop, on error and on panic. Flag an error path that leaks a slot or
  an allocation.
- **Synchronization.** Each barrier names the hazard it covers. A texture keeps one layout for its
  whole life, and `discard` starts one. Each queue has one submitting thread.
- **Device limits.** Dispatch sizes, partition counts and image sizes are checked against what the
  device reports, not assumed.
