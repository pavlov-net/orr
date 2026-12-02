# orr_gpu review

Judge changes against `.claude/skills/vulkan/SKILL.md` and `.claude/skills/metal/SKILL.md`.

- **Important:** a change to the shared API that one backend doesn't follow; a buffer, heap slot
  or pipeline freed before every command list using it resolves, or leaked on an error or panic
  path; a dispatch, partition or image size not checked against the device's limits.
- **Synchronization.** Each barrier names the hazard it covers. Validation's sync checks miss
  device-address copies, so a clean validation run is no proof for those paths.
