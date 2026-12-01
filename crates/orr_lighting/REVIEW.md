# orr_lighting review

- **Ray origins.** A ray's start offset is larger than the position error at that site: f32
  rounding at the point's magnitude, transform rounding before it cancels, and, for hits not
  rebuilt from barycentrics (strands), error that grows with the ray's length. The offset goes
  along the surface normal, not the light or ray direction, and walk and interior exits keep the
  vertex's origin policy. A fixed floor that covers geometric error is a bug, not a margin.
- **Reference mode is unbiased.** Flag any approximation, clamp or shortcut that reaches it.
- **Estimators agree.** Light sampling and BSDF rays that reach the same light read the same
  density, and each light is counted once (the sky in froxels and in particle light, the
  environment and the domes). A change to an estimator applies to real time and reference mode
  alike, or says why they differ.
