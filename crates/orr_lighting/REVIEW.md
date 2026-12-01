# orr_lighting review

Judge changes against the transport, numerics and openpbr guides.

- **Important:** anything that keeps reference mode from converging to the right image; an
  estimator change made in one mode only; a light counted twice or not at all; a ray offset
  smaller than the position error at any site that uses it; a fixed floor that covers geometric
  error.
- **Ray origins** need a check at each call site, not only in `ray_origin`. Look at walk and
  interior exits, strands, sheets, particles, froxels and manifold steps, which have each used
  their own offset.
