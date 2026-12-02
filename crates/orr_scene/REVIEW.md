# orr_scene review

- **Raster and ray tracing see one scene.** Culling, cuts, back-face rules, material classes and
  feature flags match between what a view rasters and what its traced copy holds, also while pages
  stream in and out.
- **Refused work changes nothing.** A placement, mount, edit or stream step that fails or is refused
  keeps its bind points, holds and locks, and leaves every table as it was. Growth takes all the
  memory it needs before it changes anything.
- **Flags follow their source.** Feature bits and caster flags change when the material, material
  set or producer that sets them changes or is freed.
- **Capacity from demand.** Tables, work lists and id ranges are sized from counted demand or from
  the id space, not from a budget that measures something else.
