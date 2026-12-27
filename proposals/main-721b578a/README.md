# The patches on main 721b578a (2026-12-27, after #409, #413, #421, #430, #434, #435 and #436)

Every file applies to 721b578a with `git apply`, alone or together. None needed a change to its code. The recorder needed new context
in Cargo.lock, and the smoke patch was already moved to the new smoke kernel by its own thread. All eight and the recorder build
together on Linux, NVIDIA's forest included. Nothing here has run on a GPU on this main.

- all-six.patch: light cache fix, brightness pass, a quarter of the photons, fewer full paths behind glass, search glass, light picking.
- all-eight.patch: those, plus smooth-glass-paths-straight-on-after-8 and smoke-cells-on-64-threads.
- recorder-with-forest.patch: the recorder, on top of any of these or of main. Over recorder-on-main.patch it adds that `ORR_REC_TIME`
  holds the wind still in nvidia-forest as well, which a comparison with a reference needs.
- all-eight-and-recorder.patch: everything in one.
- correct-gpu-times.patch: the two timing fixes (44a0d76, 6338c9c), on top of any of these or of main.

Keep references made before this main out of any comparison: the lakeshore has other grass and ground now.

2026-12-27 20:30Z: light-cache-forgets-when-lights-change is the second version, which a flickering flame doesn't break. all-six, all-eight and
all-eight-and-recorder have it; older/ keeps the first version, whose results don't count for this patch where lights change. All of it builds
with the recorder and the timing fixes. No patch lowers the number of light candidates.

2026-12-27 20:48Z: recorder-with-changing-lights.patch adds lights that flicker, blink, dim or switch (`ORR_REC_SCRIPT`) to the recorder and to
many-lights. It goes on last, after recorder-with-forest and correct-gpu-times, with or without the six or the eight. Its head has the command.

2026-12-27 21:25Z: the brightness pass (give-back-light-the-denoiser-takes) will get a new version: today's makes a lit shop sign 4 to 5% too bright and
varies more between frames. all-six and all-eight still hold today's. 4 and 2 light candidates are dropped after the hard scenes on the 5090.

2026-12-27 21:50Z: cheaper-caustics-glass-and-light-picking.patch is the third pull request by itself: a quarter of the photons, both glass
patches and the light picking fix, without the light cache fix and the brightness pass. It builds, every lighting shader compiles for
Vulkan, and the CPU tests of orr_lighting and orr_scene pass. correct-gpu-times.patch is the first pull request.
