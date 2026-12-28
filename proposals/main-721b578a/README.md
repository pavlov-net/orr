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

2026-12-27 22:55Z: light-cache-forgets-when-lights-change.patch, all-six, all-eight and all-eight-and-recorder hold a corrected light cache fix: a lamp
that creeps back to its brightness after a drop and then drops again now counts as changed. One line and a test; the files before it are in
older/2026-12-27-2030Z/. The other patches didn't change. Every patch also applies to main 54e524f4 without changes (recorder-with-changing-lights
goes on top of the recorder, as before). The caustics, glass and light picking patch with the timing fixes passes the CPU tests of every crate there,
except that orr_atmosphere:reference_slow_test was stopped after ten minutes without a result; no patch touches that crate.
Runs already going on 721b578a can carry on.

2026-12-28 00:20Z: give-back-light-the-denoiser-takes.patch is its second version (lit signs stay right, 0.11 ms) and light-cache-forgets-when-lights-change.patch
its third (the cache starts anew in one frame, about 0.3 ms). all-six, all-eight and all-eight-and-recorder hold both; the files before them are in
older/. The brightness pass's patch hasn't run in this form: look at one picture first. The two pieces go in together or not at all.
The same pieces on main aaed2045 are in main-aaed2045/.

2026-12-28 00:40Z: the brightness pass is OUT of the set and of the pull requests, until the cause of the light lost in the denoisers is known (Stuart doubts
that it is right). It stays here as a patch by itself, give-back-light-the-denoiser-takes.patch, and still goes on top of the others. all-five.patch replaces
all-six.patch, and all-seven-and-recorder.patch replaces all-eight-and-recorder.patch. The sets with the brightness pass are in older/with-brightness-pass/.

2026-12-28 00:45Z: don't ship smooth-glass-paths-straight-on-after-8 (it is in all-eight): on the 5090 it draws white streaks inside thick glass
the camera looks into. smooth-glass-after-a-bounce-straight-on-after-8.patch replaces it, on top of any of these; not run on a GPU yet.
