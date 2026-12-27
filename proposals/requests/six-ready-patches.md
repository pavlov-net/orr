# The six ready patches together on the 5090

Asked for by "Show how rendering improvements fit together". Nobody has run the six final patches together on a GPU: earlier rows used
prototypes, or four patches with the withdrawn `glass-paths-straight-on-after-8`. Stuart picks the path for the PRs from these figures.
Run it after the whole frame timings that are on the card now.

Build (changed 2026-12-27, main has moved): main 721b578a plus
/mnt/project-files/neural/proposals/main-721b578a/all-six.patch, then recorder-with-forest.patch and correct-gpu-times.patch from the same folder (`git apply`, in
that order; main's own build takes the last two as well). README.md there says what each file is. They build together on Linux with Bazel, NVIDIA's forest included; nothing has run
on a GPU on this main. Make every reference again: none from before 721b578a counts, and the lakeshore has other grass and ground.

1. orr's GPU tests for lighting, all of them, on the patched build. Stop at the first lost device.
2. The render test list, complete, with DLSS (`--dlss`), on the patched build. Compare its failures with main's own.
3. Whole frame time (`frame_ms`, not the sum of passes) and FLIP at 1080p output, moving camera, in the glass scene, Sponza, lakeshore
   and both Cornell box cameras: main; the six patches; the six with sparse paths. Put two rows in front that nobody uses, because
   DLSS is slow in a program's first rows.

Please keep the results in /mnt/project-files/neural/proposals/together/.

Added with the new main:

4. NVIDIA's forest, if its pack is on the machine (or can be downloaded: the content pack of
   https://github.com/nvpro-samples/vk_forest_ray_tracing, MIT): `nvidia-forest --scene DIR --pack FILE --headless --frames 100000
   --reconstruction upscale --extent 1920x1080` with `ORR_REC_TIME=10`, which holds the wind still. Two views: the pack's own, and one
   under the trees (`--stand`; pick one in deep shade with sun spots on the ground and note its numbers). Rows: main; the six; the six
   with sparse paths. Moving with `yaw` and still. Watch video memory: stop if it passes 24 GB on the 5090.
   Besides the means, report the five worst tiles by bias, and the flicker.
5. One row of all-eight.patch in glass (it adds the smooth glass patch, and the smoke patch, which glass doesn't use).

2026-12-27 20:30Z: all-six.patch now has the second version of the light cache fix. Build it afresh if you took the file before that. Please add
one check: the town with one lamp that flickers (`blink` in the changing lights thread's recorder), main against the six, for error and
flicker, because the first version failed there.
