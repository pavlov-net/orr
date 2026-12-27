# Run plan for the next turn on the card

Trees on main 721b578a: m (main), p (six patches), q (all eight), n (the six without fewer-caustic-photons), each with
recorder-with-forest.patch and correct-gpu-times.patch. Where the requests beside this file differ, this plan wins.

Build all four first, then run in this order. 1920x1080 output through DLSS everywhere, `ORR_SHADER_NEURAL=0`,
`ORR_REC_WARM=256`, `ORR_REC_FRAMES=32`, a new directory for each program, one new `ORR_REC_REF` file for each view.

`MV` stands for `rr=1,yaw=20,slide=5,frames=16`.

## A. Frame time and FLIP

Views: dielectrics; sponza; bench lakeside; cornell-box; cornell-box --camera camera_caustics.

1. m: `ref:frames=2048|w1:rr=1|w2:rr=1|main:rr=1|main-mv:MV` (1024 reference frames in lakeside)
2. p: `six:rr=1|six-mv:MV|sixs:rr=1,sparse=1|sixs-mv:MV,sparse=1`
3. dielectrics and both Cornell box views only, q: `eight:rr=1|eight-mv:MV`
4. m: `main2:rr=1|main2-mv:MV`

A program that starts from a kept reference still takes `ref` as its first setting if the recorder asks for it.

## B. GPU tests

1. p: all of the lighting area. Then m, only the tests that failed in p.
2. q: the glass tests (`dielectric`). `rays_that_meet_the_sun_through_rough_glass_keep_its_light` is the one that failed before.

## C. A small glass ball by a wide lake

`dielectrics --sea 8`, in m, p and n, the reference made once in m:
`main:rr=1|main-mv:MV|cut1:rr=1,cut=1,frames=8|cut8:rr=1,cut=8,frames=8|cut32:rr=1,cut=32,frames=8`, with two throwaway rows first in m,
and in p also `sixs:rr=1,sparse=1|sixs-mv:MV,sparse=1`.

## D. A bar full of glasses, right after C

`scene-viewer glass_bar.usda --camera NAME --headless --frames 1000000`, unpacked from glass_bar.usda.gz beside this file, for the
cameras Bar, Counter, Window and Corner. One reference a camera, 2048 frames, made in m.

1. m: `ref:frames=2048|w1:rr=1|w2:rr=1|main:rr=1|main-mv:rr=1,yaw=20,frames=16`
2. p: `ref|six:rr=1|six-mv:rr=1,yaw=20,frames=16|sixs:rr=1,sparse=1|sixs-mv:rr=1,yaw=20,frames=16,sparse=1`

Only yaw here: the camera must not slide through a glass. Check on the first images that DLSS is on and the output is 1920 wide.

## A, last view. NVIDIA's forest

`nvidia-forest --scene DIR --pack FILE --headless --frames 1000000 --reconstruction upscale --extent 1920x1080` with
`ORR_REC_TIME=10`, the pack's own view first, then one under the trees with `--stand`, in deep shade with sun spots on the ground; note
its numbers. Rows as in A for m and p, 1024 reference frames. Start nothing more above 24 GB of video memory.

## Not in this turn

The scripted lights, the flickering lamp (the changing lights thread has the recorder for it) and the complete render list.

## What to send

Per row: name, frame_ms, bias, tiles_over_5pct, flip_frame, flip_mean, flicker, flicker_worst, worst_tiles, paths, photons, ray
reconstruction. Send each scene when it is done. Keep the directories.
