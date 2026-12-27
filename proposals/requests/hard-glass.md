# Hard scenes for the photon and glass patches, on the 5090

Asked for by "Show how rendering improvements fit together". Stuart, 2026-12-27: "We should adversarially test things with harder scenes
as needed before drawing conclusions" and "Not necessarily looking for insane extreme tests, but things that could be real". The three
patches below have only been measured in the glass scene, Cornell box, lakeshore and Sponza. Run this after six-ready-patches.md, with
the same build; the light scenes are the light selection thread's and aren't in here.

Build: the build of six-ready-patches.md, on main 721b578a (it has the recorder in it). The recorder sits in orr itself, so it should
measure scene-viewer too (not tried; tell me if it doesn't, and take plain images instead).

Patches under test: fewer-caustic-photons (P), sparse-paths-fewer-full-paths-behind-glass (S), search-glass-where-light-comes (G).

## 1. A bar full of glasses

`scene-viewer /mnt/project-files/neural/proposals/hard-scenes/glass_bar.usda --camera NAME --headless --frames N`, 1080p output, DLSS.
55 clear, colored and frosted glasses and bottles, two solid window panes that let in all of the sun, three lamps, a light strip.
Cameras: Bar (glass behind glass), Counter (caustics close up), Window, Corner (the far wall and floor, lit only through the window).

Rows, for each camera, moving (yaw) and still: main; all six patches; all six with sparse paths. Where the six do worse than main in
any tile, also main with P alone, S alone and G alone. Two unused rows first.

## 2. A small glass ball by a wide lake

`dielectrics --sea 8`: the water takes most of the caster area, so the ball and the prisms get few of a quarter of the photons.
Rows: main; the six; and the six without P (`git apply -R` it; the recorder on main has no key for the photon count), moving and still, plus `cut=1`, `cut=8` and `cut=32` for the time a caustic
takes to come back.

## 3. Glass and light that move

The glass scene with the scripts of the caustics thread's branch (`ORR_REC_SCRIPT`: a lamp that steps, blinks and fades, and a glass ball
that moves), if that thread's build is on the card anyway. The question is whether bright specks show for the frames after light
first reaches a place where G has learned that there is none, and whether caustics lag behind the ball.

## What to report

Whole frame time, FLIP, and per row the worst tiles by bias (the five worst, with their place) and the flicker between frames, besides the
means. Keep the references (ORR_REC_REF, 2048 frames) and the images. A patch fails a scene when a tile is off by more than main's worst,
or specks or flicker show that main lacks. Results in /mnt/project-files/neural/proposals/hard-scenes/results-5090/.

2026-12-27 20:50Z: the bar scene is checked. Take glass_bar.usda again if you copied it before this: the first file had its counter in the wrong
place. Rendered in software as the reference (main 721b578a, camera Bar) it looks right: shelves of glasses, sun on the counter,
`--ev100 9` for Bar, 10 for Counter and Corner, 11 for Window (only Bar's was looked at).
