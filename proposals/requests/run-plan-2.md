# Run plan, second version

It replaces the order and the trees of run-plan.md. Settings, commands, references and what to send stay as described there.

## Trees, all on 721b578a, recorder-with-forest and correct-gpu-times applied last

- m: main. Unchanged.
- t: **three**, a new tree: sparse-paths-fewer-full-paths-behind-glass, search-glass-where-light-comes, fewer-caustic-photons.
- q: **four**, was eight: the three and smooth-glass-paths-straight-on-after-8.
- n: **two**, was the six without photons: sparse-paths-fewer-full-paths-behind-glass and search-glass-where-light-comes.
- p: **six**. Unchanged until a new brightness patch comes.
- mf and pf: unchanged.

Build in t, q and n: dielectrics, cornell-box, scene-viewer, and the GPU tests in t and q. Also sponza and bench in t.

## Order

`MV` stands for `rr=1,yaw=20,slide=5,frames=16`. Every program names `ref` first. Send each numbered step when it is done.

1. **Glass scene and Cornell box** (dielectrics, cornell-box, cornell-box camera_caustics), for each view:
   m `ref:frames=2048|w1:rr=1|w2:rr=1|main:rr=1|main-mv:MV`,
   t `ref|three:rr=1|three-mv:MV|threes:rr=1,sparse=1|threes-mv:MV,sparse=1`,
   q `ref|four:rr=1|four-mv:MV`,
   m `ref|main2:rr=1|main2-mv:MV`.
2. **Tests**: the caustics and dielectric tests of the lighting area in t, then the dielectric and caustics tests in q. What fails there
   also runs in m.
3. **The lake**: `dielectrics --sea 8`, in m, t and n: still, moving, cut1, cut8, cut32, as in part C.
4. **The bar**: four cameras, still and moving with yaw only, in m and t, with sparse paths too in t, as in part D.
5. The other lighting tests in t.
6. The six (p) in the three views of step 1: `ref|six:rr=1|six-mv:MV|sixs:rr=1,sparse=1|sixs-mv:MV,sparse=1`. The kept references serve.
7. Sponza and lakeside: m, t, p, m. Then the forest, then the flickering lamp.

Steps 1 to 4 matter most. Between steps the lock is released and another thread may take the card.
