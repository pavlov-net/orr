# Render area

`//tests/render:quick_test` renders the scenes of orr_assets' quick playlist in real time and
compares them with their oracles. Every scene gets the same frames and limits: one that fails or is
too noisy to judge is real time's to fix, not a reason for more frames. `:complete_test` renders
every scene in real time and in reference mode, and compares each with the oracle and the two with
each other, which tells an error both modes share from one of real time's own. `:cpu_test` checks
what needs no GPU.

`:denoised_test` renders every still scene with ray reconstruction, DLSS (with `--dlss`) or MetalFX,
at 4 times its size, shrinks the picture back and compares it with the same oracle. It runs only
when you name it. Ray reconstruction is much further from the oracles than real time alone, so a
scene past real time's limits reads "not assessed", with its worst errors, and doesn't fail.

Cooked scenes stay in orr's cache directory from run to run, apart for each build of the cook, so an
edit to the cook cooks them again.

The module docs under `tests/src/render/` describe the scene header, the gates and temporal shots.

## Known differences

`known_differences.toml` lists gates where orr is expected to differ from a scene's reference
renders, each with why and the figure reference mode measured. The report marks them "known", and a
gate that leaves its figure fails; real time is held to the same figures within its own limits. They
are for a reference renderer shown wrong by something other than either renderer, such as a closed
form or the OpenPBR spec's accurate model, never for an orr bug. Mark only gates whose figure that account predicts within the gate's
threshold, so the entry excuses nothing it doesn't explain, and that lie past their threshold or so
close under it that a run's noise can cross it. `:cpu_test` checks each entry against
the pinned scenes and their gates. `tests/src/render/known.rs` says how to write and judge one.

## Checking DLSS's inputs by eye

The temporal shots judge ray reconstruction against its own control arm, so wrong inputs (motion
vectors with the wrong sign or scale, depth in the wrong convention, jitter that isn't centered)
would weaken both arms alike and could still pass. Before recording DLSS baselines for the shots,
and after changing what orr passes NGX, look at the inputs once in NGX's debug overlay. The shots
render through the same `Renderer` as the examples, so a windowed example shows what the shots
pass.

1. Run a windowed example with NGX's development DLLs on Windows:
   `cargo run --release -p orr_examples --example viewer --features orr/dlss-debug-overlay`.
2. Press Ctrl+Alt+F12 to step the overlay through the inputs as NGX read them, and F11 to show
   one full screen. Check each against the scene while the camera orbits:
   - color: lit and unclamped, without the output's exposure or tonemap;
   - motion vectors: following the orbit, the ground's changing smoothly with distance, and
     nothing with `--still`;
   - depth: smooth over the ground and stepping at object edges, with no band at the far plane;
   - jitter: a scatter centered on the pixel that covers it evenly;
   - normals, roughness, diffuse and specular albedo: matching the surfaces, with no channel
     swapped and no NaN;
   - specular hit distance: short where the mirror sphere meets the ground, long where it
     reflects the sky.
A wrong input is orr's bug: fix it in orr rather than working around it in the tests.
