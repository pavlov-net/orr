//! The TLAS a kernel traces, by its address in a root and through a pointer, and the empty one.

use orr_gpu::{Hazards, Stages, Tlas};
use tests::gpu::shaders::rays;
use tests::gpu::{
    CUSTOM_INDEX, assert_clean, device, pipeline, readback, render, run, triangle_scene, upload,
};

/// Traces 1024x1024 rays at `scene` through `entry`; returns the per-pixel results.
fn trace(scene: Tlas, entry: &str) -> Vec<u32> {
    let (w, h) = (1024u32, 1024u32);
    let out = readback::<u32>(u64::from(w * h), "rays out");
    let scene_ptr = upload(&[scene], "scene pointer");
    let root = upload(
        &[rays::Root {
            out: out.gpu(),
            scene,
            scene_ptr: scene_ptr.gpu(),
            width: w,
            height: h,
        }],
        "rays root",
    );
    let p = pipeline(&rays::MODULE, entry);
    let mut list = render().command_list().unwrap();
    list.dispatch(&p, root.gpu(), [w.div_ceil(8), h.div_ceil(4), 1]);
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    run(list);
    out.as_slice().unwrap().to_vec()
}

/// Pixels whose center is inside the triangle hit; those within 1e-3 of an edge are skipped.
fn check_triangle(got: &[u32]) {
    let (w, h) = (1024usize, 1024usize);
    let mut wrong = 0;
    let mut hits = 0;
    for y in 0..h {
        for x in 0..w {
            let (px, py) = ((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
            let edges = [px - 0.1, py - 0.1, 1.0 - px - py];
            if edges.iter().any(|e| e.abs() < 1e-3) {
                continue;
            }
            let inside = edges.iter().all(|&e| e > 0.0);
            let expected = if inside { CUSTOM_INDEX + 1 } else { 0 };
            hits += usize::from(inside);
            wrong += usize::from(got[y * w + x] != expected);
        }
    }
    assert!(hits > 100_000);
    assert_eq!(wrong, 0, "rays disagreeing with the CPU reference");
}

#[test]
fn tlas_address_in_root_and_through_pointer() {
    let scene = triangle_scene();
    check_triangle(&trace(scene.tlas.tlas(), "main"));
    check_triangle(&trace(scene.tlas.tlas(), "main_ptr"));
    assert_clean();
}

#[test]
fn empty_tlas_misses_every_ray() {
    let empty = device().empty_tlas();
    assert_ne!(empty, Tlas(0));
    for entry in ["main", "main_ptr"] {
        let got = trace(empty, entry);
        assert!(
            got.iter().all(|&v| v == 0),
            "{entry}: a ray hit the empty TLAS"
        );
    }
    assert_clean();
}
