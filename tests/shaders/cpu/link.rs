use std::assert_matches;

use orr_shaders::{DEFAULT_ENVIRONMENT, DEFAULT_MEDIUM, KernelSet, Mismatch};
use tests::shaders::link::renderer::MODULES as RENDERER;
use tests::shaders::link::{AirData, edited, linked, orr_strata, unlinked};

const PRIMARY: u32 = 0;
const SECONDARY: u32 = 1;

#[test]
fn every_surface_method_reaches_the_type_linked_for_its_id() {
    use linked::surface::{GRASS, GROUND, MOSS};
    for kind in [PRIMARY, SECONDARY] {
        for depth in [0, 3] {
            let call = |id| tests::shaders::link::surface(id, kind, depth, 0.01, 0.002);
            let ground = call(GROUND);
            assert_eq!(ground.albedo, [1.0, kind as f32, depth as f32, 0.01]);
            assert_eq!(ground.depth_offset, 0.125);
            assert_eq!(ground.coverage, if kind == PRIMARY { 0.75 } else { 0.5 });

            let grass = call(GRASS);
            assert_eq!(grass.albedo, [2.0, kind as f32, depth as f32, 0.002]);
            assert_eq!(grass.depth_offset, if depth == 0 { 0.5 } else { 0.0 });
            // Grass leaves coverage to StandardSurface.
            assert_eq!(grass.coverage, 0.25);

            let standard = call(0);
            assert_eq!(standard.albedo, [0.5, 0.5, 0.5, 1.0]);
            assert_eq!(standard.depth_offset, 0.0);
            assert_eq!(standard.coverage, 0.25);
            assert_eq!(
                call(4),
                standard,
                "an id nothing links to falls back to the default"
            );

            // Moss adjusts StandardSurface past depth 0, and its fuzz, the one lobe method
            // among the three types, shows on it alone.
            let moss = call(MOSS);
            if depth == 0 {
                assert_eq!(moss.albedo, [4.5, 0.5, 0.5, 1.0]);
                assert_eq!((moss.depth_offset, moss.coverage), (0.0, 0.25));
            } else {
                assert_eq!(moss.albedo, [4.5, 0.5, 0.5, 0.01]);
                assert_eq!((moss.depth_offset, moss.coverage), (0.25, 0.25));
            }
        }
    }
    assert_eq!(
        linked::KERNELS.surface_declares,
        {
            use orr_shaders::surface_declares::{ADJUST, COVERAGE, FUZZ, SURFACE};
            [SURFACE | COVERAGE, SURFACE, ADJUST | FUZZ]
        },
        "what each type declares, in link order"
    );
}

#[test]
fn displacement_environment_and_medium_reach_the_linked_types() {
    let (p, n) = ([3.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    assert_eq!(
        tests::shaders::link::displace(linked::displacement::WAVES, p, n),
        [0.0, 3.0, 2.0]
    );
    assert_eq!(tests::shaders::link::displace(0, p, n), [0.0, 0.0, 0.5]);
    assert_eq!(
        tests::shaders::link::environment([0.0, 0.25, 0.0]),
        [4.0, 0.25, 6.0]
    );

    let air = AirData {
        scattering: [0.01, 0.02, 0.04],
        absorption: 0.005,
        anisotropy: 0.7,
        pad: [0.0; 3],
    };
    let m = tests::shaders::link::medium(&air, 10.0);
    assert_eq!(&m[0..3], &air.scattering);
    assert_eq!(&m[3..6], &air.scattering.map(|s| s + air.absorption));
    assert_eq!(m[6], 0.7);
    for c in 0..3 {
        let expected = (-(air.scattering[c] + air.absorption) * 10.0).exp();
        assert!(
            (m[7 + c] - expected).abs() < 1e-6,
            "{} {expected}",
            m[7 + c]
        );
    }
}

#[test]
fn kernel_set_holds_the_kernels_that_declare_a_linked_point() {
    let mut kernels: Vec<&str> = linked::KERNELS.modules.iter().map(|m| m.kernel).collect();
    kernels.sort_unstable();
    assert_eq!(kernels, ["resolve", "sky", "tessellate"]);
    linked::KERNELS
        .check(RENDERER)
        .unwrap_or_else(|e| panic!("{e}"));
    for &own in RENDERER {
        let m = linked::KERNELS.module(own).unwrap();
        if own.kernel == "plain" {
            assert!(core::ptr::eq(m, own));
        } else {
            assert_ne!(m.key, own.key, "{}", own.kernel);
        }
    }
}

#[test]
fn nothing_linked_keeps_the_renderer_defaults() {
    assert!(unlinked::KERNELS.modules.is_empty());
    for &own in RENDERER {
        assert!(core::ptr::eq(unlinked::KERNELS.module(own).unwrap(), own));
    }
    assert!(KernelSet::default().check(RENDERER).is_ok());
}

#[test]
fn kernel_set_names_its_linked_types() {
    let names = |set: &KernelSet| (set.surface_types, set.environment, set.medium);
    assert_eq!(
        names(&linked::KERNELS),
        (&["GroundBlend", "Grass", "Moss"][..], "Dome", "Air")
    );
    assert_eq!(
        names(&unlinked::KERNELS),
        (&[][..], DEFAULT_ENVIRONMENT, DEFAULT_MEDIUM)
    );
}

/// The largest pipeline a scene's own mask makes from orr's kernels with a large layered ground
/// linked: the surface gets a closest-hit made for it, and the emitter view holds none of a
/// surface without a coat or fuzz.
#[test]
fn a_large_surface_linked_into_orr_gets_its_own_stage() {
    use orr::lighting::path_stage_sizes;
    const SCENE_MOST: u128 = u128::MAX >> 32;
    let variant = orr_shaders::Variant::requested().unwrap();
    let sizes = path_stage_sizes(&orr_strata::KERNELS, SCENE_MOST, variant).unwrap();
    let hit = sizes.stages.iter().find(|s| {
        (s.entry, s.geometry) == ("surface_hit", ".triangles") && s.surface_type == Some("Strata")
    });
    assert!(hit.is_some_and(|h| h.own.is_some()), "{hit:?}");
    let view = sizes.stages.iter().find(|s| s.entry == "emitter_view");
    assert_eq!(view.and_then(|s| s.linked), Some(0), "{view:?}");
}

#[test]
fn a_set_built_against_an_edited_root_is_rejected() {
    let e = edited::KERNELS.check(RENDERER).unwrap_err();
    assert_eq!(e.kernel, "resolve");
    assert_matches!(e.reason, Mismatch::Interface { .. }, "{e}");
}

mod hot_reload {
    use std::fs;
    use std::path::{Path, PathBuf};

    use orr_shaders::{Reload, Variant, Watcher};
    use test_util::hot::Editable;
    use tests::shaders::link::linked;

    /// An edit of a copy of a consumer module, undone when dropped.
    struct Edit {
        path: PathBuf,
        original: String,
    }

    impl Edit {
        fn new(dir: &Path, file: &str, from: &str, to: &str) -> Self {
            let path = dir.join(file);
            let original = fs::read_to_string(&path).unwrap();
            let edited = original.replace(from, to);
            assert_ne!(edited, original, "{file} has no {from:?}");
            fs::write(&path, edited).unwrap();
            Self { path, original }
        }
    }

    impl Drop for Edit {
        fn drop(&mut self) {
            fs::write(&self.path, &self.original).unwrap();
        }
    }

    /// A new file beside the copies, removed when dropped.
    struct NewFile(PathBuf);

    impl NewFile {
        fn new(dir: &Path, file: &str, text: &str) -> Self {
            let path = dir.join(file);
            fs::write(&path, text).unwrap();
            Self(path)
        }
    }

    impl Drop for NewFile {
        fn drop(&mut self) {
            fs::remove_file(&self.0).unwrap();
        }
    }

    fn reloaded(w: &mut Watcher) -> Vec<&'static str> {
        let mut names: Vec<_> = w
            .scan()
            .into_iter()
            .map(|r| match r {
                Reload::Module { module, .. } => module.name,
                Reload::Rejected { module, reason } => panic!("{}: {reason}", module.name),
            })
            .collect();
        names.sort_unstable();
        names
    }

    #[test]
    fn editing_a_linked_consumer_module_reloads_the_kernels_it_links_into() {
        let modules = linked::KERNELS.modules;
        let hot = Editable::new(modules[0], "ground.slang");
        let src = hot.src.as_path();
        let mut w = Watcher::new(Variant::PLAIN);
        for m in modules {
            w.watch(hot.module(m)).unwrap();
        }
        assert!(reloaded(&mut w).is_empty());
        {
            let _ground = Edit::new(
                src,
                "ground.slang",
                "depth_offset = GROUND_DEPTH_OFFSET;",
                "depth_offset = 0.25;",
            );
            assert_eq!(reloaded(&mut w), ["resolve"]);
            assert!(reloaded(&mut w).is_empty());
        }
        assert_eq!(reloaded(&mut w), ["resolve"]);
        {
            // The import of `ground_offset` finds the SPIR-V form, which no compile read.
            let _form = NewFile::new(
                src,
                "ground_offset.spirv.slang",
                "public static const float GROUND_DEPTH_OFFSET = 0.375;\n",
            );
            assert_eq!(reloaded(&mut w), ["resolve"]);
            assert!(reloaded(&mut w).is_empty());
        }
        assert_eq!(reloaded(&mut w), ["resolve"]);
        let _air = Edit::new(
            src,
            "air.slang",
            "return exp(-(d.scattering + d.absorption) * t);",
            "return exp(-(d.scattering + d.absorption) * t * 0.5);",
        );
        assert_eq!(reloaded(&mut w), ["sky"]);
    }
}
