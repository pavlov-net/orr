use std::assert_matches;

use orr_shaders::{DEFAULT_ENVIRONMENT, DEFAULT_MEDIUM, KernelSet, LinkPoint, Mismatch};
use tests::shaders::link::renderer::MODULES as RENDERER;
use tests::shaders::link::{AirData, edited, linked, orr_linked, unlinked};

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
    assert_eq!(
        kernels,
        [
            "shaders_link.resolve",
            "shaders_link.sky",
            "shaders_link.tessellate"
        ]
    );
    linked::KERNELS
        .check(RENDERER)
        .unwrap_or_else(|e| panic!("{e}"));
    for &own in RENDERER {
        let m = linked::KERNELS.module(own).unwrap();
        if own.kernel == "shaders_link.plain" {
            assert!(core::ptr::eq(m, own));
        } else {
            assert!(m.linked && !own.linked, "{}", own.kernel);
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

#[test]
fn a_set_built_against_an_edited_root_is_rejected() {
    let e = edited::KERNELS.check(RENDERER).unwrap_err();
    assert_eq!(e.kernel, "shaders_link.resolve");
    assert_matches!(e.reason, Mismatch::Interface { .. }, "{e}");
}

/// A set may hold several crates' kernels, and each crate checks its own.
#[test]
fn a_set_is_checked_against_the_kernels_of_the_crates_given() {
    let modules = [linked::KERNELS.modules, orr_linked::KERNELS.modules].concat();
    let both = KernelSet {
        modules: modules.leak(),
        ..linked::KERNELS
    };
    both.check(RENDERER).unwrap_or_else(|e| panic!("{e}"));

    let all_but_resolve: Vec<_> = RENDERER
        .iter()
        .copied()
        .filter(|m| m.kernel != "shaders_link.resolve")
        .collect();
    let e = linked::KERNELS.check(&all_but_resolve).unwrap_err();
    assert_eq!(e.kernel, "shaders_link.resolve");
    assert_eq!(e.reason, Mismatch::UnknownKernel);
}

/// The sky's kernel would otherwise keep the default environment and medium.
#[test]
fn a_set_built_without_a_kernel_that_uses_a_point_it_links_is_rejected() {
    let e = orr_linked::KERNELS.check(RENDERER).unwrap_err();
    assert_eq!(e.kernel, "shaders_link.sky");
    let point = LinkPoint::Environment;
    assert_eq!(e.reason, Mismatch::NotLinked { point });
}

mod hot_reload {
    use std::fs;
    use std::path::{Path, PathBuf};

    use orr_shaders::{Reload, ShaderModule, Variant, Watcher};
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

    /// A watcher of copies of `kernels`, compiled as their pipelines are, with nothing to reload.
    /// It has a kernel store, as programs do: compiles load the modules it keeps, which ask for
    /// no files.
    fn watcher(hot: &Editable, kernels: &[&'static ShaderModule]) -> Watcher {
        orr_shaders::set_kernel_store(&test_util::dirs::scratch().join("link-kernels"));
        let mut w = Watcher::new(Variant::PLAIN);
        for m in kernels {
            let m = hot.module(m);
            m.code(Variant::PLAIN).unwrap();
            w.watch(m).unwrap();
        }
        assert!(reloaded(&mut w).is_empty());
        w
    }

    #[test]
    fn editing_a_linked_consumer_module_reloads_the_kernels_it_links_into() {
        let hot = Editable::new(linked::KERNELS.modules[0], "ground.slang");
        let src = hot.src.as_path();
        let mut w = watcher(&hot, linked::KERNELS.modules);
        {
            let _ground = Edit::new(
                src,
                "ground.slang",
                "depth_offset = GROUND_DEPTH_OFFSET;",
                "depth_offset = 0.25;",
            );
            assert_eq!(reloaded(&mut w), ["shaders_link.resolve"]);
            assert!(reloaded(&mut w).is_empty());
        }
        assert_eq!(reloaded(&mut w), ["shaders_link.resolve"]);
        let _air = Edit::new(
            src,
            "air.slang",
            "return exp(-(d.scattering + d.absorption) * t);",
            "return exp(-(d.scattering + d.absorption) * t * 0.5);",
        );
        assert_eq!(reloaded(&mut w), ["shaders_link.sky"]);
    }

    /// Its pipelines then take the edited code when they compile, and only undoing the edit
    /// replaces it.
    #[test]
    fn an_edit_before_a_watched_kernel_compiles_is_what_it_runs() {
        let resolve = linked::KERNELS
            .modules
            .iter()
            .find(|m| m.name == "shaders_link.resolve");
        let hot = Editable::new(resolve.unwrap(), "ground.slang");
        orr_shaders::set_kernel_store(&test_util::dirs::scratch().join("link-kernels"));
        let copy = hot.module(resolve.unwrap());
        let built = |key| -> &'static ShaderModule {
            Box::leak(Box::new(ShaderModule {
                key: Some(key),
                ..*copy
            }))
        };
        let mut w = Watcher::new(Variant::PLAIN);
        w.watch(built("a key that no store holds")).unwrap();
        {
            let _ground = Edit::new(
                &hot.src,
                "ground.slang",
                "depth_offset = GROUND_DEPTH_OFFSET;",
                "depth_offset = 0.25;",
            );
            assert!(reloaded(&mut w).is_empty());
            // The next launch of the same build finds the edited code in the store.
            let next = built("another key that no store holds");
            assert!(next.stored_code(Variant::PLAIN).unwrap().is_some());
        }
        assert_eq!(reloaded(&mut w), ["shaders_link.resolve"]);
    }

    /// The build linked no medium into the kernel, which would run with the default one.
    #[test]
    fn an_edit_that_uses_another_link_point_takes_a_rebuild() {
        let resolve = linked::KERNELS
            .modules
            .iter()
            .find(|m| m.name == "shaders_link.resolve");
        let resolve = *resolve.unwrap();
        let hot = Editable::new(resolve, "ground.slang");
        let mut w = watcher(&hot, &[resolve]);
        let _ground = Edit::new(
            &hot.src,
            "ground.slang",
            "import ground_offset;",
            "import ground_offset;\nimport orr_lighting.media;\n\
             extern struct Medium : IMedium = NoMedium;",
        );
        match &w.scan()[..] {
            [Reload::Rejected { module, reason }] => {
                assert_eq!(module.name, "shaders_link.resolve");
                assert!(reason.contains("rebuild required"), "{reason}");
            }
            other => panic!("expected a rejected kernel, got {other:?}"),
        }
    }

    /// The imports then find these, which no compile read: a form for the code that pipelines take,
    /// and a file that comes before `ground-unit.slang`, whose import is in a module that comes from
    /// the kernel store.
    #[test]
    fn a_new_file_that_an_import_finds_reloads_the_kernel() {
        let resolve = linked::KERNELS
            .modules
            .iter()
            .find(|m| m.name == "shaders_link.resolve");
        let resolve = *resolve.unwrap();
        let hot = Editable::new(resolve, "ground_offset.slang");
        let mut w = watcher(&hot, &[resolve]);
        let form = if cfg!(target_vendor = "apple") {
            "ground_offset.metal.slang"
        } else {
            "ground_offset.spirv.slang"
        };
        for (file, text) in [
            (
                form,
                "public static const float GROUND_DEPTH_OFFSET = 0.375;\n",
            ),
            (
                "ground_unit.slang",
                "public static const float GROUND_UNIT = 2.0;\n",
            ),
        ] {
            {
                let _new = NewFile::new(&hot.src, file, text);
                assert_eq!(reloaded(&mut w), ["shaders_link.resolve"], "{file}");
                assert!(reloaded(&mut w).is_empty(), "{file}");
            }
            assert_eq!(reloaded(&mut w), ["shaders_link.resolve"], "without {file}");
        }
    }

    /// An edit imports a module that isn't there yet, and then has a mistake.
    #[test]
    fn mending_what_a_rejected_edit_imports_reloads_the_kernel() {
        let resolve = linked::KERNELS
            .modules
            .iter()
            .find(|m| m.name == "shaders_link.resolve");
        let resolve = *resolve.unwrap();
        let hot = Editable::new(resolve, "ground.slang");
        let mut w = watcher(&hot, &[resolve]);
        let mut rejected = |when: &str| match &w.scan()[..] {
            [Reload::Rejected { .. }] => {}
            other => panic!("expected a rejected kernel {when}, got {other:?}"),
        };
        let _ground = Edit::new(
            &hot.src,
            "ground.slang",
            "import ground_offset;",
            "import ground_added;",
        );
        rejected("without the module");
        let added = NewFile::new(
            &hot.src,
            "ground_added.slang",
            "public static const float GROUND_DEPTH_OFFSET = ;\n",
        );
        rejected("with a mistake in it");
        fs::write(
            &added.0,
            "public static const float GROUND_DEPTH_OFFSET = 0.375;\n",
        )
        .unwrap();
        assert_eq!(reloaded(&mut w), ["shaders_link.resolve"]);
        assert!(reloaded(&mut w).is_empty());
    }
}
