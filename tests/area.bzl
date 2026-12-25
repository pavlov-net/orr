"""The areas of the `tests` crate. Each is a library and a build script of its own, so that a test
depends on the areas it uses alone, and has a package with its tests and Slang."""

load("@bazel_skylib//rules:write_file.bzl", "write_file")
load("@crates//tests:data.bzl", "all_crate_deps", "crate_data")
load("@rules_rs//rs:rust_library.bzl", "rust_library")
load("//bazel:orr.bzl", "EDITION", "SHADER_LIBRARY", "orr_binary", "orr_build_script", "orr_kernels_test", "orr_library", "orr_manifest", "orr_test")

_AREAS = [
    "atmosphere",
    "gpu",
    "lighting",
    "output",
    "pack",
    "render",
    "scene",
    "shaders",
]

def area_package(gpu_srcs = []):
    """What the crate takes from each package of tests under it.

    Args:
      gpu_srcs: Its module of `//tests:gpu_test`.
    """
    orr_manifest()
    native.filegroup(
        name = "slang",
        srcs = native.glob(
            ["**/*." + extension for extension in ["cpp", "h", "slang"]],
            allow_empty = True,
        ),
        visibility = ["//tests:__pkg__"],
    )
    native.filegroup(
        name = "gpu",
        srcs = gpu_srcs,
        visibility = ["//tests:__pkg__"],
    )

def area(name, deps, areas = [], slang_deps = [], link_deps = [], compile_data = [], build_sets_flags = False):
    """An area of the crate: `src/<name>`, and the package `<name>`'s Slang, which `build/<name>.rs`
    compiles.

    Args:
      name: The area.
      deps: What its module uses.
      areas: The other areas its module uses.
      slang_deps: The crates whose Slang its kernels import.
      link_deps: Other crates whose metadata the build script reads.
      compile_data: Files its module includes.
      build_sets_flags: As `orr_library` takes it.
    """
    crate = crate_data()
    crate = crate | {
        # `aliases` depends on every crate it names, and none has another name here.
        "aliases": {},
        "crate_features": [
            feature
            for feature in crate["crate_features"]
            if feature not in _AREAS + ["default"]
        ] + [name],
    }
    slang = ["//tests/%s:slang" % name]
    slang_deps = ["//crates/" + dep for dep in slang_deps]
    orr_build_script(
        name = name + "_build_script",
        srcs = native.glob(["build/main.rs", "build/%s.rs" % name], allow_empty = True),
        all_crate_deps = all_crate_deps,
        crate = crate,
        crate_root = "build/main.rs",
        data = slang + [dep + ":slang" for dep in slang_deps],
        link_deps = slang_deps + ["//crates/" + dep for dep in link_deps],
    )
    native.filegroup(
        name = name + "_kernels",
        srcs = [
            ":%s_build_script" % name,
            "@vulkan_sdk//:slang",
        ] + slang + SHADER_LIBRARY + [dep + ":kernels" for dep in slang_deps],
        visibility = ["//tests:__subpackages__"],
    )
    if native.glob(["build/%s.rs" % name], allow_empty = True):
        orr_kernels_test(
            name = name + "_kernels_slow_test",
            build_script = ":" + name + "_build_script",
            kernels = ":" + name + "_kernels",
        )
    orr_library(
        name = "tests_" + name,
        srcs = ["src/lib.rs", "src/libtest.rs"] + native.glob(
            ["src/%s.rs" % name, "src/%s/**/*.rs" % name],
            allow_empty = True,
        ),
        build_script = ":" + name + "_build_script",
        build_sets_flags = build_sets_flags,
        compile_data = compile_data,
        crate = crate,
        crate_name = "tests_" + name,
        deps = deps + [":tests_" + area for area in areas],
    )

def _areas(name, areas):
    """The `tests` library Cargo builds, with only `areas` in it.

    Args:
      name: The target.
      areas: The areas.
    """
    root = name + "_root"
    write_file(
        name = root,
        out = root + ".rs",
        # Every area has `libtest`.
        content = ["//! The areas %s." % " and ".join(areas)] +
                  ["pub use tests_%s::*;" % area for area in areas] +
                  ["pub use tests_%s::libtest;" % areas[0], ""],
    )
    rust_library(
        name = name,
        srcs = [root + ".rs"],
        crate_name = "tests",
        crate_root = root + ".rs",
        edition = EDITION,
        tags = ["noclippy"],
        deps = ["//tests:tests_" + area for area in areas],
    )

def area_test(name, areas, crate_root, deps, srcs = None, harness = True, cpu = False, kernels = [], data = [], **kwargs):
    """A test target of Cargo.toml.

    Args:
      name: The target, which ends in `_test`.
      areas: The areas it uses, its own first.
      crate_root: Its root module.
      deps: What it uses besides them.
      srcs: Its sources, if it has more than its root.
      harness: Whether libtest runs it.
      cpu: Whether it needs neither a GPU nor a display.
      kernels: Further packages whose kernels it compiles.
      data: Files it reads.
      **kwargs: Passed to `orr_test`.
    """
    if areas:
        _areas(name = name + "_areas", areas = areas)
        deps = deps + [
            ":%s_areas" % name,
            # For its `cfg`s.
            "//tests:%s_build_script" % areas[0],
        ]
    orr_test(
        name = name,
        srcs = srcs,
        all_crate_deps = all_crate_deps,
        crate = crate_data(),
        crate_root = crate_root,
        data = data + ["//tests:%s_kernels" % area for area in areas],
        gpu = not cpu,
        kernels = kernels,
        use_libtest_harness = harness,
        deps = deps,
        **kwargs,
    )

def area_binary(name, areas, srcs, crate_root, kernels = [], **kwargs):
    """An example or a benchmark of Cargo.toml, for `bazel run`.

    Args:
      name: The target.
      areas: The areas it uses.
      srcs: Its sources.
      crate_root: Its root module.
      kernels: Further packages whose kernels it compiles.
      **kwargs: Passed to `orr_binary`.
    """
    _areas(name = name + "_areas", areas = areas)
    orr_binary(
        name = name,
        srcs = srcs,
        all_crate_deps = all_crate_deps,
        crate = crate_data(),
        crate_root = crate_root,
        data = ["//tests:%s_kernels" % area for area in areas],
        dev = True,
        kernels = kernels,
        lib = ":%s_areas" % name,
        **kwargs,
    )
