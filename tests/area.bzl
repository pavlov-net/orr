"""The `tests` package's areas. Each is a library and a build script of its own, so that a test
depends on the areas it uses alone."""

load("@bazel_skylib//rules:write_file.bzl", "write_file")
load("@crates//tests:data.bzl", "all_crate_deps", "crate_data")
load("@rules_rs//rs:rust_library.bzl", "rust_library")
load("//bazel:orr.bzl", "EDITION", "orr_binary", "orr_build_script", "orr_library", "orr_test")

_AREAS = [
    "gpu",
    "output",
    "pack",
    "render",
    "scene",
    "shaders",
]

def area(name, deps, slang_deps = [], link_deps = [], srcs = [], compile_data = []):
    """An area of the package: `src/<name>`, and the Slang `build/<name>.rs` compiles.

    Args:
      name: The area.
      deps: What its module uses.
      slang_deps: The crates whose Slang its kernels import.
      link_deps: Other crates whose metadata the build script reads.
      srcs: Further sources its module uses.
      compile_data: Files its module includes.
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
    slang = native.glob(
        [name + "/**/*." + extension for extension in ["cpp", "h", "slang"]],
        allow_empty = True,
    )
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
        srcs = ([":" + name + "_build_script"] if slang else []) + slang +
               [dep + ":kernels" for dep in slang_deps],
    )
    orr_library(
        name = "tests_" + name,
        srcs = ["src/lib.rs", "src/libtest.rs"] + srcs + native.glob(
            ["src/%s.rs" % name, "src/%s/**/*.rs" % name],
            allow_empty = True,
        ),
        compile_data = compile_data,
        crate = crate,
        crate_name = "tests_" + name,
        deps = deps + [":" + name + "_build_script"],
    )

def areas(name, areas, **kwargs):
    """The `tests` library Cargo builds, with only `areas` in it.

    Args:
      name: The target.
      areas: The areas.
      **kwargs: Passed to `rust_library`.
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
        deps = [":tests_" + area for area in areas],
        **kwargs
    )

_areas = areas

def area_test(name, areas, crate_root, deps, srcs = None, harness = True, cpu = False, kernels = [], data = [], **kwargs):
    """A test target of Cargo.toml.

    Args:
      name: The target.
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
        _areas(name = name + "_tests", areas = areas)
        deps = deps + [
            ":%s_tests" % name,
            # For its `cfg`s.
            ":%s_build_script" % areas[0],
        ]
    orr_test(
        name = name,
        srcs = srcs,
        all_crate_deps = all_crate_deps,
        crate = crate_data(),
        crate_root = crate_root,
        data = data + [":" + area + "_kernels" for area in areas],
        gpu = not cpu,
        kernels = kernels,
        use_libtest_harness = harness,
        deps = deps,
        **kwargs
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
    _areas(name = name + "_tests", areas = areas)
    orr_binary(
        name = name,
        srcs = srcs,
        all_crate_deps = all_crate_deps,
        crate = crate_data(),
        crate_root = crate_root,
        data = [":" + area + "_kernels" for area in areas],
        dev = True,
        kernels = kernels,
        lib = ":%s_tests" % name,
        **kwargs
    )
