"""orr's crates, tests and programs, from what Cargo resolved for them.

Each package loads its own crate's `data.bzl`, so a dependency change reloads the packages it
touches alone."""

load("@rules_rs//rs:cargo_build_script.bzl", "cargo_build_script")
load("@rules_rs//rs:rust_binary.bzl", "rust_binary")
load("@rules_rs//rs:rust_library.bzl", "rust_library")
load("@rules_rs//rs:rust_test.bzl", "rust_test")
load("@rules_rust//rust:defs.bzl", "rust_doc_test")
load("//bazel/docs:api.bzl", "rustdoc_json")

# The `opt-level` Cargo.toml's dev profile gives each crate that it doesn't leave at 0.
_OPT_LEVELS = {
    "lighting_math": 3,
    "openpbr_ref": 3,
    "orr_atmosphere": 3,
    "orr_cook": 3,
    "orr_fmod": 3,
    "orr_gpu": 1,
    "orr_pack": 3,
    "shader_math": 3,
    "tests": 3,
}

# The Slang every kernel build mounts.
SHADER_LIBRARY = [
    "//crates/orr_color:slang",
    "//crates/orr_shaders:slang",
]

# How cc_library compiles C++ that a build script would, or that tests call.
CXX_COPTS = select({
    "@platforms//os:windows": [
        "/std:c++17",
        "/O2",
        "/w",
    ],
    "//conditions:default": [
        "-std=c++17",
        "-O3",
        "-w",
    ],
})

def sdk_directory(files):
    """The path of the `sdk` directory beside the target `files`, for a build script's environment.

    A script's data lists the files alone: linking a directory and then a file in it writes to the
    directory, which macOS' sandbox refuses."""
    return "$${pwd}/%s/sdk" % Label(files).workspace_root

def _path_map(package, script):
    """`ORR_PATH_MAP` for the build script `script` of `package`.

    An action's directory differs each time, so its files are named as a test finds them from its
    working directory."""
    out = "$${pwd}/$(BINDIR)"
    crate = "%s/%s/%s.crf" % (out, package, script)
    return ";".join([
        "%s=%s" % (dir, name)
        for dir, name in [
            # The script's own inputs: its crate's, and every other package's.
            (crate + "/m", package),
            (crate + "/_main", ""),
            (crate, ".."),
            (out, ""),
            ("$${pwd}/external", ".."),
            ("$${pwd}", ""),
        ]
    ])

def _build_directory(program):
    """The directory the build runs in, from the one `bazel run` starts a program in on Windows.

    That is `<program>.exe.runfiles` beside the program, without the workspace's directory that it
    adds elsewhere.

    Args:
      program: The program's file, from its package's directory."""
    return "/".join([".."] * (4 + (native.package_name() + "/" + program).count("/")))

def data_env(files):
    """Variables for a test's `env` that name files of its `data`, from the directory it starts in.

    Args:
      files: The label of each variable's file or directory, which Bazel downloads or builds."""
    return select({
        # Where the build runs, as `_run_env` has it. rules_rust makes an `execpath` absolute with a
        # variable that only builds fill in.
        "@platforms//os:windows": {
            name: ("external/$(rlocationpath %s)" if file.startswith("@") else "$(BINDIR)/$(rootpath %s)") % file
            for name, file in files.items()
        },
        "//conditions:default": {name: "$(rootpath %s)" % file for name, file in files.items()},
    })

def _run_env(program):
    """The environment a program of the package finds its files with, in the directory it starts in.

    Windows makes no runfiles directory without a privilege to create symbolic links. Tests there
    start where the build runs, which has every file under another name, and what `bazel run`
    starts is in an empty directory under it. `program` is as `_build_directory` takes it."""
    up = _build_directory(program)
    return select({
        "@platforms//os:windows": {
            "ORR_PATH_MAP": ";".join([
                "$(BINDIR)=",
                "external=..",
                ".=",
                up + "/$(BINDIR)=",
                up + "/external=..",
                up + "=",
            ]),
            "RUNTEST_PRESERVE_CWD": "1",
        },
        "//conditions:default": {"ORR_PATH_MAP": ".="},
    })

def _with_dlss(value, otherwise):
    """`value` of the DLSS SDK's repository for the target, or `otherwise` in a build without it."""
    return select({
        "//bazel:dlss_linux": value("@dlss_linux"),
        "//bazel:dlss_windows": value("@dlss_windows"),
        "//conditions:default": otherwise,
    })

# What building orr_dlss reads, and its build script's environment.
DLSS_BUILD_FILES = _with_dlss(
    lambda sdk: [
        sdk + "//:build",
        "@vulkan_headers//:headers",
    ],
    [],
)
DLSS_BUILD_ENV = _with_dlss(
    lambda sdk: {
        "CLANG_PATH": "$(CLANG_PATH)",
        "DLSS_SDK": sdk_directory(sdk + "//:build"),
        "LIBCLANG_PATH": "$(LIBCLANG_PATH)",
        "VULKAN_SDK": sdk_directory("@vulkan_headers//:headers"),
    },
    {},
)

# NVIDIA's shared libraries, which orr_dlss loads as a program runs.
_DLSS_SHARED_LIBRARIES = _with_dlss(
    lambda sdk: [
        sdk + "//:sdk",
        sdk + "//:shared_libraries",
    ],
    [],
)

def _dlss_env(root):
    """Where those are, by the way to the directory the build runs in, for Windows (`_run_env`)."""
    return select({
        "//bazel:dlss_linux": {"DLSS_SDK": "$(rootpath @dlss_linux//:sdk)"},
        "//bazel:dlss_windows": {"DLSS_SDK": root + "external/$(rlocationpath @dlss_windows//:sdk)"},
        "//conditions:default": {},
    })

def _with_anr(value, otherwise):
    """`value` of ANR's SDK's repository for the target, or `otherwise` in a build without it."""
    return select({
        "//bazel:anr_linux": value("@anr_linux"),
        "//bazel:anr_windows": value("@anr_windows"),
        "//conditions:default": otherwise,
    })

# What building orr_anr reads, and its build script's environment.
ANR_BUILD_FILES = _with_anr(lambda sdk: [sdk + "//:build"], [])
ANR_BUILD_ENV = _with_anr(
    lambda sdk: {
        "ANR_SDK": sdk_directory(sdk + "//:build"),
        "CLANG_PATH": "$(CLANG_PATH)",
        "LIBCLANG_PATH": "$(LIBCLANG_PATH)",
    },
    {},
)

# ANR's library, and the models and kernels it reads, which orr_anr loads as a program runs.
_ANR_RUNTIME = _with_anr(
    lambda sdk: [
        sdk + "//:runtime",
        sdk + "//:sdk",
    ],
    [],
)

def _anr_env(root):
    """Where those are, as `_dlss_env` has DLSS's."""
    return select({
        "//bazel:anr_linux": {"ANR_SDK": "$(rootpath @anr_linux//:sdk)"},
        "//bazel:anr_windows": {"ANR_SDK": root + "external/$(rlocationpath @anr_windows//:sdk)"},
        "//conditions:default": {},
    })

_OIDN_WEIGHTS = {
    "OIDN_PRUNED_WEIGHTS": "@oidn_pruned_weights//file",
    "OIDN_WEIGHTS": "@oidn_weights//file",
}

# The weights of Open Image Denoise's networks, which nothing runs on a Mac.
OIDN_WEIGHTS = select({
    "@platforms//os:macos": [],
    "//conditions:default": _OIDN_WEIGHTS.values(),
})

def oidn_env(root = ""):
    """The variables that name them.

    Args:
      root: The way to the directory the build runs in, for Windows (`_run_env`); tests start there."""
    return select({
        "@platforms//os:macos": {},
        "@platforms//os:windows": {
            name: root + "external/$(rlocationpath %s)" % file
            for name, file in _OIDN_WEIGHTS.items()
        },
        "//conditions:default": {name: "$(rootpath %s)" % file for name, file in _OIDN_WEIGHTS.items()},
    })

# What the loader, the driver and the window system read, and the settings of the tests' devices.
_GPU_ENV = [
    "AFTERMATH_SDK",
    "DISPLAY",
    "HOME",
    "LOCALAPPDATA",
    "MTL_DEBUG_LAYER",
    "MTL_SHADER_VALIDATION",
    "NV_ALLOW_RAYTRACING_VALIDATION",
    "ORR_AFTERMATH_DIR",
    "ORR_CAPTURE",
    "ORR_DENOISER",
    "ORR_DIAGNOSTICS",
    "ORR_GPU_EXPECT_FAULT",
    "ORR_SHADER_ASSERTS",
    "ORR_SHADER_CLUSTERS",
    "ORR_SHADER_DEBUG_INFO",
    "ORR_SHADER_FLOAT_ADD",
    "ORR_SHADER_NEURAL",
    "ORR_SHADER_OMM",
    "ORR_TEST_SPECIALIZED",
    "ORR_VALIDATION",
    "RUST_LOG",
    "USERPROFILE",
    "VK_INSTANCE_LAYERS",
    "VK_KHRONOS_VALIDATION_VALIDATE_SYNC",
    "VK_LAYER_PATH",
    "WAYLAND_DISPLAY",
    "XAUTHORITY",
    "XDG_CACHE_HOME",
    "XDG_RUNTIME_DIR",
    "__GL_SHADER_DISK_CACHE_PATH",
    "__GL_SHADER_DISK_CACHE_SIZE",
]

def _opt_level(crate):
    return _OPT_LEVELS.get(crate["package_name"], 0)

def _rustc_env():
    # Relative, as the sources are named in every other output.
    return {"CARGO_MANIFEST_DIR": native.package_name()}

def _attributes(crate):
    """What every target of a crate takes from Cargo."""
    return {
        "aliases": crate["aliases"],
        "crate_features": crate["crate_features"],
        "edition": crate["edition"],
        "lint_config": crate.get("lint_config"),
        "rustc_flags": select({
            "//bazel:optimized": [],
            # Cargo.toml's dev profile.
            "//conditions:default": ["-Copt-level=%d" % _opt_level(crate), "-Clto=off"],
        }),
        "version": native.module_version(),
    }

_LINKER = Label("@mold//:linker")
_LINKER_FLAGS = select({
    "@platforms//os:windows": ["-Clinker=$(execpath %s)" % _LINKER],
    # GCC takes no path for its linker, but a `real-ld` in a directory it searches comes first.
    "@rules_cc//cc/compiler:gcc": ["-Clink-arg=-B" + _LINKER.workspace_root],
    "//conditions:default": ["-Clink-arg=--ld-path=$(execpath %s)" % _LINKER],
})

def _program_attributes(crate, compile_data = [], program = None):
    """`_attributes` for a target that links: with `program`, that program's unit tests."""
    attributes = _attributes(crate)

    # A program's tests take its compile data as well as their own, and a file in both is an error.
    return attributes | {
        "compile_data": compile_data + ([] if program else [_LINKER]),
        "rustc_flags": attributes["rustc_flags"] + _LINKER_FLAGS,
    }

def orr_build_script(
        name,
        crate,
        all_crate_deps,
        srcs = ["build.rs"],
        crate_root = "build.rs",
        links = None,
        link_deps = [],
        data = [],
        env = {},
        toolchains = [],
        compiles_slang = True):
    """The package's Cargo build script, and `<name>_outputs`, a library that brings what it makes to
    the libraries and the other build scripts that depend on it.

    Args:
      name: `build_script`, or that with a suffix.
      crate: The crate's `crate_data()`.
      all_crate_deps: From the crate's `data.bzl`.
      srcs: The script's sources.
      crate_root: Its root module.
      links: The crate's `links` in Cargo.toml.
      link_deps: The packages of the dependencies whose metadata the script reads.
      data: The files the script reads.
      env: Its environment.
      toolchains: Targets with Make variables for `env`.
      compiles_slang: Whether it runs orr_shaders' build.
    """
    if compiles_slang:
        data = data + SHADER_LIBRARY + ["@slang//:libraries"] + select({
            # Xcode's compiler, which Bazel can't see, writes its version into what this makes.
            "@platforms//os:macos": ["@host_tools//:metal.txt"],
            "//conditions:default": [],
        })

        # It reads the kernels and shared modules an edit left alone from the kernel store, which
        # is outside the sandbox. CI keeps the sandbox (.github/actions/setup).
        tags = ["no-sandbox"]
        toolchains = toolchains + ["@host_tools//:vars"]
        env = {
            # Without the user's name in it, so that machines can share what the scripts make.
            "ORR_KERNEL_STORE": "$(ORR_CACHE_FROM_HOME)/kernels",
            # The modules it compiles at once. Fewer than the machine's cores, because Bazel runs
            # as many scripts at once as if each used one.
            "NUM_JOBS": "4",
            "ORR_PATH_MAP": _path_map(native.package_name(), name),
            "SLANG_DIR": sdk_directory("@slang//:libraries"),
        } | env | select({
            # Documenting needs no Metal libraries, so no Metal compiler either.
            "//bazel/docs:is_documenting": {"ORR_METAL_CHECK": "0"},
            "//conditions:default": {},
        }) | select({
            # A program to give away finds its kernels without their sources, by the keys in it.
            "//bazel:optimized": {},
            # Without them, an edit inside a shader leaves the Rust as it was, and no crate compiles.
            "//conditions:default": {"ORR_KERNEL_KEYS": "0"},
        })
    else:
        tags = []
    link_outputs = [dep + ":build_script_outputs" for dep in link_deps]
    cargo_build_script(
        name = name,
        aliases = crate["aliases"],
        build_script_env = select({
            "//bazel:optimized": {"OPT_LEVEL": "3"},
            "//conditions:default": {"OPT_LEVEL": str(_opt_level(crate))},
        }) | env,
        crate_features = crate["crate_features"],
        crate_root = crate_root,
        data = data,
        deps = all_crate_deps(build = True),
        edition = crate["edition"],
        link_deps = link_outputs,
        lint_config = crate.get("lint_config"),
        links = links,
        pkg_name = crate["package_name"],
        srcs = srcs,
        tags = tags,
        toolchains = toolchains,
        version = native.module_version(),
        visibility = ["//visibility:public"],
    )
    rust_library(
        name = name + "_outputs",
        srcs = ["//bazel:build_script_outputs.rs"],
        crate_name = ("%s_%s_outputs" % (native.package_name(), name)).replace("/", "_"),
        crate_root = "//bazel:build_script_outputs.rs",
        edition = crate["edition"],
        # Built only for what depends on it.
        tags = [
            "manual",
            "noclippy",
        ],
        visibility = ["//visibility:public"],
        # Metadata can name files of the scripts whose metadata this one read.
        deps = [":" + name] + link_outputs,
    )

def _package(crate):
    return crate if crate.startswith("//") else "//crates/" + crate

def orr_manifest(packages = []):
    """`:manifest`, the files of a package that xtask's tests check.

    Args:
      packages: The packages under it that hold more of its crate."""
    native.filegroup(
        name = "manifest",
        srcs = native.glob([
            "BUILD.bazel",
            "Cargo.toml",
            "LICENSE-*",
            "THIRD_PARTY_LICENSES.md",
            # The targets Cargo finds.
            "benches/*.rs",
            "examples/*.rs",
            "src/bin/*.rs",
            "tests/*.rs",
            "tests/*/main.rs",
        ], allow_empty = True) + [package + ":manifest" for package in packages],
        visibility = ["//visibility:public"],
    )

def orr_library(
        name,
        srcs,
        crate,
        crate_name,
        deps,
        compile_data = [],
        build_script = None,
        build_sets_flags = False):
    """A crate's library alone.

    Args:
      name: The target's name.
      srcs: Its sources, with `src/lib.rs`.
      crate: The crate's `crate_data()`.
      crate_name: The crate's name.
      deps: Its dependencies.
      compile_data: Files its Rust includes.
      build_script: Its build script, if it has one.
      build_sets_flags: Whether the build script does more than write files into `OUT_DIR`: sets
        `cfg`s or variables, or links a library.
    """
    rustc_env = _rustc_env()
    if build_sets_flags:
        deps = deps + [build_script]
    elif build_script:
        # Its files alone. On Windows, rules_rust compiles a library that depends on a build script
        # as one codegen unit, which takes several times as long.
        deps = deps + [build_script + "_outputs"]
        rustc_env = rustc_env | {"OUT_DIR": "$${pwd}/$(BINDIR)/%s/%s.out_dir" % (
            native.package_name(),
            build_script.removeprefix(":"),
        )}
    rust_library(
        name = name,
        srcs = srcs,
        compile_data = compile_data,
        crate_name = crate_name,
        crate_root = "src/lib.rs",
        rustc_env = rustc_env,
        visibility = ["//visibility:public"],
        deps = deps,
        **_attributes(crate),
    )

def orr_crate(
        name,
        crate,
        all_crate_deps,
        crate_name = None,
        srcs = None,
        slang = False,
        kernels = False,
        kernels_test = True,
        slang_deps = [],
        slang_data = [],
        link_deps = [],
        links = None,
        link_libraries = [],
        compile_data = [],
        build_srcs = None,
        build_sets_flags = False,
        build_data = [],
        build_env = {},
        build_toolchains = [],
        test_opts = {}):
    """A library, its build script, its unit tests, and its docs with the tests in them.

    Args:
      name: The library, named as the package's directory for other crates to find.
      crate: The crate's `crate_data()`.
      all_crate_deps: From the crate's `data.bzl`.
      crate_name: The crate's name, if it isn't `name`.
      srcs: Its sources, if they aren't `src/`.
      slang: Whether the crate has Slang that others import: makes `:slang`, its sources with
        those of the crates in `slang_deps`.
      kernels: Whether its build script compiles kernels. `:kernels` is what compiling their code
        as a program runs reads, or without any, the crate's Slang alone.
      kernels_test: Whether `kernels` includes any of its own, which a slow test then compiles.
      slang_deps: The orr crates whose Slang its own imports: a name, or a package outside
        `crates/`.
      slang_data: What its Slang imports from elsewhere.
      link_deps: Further packages whose metadata its build script reads. `slang_data` has what its
        Slang imports of theirs.
      links: The crate's `links` in Cargo.toml.
      link_libraries: The C++ libraries it calls.
      compile_data: Files its Rust includes.
      build_srcs: The build script's sources, when there is one.
      build_sets_flags: As `orr_library` takes it.
      build_data: Files the build script reads, besides the package's own.
      build_env: The build script's environment.
      build_toolchains: Targets with Make variables for `build_env`.
      test_opts: Further attributes of the unit tests, as `orr_test` takes them.
    """
    orr_manifest()
    if slang:
        native.filegroup(
            name = "slang",
            srcs = native.glob([
                "**/*.h",
                "**/*.msl",
                "**/*.slang",
                "types.json",
            ], allow_empty = True) + slang_data + ["%s:slang" % _package(dep) for dep in slang_deps],
            visibility = ["//visibility:public"],
        )
    if kernels:
        native.filegroup(
            name = "kernels",
            srcs = [
                ":build_script",
                ":slang",
                "@slang//:libraries",
            ] + SHADER_LIBRARY + ["%s:kernels" % _package(dep) for dep in slang_deps],
            visibility = ["//visibility:public"],
        )
        if kernels_test:
            orr_kernels_test(
                name = "kernels_slow_test",
                build_script = ":build_script",
                kernels = ":kernels",
            )
    else:
        native.filegroup(
            name = "kernels",
            srcs = [":slang"] if slang else [],
            visibility = ["//visibility:public"],
        )
    if build_srcs:
        orr_build_script(
            name = "build_script",
            all_crate_deps = all_crate_deps,
            compiles_slang = kernels,
            crate = crate,
            data = ([":slang"] if slang else []) + build_data,
            env = build_env,
            link_deps = [_package(dep) for dep in slang_deps] + link_deps,
            links = links,
            srcs = build_srcs,
            toolchains = build_toolchains,
        )
    orr_library(
        name = name,
        srcs = srcs or native.glob(["src/**/*.rs"], exclude = ["src/bin/**", "src/main.rs"]),
        compile_data = compile_data,
        build_script = ":build_script" if build_srcs else None,
        build_sets_flags = build_sets_flags,
        crate = crate,
        crate_name = crate_name or name,
        deps = all_crate_deps(normal = True) + link_libraries,
    )
    rustdoc_json(
        name = name + "_doc",
        crate = ":" + name,
        crate_features = crate["crate_features"],
        visibility = ["//crates:__pkg__"],
    )
    rust_doc_test(
        name = name + "_doc_test",
        compile_data = [_LINKER],
        crate = ":" + name,
        crate_features = crate["crate_features"],
        rustdoc_flags = _LINKER_FLAGS,
        deps = all_crate_deps(normal_dev = True),
    )
    orr_test(
        name = name + "_test",
        all_crate_deps = all_crate_deps,
        compile_data = compile_data,
        crate = crate,
        library = ":" + name,
        **test_opts,
    )

def _without_test(name):
    """What a test's name says before the `_test` that Bazel's convention ends it with."""
    return name.removesuffix("_test")

# A device test runs outside the sandbox, whose files it can't share: the stores of compiled kernels
# and pipelines outlive it. As tags these would hold for its compile too, which would then wait for
# the GPU.
GPU_EXEC_PROPERTIES = {
    "test.no-sandbox": "",
    "test.resources:gpu:1": "",
}

# The file name of every GPU test's program. NVIDIA's driver keeps the pipelines it compiled for a
# program by that name, so these find each other's.
_GPU_PROGRAM = "gpu_test"

def _program(target, file):
    """Where `target` puts its program, named `file`, from its package's directory.

    It is a directory of its own. On Windows a program comes with a library that rules_rust would
    find beside the package's, and fail on if the program links meanwhile."""
    return "%s_/%s" % (target, file)

# What fails a test that takes over its program's limit, which is libtest's own. It is still unstable
# Rust, and knows a program's kind by its root module's directory, which has to be `src` or `tests`.
# One test runs at a time, as others beside it would slow it down. Linux alone has the limit: one
# system's times are enough.
_TIME_LIMIT_ARGS = select({
    "@platforms//os:linux": [
        "-Zunstable-options",
        "--ensure-time",
        "--test-threads=1",
    ],
    "//conditions:default": [],
})

def _time_limit_env(ms):
    # What libtest warns at, then what it fails at.
    limit = "%d,%d" % (ms, ms)
    return select({
        "@platforms//os:linux": {
            "RUSTC_BOOTSTRAP": "1",
            "RUST_TEST_TIME_INTEGRATION": limit,
            "RUST_TEST_TIME_UNIT": limit,
        },
        "//conditions:default": {},
    })

def orr_test(
        name,
        crate,
        all_crate_deps,
        library = None,
        program = None,
        lib = None,
        srcs = None,
        crate_root = None,
        deps = None,
        gpu = False,
        cores = 0,
        compile_data = [],
        data = [],
        env = {},
        env_inherit = [],
        kernels = [],
        slow = False,
        tags = [],
        time_limit_ms = 1000,
        **kwargs):
    """A Cargo test target.

    Args:
      name: The target's name, which ends in `_test`.
      crate: The crate's `crate_data()`.
      all_crate_deps: From the crate's `data.bzl`.
      library: The library whose unit tests these are; else, without `program`, `srcs` and
        `crate_root` are a test of its own.
      program: The `orr_binary` whose unit tests these are.
      lib: The library a test of its own checks, if it isn't the package's.
      srcs: Its sources, if it has more than its root.
      crate_root: Its root module, if it isn't `tests/<name>.rs` without the `_test`.
      deps: Its dependencies, where they are fewer than every one the package has.
      gpu: Whether it needs a GPU or a display.
      cores: The cores its own threads use, where it has more than one test's.
      compile_data: Files its Rust includes.
      data: Files it reads.
      env: Its environment.
      env_inherit: Variables it takes from the caller's.
      kernels: The crates whose kernels it compiles, as labels of their packages.
      slow: Whether it has modules named `slow`, of tests that are `#[ignore]` for the time they
        take. A second target runs them, with `_slow_test` in place of `_test`.
      tags: Further tags.
      time_limit_ms: The milliseconds each of its tests may take on Linux, if it needs no GPU.
      **kwargs: Passed to `rust_test`.
    """
    exec_properties = {}
    toolchains = []
    if gpu:
        tags = tags + ["gpu"]
        exec_properties = GPU_EXEC_PROPERTIES
        env = {
            "ORR_KERNEL_STORE": "$(ORR_CACHE)/kernels",
            "ORR_TEST_PIPELINE_STORE": "$(ORR_CACHE)/test-pipelines",
        } | _anr_env("") | _dlss_env("") | env

        # Bazel can't see the driver, whose version is in the file.
        data = data + _ANR_RUNTIME + _DLSS_SHARED_LIBRARIES + ["@host_tools//:gpu.txt"]

        # A driver with nothing cached can compile for longer than a `medium` test's 5 minutes.
        kwargs = {"timeout": "long"} | kwargs
        env_inherit = env_inherit + _GPU_ENV
        toolchains = ["@host_tools//:vars"]
    if cores:
        exec_properties = exec_properties | {"test.cpu:%d" % cores: ""}
    tested = library or program
    if not tested:
        crate_root = crate_root or "tests/%s.rs" % _without_test(name)
        srcs = srcs or [crate_root]
    if not gpu and kwargs.get("use_libtest_harness", True):
        if crate_root and ("/" + crate_root).split("/")[-2] not in ("src", "tests"):
            fail("libtest limits no test under %s: put it in a directory named `tests`" % crate_root)
        kwargs = kwargs | {"args": _TIME_LIMIT_ARGS}
        env = _time_limit_env(time_limit_ms) | env
    if deps == None:
        deps = all_crate_deps(normal_dev = True)
        if not tested:
            package = native.package_name().split("/")[-1]
            deps = deps + all_crate_deps(normal = True) + [lib or ":" + package]
    binary_name = _program(name, _GPU_PROGRAM if gpu else name)
    rust_test(
        name = name,
        binary_name = binary_name,
        srcs = srcs or [],
        crate = tested,
        crate_root = crate_root,
        data = data + ["%s:kernels" % package for package in kernels],
        env = _run_env(binary_name) | env,
        env_inherit = env_inherit,
        rustc_env = _rustc_env(),
        exec_properties = exec_properties,
        tags = tags,
        toolchains = toolchains,
        deps = deps,
        **(_program_attributes(crate, compile_data, program) | kwargs),
    )
    if slow:
        rerun_test(
            name = _without_test(name) + "_slow_test",
            args = ["--ignored", "slow::"],
            exec_properties = exec_properties,
            tags = tags + ["slow"],
            test = name,
            timeout = "eternal",
        )

def orr_tests(crate, all_crate_deps, settings = {}, **kwargs):
    """A test for each of the package's `tests/*.rs`, but those the file has above this.

    Args:
      crate: The crate's `crate_data()`.
      all_crate_deps: From the crate's `data.bzl`.
      settings: What a test, by its file's name, takes besides what they all do.
      **kwargs: What every test takes, as `orr_test` does.
    """
    names = [
        file.removeprefix("tests/").removesuffix(".rs")
        for file in native.glob(["tests/*.rs"])
    ]
    for name in settings:
        if name not in names:
            fail("no tests/%s.rs" % name)
    for name in names:
        if not native.existing_rule(name + "_test"):
            orr_test(
                name = name + "_test",
                all_crate_deps = all_crate_deps,
                crate = crate,
                **(kwargs | settings.get(name, {})),
            )

def _rerun_test(ctx):
    program = ctx.actions.declare_file(_program(ctx.label.name, ctx.executable.test.basename))
    ctx.actions.symlink(output = program, target_file = ctx.executable.test, is_executable = True)
    test = ctx.attr.test[RunEnvironmentInfo]
    env = {name: ctx.expand_location(value, ctx.attr.data) for name, value in ctx.attr.env.items()}
    return [
        DefaultInfo(
            executable = program,
            runfiles = ctx.runfiles(ctx.files.data).merge(ctx.attr.test[DefaultInfo].default_runfiles),
        ),
        RunEnvironmentInfo(
            test.environment | env,
            # Bazel would take an inherited one over `env`'s.
            [name for name in test.inherited_environment if name not in env],
        ),
    ]

rerun_test = rule(
    doc = "Another target's program as a test, with `args` of its own.",
    implementation = _rerun_test,
    attrs = {
        "data": attr.label_list(allow_files = True, doc = "Further files it reads."),
        "env": attr.string_dict(doc = "Further variables, which may name `data`'s files."),
        "test": attr.label(cfg = "target", executable = True, mandatory = True),
    },
    test = True,
)

def ignored_test(name, test, tests, gpu = False, tags = [], **kwargs):
    """Runs `#[ignore]` tests of another target, which `//...` leaves out.

    Args:
      name: The target, which ends in `_test`.
      test: The other target.
      tests: The tests' paths.
      gpu: Whether they need a GPU.
      tags: Further tags.
      **kwargs: Passed to `rerun_test`.
    """
    if gpu:
        kwargs = {"exec_properties": GPU_EXEC_PROPERTIES} | kwargs
        tags = tags + ["gpu"]
    rerun_test(
        name = name,
        args = [
            "--ignored",
            "--exact",
            "--nocapture",
        ] + tests,
        tags = tags + ["manual"],
        test = test,
        **kwargs,
    )

def orr_kernels_test(name, build_script, kernels):
    """Compiles the code of every kernel of a build script, which otherwise a program does as it runs.

    Args:
      name: The target, which ends in `_slow_test`.
      build_script: The script.
      kernels: What compiling its kernels' code reads.
    """
    cores = 4
    rerun_test(
        name = name,
        timeout = "eternal",
        args = [
            "kernels",
            "--built",
            "$(rootpath %s)" % build_script,
            "--jobs",
            str(cores),
            "--store",
            # Bazel splits this at its spaces outside of quotes.
            "'$(ORR_CACHE)/kernels'",
        ],
        data = [
            build_script,
            kernels,
        ],
        exec_properties = {
            "test.cpu:%d" % cores: "",
            # For the store, which the GPU tests then read.
            "test.no-sandbox": "",
        },
        tags = ["slow"],
        test = "//xtask",
        toolchains = ["@host_tools//:vars"],
    )

def orr_binary(
        name,
        crate,
        all_crate_deps,
        srcs,
        crate_root,
        lib = None,
        data = [],
        dev = False,
        kernels = [],
        **kwargs):
    """A program of a crate, for `bazel run`.

    Args:
      name: The target's name.
      crate: The crate's `crate_data()`.
      all_crate_deps: From the crate's `data.bzl`.
      srcs: Its sources.
      crate_root: Its root module.
      lib: The package's own library.
      data: Files it reads.
      dev: Whether it is an example or a benchmark, which also has the dev-dependencies.
      kernels: The crates whose kernels it compiles, as labels of their packages.
      **kwargs: Passed to `rust_binary`.
    """
    binary_name = _program(name, name)
    rust_binary(
        name = name,
        binary_name = binary_name,
        srcs = srcs,
        crate_root = crate_root,
        data = data + _ANR_RUNTIME + _DLSS_SHARED_LIBRARIES + (OIDN_WEIGHTS if dev else []) + ["%s:kernels" % package for package in kernels],
        env = _run_env(binary_name) | _anr_env(_build_directory(binary_name) + "/") | _dlss_env(_build_directory(binary_name) + "/") | (oidn_env(_build_directory(binary_name) + "/") if dev else {}),
        rustc_env = _rustc_env(),
        deps = all_crate_deps(normal = True, normal_dev = dev) + ([lib] if lib else []),
        **(_program_attributes(crate) | kwargs),
    )
    if not dev:
        rustdoc_json(
            name = name + "_doc",
            crate = ":" + name,
            crate_features = crate["crate_features"],
            rustdoc_flags = ["--document-private-items"],
        )
