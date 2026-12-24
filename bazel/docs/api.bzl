"""What the docs site's API reference is written from: rustdoc's JSON of each crate for each platform
the site shows, and the Slang API."""

load("@rules_cc//cc:find_cc_toolchain.bzl", "use_cc_toolchain")
load("@rules_rust//rust/private:common.bzl", "rust_common")
load("@rules_rust//rust/private:providers.bzl", "LintsInfo")
load("@rules_rust//rust/private:rustdoc.bzl", "rustdoc_compile_action")
load("@rules_rust//rust/private:rustdoc_toolchain.bzl", "find_rustdoc")

# The platforms the site shows, each by the target rustdoc documents it as.
_PLATFORMS = [
    "aarch64-apple-darwin",
    "x86_64-pc-windows-msvc",
]

def _rustdoc_json(ctx):
    crate = ctx.attr.crate[rust_common.crate_info]
    toolchain = ctx.toolchains[rust_common.toolchain_type]
    out = ctx.actions.declare_file("%s/%s.json" % (ctx.label.name, crate.name))

    flags = ctx.actions.args()
    flags.add_all(["-Zunstable-options", "--output-format=json", "-Dwarnings"])
    flags.add_all(ctx.attr.rustdoc_flags)

    # The action takes the crate's own output as an input. Its root stands in for that, as
    # rustdoc reads only the source.
    fields = {name: getattr(crate, name) for name in dir(crate) if name not in ["to_json", "to_proto"]}
    crate = rust_common.create_crate_info(**(fields | {"output": crate.root}))
    action = rustdoc_compile_action(
        ctx = ctx,
        crate_info = crate,
        lints_info = ctx.attr.crate[LintsInfo] if LintsInfo in ctx.attr.crate else None,
        output = out,
        rust_toolchain = toolchain,
        rustdoc_flags = flags,
        rustdoc_toolchain = find_rustdoc(ctx, toolchain),
    )
    ctx.actions.run(
        arguments = action.arguments,
        # A release's rustdoc writes JSON only with this, as its format is unstable.
        env = action.env | {"RUSTC_BOOTSTRAP": "1"},
        executable = action.executable,
        inputs = action.inputs,
        mnemonic = "RustdocJson",
        outputs = [out],
        progress_message = "Documenting %{label}",
        toolchain = rust_common.toolchain_type,
        tools = action.tools,
    )
    return [DefaultInfo(files = depset([out]))]

rustdoc_json = rule(
    doc = "A crate's docs as rustdoc's JSON. A warning, as for a link to nothing, fails it.",
    implementation = _rustdoc_json,
    attrs = {
        "crate": attr.label(mandatory = True, providers = [rust_common.crate_info]),
        "crate_features": attr.string_list(doc = "The crate's own, which it doesn't pass on."),
        "rustdoc_flags": attr.string_list(),
        "_error_format": attr.label(default = "@rules_rust//rust/settings:error_format"),
    },
    fragments = ["cpp"],
    toolchains = [
        rust_common.toolchain_type,
        config_common.toolchain_type(rust_common.rustdoc_toolchain_type, mandatory = False),
    ] + use_cc_toolchain(mandatory = False),
)

_SETTINGS = {
    "//bazel/docs:documenting": True,
    "//bazel:dlss": False,
    # .bazelrc's is for the host's CPU.
    "@rules_rust//rust/settings:extra_rustc_flag": [],
    # Compiles the crates' dependencies only as far as documenting reads them.
    "@rules_rust//rust/settings:pipelined_compilation": True,
    # Otherwise it downloads Apple's SDK.
    "@rules_rust//rust/settings:use_hermetic_macos_sdkroot": False,
}

def _documenting(platforms):
    """Builds for each of `platforms`, only to document."""
    return transition(
        implementation = lambda _settings, _attr: {
            triple: _SETTINGS | {"//command_line_option:platforms": "@rules_rs//rs/platforms:" + triple}
            for triple in platforms
        },
        inputs = [],
        outputs = _SETTINGS.keys() + ["//command_line_option:platforms"],
    )

def _api(ctx):
    outs = []

    def link(path, file):
        out = ctx.actions.declare_file("%s/%s" % (ctx.label.name, path))
        ctx.actions.symlink(output = out, target_file = file)
        outs.append(out)

    for triple, crates in ctx.split_attr.crates.items():
        for json in [file for crate in crates for file in crate[DefaultInfo].files.to_list()]:
            link("rust/%s/%s" % (triple, json.basename), json)
    link("slang.json", ctx.files.slang[0])
    return [DefaultInfo(files = depset(outs))]

api = rule(
    doc = """What the site shows: the `rustdoc_json` of each of `crates` for each platform, as
    `<name>/rust/<target>/<crate>.json`, and the `slang_api` as `<name>/slang.json`.""",
    implementation = _api,
    attrs = {
        "crates": attr.label_list(cfg = _documenting(_PLATFORMS), mandatory = True),
        # The Slang is the same for every platform. This one's build scripts run for `crates` too.
        "slang": attr.label(cfg = _documenting(_PLATFORMS[:1]), mandatory = True),
    },
)

def _slang_api(ctx):
    out = ctx.actions.declare_file(ctx.label.name + ".json")
    args = ctx.actions.args()
    args.add(out)
    inputs = []
    for crate in ctx.attr.crates:
        package = crate.label.package
        files = {file.short_path: file for file in crate[DefaultInfo].files.to_list()}
        if package + "/src/lib.slang" not in files:
            continue
        inputs.append(crate[DefaultInfo].files)
        name = package.split("/")[-1]
        build = files.get(package + "/build_script.out_dir")
        if build:
            args.add_all([build], expand_directories = False, format_each = name + "=%s/shaders.manifest.json")
        else:
            args.add(name)
    ctx.actions.run(
        arguments = [args],
        env = {
            # As orr_shaders' paths.rs reads it: how the build scripts' outputs name each directory.
            "ORR_PATH_MAP": "%s=;external=..;.=" % ctx.bin_dir.path,
            "VULKAN_SDK": ctx.attr._vulkan_sdk.label.workspace_root + "/sdk",
        },
        executable = ctx.executable._tool,
        inputs = depset(ctx.files._vulkan_sdk, transitive = inputs),
        mnemonic = "SlangApi",
        outputs = [out],
        progress_message = "Reading the Slang API",
    )
    return [DefaultInfo(files = depset([out]))]

slang_api = rule(
    doc = "The Slang API of those of `crates` that have one, as JSON. A declaration without a doc fails it.",
    implementation = _slang_api,
    attrs = {
        "crates": attr.label_list(allow_files = True, doc = "Each crate's `:kernels`.", mandatory = True),
        "_tool": attr.label(cfg = "exec", default = "//bazel/docs:slang_api", executable = True),
        "_vulkan_sdk": attr.label(default = "@vulkan_sdk//:slang"),
    },
)
