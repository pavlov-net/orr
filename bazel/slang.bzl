"""Slang's release for the host, cut down to what orr's builds load."""

_BUILD = """package(default_visibility = ["//visibility:public"])

# The directory `SLANG_DIR` names, and the libraries in it.
exports_files(["sdk"])

filegroup(
    name = "libraries",
    srcs = glob(
        ["sdk/bin/*slang*.dll", "sdk/lib/libslang*"],
        allow_empty = True,
    ),
)
"""

def _impl(rctx):
    # Bazel's names for the hosts are "linux", "mac os x" and "windows" with a version.
    os = rctx.os.name[:3]
    [platform] = [platform for platform in rctx.attr.sha256 if platform.startswith(os)]
    rctx.download_and_extract(
        "https://github.com/shader-slang/slang/releases/download/v{0}/slang-{0}-{1}.tar.gz".format(rctx.attr.version, platform),
        output = "sdk",
        sha256 = rctx.attr.sha256[platform],
    )

    # The builds never load Slang's LLVM backend, most of the release.
    for path in rctx.path("sdk").readdir():
        if path.basename not in ["bin", "lib"]:
            rctx.delete(path)
            continue
        for file in path.readdir():
            if "slang-llvm" in file.basename:
                rctx.delete(file)
    rctx.file("BUILD.bazel", _BUILD)
    return rctx.repo_metadata(reproducible = True)

slang = repository_rule(
    doc = "Downloads the Slang release for the host, whichever platform a build is for.",
    implementation = _impl,
    attrs = {
        "sha256": attr.string_dict(
            doc = "Of the release's archive for each platform.",
            mandatory = True,
        ),
        "version": attr.string(mandatory = True),
    },
)
