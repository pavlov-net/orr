"""mold's release for the host."""

_BUILD = """exports_files(["{0}"])

alias(
    name = "linker",
    actual = "{0}",
    visibility = ["//visibility:public"],
)
"""

def _impl(rctx):
    # Bazel's names for the hosts are "linux", "mac os x" and "windows" with a version.
    os = rctx.os.name[:3]
    release, archive, program, linker = {
        # The name GCC looks for before that of any linker its options choose.
        "lin": (rctx.attr.linux, "x86_64-linux.tar.gz", "bin/mold", "real-ld"),
        # From its name mold knows which system to link for.
        "mac": (rctx.attr.macos, "arm64-macos.tar.gz", "bin/mold", "ld64.mold"),
        "win": (rctx.attr.windows, "x86_64-windows.zip", "bin/mold-link.exe", "mold-link.exe"),
    }[os]
    [(tag, sha256)] = release.items()
    name = "mold-{}-{}".format(tag.removeprefix("v"), archive)
    rctx.download_and_extract(
        "https://github.com/rui314/mold/releases/download/{}/{}".format(tag, name),
        output = "release",
        sha256 = sha256,
        # The Windows archive has no directory of its own.
        strip_prefix = "" if os == "win" else name.removesuffix(".tar.gz"),
    )
    rctx.rename("release/" + program, linker)
    rctx.delete("release")
    rctx.file("BUILD.bazel", _BUILD.format(linker))
    return rctx.repo_metadata(reproducible = True)

mold = repository_rule(
    doc = """Downloads the mold release for the host, as `:linker`.

    Each platform has the release's tag, with its archive's sha256.""",
    implementation = _impl,
    attrs = {
        "linux": attr.string_dict(mandatory = True),
        "macos": attr.string_dict(mandatory = True),
        "windows": attr.string_dict(mandatory = True),
    },
)
