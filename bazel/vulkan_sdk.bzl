"""The Vulkan SDK, cut down to what orr's builds read."""

_BUILD = """package(default_visibility = ["//visibility:public"])

# The directory `VULKAN_SDK` names, and the files in it.
exports_files(["sdk"])

filegroup(
    name = "files",
    srcs = glob(["sdk/**"]),
)

# What compiling a kernel reads.
filegroup(
    name = "slang",
    srcs = glob(
        ["sdk/%s/*slang*", "sdk/lib/*slang*"],
        allow_empty = True,
    ),
)
"""

def _wanted(name):
    """Slang's libraries, tools and headers, and the Vulkan headers. The builds never load Slang's
    LLVM backend."""
    if name in ["vulkan", "vk_video"]:
        return True
    return "slang" in name and "slang-llvm" not in name and not name.startswith(("glslang.", "libglslang."))

def _install(rctx, installer):
    """Runs LunarG's installer, which `copy_only` keeps to its own directory."""
    result = rctx.execute(
        [
            installer,
            "--root",
            str(rctx.path("full")),
            "--accept-licenses",
            "--default-answer",
            "--confirm-command",
            "install",
            "copy_only=1",
        ],
        timeout = 1800,
    )
    if result.return_code != 0:
        fail("the Vulkan SDK's installer failed:\n%s%s" % (result.stdout, result.stderr))

def _impl(rctx):
    version = rctx.attr.version
    url = "https://sdk.lunarg.com/sdk/download/%s/" % version
    os = rctx.os.name
    if os.startswith("windows"):
        rctx.download(
            url + "windows/vulkansdk-windows-X64-%s.exe" % version,
            output = "download/installer.exe",
            sha256 = rctx.attr.sha256["windows"],
        )
        _install(rctx, "download/installer.exe")
        root = "full"
    elif os.startswith("mac"):
        rctx.download_and_extract(
            url + "mac/vulkansdk-macos-%s.zip" % version,
            output = "download",
            sha256 = rctx.attr.sha256["mac"],
        )
        name = "vulkansdk-macOS-" + version
        _install(rctx, "download/{0}.app/Contents/MacOS/{0}".format(name))
        root = "full/macOS"
    else:
        rctx.download_and_extract(
            url + "linux/vulkansdk-linux-x86_64-%s.tar.xz" % version,
            output = "full",
            sha256 = rctx.attr.sha256["linux"],
        )
        root = "full/%s/x86_64" % version

    # As the directory is written: a disk that ignores case would list each file for `bin` and `Bin`.
    bin = "Bin" if os.startswith("windows") else "bin"
    for dir in rctx.path(root).readdir():
        if not dir.is_dir:
            continue
        for path in dir.readdir():
            if _wanted(path.basename):
                rctx.rename(path, "sdk/%s/%s" % (dir.basename, path.basename))
    rctx.delete("download")
    rctx.delete("full")
    rctx.file("BUILD.bazel", _BUILD % bin)
    return rctx.repo_metadata(reproducible = True)

vulkan_sdk = repository_rule(
    doc = "Downloads the Vulkan SDK for the host and keeps its Slang and headers.",
    implementation = _impl,
    attrs = {
        "sha256": attr.string_dict(
            doc = "Of the download for `linux`, `mac` and `windows`.",
            mandatory = True,
        ),
        "version": attr.string(mandatory = True),
    },
)
