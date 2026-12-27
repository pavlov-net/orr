"""Mesa's software Vulkan driver with the loader and Khronos' validation layer."""

_BUILD = """exports_files(["vulkan"], visibility = ["//visibility:public"])
"""

_DRIVER = """{"file_format_version": "1.0.1", "ICD": {"api_version": "1.4", "library_path": "./libvulkan_lvp.so"}}
"""

# The libraries the driver, the loader and the layer load, by the names they load them by.
_LIBRARIES = [
    "libLLVM.so.*",
    "libSPIRV-Tools.so",
    "libVkLayer_khronos_validation.so",
    "libX11-xcb.so.1",
    "libXau.so.6",
    "libXdmcp.so.6",
    "libdrm.so.2",
    "libexpat.so.1",
    "libffi.so.8",
    "libgcc_s.so.1",
    "libiconv.so.2",
    "libicudata.so.??",
    "libicuuc.so.??",
    "libstdc++.so.6",
    "libvulkan.so.1",
    "libvulkan_lvp.so",
    "libwayland-client.so.0",
    "libxcb.so.1",
    "libxcb-dri3.so.0",
    "libxcb-present.so.0",
    "libxcb-randr.so.0",
    "libxcb-shm.so.0",
    "libxcb-sync.so.1",
    "libxcb-xfixes.so.0",
    "libxml2.so.16",
    "libxshmfence.so.1",
    "libz.so.1",
    "libzstd.so.1",
]

def _impl(rctx):
    for name, sha256 in rctx.attr.packages.items():
        rctx.download_and_extract(
            "https://conda.anaconda.org/conda-forge/linux-64/%s.conda" % name,
            output = "download",
            sha256 = sha256,
            type = "zip",
        )
        rctx.extract("download/pkg-%s.tar.zst" % name, output = "package")

    # Most are links to a file with a longer version.
    copy = "mkdir vulkan && cd package/lib && cp -L %s ../../vulkan" % " ".join(_LIBRARIES)
    result = rctx.execute(["sh", "-c", copy])
    if result.return_code:
        fail(result.stderr)
    rctx.symlink("package/share/vulkan/explicit_layer.d/VkLayer_khronos_validation.json", "layer")
    layer = rctx.read("layer").replace('"libVkLayer_', '"./libVkLayer_')
    rctx.delete("layer")
    rctx.file("vulkan/layer.json", layer)
    rctx.file("vulkan/driver.json", _DRIVER)
    rctx.delete("package")
    rctx.delete("download")
    rctx.file("BUILD.bazel", _BUILD)
    return rctx.repo_metadata(reproducible = True)

lavapipe = repository_rule(
    doc = """Downloads conda-forge's builds for x86-64 Linux as the directory `:vulkan`.

    `packages` has each package's file name with its sha256.""",
    implementation = _impl,
    attrs = {"packages": attr.string_dict(mandatory = True)},
)
