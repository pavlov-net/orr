"""GPU tests on a machine without a GPU."""

load("//bazel:orr.bzl", "rerun_test")

_VULKAN = "$(rootpath @lavapipe//:vulkan)"
_LAYER = "tests/memory_layer"

def software_gpu_test(name, test, args, env = {}, **kwargs):
    """Runs tests of a GPU test program on Mesa's software driver, with Vulkan's validation and the
    layer that makes memory run out.

    Args:
      name: The target.
      test: The program.
      args: The tests' names, by any part of them, and options of libtest.
      env: Variables beside the driver's.
      **kwargs: Passed to `rerun_test`.
    """
    rerun_test(
        name = name,
        args = args,
        data = [
            "//tests/memory_layer",
            "@lavapipe//:vulkan",
        ],
        env = {
            # LLVM's code for AVX-512 is wrong in large kernels.
            "GALLIUM_OVERRIDE_CPU_CAPS": "avx",
            # Rays that hit apart would share the texture level of the coarsest of four, and slanted
            # footprints read coarser levels than on a GPU.
            "GALLIVM_PERF": "no_quad_lod,no_lod_ellipse",
            "LD_LIBRARY_PATH": _VULKAN,
            # Four threads at a time: a path pipeline takes half the memory it does with eight.
            "LP_NATIVE_VECTOR_WIDTH": "128",
            # It would hold only machine code, which takes little of a pipeline's time to make.
            "MESA_SHADER_CACHE_DISABLE": "true",
            "ORR_SHADER_ASSERTS": "0",
            "ORR_SHADER_DEBUG_INFO": "off",
            "VK_DRIVER_FILES": _VULKAN + "/driver.json",
            "MEMORY_LAYER": _LAYER + "/libmemory_layer.so",
            # Validation counts a submit that fails below it as running, so shortages come first.
            "VK_INSTANCE_LAYERS": "VK_LAYER_ORR_memory:VK_LAYER_KHRONOS_validation",
            # The driver runs the ballots orr guards loads with in ray generation, though it
            # does not say so.
            "VK_KHRONOS_VALIDATION_MESSAGE_ID_FILTER": "VUID-RuntimeSpirv-None-06343",
            "VK_KHRONOS_VALIDATION_VALIDATE_SYNC": "1",
            "VK_LAYER_PATH": _VULKAN + ":" + _LAYER,
            # The driver keeps memory in a file there, and the usual one holds a tenth of the
            # machine's.
            "XDG_RUNTIME_DIR": "/dev/shm",
        } | env,
        target_compatible_with = ["@platforms//os:linux", "@platforms//cpu:x86_64"],
        # It keeps the kernel code it makes in the user's cache, as the GPU tests do.
        exec_properties = {
            # The driver runs shaders on threads of its own.
            "test.cpu:2": "",
            "test.no-sandbox": "",
        },
        test = test,
        **kwargs,
    )
