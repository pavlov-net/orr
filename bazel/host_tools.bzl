"""What the machine has that the build and tests use, as Make variables."""

_BUILD = """load("@orr//bazel:make_variables.bzl", "make_variables")

make_variables(
    name = "vars",
    variables = {variables},
    visibility = ["//visibility:public"],
)

exports_files(["gpu.txt", "metal.txt"])
"""

def _libclang(rctx):
    """The directory libclang is in: `LIBCLANG_PATH`, else where each platform's installer puts it."""
    given = rctx.getenv("LIBCLANG_PATH")
    if given:
        return given
    os = rctx.os.name
    if os.startswith("windows"):
        # Visual Studio's own Clang first: an older one can't read its C++ headers.
        vswhere = "%s/Microsoft Visual Studio/Installer/vswhere.exe" % rctx.getenv(
            "ProgramFiles(x86)",
            "C:/Program Files (x86)",
        )
        dirs = []
        if rctx.path(vswhere).exists:
            find = [vswhere, "-products", "*", "-latest", "-property", "installationPath"]
            dirs.append(rctx.execute(find).stdout.strip().replace("\\", "/") + "/VC/Tools/Llvm/x64/bin")
        dirs.append(rctx.getenv("ProgramFiles", "C:/Program Files") + "/LLVM/bin")
        names = ["libclang.dll"]
    elif os.startswith("mac"):
        xcode = rctx.execute(["xcode-select", "--print-path"])
        dirs = [
            xcode.stdout.strip() + "/Toolchains/XcodeDefault.xctoolchain/usr/lib",
            "/Library/Developer/CommandLineTools/usr/lib",
        ]
        names = ["libclang.dylib"]
    else:
        config = rctx.which("llvm-config")
        dirs = [rctx.execute([config, "--libdir"]).stdout.strip()] if config else []
        dirs += ["/usr/lib/llvm-%d/lib" % version for version in range(30, 14, -1)]
        names = ["libclang.so", "libclang.so.1"]
    for dir in dirs:
        for name in names:
            if rctx.path(dir + "/" + name).exists:
                return dir
    return ""

def _cache(rctx):
    """The user's cache directory for orr, as `test_util::dirs::store` finds it."""
    given = rctx.getenv("ORR_CACHE")
    if given:
        return given.replace("\\", "/")
    os = rctx.os.name
    home = rctx.getenv("HOME", "/tmp")
    if os.startswith("windows"):
        dir = rctx.getenv("LOCALAPPDATA", "C:/Windows/Temp")
    elif os.startswith("mac"):
        dir = home + "/Library/Caches"
    else:
        dir = rctx.getenv("XDG_CACHE_HOME") or home + "/.cache"
    return dir.replace("\\", "/") + "/orr"

def _from_home(rctx, dir):
    """`dir` from the user's home directory, `~`, so that it is the same for every user."""
    home = rctx.getenv("USERPROFILE" if rctx.os.name.startswith("windows") else "HOME", "")
    home = home.replace("\\", "/") + "/"
    return "~/" + dir[len(home):] if home != "/" and dir.startswith(home) else dir

def _output(rctx, command):
    """What a command prints, and nothing if it fails. Its file is watched, for a new version."""
    path = rctx.which(command[0])
    if not path:
        return ""
    rctx.watch(path)
    result = rctx.execute([path] + command[1:])
    return result.stdout if result.return_code == 0 else ""

def _gpu(rctx):
    """The GPU and its driver, which on a Mac comes with the system."""
    if rctx.os.name.startswith("mac"):
        return _output(rctx, ["sysctl", "-n", "hw.model", "kern.osversion"])
    return _output(rctx, ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])

def _metal(rctx):
    """The version of the Metal compiler, which is a part of Xcode."""
    if not rctx.os.name.startswith("mac"):
        return ""
    xcode = rctx.path(_output(rctx, ["xcode-select", "--print-path"]).strip() + "/../version.plist")
    if xcode.exists:
        rctx.watch(xcode)
    version = _output(rctx, ["xcrun", "metal", "--version"])

    # Xcode mounts the compiler in a directory with a random name, so machines with the same
    # version would share nothing built with it.
    return "\n".join([line for line in version.splitlines() if not line.startswith("InstalledDir:")])

def _impl(rctx):
    libclang = _libclang(rctx)
    cache = _cache(rctx)
    variables = {
        # The Clang bindgen asks for its headers, which have to match libclang. On Windows alone
        # they are in one directory, and elsewhere it finds the right one.
        "CLANG_PATH": libclang + "/clang.exe" if rctx.os.name.startswith("windows") else "",
        "LIBCLANG_PATH": libclang,
        "ORR_CACHE": cache,
        "ORR_CACHE_FROM_HOME": _from_home(rctx, cache),
    }
    rctx.file("gpu.txt", _gpu(rctx))
    rctx.file("metal.txt", _metal(rctx))
    rctx.file("BUILD.bazel", _BUILD.format(variables = json.encode(variables)))

host_tools = repository_rule(
    doc = """Finds libclang and the user's cache directory. An empty name means the build that needs
libclang says so. `gpu.txt` and `metal.txt` say what GPU, driver and Metal compiler
the machine has, for what depends on them to run again when they change.""",
    implementation = _impl,
    environ = [
        "HOME",
        "LIBCLANG_PATH",
        "LOCALAPPDATA",
        "ORR_CACHE",
        "PATH",
        "ProgramFiles",
        "ProgramFiles(x86)",
        "USERPROFILE",
        "XDG_CACHE_HOME",
    ],
    local = True,
)
