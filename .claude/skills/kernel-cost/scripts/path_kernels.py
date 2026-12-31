"""Compiles the checkout's path kernels, for the scripts beside this one."""
import atexit
import os
import pathlib
import subprocess
import sys
import tempfile


def compiled(kernels, debug):
    """The SPIR-V files of `path/NAME.slang` for each name in `kernels`, in that order, with the
    debug info `debug` (`off` or `lines`), as this checkout's sources make them now. The files last
    until the script ends."""
    # The scripts live in <checkout>/.claude/skills/<skill>/scripts, so this is the checkout the
    # skill came from, worktrees included.
    checkout = pathlib.Path(__file__).resolve().parents[4]
    scratch = tempfile.TemporaryDirectory()
    atexit.register(scratch.cleanup)
    # What ships has no asserts.
    environment = {"ORR_SHADER_ASSERTS": "0", **os.environ, "ORR_SHADER_DEBUG_INFO": debug}
    command = ["cargo", "run", "--locked", "--quiet", "-p", "xtask", "--", "spirv", "orr_lighting",
               scratch.name, *("path/%s" % kernel for kernel in kernels)]
    result = subprocess.run(command, cwd=checkout, env=environment)
    if result.returncode != 0:
        sys.exit(result.returncode)
    return [os.path.join(scratch.name, "path.%s.spv" % kernel) for kernel in kernels]
