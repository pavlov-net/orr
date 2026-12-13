"""Costly arithmetic in SPIR-V modules as the shader build emits them, by source line.

    python -I spv_ops.py [--top N] MODULE.spv [...]
    python -I spv_ops.py [--top N] --kernel NAME [...]   path/NAME.spv from the newest build
                                                         with line tables

Needs a build with line tables (dev, the profiling profile, or ORR_SHADER_DEBUG_INFO=lines).
Prints the total of each kind of costly instruction per module, then for each group of kinds
the N source lines (default 20) with the most. A count is instructions over every inlined copy
of the line, times vector lanes: code the driver compiles, not work the GPU runs.

Each divide and remainder is classed by its divisor:
  const    a constant. Slang turns a float divide by a constant into a multiply, nearly all
           that remain divide a constant by a constant, which drivers fold, and drivers turn
           an integer divide by a constant into a multiply and shifts. Only frem and fmod by
           a constant are listed.
  uniform  computed only from constants, specialization constants and frame data (root
           fields, and data read at addresses computed the same way), or one of several such
           values picked by a branch or a select or stored in a local. Reciprocals stored by
           the host beside the data (or shifts, for powers of two), picked the same way, can
           replace it. Check that the host writes that data, not an earlier pass or the
           kernel itself.
  varying  anything else.
pow is split by its exponent: pow.const (often a few multiplies) and pow.varying. normalize and
refract count once per call (one square root), other functions once per lane.
"""
import collections
import json
import os
import pathlib
import struct
import subprocess
import sys

OP_STRING, OP_LINE, OP_NO_LINE, OP_FUNCTION, OP_FUNCTION_END = 7, 8, 317, 54, 56
OP_EXT_INST_IMPORT, OP_EXT_INST = 11, 12
OP_TYPE_INT, OP_TYPE_FLOAT, OP_TYPE_VECTOR = 21, 22, 23
OP_VARIABLE, OP_UNTYPED_VARIABLE, OP_LOAD, OP_STORE, OP_PHI, OP_SELECT = 59, 4418, 61, 62, 245, 169
OP_IMUL, OP_FMUL = 132, 133
OP_VECTOR_SHUFFLE, OP_COMPOSITE_EXTRACT, OP_COMPOSITE_INSERT = 79, 81, 82
CONSTANTS = {41, 42, 43, 44, 46}  # OpConstant*
SPEC_CONSTANTS = {48, 49, 50, 51, 52}  # OpSpecConstant*: known when the pipeline is made
# UniformConstant, Uniform, PushConstant, StorageBuffer, ShaderRecordBufferKHR: a variable in
# one of these holds frame data, so a load at an address computed from frame data is frame data.
FRAME_STORAGE = {0, 2, 9, 12, 5343}
LOCAL_STORAGE = {6, 7}  # Private, Function
# Ops that take no pointer, with literals that could pass for one: lines, variables, merges and
# branches.
NO_POINTERS = {8, 317, 59, 4418, 246, 247, 249, 250, 251}
# Access chains (typed, then untyped, whose first operand is a type), by their base's operand.
CHAINS = {65: 0, 66: 0, 67: 0, 70: 0, 4419: 1, 4420: 1, 4423: 1, 4424: 1}
# Ops whose result is computed only from their id operands: access chains, composites, copies,
# conversions, arithmetic, comparisons, selects and bit operations.
PURE = set(CHAINS) | {77, 78, 79, 80, 81, 82, 83, 400} | set(range(109, 205))
DIVIDES = {136: "fdiv", 140: "frem", 141: "fmod",
           134: "udiv", 135: "sdiv", 137: "umod", 138: "srem", 139: "smod"}
FLOAT_DIVIDES = {"fdiv", "frem", "fmod"}
INTEGER_DIVIDES = set(DIVIDES.values()) - FLOAT_DIVIDES
ONE_PER_CALL = {"normalize", "refract"}
GLSL = {13: "sin", 14: "cos", 15: "tan", 16: "asin", 17: "acos", 18: "atan", 19: "sinh",
        20: "cosh", 21: "tanh", 22: "asinh", 23: "acosh", 24: "atanh", 25: "atan2", 26: "pow",
        27: "exp", 28: "log", 29: "exp2", 30: "log2", 31: "sqrt", 32: "rsqrt",
        66: "length", 67: "distance", 69: "normalize", 72: "refract"}

# Groups the report lists lines for, by the kind's name without its width and class.
GROUPS = [
    ("divides by a frame-uniform value, and remainders by a constant",
     lambda name, cls: cls == "uniform" or cls == "const" and name in {"frem", "fmod"}),
    ("integer divides by a varying value",
     lambda name, cls: name in INTEGER_DIVIDES and cls == "varying"),
    ("float divides by a varying value",
     lambda name, cls: name in FLOAT_DIVIDES and cls == "varying"),
    ("pow", lambda name, cls: name == "pow"),
    ("inverse trig, tan and hyperbolic", lambda name, cls: name in {
        "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh"}),
    ("exp, log, sin, cos", lambda name, cls: name in {"exp", "log", "exp2", "log2", "sin", "cos"}),
    ("square roots", lambda name, cls: name in {
        "sqrt", "rsqrt", "length", "distance", "normalize", "refract"}),
]


def instructions(path):
    data = open(path, "rb").read()
    words = struct.unpack("<%dI" % (len(data) // 4), data)
    i = 5
    while i < len(words):
        count = words[i] >> 16
        if count == 0:
            break
        yield words[i] & 0xFFFF, words[i + 1 : i + count]
        i += count


def text(operands):
    return struct.pack("<%dI" % len(operands), *operands).split(b"\0")[0].decode("utf8", "replace")


def name(file):
    file = file.replace("\\", "/")
    # The last root wins: openpbr-bsdf-src keeps its headers under `vendor/` in the registry.
    for root in ("/crates/", "/.tools/", "/vendor/"):
        file = file.split(root)[-1]
    return file


def classify(insts):
    """The ids of constants and of frame data (constants included)."""
    constants, frame, defs = set(), set(), {}
    # Locals (Function and Private variables) and the pointers into them, by their variable.
    locals_, root = {}, {}
    for op, operands in insts:
        if op in CONSTANTS:
            constants.add(operands[1])
        elif op in SPEC_CONSTANTS:
            frame.add(operands[1])
        elif op == OP_VARIABLE or op == OP_UNTYPED_VARIABLE:
            if operands[2] in FRAME_STORAGE:
                frame.add(operands[1])
            elif operands[2] in LOCAL_STORAGE:
                # The values a local can hold: its initializer and what is stored into it.
                initializer = operands[3:4] if op == OP_VARIABLE else operands[4:5]
                locals_[operands[1]] = list(initializer)
                root[operands[1]] = operands[1]
        if op in PURE or op in (OP_LOAD, OP_PHI, OP_EXT_INST):
            defs[operands[1]] = (op, operands[2:])
        if op in CHAINS and operands[2 + CHAINS[op]] in root:
            root[operands[1]] = root[operands[2 + CHAINS[op]]]

    # A local holds frame data when every value stored into it is frame data. One whose pointer
    # reaches anything but a load, a store's pointer or a chain's base may be written there, so
    # it is varying.
    inside = False
    for op, operands in insts:
        if op == OP_FUNCTION:
            inside = True
        elif op == OP_FUNCTION_END:
            inside = False
        if not inside or op in NO_POINTERS:
            continue
        if op == OP_STORE:
            if root.get(operands[0]) in locals_:
                locals_[root[operands[0]]].append(operands[1])
            uses = operands[1:2]  # the value; the rest are memory operands
        elif op == OP_LOAD:
            continue
        elif op == OP_EXT_INST:
            uses = operands[4:]
        elif op == OP_COMPOSITE_EXTRACT:
            uses = operands[2:3]
        elif op in (OP_COMPOSITE_INSERT, OP_VECTOR_SHUFFLE):
            uses = operands[2:4]
        elif op in CHAINS:
            uses = operands[2:2 + CHAINS[op]] + operands[3 + CHAINS[op]:]
        else:
            uses = operands
        for x in uses:
            if x in root:
                locals_.pop(root[x], None)

    def inputs(op, ids):
        if op == OP_LOAD:
            return ids[:1]  # the pointer; the rest are memory operands
        if op == OP_PHI:
            return ids[0::2]  # values, not their blocks
        if op == OP_SELECT:
            return ids[1:]  # values, not the condition, as for a phi
        if op == OP_EXT_INST:
            return ids[2:]  # after the set and the instruction number
        if op in CHAINS:
            return ids[CHAINS[op]:]
        # The PURE ops with literal operands: extract and insert indices, shuffle lanes.
        if op == OP_COMPOSITE_EXTRACT:
            return ids[:1]
        if op in (OP_COMPOSITE_INSERT, OP_VECTOR_SHUFFLE):
            return ids[:2]
        return ids

    # Grow both sets to a fixed point. A phi joins only once every value it merges is in, so a
    # loop's counter stays varying.
    frame |= constants
    changed = True
    while changed:
        changed = False
        for variable, values in locals_.items():
            if variable not in frame and all(x in frame for x in values):
                frame.add(variable)
                # A local only ever given one constant reads as that constant: the pointer
                # joins the constants, and so do chains into it and loads from them.
                if len(set(values)) == 1 and values[0] in constants:
                    constants.add(variable)
                changed = True
        for result, (op, ids) in defs.items():
            if result in frame:
                continue
            args = inputs(op, ids)
            # An id no PURE op, load or phi defines (a ray query's result, an image read, a
            # parameter) is varying.
            if not args or not all(x in frame for x in args):
                continue
            frame.add(result)
            if op not in (OP_PHI, OP_SELECT) and all(x in constants for x in args):
                constants.add(result)
            changed = True
    return constants, frame


def analyze(path):
    """Counts per (file, line, kind) in one module."""
    insts = list(instructions(path))
    strings, types, glsl = {}, {}, None
    for op, operands in insts:
        if op == OP_STRING:
            strings[operands[0]] = text(operands[1:])
        elif op == OP_EXT_INST_IMPORT and text(operands[1:]).startswith("GLSL.std.450"):
            glsl = operands[0]
        elif op in (OP_TYPE_INT, OP_TYPE_FLOAT):
            types[operands[0]] = (operands[1], 1)
        elif op == OP_TYPE_VECTOR:
            types[operands[0]] = (types.get(operands[1], (32,))[0], operands[2])
    if glsl is None:
        print("%s imports no GLSL.std.450: its math functions are not counted" % path,
              file=sys.stderr)
    constants, frame = classify(insts)

    if not any(op == OP_LINE for op, _ in insts):
        sys.exit("%s has no line info: build in dev, with the profiling profile or with "
                 "ORR_SHADER_DEBUG_INFO=lines" % path)
    counts = collections.Counter()
    current, inside = None, False
    for op, operands in insts:
        if op == OP_FUNCTION:
            current, inside = None, True
        elif op == OP_FUNCTION_END:
            inside = False
        elif op == OP_LINE:
            current = (strings.get(operands[0], "?"), operands[1])
        elif op == OP_NO_LINE:
            # Not at OpLabel, which SPIR-V ends a line at: Slang emits a line only when it
            # changes, so a block that goes on with the same line has none of its own.
            current = None
        elif inside:
            kind = None
            if op in DIVIDES:
                divisor = operands[3]
                cls = ("const" if divisor in constants
                       else "uniform" if divisor in frame else "varying")
                kind = (DIVIDES[op], cls)
            elif op == OP_EXT_INST and operands[2] == glsl and operands[3] in GLSL:
                kind = (GLSL[operands[3]], "")
                if kind[0] == "pow":
                    kind = ("pow", "const" if operands[5] in constants else "varying")
            elif op in (OP_IMUL, OP_FMUL) and types.get(operands[0], (0,))[0] == 64:
                kind = ("imul" if op == OP_IMUL else "fmul", "")
            if kind:
                bits, lanes = types.get(operands[0], (32, 1))
                if kind[0] in ONE_PER_CALL:
                    lanes = 1
                file, line = current if current else ("?", 0)
                counts[(name(file), line, kind[0], bits, kind[1])] += lanes
    return counts


def label(kind, bits, cls):
    return kind + ("64" if bits == 64 else "") + ("." + cls if cls else "")


def report(paths, top):
    modules = [os.path.basename(path)[:-4] if path.endswith(".spv") else path for path in paths]
    if len(set(modules)) < len(modules):
        modules = list(paths)  # the same kernel from two builds
    by_module = [analyze(path) for path in paths]
    rows = collections.defaultdict(lambda: [0] * len(paths))
    for m, counts in enumerate(by_module):
        for key, count in counts.items():
            rows[key][m] += count

    totals = collections.defaultdict(lambda: [0] * len(paths))
    for (file, line, kind, bits, cls), per in rows.items():
        for m, count in enumerate(per):
            totals[label(kind, bits, cls)][m] += count
    width = max(8, *(len(m) for m in modules))
    print("totals" + "".join(" %*s" % (width, m) for m in modules))
    for kind in sorted(totals):
        print("  %-18s" % kind + "".join(" %*d" % (width, n) for n in totals[kind]))

    for title, member in GROUPS + [("64-bit", None)]:
        keys = [key for key in rows
                if (key[3] == 64 if member is None else key[3] != 64 and member(key[2], key[4]))]
        if not keys:
            continue
        keys.sort(key=lambda key: -sum(rows[key]))
        print("%s:" % title)
        for file, line, kind, bits, cls in keys[:top]:
            per = rows[(file, line, kind, bits, cls)]
            split = ""
            if len(paths) > 1:
                split = "  [%s]" % ", ".join("%s %d" % (m, n) for m, n in zip(modules, per) if n)
            print("  %6d  %-16s %s:%d%s" % (sum(per), label(kind, bits, cls), file, line, split))


def newest_kernels(kernels):
    # The script lives in <checkout>/.claude/skills/<skill>/scripts, so this finds the build of
    # the checkout the skill came from, worktrees included.
    checkout = pathlib.Path(__file__).resolve().parents[4]
    metadata = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--no-deps"],
        cwd=checkout, capture_output=True, text=True, check=True)
    build = pathlib.Path(json.loads(metadata.stdout)["build_directory"])
    # All from one build, the newest whose modules have line tables.
    builds = [[directory / ("%s.spv" % kernel) for kernel in kernels]
              for directory in build.glob("*/build/orr_lighting/*/out/path")]
    builds = [modules for modules in builds if all(module.exists() for module in modules)]
    builds.sort(key=lambda modules: -modules[0].stat().st_mtime)
    for modules in builds:
        if any(op == OP_LINE for op, _ in instructions(modules[0])):
            print(modules[0].parent)
            return [str(module) for module in modules]
    sys.exit("no build of path/{%s}.spv with line tables under %s: build the lighting crate in "
             "dev or with the profiling profile" % (",".join(kernels), build))


if __name__ == "__main__":
    args = sys.argv[1:]
    top = 20
    if "--top" in args:
        at = args.index("--top")
        if at + 1 == len(args) or not args[at + 1].isdigit():
            sys.exit(__doc__)
        top = int(args[at + 1])
        del args[at : at + 2]
    if args[:1] == ["--kernel"]:
        args = args[1:]
        if not args or any(arg.startswith("--") for arg in args):
            sys.exit(__doc__)
        args = newest_kernels(args)
    if not args or any(arg.startswith("--") for arg in args):
        sys.exit(__doc__)
    report(args, top)
