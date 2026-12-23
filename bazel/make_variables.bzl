"""Make variables from strings and from where files are."""

def _impl(ctx):
    return [platform_common.TemplateVariableInfo(ctx.attr.variables)]

make_variables = rule(
    doc = "Make variables for a target that lists this one in its `toolchains`.",
    implementation = _impl,
    attrs = {"variables": attr.string_dict(mandatory = True)},
)

def _directory_impl(ctx):
    path = ctx.file.file.path
    if not path.endswith("/" + ctx.attr.path):
        fail("%s isn't %s in a directory" % (path, ctx.attr.path))
    return [platform_common.TemplateVariableInfo({
        ctx.attr.variable: path.removesuffix("/" + ctx.attr.path),
    })]

directory_variable = rule(
    doc = "A Make variable with the path of the directory that has `file` at `path`.",
    implementation = _directory_impl,
    attrs = {
        "file": attr.label(allow_single_file = True, mandatory = True),
        "path": attr.string(mandatory = True),
        "variable": attr.string(mandatory = True),
    },
)
