"""Make variables from strings."""

def _impl(ctx):
    return [platform_common.TemplateVariableInfo(ctx.attr.variables)]

make_variables = rule(
    doc = "Make variables for a target that lists this one in its `toolchains`.",
    implementation = _impl,
    attrs = {"variables": attr.string_dict(mandatory = True)},
)
