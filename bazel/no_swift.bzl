"""A repository without Swift toolchains, in place of the one rules_swift makes."""

no_swift = repository_rule(
    implementation = lambda ctx: ctx.file("BUILD.bazel"),
)
