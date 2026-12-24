# Bazel's flags name library directories that have spaces in them, without quotes. MSBuild finds
# those directories itself.
set(ENV{LDFLAGS} "")
