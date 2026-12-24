"""The render playlists of an orr_assets release, with the files a run reads."""

_RELEASES = "https://github.com/pavlov-net/orr_assets/releases/download"

_BUILD = """package(default_visibility = ["//visibility:public"])

# The directory with `quick.toml` and `complete.toml`, whose paths are relative to it.
exports_files(["playlists"])

filegroup(
    name = "files",
    srcs = glob(["playlists/**"]),
)
"""

def _quoted(text):
    """The strings between quotes in a line of TOML."""
    return text.split("\"")[1::2]

def _listed(text):
    """A playlist's stages, and the sha256 of every file by its path."""
    stages = {}
    files = {}
    hashes = False
    for line in text.splitlines():
        if line.startswith("["):
            hashes = line == "[sha256]"
        elif hashes and "=" in line:
            path, sha256 = _quoted(line)
            if path.startswith("/") or ".." in path.split("/") or ":" in path:
                fail("the playlist names %s, outside its directory" % path)
            files[path] = sha256
        elif line.startswith("stage = "):
            stages[_quoted(line)[0]] = True
    return stages, files

def _impl(rctx):
    if rctx.attr.quick.keys() != rctx.attr.complete.keys():
        fail("quick and complete are from different releases")
    [tag] = rctx.attr.quick
    release = "%s/%s/" % (_RELEASES, tag)
    wanted = {}
    for name, sha256 in [("quick", rctx.attr.quick[tag]), ("complete", rctx.attr.complete[tag])]:
        path = "playlists/%s.toml" % name
        rctx.download(release + name + ".toml", output = path, sha256 = sha256)
        stages, files = _listed(rctx.read(path))
        every = name == "quick" or rctx.attr.every_file

        # `//tests/render:cpu_test` reads the header of each of complete's stages.
        wanted.update({path: files[path] for path in (files if every else stages)})

    # An asset is named by its sha256.
    downloads = [
        rctx.download(release + sha256, output = "playlists/" + path, sha256 = sha256, block = False)
        for path, sha256 in wanted.items()
    ]
    for download in downloads:
        download.wait()
    rctx.file("BUILD.bazel", _BUILD)
    return rctx.repo_metadata(reproducible = True)

playlists = repository_rule(
    doc = "Downloads a release's playlists, every file of quick and the stages of complete.",
    implementation = _impl,
    attrs = {
        "complete": attr.string_dict(
            doc = "The sha256 of `complete.toml`, by the release's tag.",
            mandatory = True,
        ),
        "every_file": attr.bool(doc = "Downloads every file of complete too."),
        "quick": attr.string_dict(
            doc = "The sha256 of `quick.toml`, by the release's tag.",
            mandatory = True,
        ),
    },
)
