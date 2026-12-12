//! The pins in the workspace's `Cargo.toml`, `[workspace.metadata.setup]`, and fetching what
//! they name into `.tools/`: the Slang release, repositories at a commit, files by sha256 and the
//! render playlists. Nothing here builds orr, so it runs before Slang is there.

#![allow(missing_docs, reason = "not an API")]

pub mod fetch;
mod git;
pub mod playlist;

use std::collections::BTreeMap;
use std::fmt::Display;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

use serde::Deserialize;

pub type Result<T> = std::result::Result<T, String>;

/// The workspace root, which holds `Cargo.toml` and `.tools/`.
pub fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("tools/setup sits in the workspace")
        .to_owned()
}

/// How long a development store keeps a pipeline or kernel nothing has used. Every run marks the
/// files it reads, so a worktree that runs keeps its own; the rest are kernel versions no worktree
/// builds any more.
pub const STORE_AGE: Duration = Duration::from_secs(7 * 24 * 60 * 60);

/// The most each development store keeps, which bounds its disk use when many kernel versions
/// run within [`STORE_AGE`].
pub const STORE_BYTES: u64 = 16 << 30;

/// The store the test runner, `xtask kernels` and the examples share: the one `var` names if
/// set, else the directory `name` in the target directory of the clone this workspace belongs
/// to, which every worktree of it shares, or of the workspace outside a clone. The stores are shared so: NVIDIA's driver keeps its shader cache per executable file
/// name, and a process can't read the cache of another that is running, so targets that build
/// the same kernels would each compile them, for many minutes; and a worktree whose kernels match
/// another's finds their code and pipelines.
pub fn shared_store(var: &str, name: &str) -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os(var).filter(|dir| !dir.is_empty()) {
        // Each test runs in its package's directory, which a relative path would follow.
        return std::path::absolute(dir).map_err(|e| format!("{var}: {e}"));
    }
    static CLONE_TARGET: OnceLock<PathBuf> = OnceLock::new();
    let target = CLONE_TARGET.get_or_init(|| {
        let root = workspace_root();
        let git = std::process::Command::new("git")
            .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
            .current_dir(&root)
            .stderr(std::process::Stdio::null())
            .output()
            .ok()
            .filter(|output| output.status.success())
            .map(|output| PathBuf::from(String::from_utf8_lossy(&output.stdout).trim()));
        // A tree that isn't a clone has no other worktree to share with.
        git.as_deref()
            .and_then(Path::parent)
            .unwrap_or(&root)
            .join("target")
    });
    Ok(target.join(name))
}

/// Where fetches go, where build scripts look: `ORR_TOOLS`, else the nearest `.tools` in or above
/// the workspace root, else a new one at the root.
pub fn tools_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("ORR_TOOLS").filter(|t| !t.is_empty()) {
        return PathBuf::from(dir);
    }
    let root = workspace_root();
    root.ancestors()
        .map(|d| d.join(".tools"))
        .find(|d| d.is_dir())
        .unwrap_or_else(|| root.join(".tools"))
}

/// `[workspace.metadata.setup]`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pins {
    pub tools: BTreeMap<String, Tool>,
    pub slang: Slang,
    pub git: BTreeMap<String, Git>,
    pub files: BTreeMap<String, File>,
    pub playlists: BTreeMap<String, playlist::Pin>,
}

impl Pins {
    pub fn load() -> Result<Self> {
        let path = workspace_root().join("Cargo.toml");
        let fail = |e: &dyn Display| format!("{}: {e}", path.display());
        let text = std::fs::read_to_string(&path).map_err(|e| fail(&e))?;
        let manifest = toml::Value::Table(toml::from_str(&text).map_err(|e| fail(&e))?);
        let setup = ["workspace", "metadata", "setup"]
            .iter()
            .try_fold(&manifest, |v, key| v.get(key))
            .ok_or_else(|| fail(&"has no [workspace.metadata.setup]"))?;
        setup
            .clone()
            .try_into()
            .map_err(|e| fail(&format_args!("[workspace.metadata.setup]: {e}")))
    }
}

/// A tool a contributor installs, at least `version`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tool {
    pub version: String,
    /// The crate that installs it, when it isn't the tool's name.
    #[serde(rename = "crate")]
    pub krate: Option<String>,
    /// Prints the installed version.
    pub command: String,
}

impl Tool {
    /// The installed version, or why it isn't good enough.
    pub fn check(&self, name: &str) -> Result<String> {
        let install = format!(
            "cargo install --locked {}",
            self.krate.as_deref().unwrap_or(name)
        );
        let mut words = self.command.split_whitespace();
        let program = words.next().ok_or("an empty command")?;
        let out = std::process::Command::new(program)
            .args(words)
            .output()
            .map_err(|_| format!("{name} isn't installed: {install}"))?;
        if !out.status.success() {
            return Err(format!("{name} isn't installed: {install}"));
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let found = text
            .split_whitespace()
            .find_map(version)
            .ok_or_else(|| format!("`{}` printed no version: {text:?}", self.command))?;
        let wanted = version(&self.version)
            .ok_or_else(|| format!("{name}'s pin {:?} isn't a version", self.version))?;
        if found < wanted {
            return Err(format!(
                "{name} {} is older than {}: {install}",
                dotted(&found),
                self.version
            ));
        }
        Ok(dotted(&found))
    }
}

/// The leading `major.minor.patch` of `word`, such as `0.9.152` from `0.9.152-rc.1`.
fn version(word: &str) -> Option<Vec<u64>> {
    let end = word
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(word.len());
    let parts: Option<Vec<u64>> = word[..end]
        .trim_end_matches('.')
        .split('.')
        .map(|p| p.parse().ok())
        .collect();
    parts.filter(|p| p.len() >= 2)
}

fn dotted(version: &[u64]) -> String {
    version
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(".")
}

/// The Slang release the shaders build with, and its archive for each host by sha256.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Slang {
    pub version: String,
    /// By the archive's name after `slang-<version>-`.
    pub sha256: BTreeMap<String, String>,
}

impl Slang {
    /// The archive for this host, as `sha256`'s key names it.
    fn asset() -> Result<&'static str> {
        let glibc_228 = match std::env::var("SLANG_ASSET").as_deref() {
            Err(_) | Ok("default") => false,
            Ok("glibc-2.28") => true,
            Ok(other) => {
                return Err(format!(
                    "unknown SLANG_ASSET {other:?} (default or glibc-2.28)"
                ));
            }
        };
        match (std::env::consts::OS, std::env::consts::ARCH, glibc_228) {
            ("linux", "x86_64", false) => Ok("linux-x86_64.tar.gz"),
            ("linux", "x86_64", true) => Ok("linux-x86_64-glibc-2.28.tar.gz"),
            ("macos", "aarch64", _) => Ok("macos-aarch64.tar.gz"),
            ("windows", "x86_64", _) => Ok("windows-x86_64.zip"),
            (os, arch, _) => Err(format!("Slang has no release for {os} on {arch}")),
        }
    }

    /// Fetches the release into `.tools/slang-<version>` unless the archive it came from is this
    /// one; whether it downloaded.
    pub fn fetch(&self) -> Result<bool> {
        let asset = Self::asset()?;
        let sha256 = self
            .sha256
            .get(asset)
            .ok_or_else(|| format!("no sha256 for Slang's {asset}"))?;
        let dest = tools_dir().join(format!("slang-{}", self.version));
        let marker = dest.join(".asset-sha256");
        if fetch::marked(&marker, sha256) {
            return Ok(false);
        }
        let url = format!(
            "https://github.com/shader-slang/slang/releases/download/v{0}/slang-{0}-{asset}",
            self.version
        );
        let archive = fetch::checked(&url, sha256)?;
        fetch::clear(&dest)?;
        fetch::unpack(asset, &archive, &dest)?;
        fetch::write(&marker, sha256.as_bytes())?;
        Ok(true)
    }
}

/// An option that fetches more than the build needs.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Set {
    /// What compiling orr_dlss against NGX needs.
    Dlss,
    /// LibNTC, for orr_cook's `ntc` feature.
    Ntc,
    /// The data tests check orr's tables and importers against.
    Validation,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Host {
    Windows,
    Linux,
    Macos,
}

impl Host {
    fn current() -> Option<Self> {
        match std::env::consts::OS {
            "windows" => Some(Self::Windows),
            "linux" => Some(Self::Linux),
            "macos" => Some(Self::Macos),
            _ => None,
        }
    }
}

/// A repository at a commit.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Git {
    pub repo: String,
    /// The release the commit is, for Renovate and `dir`.
    pub tag: Option<String>,
    /// The branch the commit is on, for Renovate.
    pub branch: Option<String>,
    pub commit: String,
    /// Its directory under `.tools`, with `{tag}` replaced; else the entry's name.
    pub dir: Option<String>,
    /// The paths the checkout is limited to; all of it when empty.
    #[serde(default)]
    pub paths: Vec<String>,
    /// Submodules checked out with their own submodules, one level down.
    #[serde(default)]
    pub submodules: Vec<String>,
    pub set: Option<Set>,
}

impl Git {
    pub fn dir(&self, name: &str) -> PathBuf {
        let dir = match (&self.dir, &self.tag) {
            (Some(dir), Some(tag)) => dir.replace("{tag}", tag),
            (Some(dir), None) => dir.clone(),
            (None, _) => name.to_owned(),
        };
        tools_dir().join(dir)
    }

    /// Whether it downloaded.
    pub fn fetch(&self, name: &str) -> Result<bool> {
        git::fetch(self, &self.dir(name))
    }
}

/// A file by sha256: what `url` serves, or with `member`, that file of the zip it serves.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct File {
    pub url: String,
    /// Of what `url` serves.
    pub sha256: String,
    pub member: Option<String>,
    /// Under `.tools`.
    pub path: String,
    pub host: Option<Host>,
    pub set: Option<Set>,
}

impl File {
    /// Whether this host takes it.
    pub fn for_host(&self) -> bool {
        self.host.is_none() || self.host == Host::current()
    }

    /// Whether it downloaded.
    pub fn fetch(&self) -> Result<bool> {
        let to = tools_dir().join(&self.path);
        // The sha256 of what the file came from, beside it.
        let mut marker = to.clone().into_os_string();
        marker.push(".sha256");
        let marker = PathBuf::from(marker);
        if to.exists() && fetch::marked(&marker, &self.sha256) {
            return Ok(false);
        }
        let bytes = fetch::checked(&self.url, &self.sha256)?;
        match &self.member {
            Some(member) => fetch::write(&to, &fetch::unzip_member(&bytes, member)?)?,
            None => fetch::write(&to, &bytes)?,
        }
        fetch::write(&marker, self.sha256.as_bytes())?;
        Ok(true)
    }
}
