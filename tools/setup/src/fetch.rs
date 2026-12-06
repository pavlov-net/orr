//! Downloads checked against their sha256, written so that no reader sees half a file, the
//! archives they unpack, and retries for hosts that turn a request away for a moment.

use std::io::{Cursor, Read};
use std::path::Path;
use std::sync::LazyLock;
use std::time::Duration;

use sha2::{Digest, Sha256};

use crate::Result;

/// How long one download may take.
const TIMEOUT: Duration = Duration::from_secs(600);

/// An agent that trusts the operating system's certificate store, so that downloads work behind
/// a proxy that signs with its own CA.
fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(TIMEOUT))
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                .build(),
        )
        .build()
        .new_agent()
}

/// Why an attempt failed, and whether another may succeed.
pub(crate) enum Failure {
    /// A refusal or a network error, which may pass.
    Transient(String),
    /// What no retry changes, such as a missing file.
    Permanent(String),
}

/// Runs `attempt` until it succeeds, fails for good, or has failed four times, pausing longer
/// after each failure.
pub(crate) fn retry<T>(mut attempt: impl FnMut() -> std::result::Result<T, Failure>) -> Result<T> {
    const TRIES: u64 = 4;
    for n in 1.. {
        match attempt() {
            Ok(t) => return Ok(t),
            Err(Failure::Permanent(e)) => return Err(e),
            Err(Failure::Transient(e)) if n == TRIES => return Err(e),
            Err(Failure::Transient(_)) => std::thread::sleep(Duration::from_secs(5 * n)),
        }
    }
    unreachable!("the loop returns by its last try")
}

/// What `url` serves, which must have the sha256 `sha256`.
pub fn checked(url: &str, sha256: &str) -> Result<Vec<u8>> {
    // One agent, so that downloads reuse their connections.
    static AGENT: LazyLock<ureq::Agent> = LazyLock::new(agent);
    let bytes = retry(|| {
        let mut response = AGENT.get(url).call().map_err(|e| {
            let message = format!("{url}: {e}");
            match e {
                ureq::Error::StatusCode(code) if code != 429 && code < 500 => {
                    Failure::Permanent(message)
                }
                _ => Failure::Transient(message),
            }
        })?;
        let mut bytes = Vec::new();
        response
            .body_mut()
            .as_reader()
            .read_to_end(&mut bytes)
            .map_err(|e| Failure::Transient(format!("{url}: {e}")))?;
        Ok(bytes)
    })?;
    let got = sha256_hex(&bytes);
    if got != sha256 {
        return Err(format!("{url} has sha256 {got}, not {sha256}"));
    }
    Ok(bytes)
}

/// The lowercase hex sha256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Writes `bytes` to `to` whole: processes that fetch the same file at once each write their own
/// and rename it into place.
pub fn write(to: &Path, bytes: &[u8]) -> Result<()> {
    let dir = to.parent().expect("a file in a directory");
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let name = to.file_name().expect("a file name").to_string_lossy();
    let partial = dir.join(format!("{name}.{}.partial", std::process::id()));
    std::fs::write(&partial, bytes).map_err(|e| format!("{}: {e}", partial.display()))?;
    if let Err(e) = std::fs::rename(&partial, to) {
        // On Windows a rename fails onto a file another process holds open: the one it wrote.
        let _ = std::fs::remove_file(&partial);
        if !to.exists() {
            return Err(format!("{}: {e}", to.display()));
        }
    }
    Ok(())
}

/// Removes `dir` and everything in it, if it is there.
pub(crate) fn clear(dir: &Path) -> Result<()> {
    match std::fs::remove_dir_all(dir) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            Err(format!("{}: {e}", dir.display()))
        }
        _ => Ok(()),
    }
}

/// Unpacks `archive`, a `.zip` or a `.tar.gz` by `name`, into `dest`.
pub(crate) fn unpack(name: &str, archive: &[u8], dest: &Path) -> Result<()> {
    let fail = |e: &dyn std::fmt::Display| format!("{name}: {e}");
    if name.ends_with(".zip") {
        zip::ZipArchive::new(Cursor::new(archive))
            .and_then(|mut z| z.extract(dest))
            .map_err(|e| fail(&e))
    } else if name.ends_with(".tar.gz") {
        tar::Archive::new(flate2::read::GzDecoder::new(archive))
            .unpack(dest)
            .map_err(|e| fail(&e))
    } else {
        Err(fail(&"is neither a .zip nor a .tar.gz"))
    }
}

/// The file `member` of the zip `archive`.
pub(crate) fn unzip_member(archive: &[u8], member: &str) -> Result<Vec<u8>> {
    let fail = |e: &dyn std::fmt::Display| format!("{member}: {e}");
    let mut zip = zip::ZipArchive::new(Cursor::new(archive)).map_err(|e| fail(&e))?;
    let mut entry = zip.by_name(member).map_err(|e| fail(&e))?;
    let mut bytes = Vec::new();
    entry.read_to_end(&mut bytes).map_err(|e| fail(&e))?;
    Ok(bytes)
}

/// Whether the marker file `marker` names `sha256`: what is beside it came from that.
pub(crate) fn marked(marker: &Path, sha256: &str) -> bool {
    std::fs::read_to_string(marker).is_ok_and(|s| s.trim() == sha256)
}
