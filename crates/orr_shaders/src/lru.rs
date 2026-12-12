//! Trimming a directory of files by when each was last used, the files' modification times: the
//! policy the kernel store and orr_gpu's pipeline store share.

use std::fs::File;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// Removes the `files`, each its modification time, length and path, that nothing has used for
/// longer than `max_age`, then those used longest ago until the rest hold at most `max_bytes`.
/// A file the OS won't remove, as Windows won't one another process holds open, stays.
pub fn trim(mut files: Vec<(SystemTime, u64, PathBuf)>, max_age: Duration, max_bytes: u64) {
    files.sort();
    let cutoff = SystemTime::now().checked_sub(max_age);
    let mut total: u64 = files.iter().map(|(_, len, _)| len).sum();
    for (modified, len, path) in files {
        if total <= max_bytes && cutoff.is_none_or(|cutoff| modified >= cutoff) {
            break;
        }
        match std::fs::remove_file(&path) {
            Err(e) if e.kind() != ErrorKind::NotFound => {}
            _ => total -= len,
        }
    }
}

/// Sets the modification time of `path`, a file just used, to now, so [`trim`] sees it as used.
pub fn mark_used(path: &Path) -> std::io::Result<()> {
    File::options()
        .write(true)
        .open(path)?
        .set_modified(SystemTime::now())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    const DAY: Duration = Duration::from_secs(86_400);

    #[test]
    fn a_trim_removes_files_unused_for_the_age_then_the_oldest_past_the_size() {
        let dir = std::env::temp_dir().join(format!("orr-trim-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        // Name, days since last use, bytes.
        let files = [("a", 40, 1), ("b", 20, 10), ("c", 10, 10), ("d", 1, 10)];
        for (name, days, len) in files {
            let file = File::create(dir.join(name)).unwrap();
            file.set_len(len).unwrap();
            file.set_modified(SystemTime::now() - days * DAY).unwrap();
        }
        let listed = || {
            files
                .iter()
                .map(|(name, ..)| dir.join(name))
                .filter_map(|path| {
                    let meta = fs::metadata(&path).ok()?;
                    Some((meta.modified().unwrap(), meta.len(), path))
                })
                .collect()
        };
        let left = || {
            let mut names: Vec<_> = fs::read_dir(&dir)
                .unwrap()
                .map(|e| e.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            names
        };

        trim(listed(), 30 * DAY, 100);
        assert_eq!(left(), ["b", "c", "d"]);
        trim(listed(), 30 * DAY, 20);
        assert_eq!(left(), ["c", "d"]);
        fs::remove_dir_all(&dir).unwrap();
    }
}
