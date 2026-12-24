//! Cargo packages a crate's own directory alone, so each published crate keeps a copy of the
//! workspace's license files and of the third-party notices for its own files.

use std::{fs, io};

use crate::manifests::{members, root};

const LICENSES: [&str; 2] = ["LICENSE-MIT", "LICENSE-APACHE"];
const NOTICES: &str = "THIRD_PARTY_LICENSES.md";

/// `notices` cut down to the header and the sections that name a path under `dir` (from the
/// workspace root, with `/`) in backticks, or `None` when no section does.
fn notices_for(notices: &str, dir: &str) -> Option<String> {
    let mut sections = notices.split("\n## ");
    let mut out = sections.next().unwrap_or_default().to_owned();
    let mut any = false;
    for section in sections.filter(|s| s.contains(&format!("`{dir}/"))) {
        out.push_str("\n## ");
        out.push_str(section);
        any = true;
    }
    any.then_some(out)
}

#[test]
fn published_crates_carry_the_workspace_licenses() {
    let root = root();
    let licenses = LICENSES.map(|name| (name, fs::read(root.join(name)).unwrap()));
    let notices = fs::read_to_string(root.join(NOTICES)).unwrap();
    let regen = test_util::dirs::regen();
    let mut wrong = Vec::new();
    for (dir, manifest) in members() {
        // `publish = false` keeps one off crates.io.
        if manifest["package"].get("publish").is_some() {
            continue;
        }
        let own_notices = notices_for(&notices, &dir);
        let dir = root.join(dir);
        let expected = licenses
            .iter()
            .map(|(name, text)| (*name, Some(text.as_slice())))
            .chain([(NOTICES, own_notices.as_ref().map(String::as_bytes))]);
        for (name, text) in expected {
            let copy = dir.join(name);
            if regen {
                let done = match text {
                    Some(text) => fs::write(&copy, text),
                    None => fs::remove_file(&copy).or_else(|e| match e.kind() {
                        io::ErrorKind::NotFound => Ok(()),
                        _ => Err(e),
                    }),
                };
                done.unwrap_or_else(|e| panic!("{}: {e}", copy.display()));
            } else if fs::read(&copy).ok().as_deref() != text {
                wrong.push(copy.display().to_string());
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "these differ from what the workspace root's files give, or shouldn't be there; \
         `cargo run -p xtask -- regen` rewrites them: {wrong:#?}"
    );
}
