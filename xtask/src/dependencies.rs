//! Every external dependency but the [`EXEMPT`] ones has its default features off, so a manifest
//! lists each feature orr uses and an upgrade that adds one to a crate's defaults doesn't turn it
//! on here. cargo-deny's `external-default-features` also checks the dependencies of
//! dependencies, which orr can't change.

use crate::test::{metadata, strings};

/// Crates with a feature per Apple class, which add no dependency that orr doesn't build anyway.
const EXEMPT: [&str; 3] = ["objc2-foundation", "objc2-metal", "objc2-metal-fx"];

#[test]
fn external_dependencies_have_default_features_off() {
    let meta = metadata().unwrap();
    let mut on = Vec::new();
    for package in meta["packages"].as_array().unwrap() {
        for dep in package["dependencies"].as_array().unwrap() {
            // A path dependency is a workspace member.
            let default = dep["uses_default_features"] == true
                || strings(&dep["features"]).iter().any(|f| f == "default");
            let exempt = EXEMPT.iter().any(|e| dep["name"] == *e);
            if dep["path"].is_null() && default && !exempt {
                on.push(format!("{} in {}", dep["name"], package["name"]));
            }
        }
    }
    assert!(
        on.is_empty(),
        "set `default-features = false` and list the features orr needs: {on:#?}"
    );
}
