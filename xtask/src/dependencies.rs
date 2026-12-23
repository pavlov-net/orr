//! Every external dependency has its default features off, so a manifest lists each feature orr
//! uses and an upgrade that adds one to a crate's defaults doesn't turn it on here. cargo-deny's
//! `external-default-features` also checks the dependencies of dependencies, which orr can't
//! change.

use crate::test::{metadata, strings};

#[test]
fn external_dependencies_have_default_features_off() {
    let meta = metadata().unwrap();
    let mut on = Vec::new();
    for package in meta["packages"].as_array().unwrap() {
        for dep in package["dependencies"].as_array().unwrap() {
            // A path dependency is a workspace member.
            let default = dep["uses_default_features"] == true
                || strings(&dep["features"]).iter().any(|f| f == "default");
            if dep["path"].is_null() && default {
                on.push(format!("{} in {}", dep["name"], package["name"]));
            }
        }
    }
    assert!(
        on.is_empty(),
        "set `default-features = false` and list the features orr needs: {on:#?}"
    );
}
