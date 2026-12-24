//! Every external dependency but the [`EXEMPT`] ones has its default features off, so a manifest
//! lists each feature orr uses and an upgrade that adds one to a crate's defaults doesn't turn it
//! on here. cargo-deny's `external-default-features` also checks the dependencies of
//! dependencies, which orr can't change.

use toml::{Table, Value};

use crate::manifests::{members, read, root};

/// Crates with a feature per Apple class, which add no dependency that orr doesn't build anyway.
const EXEMPT: [&str; 3] = ["objc2-foundation", "objc2-metal", "objc2-metal-fx"];

/// Every dependency table of a package's `manifest`, for every target.
fn tables(manifest: &Table) -> impl Iterator<Item = &Table> {
    let targets = manifest.get("target").and_then(Value::as_table);
    std::iter::once(manifest)
        .chain(
            targets
                .into_iter()
                .flat_map(Table::values)
                .filter_map(Value::as_table),
        )
        .flat_map(|t| {
            ["dependencies", "dev-dependencies", "build-dependencies"]
                .into_iter()
                .filter_map(|kind| t.get(kind)?.as_table())
        })
}

/// Whether the dependency's entry turns its default features on.
fn default_features(entry: &Value) -> bool {
    let named = entry
        .get("features")
        .and_then(Value::as_array)
        .is_some_and(|f| f.iter().any(|f| f.as_str() == Some("default")));
    let inherited = entry.get("workspace").is_some();
    let on = entry
        .get("default-features")
        .map_or(!inherited, |v| v.as_bool() == Some(true));
    // A path dependency is a workspace member.
    entry.get("path").is_none() && (named || on)
}

#[test]
fn external_dependencies_have_default_features_off() {
    let workspace = read(&root().join("Cargo.toml"));
    let shared = workspace["workspace"]["dependencies"].as_table().unwrap();
    let members = members();
    let on: Vec<String> = members
        .iter()
        .flat_map(|(dir, manifest)| tables(manifest).map(move |t| (dir.as_str(), t)))
        .chain([("the workspace", shared)])
        .flat_map(|(place, table)| table.iter().map(move |(name, entry)| (place, name, entry)))
        .filter(|(_, name, entry)| {
            let ours = shared.get(*name).is_some_and(|e| e.get("path").is_some());
            !ours && !EXEMPT.contains(&name.as_str()) && default_features(entry)
        })
        .map(|(place, name, _)| format!("{name} in {place}"))
        .collect();
    assert!(
        on.is_empty(),
        "set `default-features = false` and list the features orr needs: {on:#?}"
    );
}
