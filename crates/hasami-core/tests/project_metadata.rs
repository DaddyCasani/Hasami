//! Project metadata consistency: the copyright holder and the repository URL are still
//! placeholders (`<NOMBRE_TITULAR>`, `<REPO_URL>`) until the owner confirms them. Every file that
//! carries them must use the same value, and a release tag must not ship with a placeholder.

use std::path::{Path, PathBuf};

const HOLDER_PLACEHOLDER: &str = "<NOMBRE_TITULAR>";
const REPO_PLACEHOLDER: &str = "<REPO_URL>";

/// Files that must name the copyright holder, relative to the workspace root.
const HOLDER_FILES: [&str; 5] = [
    "Cargo.toml",
    "LICENSE",
    "NOTICE",
    "README.md",
    "README.es.md",
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn read(relative: &str) -> String {
    std::fs::read_to_string(root().join(relative)).unwrap_or_else(|e| panic!("{relative}: {e}"))
}

/// Value of a top-level string key in the `[workspace.package]` table (first array element for
/// arrays), without parsing TOML: `key = "value"` or `key = ["value"]`.
fn workspace_package_value(cargo_toml: &str, key: &str) -> String {
    let line = cargo_toml
        .lines()
        .find(|l| l.trim_start().starts_with(&format!("{key} =")))
        .unwrap_or_else(|| panic!("`{key}` not found in the workspace Cargo.toml"));
    let start = line.find('"').expect("opening quote") + 1;
    let end = line[start..].find('"').expect("closing quote") + start;
    line[start..end].to_owned()
}

#[test]
fn the_copyright_holder_is_the_same_in_every_file() {
    let holder = workspace_package_value(&read("Cargo.toml"), "authors");
    assert!(!holder.trim().is_empty());
    for file in HOLDER_FILES {
        assert!(
            read(file).contains(&holder),
            "{file} does not mention the copyright holder `{holder}` used in Cargo.toml"
        );
    }
}

#[test]
fn placeholders_are_written_exactly_the_same_everywhere() {
    // No near-miss spellings of the placeholders.
    for file in HOLDER_FILES {
        let text = read(file);
        for wrong in [
            "<NOMBRE-TITULAR>",
            "<NOMBRE_TITULAR >",
            "<TITULAR>",
            "<OWNER>",
            "<NAME>",
            "<REPO>",
            "<REPO-URL>",
            "<URL_REPO>",
        ] {
            assert!(
                !text.contains(wrong),
                "{file}: use {HOLDER_PLACEHOLDER} / {REPO_PLACEHOLDER}, not {wrong}"
            );
        }
    }
    // While it is a placeholder, it must carry a TODO next to it in the files that explain it.
    let cargo = read("Cargo.toml");
    if cargo.contains(HOLDER_PLACEHOLDER) || cargo.contains(REPO_PLACEHOLDER) {
        assert!(
            cargo.contains("TODO"),
            "Cargo.toml: placeholders need a TODO"
        );
        for file in ["LICENSE", "NOTICE"] {
            assert!(
                read(file).contains("TODO"),
                "{file}: placeholders need a TODO"
            );
        }
    }
}

#[test]
fn the_repository_url_is_set_in_cargo_toml() {
    let repository = workspace_package_value(&read("Cargo.toml"), "repository");
    assert!(
        repository == REPO_PLACEHOLDER || repository.starts_with("https://"),
        "repository must be {REPO_PLACEHOLDER} or an https URL, got `{repository}`"
    );
}

/// Blocks tagging a release while an owner-pending placeholder remains.
///
/// Only acts when the workflow runs on a tag (`GITHUB_REF=refs/tags/...`); on branches and pull
/// requests the placeholders are allowed.
#[test]
fn release_tags_require_the_real_holder_and_repository() {
    let github_ref = std::env::var("GITHUB_REF").unwrap_or_default();
    if !github_ref.starts_with("refs/tags/") {
        return;
    }
    let mut pending = Vec::new();
    for file in HOLDER_FILES {
        let text = read(file);
        for placeholder in [HOLDER_PLACEHOLDER, REPO_PLACEHOLDER] {
            if text.contains(placeholder) {
                pending.push(format!("{file}: {placeholder}"));
            }
        }
    }
    assert!(
        pending.is_empty(),
        "cannot release {github_ref}: confirm these placeholders first: {pending:#?}"
    );
}
