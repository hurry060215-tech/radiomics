//! Core provenance survives repackaging while dependency drift stays visible.

#[path = "../lock_identity.rs"]
mod lock_identity;

use lock_identity::canonical_graph;

const ROOT: &str = r#"
[[package]]
name = "ov-radiomics-core"
version = "1.2.3"
dependencies = ["common"]
[[package]]
name = "common"
version = "1.0.0"
source = "registry+local"
checksum = "1234"
dependencies = ["leaf"]
[[package]]
name = "leaf"
version = "2.0.1"
source = "registry+local"
checksum = "5678"
"#;

const CLI: &str = r#"
[[package]]
name = "ov-radiomics-cli"
version = "1.2.3"
dependencies = ["ov-radiomics-core", "leaf 1.2.0"]
[[package]]
name = "leaf"
version = "1.2.0"
source = "registry+local"
checksum = "old"
"#;

fn graph(lock: &str) -> Result<Vec<u8>, String> {
    canonical_graph(lock, "ov-radiomics-core", "1.2.3")
}

#[test]
fn ignores_cli_only_packages_and_normalizes_version_qualifiers_and_crlf() {
    let workspace = ROOT.replace("[\"leaf\"]", "[\"leaf 2.0.1 (registry+local)\"]") + CLI;
    assert_eq!(graph(ROOT), graph(&workspace));
    assert_eq!(graph(ROOT), graph(&workspace.replace('\n', "\r\n")));
    assert_eq!(
        graph(ROOT),
        graph(&workspace.replace("\"old\"", "\"changed\""))
    );
}

#[test]
fn version_source_checksum_and_graph_changes_invalidate_the_core() {
    let expected = graph(ROOT).unwrap();
    for (old, new) in [
        ("5678", "5679"),
        ("registry+local", "registry+other"),
        ("2.0.1", "2.0.2"),
        ("[\"common\"]", "[\"common\", \"leaf\"]"),
        ("[\"leaf\"]", "[]"),
    ] {
        assert_ne!(expected, graph(&ROOT.replace(old, new)).unwrap());
    }
    assert!(graph(&ROOT.replace("\"leaf\"", "\"missing 3.0.0\"")).is_err());
    assert!(graph(&(ROOT.to_string() + CLI)).is_err());
    assert!(graph(&ROOT.replace("1.2.3", "3.2.1")).is_err());
}
