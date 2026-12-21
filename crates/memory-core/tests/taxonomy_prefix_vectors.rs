// Purpose: Cross-language verification of shared `taxonomy-prefix/v1` test vectors
//          identical to `commerce/vectors/taxonomy-prefix/vectors.json`.
// Architectural layer: Integration test for `crates/memory-core`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use memory_core::taxonomy::{PrefixCode, TaxonomyNodeInput, TaxonomySkeleton};
use serde::Deserialize;

#[derive(Deserialize)]
struct SegmentVector {
    path: Vec<u32>,
    hex: String,
    depth: usize,
    range_lo: String,
    range_hi: Option<String>,
}

#[derive(Deserialize)]
struct LcaVector {
    a: Vec<u32>,
    b: Vec<u32>,
    lca: Vec<u32>,
}

#[derive(Deserialize)]
struct ExpectedLca {
    a: String,
    b: String,
    lca: String,
}

#[derive(Deserialize)]
struct CommerceTreeVector {
    nodes: Vec<TaxonomyNodeInput>,
    expected_snapshot_id: String,
    expected_prefixes: BTreeMap<String, String>,
    expected_lca: Vec<ExpectedLca>,
    expected_subtree_outerwear: Vec<String>,
}

#[derive(Deserialize)]
struct TaxonomyVectorFile {
    spec: String,
    segment_vectors: Vec<SegmentVector>,
    lca_vectors: Vec<LcaVector>,
    commerce_tree: CommerceTreeVector,
}

#[test]
fn taxonomy_prefix_v1_vectors_match_commerce_byte_for_byte() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../vectors/taxonomy-prefix/vectors.json");
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let vf: TaxonomyVectorFile = serde_json::from_str(&raw).expect("parse vectors.json");
    assert_eq!(vf.spec, "taxonomy-prefix/v1");

    for sv in &vf.segment_vectors {
        let code = PrefixCode::encode_path(&sv.path);
        assert_eq!(code.to_hex(), sv.hex, "path {:?}", sv.path);
        assert_eq!(code.depth(), sv.depth, "depth {:?}", sv.path);
        assert_eq!(code.decode_path().unwrap(), sv.path, "roundtrip {:?}", sv.path);
        let (lo, hi) = code.subtree_range();
        assert_eq!(hex::encode(&lo), sv.range_lo, "range_lo {:?}", sv.path);
        assert_eq!(
            hi.map(hex::encode),
            sv.range_hi,
            "range_hi {:?}",
            sv.path
        );
    }

    for lv in &vf.lca_vectors {
        let a = PrefixCode::encode_path(&lv.a);
        let b = PrefixCode::encode_path(&lv.b);
        assert_eq!(a.lca(&b), PrefixCode::encode_path(&lv.lca));
    }

    let skel = TaxonomySkeleton::compile(vf.commerce_tree.nodes).expect("compile commerce tree");
    assert_eq!(
        skel.taxonomy_snapshot_id,
        vf.commerce_tree.expected_snapshot_id,
        "taxonomy_snapshot_id must match Go core/catalog byte-for-byte"
    );

    for (id, want_hex) in &vf.commerce_tree.expected_prefixes {
        let node = skel.get(id).unwrap_or_else(|| panic!("missing node {id}"));
        assert_eq!(node.prefix.to_hex(), *want_hex, "prefix for {id}");
    }

    for pair in &vf.commerce_tree.expected_lca {
        assert_eq!(skel.lca(&pair.a, &pair.b).as_deref(), Some(pair.lca.as_str()));
    }

    assert_eq!(
        skel.subtree_members("cat-outerwear"),
        vf.commerce_tree.expected_subtree_outerwear
    );
}
