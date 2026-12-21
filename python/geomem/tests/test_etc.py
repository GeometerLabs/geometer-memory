# Purpose: Unit and oracle tests for geomem.etc (_hypmath, sarkar_construct,
#          PrefixCode byte parity with memory-core, SKOS/JSON/CSV/YAML loaders,
#          WordNet-like and US-Code-like taxonomy bundle audits).
# Architectural layer: python/geomem/tests.
# Created: 2026-12-07.

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from geomem.etc import (
    PrefixCode,
    TaxonomyError,
    TaxonomyNodeInput,
    TaxonomySkeleton,
    TreeCorpus,
    _hypmath,
    audit_tree,
    compile_taxonomy_bundle,
    load_taxonomy_csv,
    load_taxonomy_json,
    load_taxonomy_skos,
    load_taxonomy_yaml,
    poincare_to_lorentz,
    sarkar_construct,
)


# ── _hypmath oracle invariants ───────────────────────────────────────────────


def test_hypmath_poincare_lorentz_isometry_and_hyperboloid() -> None:
    pts = [
        [0.0, 0.0, 0.0],
        [0.2, -0.1, 0.05],
        [-0.35, 0.25, -0.15],
        [0.5, 0.3, -0.2],
    ]
    lor = _hypmath.poincare_to_lorentz(pts)
    # Every Lorentz point lies on the upper hyperboloid sheet: <u, u>_L == -1, u0 >= 1
    prods = [float(v) for v in _hypmath.lorentz_product(lor, lor)]
    for p, row in zip(prods, lor):
        assert abs(p + 1.0) < 1e-10
        assert float(row[0]) >= 1.0 - 1e-12

    # Round-trip Lorentz -> Poincare
    back = _hypmath.lorentz_to_poincare(lor)
    for orig, rec in zip(pts, back):
        for a, b in zip(orig, rec):
            assert abs(a - float(b)) < 1e-10

    # Pairwise Poincare distance matches Lorentz distance to float64 precision
    dp_mat = _hypmath.pairwise_poincare(pts, c=1.0)
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d_p = float(_hypmath.poincare_distance([pts[i]], [pts[j]], c=1.0)[0])
            d_l = float(_hypmath.lorentz_dist([lor[i]], [lor[j]])[0])
            assert abs(d_p - d_l) < 1e-9
            assert abs(float(dp_mat[i][j]) - d_p) < 1e-9


def test_hypmath_klein_gyromidpoint_equidistant() -> None:
    x = [[0.4, -0.2, 0.1]]
    y = [[-0.25, 0.55, -0.15]]
    mid = _hypmath.poincare_midpoint(x, y, c=1.0)
    d_xy = float(_hypmath.poincare_distance(x, y, c=1.0)[0])
    d_xm = float(_hypmath.poincare_distance(x, mid, c=1.0)[0])
    d_my = float(_hypmath.poincare_distance(mid, y, c=1.0)[0])
    assert abs(d_xm - d_my) < 1e-9
    assert abs((d_xm + d_my) - d_xy) < 1e-9


def test_hypmath_product_geodesic_and_midpoint() -> None:
    uh = _hypmath.poincare_to_lorentz([[0.25, -0.15]])
    vh = _hypmath.poincare_to_lorentz([[-0.3, 0.4]])
    ue = [[1.0, -2.0, 0.5]]
    ve = [[4.0, 2.0, -1.5]]

    total = float(_hypmath.product_distance(uh, ue, vh, ve)[0])
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        gh, ge = _hypmath.product_geodesic(uh, ue, vh, ve, [t])
        part = float(_hypmath.product_distance(uh, ue, gh, ge)[0])
        assert abs(part - t * total) < 1e-9

    mh, me = _hypmath.product_midpoint(uh, ue, vh, ve)
    d1 = float(_hypmath.product_distance(uh, ue, mh, me)[0])
    d2 = float(_hypmath.product_distance(mh, me, vh, ve)[0])
    assert abs(d1 - d2) < 1e-9
    assert abs((d1 + d2) - total) < 1e-9


# ── Exact Ultrametric PrefixCode parity with crates/memory-core/src/taxonomy.rs


def test_prefix_code_varint_boundaries_and_strict_order() -> None:
    boundary_values = [
        0,
        1,
        127,
        128,
        129,
        255,
        16_511,
        16_512,
        16_513,
        2_113_663,
        2_113_664,
        270_549_119,
        270_549_120,
        (1 << 32) - 1,
    ]
    codes = [PrefixCode.encode_path([v]) for v in boundary_values]
    # Exact decode round-trip & strict lexicographic byte order
    for v, code in zip(boundary_values, codes):
        assert code.decode_path() == [v]
        assert code.depth() == 1
    for i in range(len(codes) - 1):
        assert codes[i].as_bytes() < codes[i + 1].as_bytes()

    # Verify exact Rust byte representations at boundaries
    assert PrefixCode.encode_path([0]).to_hex() == "00"
    assert PrefixCode.encode_path([127]).to_hex() == "7f"
    assert PrefixCode.encode_path([128]).to_hex() == "8000"
    assert PrefixCode.encode_path([129]).to_hex() == "8001"
    # Two siblings sharing leading byte 0x80 must have LCA == root, never truncated 0x80
    c128 = PrefixCode.encode_path([128, 3])
    c129 = PrefixCode.encode_path([129, 3])
    assert c128.lca(c129) == PrefixCode.root()

    # Multi-segment prefix ancestry and subtree range
    parent = PrefixCode.encode_path([2, 130])
    child = parent.push_child(4)
    cousin = PrefixCode.encode_path([2, 131, 0])
    assert parent.is_ancestor_of(child)
    assert not parent.is_ancestor_of(cousin)
    assert child.lca(cousin) == PrefixCode.encode_path([2])
    lo, hi = parent.subtree_range()
    assert lo <= child.as_bytes() and (hi is None or child.as_bytes() < hi)
    assert hi is not None and cousin.as_bytes() >= hi


def test_skeleton_rejects_cycles_and_self_loops() -> None:
    with pytest.raises(TaxonomyError):
        TaxonomySkeleton.compile([TaxonomyNodeInput(node_uuid="a", label="A", parent_uuid="a")])

    with pytest.raises(TaxonomyError):
        TaxonomySkeleton.compile(
            [
                TaxonomyNodeInput(node_uuid="a", label="A", parent_uuid="b"),
                TaxonomyNodeInput(node_uuid="b", label="B", parent_uuid="a"),
            ]
        )


# ── WordNet-like & US-Code-like synthetic benchmark slices ───────────────────


def _build_wordnet_like_slice() -> list[TaxonomyNodeInput]:
    """Synthetic WordNet-style noun hierarchy (~155 nodes, depth 5)."""
    nodes = [TaxonomyNodeInput(node_uuid="wn:entity", label="entity", parent_uuid=None)]
    branches = [
        ("wn:physical_entity", "physical_entity", "wn:entity"),
        ("wn:abstract_entity", "abstract_entity", "wn:entity"),
    ]
    for nid, lbl, pid in branches:
        nodes.append(TaxonomyNodeInput(node_uuid=nid, label=lbl, parent_uuid=pid))

    lvl2 = [
        ("wn:organism", "organism", "wn:physical_entity"),
        ("wn:artifact", "artifact", "wn:physical_entity"),
        ("wn:matter", "matter", "wn:physical_entity"),
        ("wn:attribute", "attribute", "wn:abstract_entity"),
        ("wn:relation", "relation", "wn:abstract_entity"),
    ]
    for nid, lbl, pid in lvl2:
        nodes.append(TaxonomyNodeInput(node_uuid=nid, label=lbl, parent_uuid=pid))

    for p_idx, (pid, _, _) in enumerate(lvl2):
        for c in range(5):
            cid = f"{pid}.cls_{c}"
            nodes.append(TaxonomyNodeInput(node_uuid=cid, label=f"class_{p_idx}_{c}", parent_uuid=pid))
            for g in range(5):
                gid = f"{cid}.leaf_{g}"
                nodes.append(
                    TaxonomyNodeInput(node_uuid=gid, label=f"synset_{p_idx}_{c}_{g}", parent_uuid=cid)
                )
    return nodes


def _build_us_code_like_slice() -> list[TaxonomyNodeInput]:
    """Synthetic US-Code-style statutory hierarchy (~200 nodes, Title->Chapter->Subchapter->Section)."""
    nodes = [
        TaxonomyNodeInput(
            node_uuid="usc:root",
            label="United States Code",
            parent_uuid=None,
            rules={"jurisdiction": "US", "max_penalty_usd": 100000},
        )
    ]
    for title in (15, 17, 18, 26):
        tid = f"usc:t{title}"
        nodes.append(
            TaxonomyNodeInput(
                node_uuid=tid,
                label=f"Title {title}",
                parent_uuid="usc:root",
                rules={"title": title},
            )
        )
        for ch in range(1, 5):
            cid = f"{tid}:ch{ch}"
            nodes.append(
                TaxonomyNodeInput(
                    node_uuid=cid,
                    label=f"Chapter {ch}",
                    parent_uuid=tid,
                )
            )
            for sub in range(1, 3):
                sid = f"{cid}:sub{sub}"
                nodes.append(
                    TaxonomyNodeInput(
                        node_uuid=sid,
                        label=f"Subchapter {sub}",
                        parent_uuid=cid,
                    )
                )
                for sec in range(1, 6):
                    sec_id = f"{sid}:s{sec}"
                    nodes.append(
                        TaxonomyNodeInput(
                            node_uuid=sec_id,
                            label=f"Section {title}.{ch}.{sub}.{sec}",
                            parent_uuid=sid,
                            rules={"max_penalty_usd": 50000 if sec % 2 == 0 else 200000},
                        )
                    )
    return nodes


def test_wordnet_like_slice_sarkar_and_prefix_oracle() -> None:
    inputs = _build_wordnet_like_slice()
    bundle = compile_taxonomy_bundle(inputs, dim=64, seed=42)
    report = audit_tree(bundle, sample_pairs=400, seed=7)

    assert report.n_nodes == len(inputs)
    assert report.max_radius < 0.999
    assert report.lorentz_hyperboloid_max_err < 1e-9
    assert report.poincare_lorentz_max_diff < 1e-9
    assert report.ancestor_oracle_recall >= 0.9999
    assert report.prefix_ancestor_exactness == 1.0
    assert report.prefix_lca_exactness == 1.0


def test_us_code_like_slice_sarkar_and_prefix_oracle() -> None:
    inputs = _build_us_code_like_slice()
    bundle = compile_taxonomy_bundle(inputs, dim=64, seed=11)
    report = audit_tree(bundle, sample_pairs=500, seed=13)

    assert report.n_nodes == len(inputs)
    assert report.max_radius < 0.999
    assert report.lorentz_hyperboloid_max_err < 1e-9
    assert report.poincare_lorentz_max_diff < 1e-9
    assert report.ancestor_oracle_recall >= 0.9999
    assert report.prefix_ancestor_exactness == 1.0
    assert report.prefix_lca_exactness == 1.0

    # Verify root-to-leaf rule folding with strictest-min key
    eff_even = bundle.skeleton.resolve_effective_rules(
        "usc:t15:ch1:sub1:s2", strictest_min_keys=["max_penalty_usd"]
    )
    eff_odd = bundle.skeleton.resolve_effective_rules(
        "usc:t15:ch1:sub1:s1", strictest_min_keys=["max_penalty_usd"]
    )
    assert eff_even is not None and eff_even["max_penalty_usd"] == 50000
    assert eff_odd is not None and eff_odd["max_penalty_usd"] == 100000

    # Re-compiling shuffled input yields identical deterministic taxonomy_snapshot_id
    bundle_rev = compile_taxonomy_bundle(list(reversed(inputs)), dim=64, seed=11)
    assert bundle_rev.taxonomy_snapshot_id == bundle.taxonomy_snapshot_id


def test_taxonomy_loaders_json_csv_yaml_skos(tmp_path: Path) -> None:
    json_data = {
        "nodes": [
            {"node_uuid": "root", "label": "Policies", "parent_uuid": None},
            {"node_uuid": "refunds", "label": "Refunds", "parent_uuid": "root"},
            {"node_uuid": "eu_refunds", "label": "EU Refunds", "parent_uuid": "refunds"},
        ]
    }
    json_file = tmp_path / "tax.json"
    json_file.write_text(json.dumps(json_data), encoding="utf-8")
    b_json = compile_taxonomy_bundle(load_taxonomy_json(json_file), dim=32, seed=0)

    csv_text = (
        "node_uuid,label,parent_uuid\n"
        "root,Policies,\n"
        "refunds,Refunds,root\n"
        "eu_refunds,EU Refunds,refunds\n"
    )
    b_csv = compile_taxonomy_bundle(load_taxonomy_csv(csv_text), dim=32, seed=0)

    yaml_text = (
        "nodes:\n"
        "  - node_uuid: root\n"
        "    label: Policies\n"
        "    parent_uuid: null\n"
        "  - node_uuid: refunds\n"
        "    label: Refunds\n"
        "    parent_uuid: root\n"
        "  - node_uuid: eu_refunds\n"
        "    label: EU Refunds\n"
        "    parent_uuid: refunds\n"
    )
    b_yaml = compile_taxonomy_bundle(load_taxonomy_yaml(yaml_text), dim=32, seed=0)

    skos_ttl = """
    @prefix skos: <http://www.w3.org/2004/02/skos/core#> .
    @prefix ex: <https://example.org/tax/> .

    ex:root a skos:Concept ;
        skos:prefLabel "Policies"@en .
    ex:refunds a skos:Concept ;
        skos:prefLabel "Refunds"@en ;
        skos:broader ex:root .
    ex:eu_refunds a skos:Concept ;
        skos:prefLabel "EU Refunds"@en ;
        skos:broader ex:refunds .
    """
    b_skos = compile_taxonomy_bundle(load_taxonomy_skos(skos_ttl), dim=32, seed=0)

    assert b_json.taxonomy_snapshot_id == b_csv.taxonomy_snapshot_id
    assert b_json.taxonomy_snapshot_id == b_yaml.taxonomy_snapshot_id
    assert b_json.taxonomy_snapshot_id == b_skos.taxonomy_snapshot_id
    assert b_skos.skeleton.is_ancestor("root", "eu_refunds")
    assert b_skos.skeleton.lca("refunds", "eu_refunds") == "refunds"

    # Write bundle JSON and verify schema
    out_file = b_skos.write_json(tmp_path / "bundle.json")
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "taxonomy_bundle_v1"
    assert loaded["geometry"]["curvature"] == 1.0
    assert loaded["geometry"]["lorentz_dim"] == 33
