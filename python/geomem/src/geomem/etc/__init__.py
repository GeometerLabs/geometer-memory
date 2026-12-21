# Purpose: Package exports for geomem.etc (Exact Taxonomy Compiler & hyperbolic math oracle).
# Architectural layer: python/geomem.
# Created: 2026-12-07.

from __future__ import annotations

from . import _hypmath
from .compiler import (
    TAXONOMY_SNAPSHOT_DOMAIN,
    PrefixCode,
    TaxonomyBundleV1,
    TaxonomyError,
    TaxonomyNode,
    TaxonomyNodeInput,
    TaxonomySkeleton,
    TreeAuditReport,
    audit_tree,
    auto_scale_for_depth,
    compile_taxonomy_bundle,
    load_taxonomy_csv,
    load_taxonomy_json,
    load_taxonomy_skos,
    load_taxonomy_yaml,
)
from .construct import TreeCorpus, poincare_to_lorentz, sarkar_construct

__all__ = [
    "_hypmath",
    "TAXONOMY_SNAPSHOT_DOMAIN",
    "PrefixCode",
    "TaxonomyBundleV1",
    "TaxonomyError",
    "TaxonomyNode",
    "TaxonomyNodeInput",
    "TaxonomySkeleton",
    "TreeAuditReport",
    "TreeCorpus",
    "audit_tree",
    "auto_scale_for_depth",
    "compile_taxonomy_bundle",
    "load_taxonomy_csv",
    "load_taxonomy_json",
    "load_taxonomy_skos",
    "load_taxonomy_yaml",
    "poincare_to_lorentz",
    "sarkar_construct",
]
