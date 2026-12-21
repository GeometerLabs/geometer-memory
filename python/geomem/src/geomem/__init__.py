# Purpose: Top-level package entry point for geomem.
# Architectural layer: python/geomem (optional Python 3.12+ compiler, extractor, grounder, importers).
# Created: 2026-12-07.

"""Geometer Memory optional Python package (`geomem`).

Subpackages:
- `geomem.etc`: Hyperbolic math oracle, Sarkar tree embedding, Exact Ultrametric
  Prefix Skeleton compiler, and SKOS/JSON/CSV/YAML loaders.
- `geomem.ground`: Structural validators, 5-tier entity grounder, weighted
  synonymy linker, primary-parent promotion, deterministic v2 artifacts,
  v1 projection, and Phase 4b migration importers.
- `geomem.extract`: Clean-licence document parsers and single-pass structured
  open-triple + temporal-hint extraction.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__", "etc", "ground", "extract"]
