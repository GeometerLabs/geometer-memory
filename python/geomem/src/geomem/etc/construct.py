# Purpose: Combinatorial d-dimensional Sarkar tree embedding in Poincare ball
#          and Lorentz hyperboloid (c = 1.0) with zero training / zero PyTorch.
# Architectural layer: python/geomem (geomem.etc).
# Origin: Clean-room combinatorial Sarkar tree embedding for Geometer Memory.
# Date: 2026-12-07
# Changes:
#   - Replaced `geotrain.data.TreeCorpus` import with local pure-Python
#     `TreeCorpus` dataclass (zero PyTorch / geotrain dependency).
#   - Added pure-Python math/random float64 fallback when numpy is absent while
#     keeping exact numpy float64 execution when numpy is installed.

"""Sarkar-style combinatorial tree embedding (no training, no encoder).

Places each node via the c=1.0 Poincare-ball exponential map from its parent
along an i.i.d. random unit direction using a fixed tangent step magnitude
`scale` per tree edge, then maps to canonical-at-rest Lorentz coordinates via
`poincare_to_lorentz`.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

try:
    import numpy as np  # type: ignore[import-not-found]

    HAS_NUMPY = True
except ImportError:  # pragma: no cover - exercised in stdlib-only envs
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False


@dataclass(frozen=True)
class TreeCorpus:
    """Minimal rooted tree/forest representation for combinatorial embedding.

    - `parent[i]` is the integer index of node `i`'s primary parent, or `-1`
      if node `i` is a root.
    - `children[u]` lists the integer indices of `u`'s direct children.
    - `node_ids` optionally records canonical string IDs aligned with indices.
    """

    parent: list[int]
    children: dict[int, list[int]]
    node_ids: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.parent)

    @classmethod
    def from_parent_map(
        cls,
        parent_by_id: Mapping[str, Optional[str]],
    ) -> TreeCorpus:
        """Build a deterministic `TreeCorpus` from `{node_id: parent_id | None}`."""
        ordered_ids = sorted(parent_by_id.keys())
        id_to_idx = {nid: idx for idx, nid in enumerate(ordered_ids)}
        parent: list[int] = [-1] * len(ordered_ids)
        children: dict[int, list[int]] = {}
        for idx, nid in enumerate(ordered_ids):
            pid = parent_by_id[nid]
            if pid is not None:
                if pid not in id_to_idx:
                    raise ValueError(f"parent {pid!r} of node {nid!r} not in corpus")
                pidx = id_to_idx[pid]
                parent[idx] = pidx
                children.setdefault(pidx, []).append(idx)
        for kids in children.values():
            kids.sort()
        return cls(parent=parent, children=children, node_ids=ordered_ids)


def _mobius_add(x: Any, y: Any) -> Any:
    """c=1.0 Poincare-ball Mobius addition."""
    if HAS_NUMPY:
        xy = np.sum(x * y, axis=-1, keepdims=True)
        x2 = np.sum(x * x, axis=-1, keepdims=True)
        y2 = np.sum(y * y, axis=-1, keepdims=True)
        num = (1.0 + 2.0 * xy + y2) * x + (1.0 - x2) * y
        den = np.clip(1.0 + 2.0 * xy + x2 * y2, 1e-15, None)
        return num / den
    xy = sum(a * b for a, b in zip(x, y))
    x2 = sum(a * a for a in x)
    y2 = sum(b * b for b in y)
    a_coef = 1.0 + 2.0 * xy + y2
    b_coef = 1.0 - x2
    den = max(1.0 + 2.0 * xy + x2 * y2, 1e-15)
    return [(a_coef * xv + b_coef * yv) / den for xv, yv in zip(x, y)]


def _exp_map(x: Any, v: Any) -> Any:
    """c=1.0 Poincare exponential map at x along tangent vector v."""
    if HAS_NUMPY:
        normv = max(float(np.linalg.norm(v)), 1e-15)
        lam = 2.0 / max(1.0 - float(np.sum(x * x)), 1e-15)
        step = np.tanh(lam * normv / 2.0) * v / normv
        return _mobius_add(x, step)
    normv = max(math.sqrt(sum(a * a for a in v)), 1e-15)
    x2 = sum(a * a for a in x)
    lam = 2.0 / max(1.0 - x2, 1e-15)
    factor = math.tanh(lam * normv / 2.0) / normv
    step = [factor * val for val in v]
    return _mobius_add(x, step)


def poincare_to_lorentz(p: Any) -> Any:
    """[n, d] Poincare -> [n, d+1] Lorentz at c = 1.0."""
    if HAS_NUMPY:
        arr = np.asarray(p, dtype=np.float64)
        r2 = np.sum(arr * arr, axis=-1, keepdims=True)
        denom = np.clip(1.0 - r2, 1e-15, None)
        x0 = (1.0 + r2) / denom
        spatial = 2.0 * arr / denom
        return np.concatenate([x0, spatial], axis=-1)
    if p and not isinstance(p[0], (list, tuple)):
        r2 = sum(a * a for a in p)
        denom = max(1.0 - r2, 1e-15)
        return [(1.0 + r2) / denom] + [(2.0 * a) / denom for a in p]
    out: list[list[float]] = []
    for row in p:
        r2 = sum(a * a for a in row)
        denom = max(1.0 - r2, 1e-15)
        out.append([(1.0 + r2) / denom] + [(2.0 * a) / denom for a in row])
    return out


def _bfs_order(corpus: TreeCorpus) -> list[int]:
    """Deterministic BFS traversal starting from all roots (parent < 0)."""
    order: list[int] = []
    roots = [int(i) for i, p in enumerate(corpus.parent) if p < 0]
    dq: deque[int] = deque(roots)
    seen = set(roots)
    while dq:
        u = dq.popleft()
        order.append(u)
        for v in corpus.children.get(u, []):
            if v not in seen:
                seen.add(v)
                dq.append(v)
    return order


def sarkar_construct(
    corpus: TreeCorpus,
    dim: int,
    scale: float,
    seed: int = 0,
) -> Any:
    """Poincare-ball coordinates [n, dim] float64 with root(s) at the origin.

    For forests (multiple roots with `parent < 0`), roots stay at the origin
    and non-root nodes step via `_exp_map(pos[p], v)` along i.i.d. unit normal
    directions scaled by `scale`.
    """
    n = corpus.n
    if HAS_NUMPY:
        pos = np.zeros((n, dim), dtype=np.float64)
        rng = np.random.default_rng(seed)
        for node in _bfs_order(corpus):
            p = int(corpus.parent[node])
            if p < 0:
                continue
            v = rng.normal(size=dim)
            norm_v = float(np.linalg.norm(v))
            v = v / max(norm_v, 1e-15) * scale
            pos[node] = _exp_map(pos[p], v)
        return pos

    pos_list: list[list[float]] = [[0.0] * dim for _ in range(n)]
    rng_py = random.Random(seed)
    for node in _bfs_order(corpus):
        p = int(corpus.parent[node])
        if p < 0:
            continue
        v = [rng_py.gauss(0.0, 1.0) for _ in range(dim)]
        norm_v = max(math.sqrt(sum(a * a for a in v)), 1e-15)
        v = [val / norm_v * scale for val in v]
        pos_list[node] = _exp_map(pos_list[p], v)
    return pos_list
