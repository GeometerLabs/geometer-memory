# Purpose: Hyperbolic geometry math oracle (Poincare ball, Lorentz hyperboloid,
#          Klein gyromidpoint, and H^p x R^q product manifold at c=1.0).
# Architectural layer: python/geomem (geomem.etc).
# Origin: Clean-room hyperbolic geometry math oracle for Geometer Memory.
# Date: 2026-12-07
# Changes:
#   - Ported clean-room from hypergeom._hypmath without proprietary SDK notes.
#   - Added graceful pure-Python math float64 fallback when optional numpy is
#     not installed while preserving exact float64 numpy vectorized execution
#     whenever numpy is available.

"""Hyperbolic geometry primitives (`c = 1.0` Lorentz/Poincare/Klein/product oracle).

When `numpy` is installed, all functions execute as vectorized float64 numpy
operations for Poincare/Lorentz/Klein/product manifolds.
When `numpy` is absent, a pure-Python `math` implementation provides the exact
same float64 formulas over 1D/2D sequences so stdlib-only environments work
without modification.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

try:
    import numpy as np  # type: ignore[import-not-found]

    HAS_NUMPY = True
except ImportError:  # pragma: no cover - exercised in stdlib-only envs
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

_EPS = 1e-15


# ----------------------------------------------------------------------------
# Pure-Python helpers (used only when numpy is unavailable)
# ----------------------------------------------------------------------------


def _as_2d_rows(x: Any) -> list[list[float]]:
    if not isinstance(x, (list, tuple)):
        return [[float(x)]]
    if len(x) == 0:
        return [[]]
    if isinstance(x[0], (list, tuple)):
        return [[float(v) for v in row] for row in x]
    return [[float(v) for v in x]]


def _broadcast_2d(
    a: list[list[float]], b: list[list[float]]
) -> tuple[list[list[float]], list[list[float]]]:
    na, nb = len(a), len(b)
    if na == nb:
        return a, b
    if na == 1:
        return [a[0]] * nb, b
    if nb == 1:
        return a, [b[0]] * na
    raise ValueError(f"cannot broadcast shapes ({na}, ...) and ({nb}, ...)")


def _dot(u: Sequence[float], v: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(u, v))


def _norm2(u: Sequence[float]) -> float:
    return sum(a * a for a in u)


def _norm(u: Sequence[float]) -> float:
    return math.sqrt(_norm2(u))


# ----------------------------------------------------------------------------
# Poincare ball model
# ----------------------------------------------------------------------------


def radial_norm(x: Any) -> Any:
    """Euclidean norm ||x|| of each row — the specificity axis in the ball."""
    if HAS_NUMPY:
        return np.linalg.norm(np.atleast_2d(x).astype(np.float64), axis=1)
    rows = _as_2d_rows(x)
    return [_norm(r) for r in rows]


def project_to_ball(x: Any, c: float = 1.0) -> Any:
    """Project points to lie strictly inside the ball of radius 1/sqrt(c)."""
    if HAS_NUMPY:
        arr = np.atleast_2d(x).astype(np.float64)
        max_n = (1.0 / np.sqrt(c)) - 1e-9
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        scale = np.where(norms > max_n, max_n / np.maximum(norms, _EPS), 1.0)
        return arr * scale
    rows = _as_2d_rows(x)
    max_n = (1.0 / math.sqrt(c)) - 1e-9
    out: list[list[float]] = []
    for r in rows:
        n = _norm(r)
        s = (max_n / max(n, _EPS)) if n > max_n else 1.0
        out.append([v * s for v in r])
    return out


def mobius_add(x: Any, y: Any, c: float = 1.0) -> Any:
    """Mobius addition x (+)_c y, vectorized row-wise."""
    if HAS_NUMPY:
        xa = np.atleast_2d(x).astype(np.float64)
        ya = np.atleast_2d(y).astype(np.float64)
        xy = np.sum(xa * ya, axis=1, keepdims=True)
        x2 = np.sum(xa * xa, axis=1, keepdims=True)
        y2 = np.sum(ya * ya, axis=1, keepdims=True)
        num = (1.0 + 2.0 * c * xy + c * y2) * xa + (1.0 - c * x2) * ya
        den = 1.0 + 2.0 * c * xy + (c * c) * x2 * y2
        return num / np.maximum(den, _EPS)
    xs, ys = _broadcast_2d(_as_2d_rows(x), _as_2d_rows(y))
    out: list[list[float]] = []
    for xr, yr in zip(xs, ys):
        xy = _dot(xr, yr)
        x2 = _norm2(xr)
        y2 = _norm2(yr)
        a = 1.0 + 2.0 * c * xy + c * y2
        b = 1.0 - c * x2
        den = max(1.0 + 2.0 * c * xy + (c * c) * x2 * y2, _EPS)
        out.append([(a * xv + b * yv) / den for xv, yv in zip(xr, yr)])
    return out


def poincare_distance(x: Any, y: Any, c: float = 1.0) -> Any:
    """Poincare geodesic distance via the numerically stable acosh closed form."""
    if HAS_NUMPY:
        xa = np.atleast_2d(x).astype(np.float64)
        ya = np.atleast_2d(y).astype(np.float64)
        xn2 = np.sum(xa * xa, axis=1)
        yn2 = np.sum(ya * ya, axis=1)
        d2 = np.sum((xa - ya) ** 2, axis=1)
        denom = np.maximum((1.0 - c * xn2) * (1.0 - c * yn2), 1e-9)
        arg = np.maximum(1.0 + 2.0 * c * d2 / denom, 1.0 + 1e-12)
        return (1.0 / np.sqrt(c)) * np.arccosh(arg)
    xs, ys = _broadcast_2d(_as_2d_rows(x), _as_2d_rows(y))
    inv_sqrt_c = 1.0 / math.sqrt(c)
    out: list[float] = []
    for xr, yr in zip(xs, ys):
        xn2 = _norm2(xr)
        yn2 = _norm2(yr)
        d2 = sum((xv - yv) ** 2 for xv, yv in zip(xr, yr))
        denom = max((1.0 - c * xn2) * (1.0 - c * yn2), 1e-9)
        arg = max(1.0 + 2.0 * c * d2 / denom, 1.0 + 1e-12)
        out.append(inv_sqrt_c * math.acosh(arg))
    return out


def pairwise_poincare(points: Any, c: float = 1.0) -> Any:
    """Full (n, n) symmetric matrix of Poincare geodesic distances."""
    if HAS_NUMPY:
        pts = np.atleast_2d(points).astype(np.float64)
        sq = np.sum(pts * pts, axis=1)
        d2 = sq[:, None] + sq[None, :] - 2.0 * (pts @ pts.T)
        denom = np.maximum((1.0 - c * sq[:, None]) * (1.0 - c * sq[None, :]), 1e-9)
        arg = np.maximum(1.0 + 2.0 * c * d2 / denom, 1.0 + 1e-12)
        out = (1.0 / np.sqrt(c)) * np.arccosh(arg)
        np.fill_diagonal(out, 0.0)
        return 0.5 * (out + out.T)
    rows = _as_2d_rows(points)
    n = len(rows)
    sq = [_norm2(r) for r in rows]
    inv_sqrt_c = 1.0 / math.sqrt(c)
    mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d2 = sum((a - b) ** 2 for a, b in zip(rows[i], rows[j]))
            denom = max((1.0 - c * sq[i]) * (1.0 - c * sq[j]), 1e-9)
            arg = max(1.0 + 2.0 * c * d2 / denom, 1.0 + 1e-12)
            d = inv_sqrt_c * math.acosh(arg)
            mat[i][j] = d
            mat[j][i] = d
    return mat


def exp_map0(v: Any, c: float = 1.0) -> Any:
    """Exponential map at the origin: tangent vector -> point in the ball."""
    if HAS_NUMPY:
        va = np.atleast_2d(v).astype(np.float64)
        vn = np.maximum(np.linalg.norm(va, axis=1, keepdims=True), _EPS)
        sc = np.sqrt(c)
        scale = np.tanh(sc * vn) / (sc * vn)
        return scale * va
    rows = _as_2d_rows(v)
    sc = math.sqrt(c)
    out: list[list[float]] = []
    for r in rows:
        vn = max(_norm(r), _EPS)
        scale = math.tanh(sc * vn) / (sc * vn)
        out.append([scale * val for val in r])
    return out


# ----------------------------------------------------------------------------
# Lorentz / hyperboloid model (c = 1.0)
# ----------------------------------------------------------------------------


def lorentz_product(u: Any, v: Any) -> Any:
    """Minkowski inner product <u, v>_L = -u0*v0 + sum_{i>=1} ui*vi, row-wise."""
    if HAS_NUMPY:
        ua = np.atleast_2d(u).astype(np.float64)
        va = np.atleast_2d(v).astype(np.float64)
        return -ua[:, 0] * va[:, 0] + np.sum(ua[:, 1:] * va[:, 1:], axis=1)
    us, vs = _broadcast_2d(_as_2d_rows(u), _as_2d_rows(v))
    return [-ur[0] * vr[0] + _dot(ur[1:], vr[1:]) for ur, vr in zip(us, vs)]


def lorentz_dist(u: Any, v: Any) -> Any:
    """Lorentz geodesic distance arcosh(-<u, v>_L)."""
    if HAS_NUMPY:
        inner = -lorentz_product(u, v)
        return np.arccosh(np.maximum(inner, 1.0))
    prods = lorentz_product(u, v)
    return [math.acosh(max(-p, 1.0)) for p in prods]


def poincare_to_lorentz(p: Any) -> Any:
    """Poincare ball (d) -> Lorentz hyperboloid (d+1) at c = 1.0."""
    if HAS_NUMPY:
        pa = np.atleast_2d(p).astype(np.float64)
        p2 = np.sum(pa * pa, axis=1, keepdims=True)
        denom = np.maximum(1.0 - p2, 1e-12)
        x0 = (1.0 + p2) / denom
        rest = 2.0 * pa / denom
        return np.concatenate([x0, rest], axis=1)
    rows = _as_2d_rows(p)
    out: list[list[float]] = []
    for r in rows:
        p2 = _norm2(r)
        denom = max(1.0 - p2, 1e-12)
        x0 = (1.0 + p2) / denom
        out.append([x0] + [(2.0 * v) / denom for v in r])
    return out


def lorentz_to_poincare(x: Any) -> Any:
    """Lorentz hyperboloid (d+1) -> Poincare ball (d) at c = 1.0."""
    if HAS_NUMPY:
        xa = np.atleast_2d(x).astype(np.float64)
        denom = np.maximum(1.0 + xa[:, [0]], 1e-12)
        return xa[:, 1:] / denom
    rows = _as_2d_rows(x)
    out: list[list[float]] = []
    for r in rows:
        denom = max(1.0 + r[0], 1e-12)
        out.append([v / denom for v in r[1:]])
    return out


def lorentz_geodesic(u: Any, v: Any, t: Any) -> Any:
    """Point at arc-length fraction `t` of the Lorentz geodesic from `u` to `v`."""
    if HAS_NUMPY:
        ua = np.atleast_2d(u).astype(np.float64)
        va = np.atleast_2d(v).astype(np.float64)
        ta = np.atleast_1d(t).astype(np.float64)
        d = np.maximum(lorentz_dist(ua, va), _EPS)
        t_col = ta[:, None] if ta.ndim == 1 and ta.shape[0] == ua.shape[0] else ta.reshape(-1, 1)
        sinh_d = np.sinh(d)
        a = np.sinh((1.0 - t_col[:, 0]) * d) / sinh_d
        b = np.sinh(t_col[:, 0] * d) / sinh_d
        return a[:, None] * ua + b[:, None] * va
    us, vs = _broadcast_2d(_as_2d_rows(u), _as_2d_rows(v))
    ts = [float(t)] * len(us) if isinstance(t, (int, float)) else [float(val) for val in t]
    if len(ts) == 1 and len(us) > 1:
        ts = ts * len(us)
    ds = lorentz_dist(us, vs)
    out: list[list[float]] = []
    for ur, vr, d, tv in zip(us, vs, ds, ts):
        dg = max(d, _EPS)
        sd = math.sinh(dg)
        a = math.sinh((1.0 - tv) * dg) / sd
        b = math.sinh(tv * dg) / sd
        out.append([a * xu + b * xv for xu, xv in zip(ur, vr)])
    return out


# ----------------------------------------------------------------------------
# Klein model (equidistant Einstein gyromidpoint)
# ----------------------------------------------------------------------------


def poincare_to_klein(p: Any, c: float = 1.0) -> Any:
    """Poincare ball -> Klein model: x_K = 2x / (1 + c*||x||^2)."""
    if HAS_NUMPY:
        pa = np.atleast_2d(p).astype(np.float64)
        p2 = np.sum(pa * pa, axis=1, keepdims=True)
        return 2.0 * pa / np.maximum(1.0 + c * p2, _EPS)
    rows = _as_2d_rows(p)
    out: list[list[float]] = []
    for r in rows:
        denom = max(1.0 + c * _norm2(r), _EPS)
        out.append([(2.0 * v) / denom for v in r])
    return out


def klein_to_poincare(k: Any, c: float = 1.0) -> Any:
    """Klein model -> Poincare ball: x_P = x / (1 + sqrt(1 - c*||x||^2))."""
    if HAS_NUMPY:
        ka = np.atleast_2d(k).astype(np.float64)
        k2 = np.sum(ka * ka, axis=1, keepdims=True)
        root = np.sqrt(np.maximum(1.0 - c * k2, _EPS))
        return ka / np.maximum(1.0 + root, _EPS)
    rows = _as_2d_rows(k)
    out: list[list[float]] = []
    for r in rows:
        root = math.sqrt(max(1.0 - c * _norm2(r), _EPS))
        denom = max(1.0 + root, _EPS)
        out.append([v / denom for v in r])
    return out


def klein_gyromidpoint(x_k: Any, y_k: Any, c: float = 1.0) -> Any:
    """Einstein gyromidpoint in Klein coordinates (equidistant hyperbolic midpoint)."""
    if HAS_NUMPY:
        xa = np.atleast_2d(x_k).astype(np.float64)
        ya = np.atleast_2d(y_k).astype(np.float64)
        gx = 1.0 / np.sqrt(np.maximum(1.0 - c * np.sum(xa * xa, axis=1, keepdims=True), _EPS))
        gy = 1.0 / np.sqrt(np.maximum(1.0 - c * np.sum(ya * ya, axis=1, keepdims=True), _EPS))
        return (gx * xa + gy * ya) / (gx + gy)
    xs, ys = _broadcast_2d(_as_2d_rows(x_k), _as_2d_rows(y_k))
    out: list[list[float]] = []
    for xr, yr in zip(xs, ys):
        gx = 1.0 / math.sqrt(max(1.0 - c * _norm2(xr), _EPS))
        gy = 1.0 / math.sqrt(max(1.0 - c * _norm2(yr), _EPS))
        denom = gx + gy
        out.append([(gx * xv + gy * yv) / denom for xv, yv in zip(xr, yr)])
    return out


def poincare_midpoint(x_p: Any, y_p: Any, c: float = 1.0) -> Any:
    """Equidistant hyperbolic midpoint of two Poincare points via Klein gyromidpoint."""
    xk = poincare_to_klein(x_p, c=c)
    yk = poincare_to_klein(y_p, c=c)
    mk = klein_gyromidpoint(xk, yk, c=c)
    return klein_to_poincare(mk, c=c)


# ----------------------------------------------------------------------------
# Product manifold H^p x R^q (c = 1.0 Lorentz factor x Euclidean factor)
# ----------------------------------------------------------------------------


def product_distance(uh: Any, ue: Any, vh: Any, ve: Any) -> Any:
    """Product-manifold distance: sqrt(d_H(uh, vh)^2 + ||ue - ve||^2)."""
    dh = lorentz_dist(uh, vh)
    if HAS_NUMPY:
        uea = np.atleast_2d(ue).astype(np.float64)
        vea = np.atleast_2d(ve).astype(np.float64)
        de = np.linalg.norm(uea - vea, axis=1)
        return np.sqrt(dh * dh + de * de)
    ues, ves = _broadcast_2d(_as_2d_rows(ue), _as_2d_rows(ve))
    out: list[float] = []
    for dhi, uer, ver in zip(dh, ues, ves):
        de2 = sum((a - b) ** 2 for a, b in zip(uer, ver))
        out.append(math.sqrt(dhi * dhi + de2))
    return out


def product_geodesic(uh: Any, ue: Any, vh: Any, ve: Any, t: Any) -> tuple[Any, Any]:
    """Point at arc-length fraction `t` along the H^p x R^q product geodesic."""
    gamma_h = lorentz_geodesic(uh, vh, t)
    if HAS_NUMPY:
        uea = np.atleast_2d(ue).astype(np.float64)
        vea = np.atleast_2d(ve).astype(np.float64)
        t_col = np.atleast_1d(t).astype(np.float64).reshape(-1, 1)
        gamma_e = (1.0 - t_col) * uea + t_col * vea
        return gamma_h, gamma_e
    ues, ves = _broadcast_2d(_as_2d_rows(ue), _as_2d_rows(ve))
    ts = [float(t)] * len(ues) if isinstance(t, (int, float)) else [float(val) for val in t]
    if len(ts) == 1 and len(ues) > 1:
        ts = ts * len(ues)
    gamma_e = [
        [(1.0 - tv) * a + tv * b for a, b in zip(uer, ver)]
        for uer, ver, tv in zip(ues, ves, ts)
    ]
    return gamma_h, gamma_e


def product_midpoint(uh: Any, ue: Any, vh: Any, ve: Any) -> tuple[Any, Any]:
    """Equidistant product-manifold midpoint (t = 1/2)."""
    uh_p = lorentz_to_poincare(uh)
    vh_p = lorentz_to_poincare(vh)
    mid_h_p = poincare_midpoint(uh_p, vh_p, c=1.0)
    mid_h = poincare_to_lorentz(mid_h_p)
    if HAS_NUMPY:
        uea = np.atleast_2d(ue).astype(np.float64)
        vea = np.atleast_2d(ve).astype(np.float64)
        mid_e = 0.5 * (uea + vea)
        return mid_h, mid_e
    ues, ves = _broadcast_2d(_as_2d_rows(ue), _as_2d_rows(ve))
    mid_e = [[0.5 * (a + b) for a, b in zip(uer, ver)] for uer, ver in zip(ues, ves)]
    return mid_h, mid_e
