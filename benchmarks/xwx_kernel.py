"""Measure a compiled ``XWXd`` kernel against the chunked products (0.2 slice 3c, step 2).

Usage: ``python benchmarks/xwx_kernel.py --n N [--integer] [--threads T] [--repeats R] [--skip-numpy]
[--reduce]``

A measurement prototype, not part of hgam. It needs Numba, which is **not** an hgam dependency
(``uv pip install numba`` into the environment first; whether a kernel ships, and behind which optional extra,
is Jonathan's question on the step 2 pull request). Finding 0003, "Slice 3c, step 2: a compiled kernel",
records its output.

mgcv counterpart followed: ``XWXd0`` / ``XWXijs`` / ``XWyd`` (discrete.c, mgcv 1.9-4). The branches, the
``rfac`` / ``alpha`` cost rules and the BLAS products are those of :func:`hgam.engine.discrete_ops._xwx_ij`;
what changes is the O(n) work. :func:`~hgam.engine.discrete_ops.xwxd` makes a few NumPy passes over all n rows
for every sub-block ``(r, c)`` of a term pair (about 210 sub-blocks on the exit model); here one compiled loop
over the rows per term pair accumulates ``Wbar`` for all of the pair's sub-blocks at once, as mgcv's C loop
does. With ``--threads T > 1`` the term-pair blocks run on ``T`` threads (the kernels release the GIL), as
``XWXd0`` runs them under OpenMP. ``--reduce`` first sums ``w`` and ``w z`` over the distinct rows of the
referenced index columns (Q1 option (a) on the step 2 pull request) and runs the kernel on those rows.

Prints one Markdown row per route: first call (includes JIT compilation on a cold Numba cache), median of
``R`` more, and the largest difference from ``chunked`` relative to its largest entry. Time with
``OPENBLAS_NUM_THREADS`` equal to ``--threads``.
"""

import argparse
import dataclasses
import importlib.util
import statistics
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from hgam.engine.discrete_ops import _check_compact, _lead_columns, xwxd, xwyd, ztb

try:
    from numba import njit
except ImportError as err:  # pragma: no cover - a measurement script
    raise SystemExit("benchmarks/xwx_kernel.py needs Numba: uv pip install numba") from err

_spec = importlib.util.spec_from_file_location("xwx_paths", Path(__file__).resolve().parent / "xwx_paths.py")
assert _spec is not None and _spec.loader is not None
xwx_paths = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xwx_paths)


@njit(cache=True, nogil=True)
def acc_diag(K: Any, w: Any, L: Any, m: int) -> Any:
    """``i == j``: the diagonal ``Wbar`` of every sub-block ``r <= c``, one pass over the rows."""
    n, rt = L.shape
    out = np.zeros((m, rt, rt))
    for q in range(n):
        a = K[q]
        for r in range(rt):
            wr = w[q] * L[q, r]
            for c in range(r, rt):
                out[a, r, c] += wr * L[q, c]
    return out


@njit(cache=True, nogil=True)
def acc_dense(Ki: Any, Kj: Any, w: Any, Li: Any, Lj: Any, mim: int, mjm: int) -> Any:
    """``n > m_i m_j``: dense ``Wbar`` of every sub-block, one pass over the rows."""
    n, rt = Li.shape
    ct = Lj.shape[1]
    out = np.zeros((mim, mjm, rt, ct))
    for q in range(n):
        a, b = Ki[q], Kj[q]
        for r in range(rt):
            wr = w[q] * Li[q, r]
            for c in range(ct):
                out[a, b, r, c] += wr * Lj[q, c]
    return out


@njit(cache=True, nogil=True)
def acc_sparse(inv: Any, w: Any, Li: Any, Lj: Any, npairs: int) -> Any:
    """Otherwise: ``Wbar`` on the unique index pairs (``indReduce``'s sum), every sub-block, one pass."""
    n, rt = Li.shape
    ct = Lj.shape[1]
    out = np.zeros((npairs, rt, ct))
    for q in range(n):
        e = inv[q]
        for r in range(rt):
            wr = w[q] * Li[q, r]
            for c in range(ct):
                out[e, r, c] += wr * Lj[q, c]
    return out


@njit(cache=True, nogil=True)
def sparse_mult(rows: Any, cols: Any, vals: Any, Xo: Any, m: int) -> Any:
    """``Wbar Xo`` over the unique pairs ``(rows[e], cols[e])``: ``indReduce``'s product."""
    out = np.zeros((m, Xo.shape[1]))
    for e in range(vals.size):
        a, b, v = rows[e], cols[e], vals[e]
        for t in range(Xo.shape[1]):
            out[a, t] += v * Xo[b, t]
    return out


@njit(cache=True, nogil=True)
def acc_xty(K: Any, wy: Any, L: Any, m: int) -> Any:
    """``singleXty`` / ``tensorXty``'s sums for every lead column of a term, one pass."""
    n, rt = L.shape
    out = np.zeros((m, rt))
    for q in range(n):
        a = K[q]
        for r in range(rt):
            out[a, r] += wy[q] * L[q, r]
    return out


class Prepared:
    """What depends on ``k`` only, built once per fit: each term's lead columns as an n x rt matrix, the index
    columns, and each index-column pair's unique pairs (filled on first use)."""

    def __init__(self, cd: Any) -> None:
        Xs, k, ks, vs, pt, width = _check_compact("xwx_kernel", cd.X, cd.k, cd.ks, cd.ts, cd.dt, cd.v, cd.qc)
        self.Xs, self.ks, self.vs, self.pt, self.width = Xs, ks, vs, pt, width
        self.ts, self.dt, self.qc = list(cd.ts), list(cd.dt), list(cd.qc)
        self.n = k.shape[0]
        self.kcols = [np.ascontiguousarray(k[:, c]) for c in range(k.shape[1])]
        self.leads = [
            np.ascontiguousarray(np.column_stack(_lead_columns(Xs, k, ks, t0, d)))
            if d > 1
            else np.ones((self.n, 1))
            for t0, d in zip(self.ts, self.dt, strict=True)
        ]
        self.pairs: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def pair(self, ca: int, cb: int, mb: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if (ca, cb) not in self.pairs:
            key = self.kcols[ca].astype(np.int64) * mb + self.kcols[cb]
            uniq, inv = np.unique(key, return_inverse=True)
            a, b = np.divmod(uniq, mb)
            self.pairs[(ca, cb)] = (inv.reshape(-1).astype(np.int64), a, b)
        return self.pairs[(ca, cb)]


def xwx_ij(P: Prepared, w: np.ndarray, i: int, j: int) -> np.ndarray:
    """``XWXijs``'s block for terms ``i <= j``, unconstrained; branches as in ``_xwx_ij``."""
    Xs, ks, ts, dt, n = P.Xs, P.ks, P.ts, P.dt, P.n
    im, jm = ts[i] + dt[i] - 1, ts[j] + dt[j] - 1
    Xi, Xj = Xs[im], Xs[jm]
    mim, mjm = Xi.shape[0], Xj.shape[0]
    pim, pjm = Xi.shape[1], Xj.shape[1]
    ci, cj = int(ks[im, 0]), int(ks[jm, 0])
    Ki, Kj = P.kcols[ci], P.kcols[cj]
    if dt[i] == 1 and dt[j] == 1 and Xs[ts[i]].shape[0] == n and Xs[ts[j]].shape[0] == n:
        return (Xi[Ki] * w[:, None]).T @ Xj[Kj]
    Li, Lj = P.leads[i], P.leads[j]
    rt, ct = Li.shape[1], Lj.shape[1]
    out = np.zeros((rt * pim, ct * pjm))
    if i == j:
        wb = acc_diag(Ki, w, Li, mim)
        for r in range(rt):
            for c in range(r, rt):
                blk = Xi.T @ (wb[:, r, c][:, None] * Xi)
                out[r * pim : (r + 1) * pim, c * pim : (c + 1) * pim] = blk
                out[c * pim : (c + 1) * pim, r * pim : (r + 1) * pim] = blk.T
        return out
    acc_w = n > mim * mjm
    if acc_w:
        rfac = not (pim * mim * mjm + pim * pjm * mjm > mim * mjm * pjm + pim * pjm * mim)
        W4 = acc_dense(Ki, Kj, w, Li, Lj, mim, mjm)
    else:
        alpha = (2 if dt[i] > 1 else 1) + (1 if dt[j] > 1 else 0) + 1
        rfac = not (alpha * n * pim + mjm * pim * pjm < alpha * n * pjm + mim * pim * pjm)
        if mim == n:
            rfac = False
        elif mjm == n:
            rfac = True
        inv, pa, pb = P.pair(ci, cj, mjm)
        V = acc_sparse(inv, w, Li, Lj, pa.size)
    for r in range(rt):
        for c in range(ct):
            if acc_w:
                Wbar = W4[:, :, r, c]
                blk = Xi.T @ (Wbar @ Xj) if rfac else (Wbar.T @ Xi).T @ Xj
            else:
                vals = np.ascontiguousarray(V[:, r, c])
                if rfac:
                    blk = Xi.T @ sparse_mult(pa, pb, vals, Xj, mim)
                else:
                    blk = sparse_mult(pb, pa, vals, Xi, mjm).T @ Xj
            out[r * pim : (r + 1) * pim, c * pjm : (c + 1) * pjm] = blk
    return out


def kernel_xwxd(P: Prepared, w: np.ndarray, threads: int) -> np.ndarray:
    """``XWXd0``: every term pair's block, constrained by ``Z'`` / ``Z``, on ``threads`` threads."""
    nt = len(P.ts)
    jobs = [(r, c) for r in range(nt) for c in range(r, nt)]

    def one(rc: tuple[int, int]) -> np.ndarray:
        r, c = rc
        blk = xwx_ij(P, w, r, c)
        if P.dt[r] > 1 and P.qc[r] != 0:
            blk = ztb(blk, P.vs[r], int(P.qc[r]), P.pt[r])
        if P.dt[c] > 1 and P.qc[c] != 0:
            blk = ztb(blk.T, P.vs[c], int(P.qc[c]), P.pt[c]).T
        return blk

    if threads > 1:
        with ThreadPoolExecutor(threads) as ex:
            blocks = list(ex.map(one, jobs))
    else:
        blocks = [one(rc) for rc in jobs]
    start = np.concatenate(([0], np.cumsum(P.width)))
    out = np.zeros((int(start[-1]), int(start[-1])))
    for (r, c), blk in zip(jobs, blocks, strict=True):
        out[start[r] : start[r + 1], start[c] : start[c + 1]] = blk
        out[start[c] : start[c + 1], start[r] : start[r + 1]] = blk.T
    return out


def kernel_xwyd(P: Prepared, w: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``XWyd``: each term's ``X' W y``, one pass per term."""
    wy = w * y
    parts = []
    for i in range(len(P.ts)):
        last = P.ts[i] + P.dt[i] - 1
        Xm = P.Xs[last]
        t = acc_xty(P.kcols[int(P.ks[last, 0])], wy, P.leads[i], Xm.shape[0])
        xy0 = (Xm.T @ t).T.reshape(-1)  # sub-block r is Xm' t[:, r]
        if P.dt[i] > 1 and P.qc[i] != 0:
            xy0 = ztb(xy0, P.vs[i], int(P.qc[i]), P.pt[i])
        parts.append(xy0)
    return np.concatenate(parts)


def timed(f: Callable[[], tuple[np.ndarray, np.ndarray]], repeats: int) -> tuple[Any, float, float]:
    t0 = time.perf_counter()
    out = f()
    first = time.perf_counter() - t0
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = f()
        times.append(time.perf_counter() - t0)
    return out, first, statistics.median(times) if times else first


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--integer", action="store_true", help="whole-year AttdAge and PolYear")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--skip-numpy", action="store_true", help="skip the NumPy xwxd (46 s at 10^7)")
    parser.add_argument("--reduce", action="store_true", help="also time the kernel on the distinct rows")
    args = parser.parse_args(argv)
    cd = xwx_paths.design(args.n, args.integer)
    n = cd.k.shape[0]
    rng = np.random.default_rng(1)
    w, wz = rng.uniform(0.5, 2.0, n), rng.normal(size=n)
    t0 = time.perf_counter()
    P = Prepared(cd)
    prep = time.perf_counter() - t0
    routes: list[tuple[str, Callable[[], tuple[np.ndarray, np.ndarray]]]] = [
        ("chunked", lambda: cd.cross_products(w, wz))
    ]
    if not args.skip_numpy:
        pairs: dict[Any, Any] = {}
        routes.append(
            (
                "xwxd (NumPy)",
                lambda: (
                    xwxd(cd.X, w, cd.k, cd.ks, cd.ts, cd.dt, cd.v, cd.qc, cache=pairs),
                    xwyd(cd.X, w, wz / w, cd.k, cd.ks, cd.ts, cd.dt, cd.v, cd.qc),
                ),
            )
        )
    routes.append(("xwxd (kernel)", lambda: (kernel_xwxd(P, w, args.threads), kernel_xwyd(P, w, wz / w))))
    if args.reduce:
        first, inverse = xwx_paths.unique_rows(cd)
        m = first.size
        Pr = Prepared(dataclasses.replace(cd, k=cd.k[first]))

        def reduced_kernel() -> tuple[np.ndarray, np.ndarray]:
            wu = np.bincount(inverse, weights=w, minlength=m)
            wzu = np.bincount(inverse, weights=wz, minlength=m)
            return kernel_xwxd(Pr, wu, args.threads), kernel_xwyd(Pr, wu, wzu / wu)

        routes.append(("reduced + kernel", reduced_kernel))
    frame = "integer" if args.integer else "synthetic"
    print(f"{frame} frame, n = {n}, {args.threads} thread(s); kernel set-up (lead columns) {prep:.2f} s")
    print("| route | first call (s) | median (s) | X'WX diff | X'Wz diff |")
    print("|---|---|---|---|---|")
    ref = None
    for name, f in routes:
        (xx, xy), t_first, t_med = timed(f, args.repeats)
        if ref is None:
            ref = (xx, xy)
        dx = np.abs(xx - ref[0]).max() / np.abs(ref[0]).max()
        dy = np.abs(xy - ref[1]).max() / np.abs(ref[1]).max()
        print(f"| {name} | {t_first:.3f} | {t_med:.3f} | {dx:.1e} | {dy:.1e} |", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
