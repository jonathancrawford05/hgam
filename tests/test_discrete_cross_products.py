"""The chunked dense ``X'WX`` / ``X'Wz`` of a discrete fit from its compact design (0.2 slice 3c, step 1a).

:meth:`~hgam.frontend.discrete_design.CompactDesign.cross_products` is hgam's substitution for ``XWXd`` /
``XWyd`` (Jonathan's option (d) on PR #89): it gathers the dense rows of one block of data rows at a time
from the compact design and accumulates the BLAS products. It is held to the dense products ``bam_fitd``
formed from the n-row model matrix before this step (``_weighted_cross_products``) at 1e-12 relative, since
only the summation order changes, and the exit fit through it to the dense-path fit. The fit's key results
against mgcv stay held by ``tests/test_bam_discrete_fixtures.py`` and ``tests/test_exit.py``, which now run
this path.
"""

import dataclasses

import numpy as np
import pytest
from test_discrete_design import _load
from test_discrete_ops import HGAM_FORMULA

import hgam
import hgam.frontend.bam_fit as bam_fit
from hgam.errors import HgamValidationError
from hgam.frontend.api import Factor
from hgam.frontend.bam_fitd import _weighted_cross_products, bam_fitd
from hgam.frontend.discrete_design import CompactDesign

ROUNDING = 1e-12


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / np.max(np.abs(np.asarray(b))))


def _exit_fit(compact: bool) -> tuple[object, dict[str, object]]:
    """The exit fit through ``hgam.bam``, with the dense design and compact design ``bam_fitd`` received."""
    ref, rows = _load("xbd_exit_formula"), _load("bam_discrete_exit_formula")
    data: dict[str, object] = {}
    for name in rows["data"][0]:
        if name == "p":
            continue
        values = [r[name] for r in rows["data"]]
        data[name] = (
            Factor(values, ref["levels"][name]) if name in ref["levels"] else np.asarray(values, float)
        )
    seen: dict[str, object] = {}

    def capture(x, penalty_blocks, y, family, **kwargs):
        seen.update(x=x, y=y, family=family, penalty_blocks=penalty_blocks, **kwargs)
        return bam_fitd(x, penalty_blocks, y, family, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bam_fit, "bam_fitd", capture)
        if not compact:
            mp.setattr(bam_fit, "_compact_or_none", lambda *args: None)
        fit = hgam.bam(
            HGAM_FORMULA,
            data=data,
            family="binomial",
            link="cloglog",
            weights="ExposCnt",
            knots=rows["knots"],
            discrete=True,
            select=True,
        )
    return fit, seen


@pytest.fixture(scope="module")
def exit_fits():
    return _exit_fit(compact=True), _exit_fit(compact=False)


def test_dense_rows_are_the_model_matrix(exit_fits, margin):
    (_, seen), _ = exit_fits
    cd, x = seen["compact"], seen["x"]
    assert isinstance(cd, CompactDesign)
    assert cd.drop is None and cd.width == x.shape[1]
    diff = _rel(cd.dense_rows(slice(None)), x)
    margin(
        "chunked X'WX", "dense rows from compact design vs X, max rel", diff, "1e-12 rel", "xbd_exit_formula"
    )
    assert diff < ROUNDING
    # A block of rows is the same rows of the full gather.
    np.testing.assert_array_equal(cd.dense_rows(slice(100, 250)), cd.dense_rows(slice(None))[100:250])


def test_cross_products_are_the_dense_products(exit_fits, margin):
    (_, seen), _ = exit_fits
    cd, x = seen["compact"], seen["x"]
    rng = np.random.default_rng(3)
    positive = rng.uniform(0.1, 2.0, size=x.shape[0])
    mixed = positive.copy()
    mixed[::7] *= -1.0  # a negative weight takes the general product instead of dsyrk
    wz = rng.normal(size=x.shape[0])
    for w in (positive, mixed):
        xx_ref, xy_ref = _weighted_cross_products(x, w, wz)
        # The default block (all 4000 rows at once) and blocks of 997 rows, so the last block is short.
        for block_bytes in (None, 997 * 8 * cd.width):
            kwargs = {} if block_bytes is None else {"block_bytes": block_bytes}
            xx, xy = cd.cross_products(w, wz, **kwargs)
            if w is positive:  # dsyrk's triangle, mirrored
                np.testing.assert_array_equal(xx, xx.T)
            diff, diff_y = _rel(xx, xx_ref), _rel(xy, xy_ref)
            margin("chunked X'WX", "X'WX vs dense, max rel", diff, "1e-12 rel", "xbd_exit_formula")
            margin("chunked X'WX", "X'Wz vs dense, max rel", diff_y, "1e-12 rel", "xbd_exit_formula")
            assert diff < ROUNDING
            assert diff_y < ROUNDING


def test_dense_rows_into_a_buffer(exit_fits):
    (_, seen), _ = exit_fits
    cd = seen["compact"]
    buf = np.full((cd.width, 300), np.nan)
    np.testing.assert_array_equal(cd.dense_rows(slice(10, 210), out=buf), cd.dense_rows(slice(10, 210)))
    with pytest.raises(ValueError, match="dense_rows: out"):
        cd.dense_rows(slice(0, 301), out=buf)


def test_drop_removes_the_pivoted_columns(exit_fits):
    (_, seen), _ = exit_fits
    cd, x = seen["compact"], seen["x"]
    dropped = np.array([3, 40, 131])
    reduced = dataclasses.replace(cd, drop=dropped)
    assert reduced.width == x.shape[1] - 3
    x_kept = np.delete(x, dropped, axis=1)
    assert _rel(reduced.dense_rows(slice(None)), x_kept) < ROUNDING
    w = np.linspace(0.5, 1.5, x.shape[0])
    xx, xy = reduced.cross_products(w, w * seen["y"])
    xx_ref, xy_ref = _weighted_cross_products(x_kept, w, w * seen["y"])
    assert _rel(xx, xx_ref) < ROUNDING
    assert _rel(xy, xy_ref) < ROUNDING


FIT_TOL = 1e-6
"""The fit is iterative: bam_fitd stops at a relative deviance change of 1e-7, and with select=TRUE some
smoothing parameters sit on a flat REML ridge, so rounding-level differences in X'WX move log sp by about 1e-4
and eta by about 1e-8 (measured 1.4e-8, coefficients 1.0e-8 relative, the same 34 iterations). 1e-6 is a
hundred times that and a thousand times inside the 1e-3 eta gate."""


def test_the_exit_fit_through_the_compact_design_is_the_dense_fit(exit_fits, margin):
    (fit, seen), (dense_fit, dense_seen) = exit_fits
    assert seen["compact"] is not None and dense_seen.get("compact") is None
    assert fit.n_iterations == dense_fit.n_iterations
    diff_eta = float(np.max(np.abs(fit.eta - dense_fit.eta)))
    diff_coef = _rel(fit.coef, dense_fit.coef)
    margin("chunked X'WX", "exit fit eta, compact vs dense path, max abs", diff_eta, "1e-3 abs", "exit")
    margin("chunked X'WX", "exit fit coef, compact vs dense path, max rel", diff_coef, "1e-6 rel", "exit")
    assert diff_eta < FIT_TOL
    assert diff_coef < FIT_TOL


def test_bam_fitd_refuses_a_compact_design_of_another_shape(exit_fits):
    (_, seen), _ = exit_fits
    cd = dataclasses.replace(seen["compact"], drop=np.array([0]))
    with pytest.raises(HgamValidationError, match="compact design has"):
        bam_fitd(seen["x"], seen["penalty_blocks"], seen["y"], seen["family"], compact=cd)
