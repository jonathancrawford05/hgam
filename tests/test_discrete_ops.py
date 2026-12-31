"""``xbd``, X beta from a discrete fit's compact design, held to ``mgcv:::Xbd`` (misc.r, discrete.c).

``make_fixtures.R`` section 52 records ``bam(..., discrete = TRUE, fit = FALSE)``'s ``Xd``, ``kd``, ``ks``,
``ts``, ``dt``, ``v``, ``qc``, ``drop`` and ``lpip`` and ``Xbd`` on them: 52a on the exit fit (single
matrices, parametric and by-variable tensors, the sz terms' Kronecker sum-to-zero constraint ``qc = -1``),
52b on a small fit with a te (Householder constraint ``qc = 1``), factor-by s and te terms and mgcv's own
``drop``. Gate: deterministic pieces, 1e-8 relative. The exit fit's product is also held to hgam's dense
``X @ beta``."""

import numpy as np
import pytest

import hgam
from hgam.engine.discrete_ops import _XB_ROWS, xbd, zb
from hgam.errors import HgamNotImplementedError, HgamValidationError
from hgam.frontend.api import Factor

HGAM_FORMULA = (
    "DthCnt / ExposCnt ~ FaceSize + Smoke + FaceSize:Smoke"
    " + s(AttdAge, k=13, bs='cr') + s(PolYear, k=6, bs='cr')"
    " + ti(AttdAge, PolYear, k=c(13, 6), bs='cr')"
    " + s(FaceSize, AttdAge, bs='sz', k=13, xt=list(bs='cr'))"
    " + s(Smoke, AttdAge, bs='sz', k=13, xt=list(bs='cr'))"
    " + s(FaceSize, PolYear, bs='sz', k=6, xt=list(bs='cr'))"
    " + s(Smoke, PolYear, bs='sz', k=6, xt=list(bs='cr'))"
    " + s(AttdAge, by=StudyYear_C, k=13, bs='cr')"
)
GATE = 1e-8


def _rel(x, y) -> float:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    return float(np.max(np.abs(x - y)) / np.max(np.abs(y)))


def _inputs(ref: dict) -> dict:
    """The fixture's compact design, with mgcv's 1-based indices made 0-based."""
    return {
        "X": [np.asarray(m, dtype=np.float64).reshape(len(m), -1) for m in ref["Xd"]],
        "k": np.asarray(ref["kd"], dtype=np.intp) - 1,
        "ks": np.asarray(ref["ks"], dtype=np.intp) - 1,
        "ts": [t - 1 for t in ref["ts"]],
        "dt": ref["dt"],
        "v": ref["v"],
        "qc": ref["qc"],
        "lpip": [np.asarray(ix, dtype=np.intp) - 1 for ix in ref["lpip"]],
    }


def _drop(ref: dict) -> np.ndarray | None:
    return np.asarray(ref["drop"], dtype=np.intp) - 1 if "drop" in ref else None


@pytest.mark.parametrize("name", ["xbd_exit_formula", "xbd_te_factor_by"])
def test_xbd_meets_the_gate(name, load_fixture, margin):
    ref = load_fixture(name)
    a = _inputs(ref)
    lt = [t - 1 for t in ref["lt"]]
    assert len(ref["xb"]) == a["k"].shape[0]

    diff = _rel(xbd(beta=ref["beta"], drop=_drop(ref), **a), ref["xb"])
    margin("xbd", "X beta, max rel", diff, "1e-8 rel", name)
    assert diff < GATE

    # lt with lpip: beta is re-ordered and truncated to the selected terms, as misc.r's Xbd does ...
    diff_lt = _rel(xbd(beta=ref["beta"], drop=_drop(ref), lt=lt, **a), ref["xb_lt"])
    margin("xbd", "X beta over lt, max rel", diff_lt, "1e-8 rel", name)
    assert diff_lt < GATE
    # ... and without lpip, beta is taken as already laid out that way (the C code's assumption).
    a["lpip"] = None
    assert _rel(xbd(beta=ref["beta_lt"], lt=lt, **a), ref["xb_lt"]) < GATE


@pytest.mark.parametrize("extra", [-1, 0, 1])
def test_xbd_does_not_depend_on_the_blocks_of_rows(extra, load_fixture):
    """The fixtures fit in one of ``tensor_xb``'s blocks. The same rows repeated over two full blocks, one row
    less and one more, give each row the same bits."""
    ref = load_fixture("xbd_te_factor_by")
    a = _inputs(ref)
    one = xbd(beta=ref["beta"], drop=_drop(ref), **a)
    rows = np.arange(2 * _XB_ROWS + extra) % one.size
    a["k"] = a["k"][rows]
    assert np.array_equal(xbd(beta=ref["beta"], drop=_drop(ref), **a), one[rows])


def test_xbd_reaches_every_constraint_type(load_fixture):
    exit_ref, small = load_fixture("xbd_exit_formula"), load_fixture("xbd_te_factor_by")
    qc = set(exit_ref["qc"]) | set(small["qc"])
    assert qc == {-1, 0, 1}
    assert max(small["dt"]) == 3 and len(small["drop"]) > 0


def test_xbd_with_a_matrix_beta(load_fixture, margin):
    ref = load_fixture("xbd_exit_formula")
    out = xbd(beta=np.asarray(ref["beta_matrix"], dtype=np.float64), **_inputs(ref))
    assert out.shape == (len(ref["xb"]), 2)
    diff = _rel(out, ref["xb_matrix"])
    margin("xbd", "X B (two columns), max rel", diff, "1e-8 rel", "xbd_exit_formula")
    assert diff < GATE


def test_xbd_agrees_with_hgams_dense_design_on_the_exit_fit(load_fixture, margin):
    """hgam's fit uses the n-row model matrix at the discretised rows; xbd on mgcv's compact design with
    hgam's coefficients gives the same product. The factor levels are mgcv's, so the gauge is the same."""
    ref, rows = load_fixture("xbd_exit_formula"), load_fixture("bam_discrete_exit_formula")
    data: dict[str, object] = {}
    for name in rows["data"][0]:
        if name == "p":
            continue
        values = [r[name] for r in rows["data"]]
        if name in ref["levels"]:
            data[name] = Factor(values, ref["levels"][name])
        else:
            data[name] = np.asarray(values, dtype=np.float64)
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
    diff = _rel(xbd(beta=fit.coef, **_inputs(ref)), fit.eta)
    margin("xbd", "vs hgam dense X @ beta, max rel", diff, "1e-8 rel", "xbd_exit_formula")
    assert diff < GATE


def test_zb_maps_onto_the_constraint_null_space():
    # qc > 0: (I - vv') with its first column dropped, v a unit-norm Householder vector scaled by sqrt(2).
    rng = np.random.default_rng(0)
    u = rng.normal(size=6)
    v = np.sqrt(2.0) * u / np.linalg.norm(u)
    b = rng.normal(size=5)
    np.testing.assert_allclose(zb(b, v, 1, 6), (np.eye(6) - np.outer(v, v))[:, 1:] @ b, rtol=0, atol=1e-14)

    # qc < 0: Z = C_1 x ... x C_M x I, each C = [I; -1'] a sum-to-zero contrast (smoothCon's XZKr layout).
    def contrast(d: int) -> np.ndarray:
        return np.vstack([np.eye(d - 1), -np.ones((1, d - 1))])

    b4 = np.arange(1.0, 5.0)
    np.testing.assert_allclose(zb(b4, np.array([1.0, 3.0, 2.0]), -1, 6), np.kron(contrast(3), np.eye(2)) @ b4)
    z2 = np.kron(np.kron(contrast(3), contrast(2)), np.eye(2))
    np.testing.assert_allclose(zb(b4, np.array([2.0, 3.0, 2.0, 8.0]), -1, 12), z2 @ b4)
    np.testing.assert_array_equal(zb(b, np.zeros(0), 0, 5), b)  # qc == 0: no constraint


def test_xbd_refusals_name_what_is_missing(load_fixture):
    ref = load_fixture("xbd_te_factor_by")
    a = _inputs(ref)
    ks = a["ks"].copy()
    ks[0, 1] += 1
    with pytest.raises(HgamNotImplementedError, match="summation convention"):
        xbd(beta=ref["beta"], drop=_drop(ref), **{**a, "ks": ks})
    sparse = pytest.importorskip("scipy.sparse")
    with pytest.raises(HgamNotImplementedError, match="sXbd"):
        xbd(beta=ref["beta"], drop=_drop(ref), **{**a, "X": [sparse.csc_matrix(a["X"][0]), *a["X"][1:]]})
    with pytest.raises(HgamValidationError, match="coefficients"):
        xbd(beta=ref["beta"], **a)  # drop omitted: beta is short of the full design
    with pytest.raises(HgamValidationError, match="lt holds"):
        xbd(beta=ref["beta"], drop=_drop(ref), lt=[len(ref["ts"])], **a)
