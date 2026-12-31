"""The fit's memory at 10^7, step 2 (PLAN 0.2 item 1, finding 0003): the same values from fewer n-vectors.

Held here bit for bit against the forms they replace: ``binned_frame`` (the binned covariates read from
``discrete.mf``'s ``mf0`` and ``k``) against ``discretise_frame``; ``stack_index`` against
``np.column_stack(...).astype(np.intp)``; the in-place binomial deviance, binomial variance and cloglog link
against R's expressions as written. Every fixture test holds the fit to mgcv."""

import importlib.util
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

import hgam
import hgam.frontend.api as api
from hgam.engine import discrete_ops, gam_family
from hgam.errors import HgamValidationError
from hgam.frontend import discrete_design
from hgam.frontend.discrete import binned_frame, discrete_index, discretise_frame, stack_index
from hgam.frontend.discrete_design import distinct_rows

FORMULAS = [
    "p ~ f + t2(x, z)",
    "p ~ f + s(x, f, bs='fs', xt='cr', k=6)",
    "p ~ f + s(x, bs='cr', k=6) + s(z, bs='cr', k=6) + s(f, x, bs='sz', k=6, xt=list(bs='cr'))",
    "p ~ s(x, bs='cr', k=6) + s(z, bs='cr', k=6) + ti(x, z, bs='cr', k=c(5, 4))",
    "p ~ g + s(x, by=g, bs='cr', k=6)",
    "p ~ s(x, by=z, bs='cr', k=6)",
    "p ~ s(x, bs='cr', k=6) + s(w, bs='cr', k=6)",
]


class _Stop(Exception):
    pass


def _frame(n: int = 6000) -> dict[str, object]:
    rng = np.random.default_rng(20261206)
    return {
        "x": rng.uniform(0.0, 10.0, n),
        "z": rng.normal(0.0, 1.0, n),
        "w": rng.uniform(1.0, 5.0, n),
        "f": np.asarray(["a", "b", "c"])[rng.integers(0, 3, n)],
        "g": np.asarray(["u", "v"])[rng.integers(0, 2, n)],
        "p": rng.uniform(0.0, 1.0, n),
    }


def _captured(formula: str) -> tuple:
    seen: dict = {}

    def spy(model, data, y):
        seen.update(model=model, data=data, y=y)
        raise _Stop

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(api, "fit_engine_bam", spy)
        with pytest.raises(_Stop):
            hgam.bam(formula, _frame(), "gaussian", weights="w", discrete=True)
    return seen["model"], seen["data"], seen["y"]


@pytest.mark.parametrize("formula", FORMULAS)
def test_binned_frame_is_discretise_frames(formula: str) -> None:
    """Each covariate's value through ``k`` is ``discretise_frame``'s, bit for bit, on every term kind the
    discrete fit compresses (one-covariate margins, a jointly compressed t2, factor and numeric ``by``)."""
    model, data, y = _captured(formula)
    index = discrete_index(model, data, y)
    ours = binned_frame(model, data, index)
    ref = discretise_frame(model, data)
    assert ours.keys() == ref.keys()
    replaced = 0
    for name in ref:
        np.testing.assert_array_equal(ours[name], ref[name])
        replaced += ours[name] is not data[name]
    assert replaced >= 1  # x is binned (6000 distinct values against m = 1000)
    # only= replaces those columns alone: the prior weights here, which s(w) also compresses.
    only = binned_frame(model, data, index, only=frozenset({"w"}))
    for name in ref:
        if name == "w":
            np.testing.assert_array_equal(only[name], ref[name])
        else:
            assert only[name] is data[name]


def test_stack_index_is_column_stack() -> None:
    rng = np.random.default_rng(3)
    columns = [rng.integers(0, 50, 1000, dtype=np.int64) for _ in range(5)] + [np.zeros(1000, dtype=np.int64)]
    ref = np.column_stack(columns).astype(np.intp)
    k = stack_index(list(columns))
    assert k.dtype == np.int32 and k.flags.c_contiguous  # values fit in 32 bits, as R's integer k
    np.testing.assert_array_equal(k, ref)
    with pytest.raises(hgam.errors.HgamValidationError):
        stack_index([columns[0], columns[1][:10]])


def test_stack_index_keeps_intp_beyond_32_bits() -> None:
    """A value outside int32 keeps ``k`` as ``intp``, values unchanged."""
    columns = [np.array([0, 2**31, 5], dtype=np.int64), np.zeros(3, dtype=np.int64)]
    ref = np.column_stack(columns).astype(np.intp)
    k = stack_index(list(columns))
    assert k.dtype == np.intp
    np.testing.assert_array_equal(k, ref)


@pytest.mark.parametrize("levels", [3, 40, 5000])
def test_distinct_rows_on_int32_k(levels: int) -> None:
    """``distinct_rows`` on an int32 ``k`` (as ``stack_index`` gives) equals it on the ``intp`` copy."""
    rng = np.random.default_rng(levels + 1)
    k = np.column_stack(
        [rng.integers(0, levels, 20000) for _ in range(4)] + [np.zeros(20000, dtype=np.int64)]
    )
    ks = np.asarray([[0, 1], [1, 3], [4, 5]], dtype=np.intp)
    wide = distinct_rows(k.astype(np.intp), ks)
    narrow = distinct_rows(k.astype(np.int32), ks)
    np.testing.assert_array_equal(narrow.first, wide.first)
    np.testing.assert_array_equal(narrow.inverse, wide.inverse)


def _edge_values() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    n = 20000
    eta = np.concatenate(
        [rng.normal(0.0, 6.0, n), [-1e6, -800.0, -40.0, -30.0, -0.0, 0.0, 30.0, 40.0, 700.0, 710.0, 1e6]]
    )
    parts = [
        rng.uniform(0.0, 1.0, n // 2),
        np.zeros(n // 4),
        np.ones(n - n // 2 - n // 4),
        np.r_[0.0, 1.0, 0.5],
    ]
    y = np.concatenate(parts)
    y = np.concatenate([y, np.resize(np.r_[0.0, 1.0, 0.25], eta.size - y.size)])
    return eta, y


def test_cloglog_link_in_place_is_rs_expression() -> None:
    """``make.link("cloglog")``'s ``linkinv`` and ``mu.eta`` as R writes them."""
    eta, _ = _edge_values()
    eps = float(np.finfo(np.float64).eps)
    with np.errstate(over="ignore"):
        linkinv = np.clip(-np.expm1(-np.exp(eta)), eps, 1.0 - eps)
    e = np.exp(np.minimum(eta, 700.0))
    mu_eta = np.maximum(e * np.exp(-e), eps)
    np.testing.assert_array_equal(gam_family._cloglog_linkinv(eta), linkinv)
    np.testing.assert_array_equal(gam_family._cloglog_mu_eta(eta), mu_eta)
    eta_copy = eta.copy()
    gam_family._cloglog_linkinv(eta)
    gam_family._cloglog_mu_eta(eta)
    np.testing.assert_array_equal(eta, eta_copy)  # the input is not written


def test_binomial_deviance_in_place_is_rs_expression() -> None:
    """``binomial()$dev.resids`` and ``variance`` as written (y log(y/mu) + (1-y) log((1-y)/(1-mu))), and the
    weighted deviance's sum, bit for bit; neither ``y`` nor ``mu`` is written."""
    eta, y = _edge_values()
    rng = np.random.default_rng(5)
    wt = rng.uniform(0.0, 100.0, eta.size)
    for mu in (
        gam_family._cloglog_linkinv(eta),
        rng.uniform(0.0, 1.0, eta.size),
        np.where(rng.uniform(size=eta.size) < 0.5, 0.0, 1.0),
    ):
        m = np.clip(mu, 1e-300, 1.0 - 1e-300)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = np.where(y > 0.0, y * np.log(np.where(y > 0.0, y / m, 1.0)), 0.0)
            t0 = np.where(y < 1.0, (1.0 - y) * np.log(np.where(y < 1.0, (1.0 - y) / (1.0 - m), 1.0)), 0.0)
        terms = t1 + t0
        mu_copy, y_copy = mu.copy(), y.copy()
        ours = gam_family._binomial_deviance_terms(y, mu)
        np.testing.assert_array_equal(ours, terms)
        assert np.array_equal(np.signbit(ours), np.signbit(terms))
        np.testing.assert_array_equal(mu, mu_copy)
        np.testing.assert_array_equal(y, y_copy)
        variance = np.clip(mu * (1.0 - mu), 1e-300, None)
        np.testing.assert_array_equal(gam_family._binomial_variance(mu), variance)
        expected = float(2.0 * np.sum(wt * terms))
        assert gam_family.binomial_cloglog().deviance(y, mu, wt) == expected
        assert gam_family.binomial_logit().deviance(y, mu, wt) == expected


def _distinct_rows_by_copy(k: np.ndarray, ks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``distinct_rows`` as it was before step 2: the key built on a copy of ``k[:, cols]``."""
    cols = sorted({c for a, b in np.asarray(ks) for c in range(int(a), int(b))})
    sub = k[:, cols]
    key = np.zeros(sub.shape[0], dtype=np.int64)
    for c in sub.T:
        key = key * (int(c.max()) + 1) + c
    _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    return first[order].astype(np.intp), rank[inverse.reshape(-1)].astype(np.intp)


@pytest.mark.parametrize("levels", [3, 40, 5000])
def test_distinct_rows_without_the_copy_of_k(levels: int) -> None:
    """``distinct_rows`` builds its key in place from ``k``'s columns; ``first`` and ``inverse`` are those of
    the key built on a copy of ``k[:, cols]``, exactly."""
    rng = np.random.default_rng(levels)
    k = np.column_stack(
        [rng.integers(0, levels, 20000) for _ in range(4)] + [np.zeros(20000, dtype=np.int64)]
    )
    k = k.astype(np.intp)
    ks = np.asarray([[0, 1], [1, 3], [4, 5]], dtype=np.intp)
    rows = distinct_rows(k, ks)
    first, inverse = _distinct_rows_by_copy(k, ks)
    assert rows.first.dtype == np.intp and rows.inverse.dtype == np.intp
    np.testing.assert_array_equal(rows.first, first)
    np.testing.assert_array_equal(rows.inverse, inverse)


def test_in_place_family_pieces_take_scalars_and_broadcast_inputs() -> None:
    """PR #101 review nit: a 0-d or broadcast input takes the expression form, as R's functions and main's
    did, and gives the same values as the element-wise vector call."""
    eta = np.r_[-40.0, -0.7, 0.3, 2.0, 710.0]
    for f in (gam_family._cloglog_linkinv, gam_family._cloglog_mu_eta, gam_family._binomial_variance):
        x = eta if f is not gam_family._binomial_variance else np.r_[0.0, 0.2, 0.3, 0.9, 1.0]
        vec = f(x.copy())
        for i, xi in enumerate(x):
            assert np.ndim(f(float(xi))) == 0
            assert f(float(xi)) == vec[i]
    y = np.r_[0.0, 1.0, 0.5]
    fam = gam_family.binomial_logit()
    assert fam.deviance(y, 0.4, np.ones(3)) == fam.deviance(y, np.full(3, 0.4), np.ones(3))
    assert fam.deviance(0.5, np.r_[0.2, 0.4, 0.9], 2.0) == fam.deviance(
        np.full(3, 0.5), np.r_[0.2, 0.4, 0.9], 2.0
    )
    mu = np.r_[0.2, 0.4, 0.9]
    assert fam.deviance(y, mu, 3.0) == fam.deviance(y, mu, np.full(3, 3.0))
    # All scalars (PR #102 review): the values main gave before PR #101.
    assert gam_family._binomial_deviance_terms(0.5, 0.4) == 0.020410997260127586
    assert fam.deviance(0.5, 0.4, 1.0) == 0.04082199452025517
    assert fam.deviance(1.0, 0.4, 1.0) == 1.8325814637483102
    assert fam.deviance(0.0, 0.4, 1.0) == 1.0216512475319814


def test_numeric_borrows_a_float64_column_read_only() -> None:
    """Step 4: ``_numeric`` reads a float64 column through a read-only view (no copy); other dtypes are
    converted as before."""
    frame = {"a": np.arange(5, dtype=np.float64), "b": np.arange(5, dtype=np.int64), "c": np.arange(5.0)[::2]}
    a = api._numeric(frame, "a")
    assert np.shares_memory(a, frame["a"]) and not a.flags.writeable
    assert frame["a"].flags.writeable
    b = api._numeric(frame, "b")
    assert b.dtype == np.float64 and not np.shares_memory(b, frame["b"]) and b.flags.writeable
    c = api._numeric(frame, "c")
    np.testing.assert_array_equal(c, [0.0, 2.0, 4.0])
    with pytest.raises(HgamValidationError, match="non-finite"):
        api._numeric({"d": np.array([1.0, np.nan])}, "d")


@pytest.mark.parametrize("discrete", [True, False])
def test_fit_owns_what_it_stores_and_leaves_the_frame_alone(discrete: bool) -> None:
    """The fit does not write into the caller's columns, and ``y``, ``prior_weights`` and ``offset`` on the
    fit are its own arrays: changing the frame afterwards changes nothing in the fit."""
    frame = _frame(3000)
    frame["o"] = np.linspace(0.0, 0.2, 3000)  # varying: discrete.mf refuses a one-valued column
    before = {k: np.array(v, copy=True) for k, v in frame.items()}
    formula = "p ~ s(x, bs='cr', k=6) + offset(o)"
    kw = {"method": "fREML", "discrete": True} if discrete else {"method": "REML"}
    stored = (("y", "p"), ("prior_weights", "w"), ("offset", "o"))
    fit = (hgam.bam if discrete else hgam.gam)(formula, data=frame, family="gaussian", weights="w", **kw)
    for k, v in frame.items():
        np.testing.assert_array_equal(v, before[k])
    for attribute, column in stored:
        stored_array = getattr(fit, attribute)
        assert stored_array is not None and not np.shares_memory(stored_array, frame[column])
        np.testing.assert_array_equal(stored_array, frame[column])


def test_the_fit_holds_at_most_155_bytes_a_row(monkeypatch) -> None:
    """The fit's traced peak a row on the synthetic frame, with the distinct-row reduction on as it is at
    3 x 10^7 rows (PLAN 0.6, slice 2): 143 bytes, where 0.5.1 held 191. The difference between two sizes
    leaves out what does not grow with n."""
    path = Path(__file__).resolve().parent.parent / "benchmarks" / "large_frame.py"
    spec = importlib.util.spec_from_file_location("bench_large_frame_memory", path)
    assert spec is not None and spec.loader is not None
    large_frame = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(large_frame)
    monkeypatch.setattr(discrete_design, "DISTINCT_SHARE", 1.0)
    monkeypatch.setattr(discrete_ops, "_KERNEL", None)
    peaks = []
    for n in (20_000, 60_000):
        data = large_frame.frame(n)
        tracemalloc.start()
        try:
            large_frame.fit(data)
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    assert (peaks[1] - peaks[0]) / 40_000 <= 155
