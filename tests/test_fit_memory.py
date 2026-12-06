"""The fit's memory at 10^7, step 2 (PLAN 0.2 item 1, finding 0003): the same values from fewer n-vectors.

Held here bit for bit against the forms they replace: ``binned_frame`` (the binned covariates read from
``discrete.mf``'s ``mf0`` and ``k``) against ``discretise_frame``; ``stack_index`` against
``np.column_stack(...).astype(np.intp)``; the in-place binomial deviance, binomial variance and cloglog link
against R's expressions as written. Every fixture test holds the fit to mgcv."""

import numpy as np
import pytest

import hgam
import hgam.frontend.api as api
from hgam.engine import gam_family
from hgam.frontend.discrete import binned_frame, discrete_index, discretise_frame, stack_index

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
    assert k.dtype == np.intp and k.flags.c_contiguous
    np.testing.assert_array_equal(k, ref)
    with pytest.raises(hgam.errors.HgamValidationError):
        stack_index([columns[0], columns[1][:10]])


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
