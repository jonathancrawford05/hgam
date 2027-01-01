"""REML gams that hgam up to 0.6.0 stopped on with an error, held to ``mgcv::gam`` (section 78).

Two causes, both hgam's own departures from mgcv:

- P-IRLS started from ``coef = 0`` with full steps. Under a log link that is a mean of 1: a mean near 80
  sends the first step to an eta near 80, and the next ones overflow. ``gam.fit3`` (gam.fit3.r) starts from
  ``mustart`` and halves a diverging step; ``_gam_fit3_recursion`` ports that, for the fits the plain
  recursion does not reach (78a's first four cases, 78b's first two and its last).
- the search held log10(lambda) above -2 and refused a selection there. mgcv's ``newton`` has no bounds
  (78a's last case, 78b's last two).
"""

import warnings

import numpy as np
import pytest

from hgam.engine import gam_fit
from hgam.engine.gam_family import (
    binomial_cloglog,
    binomial_logit,
    gamma_identity,
    gamma_inverse,
    gamma_log,
    gaussian_identity,
    poisson_log,
)
from hgam.engine.gam_fit import penalized_irls_general
from hgam.engine.gam_model import fit_engine_gam, resolve_family
from hgam.errors import HgamComputationError
from hgam.frontend.api import gam

ETA_ATOL = 1e-3
SE_RTOL = 1e-2
FIXED_SP_RTOL = 1e-8
FAR = "gam_mean_far_from_one_reml"
LINES = "gam_poisson_two_lines_reml"


def _columns(fx: dict) -> dict[str, np.ndarray]:
    return {k: np.asarray([row[k] for row in fx["data"]], dtype=np.float64) for k in fx["data"][0]}


def _fit(fx: dict, data: dict):
    with warnings.catch_warnings():
        warnings.simplefilter(
            "error", RuntimeWarning
        )  # the overflow that starts the second recursion is silent
        return gam(fx["formula"].replace("'", '"'), data, fx["family"].replace("'", '"'), method="REML")


@pytest.mark.parametrize(("name", "case"), [(FAR, i) for i in range(5)] + [(LINES, i) for i in range(4)])
def test_the_fit_meets_the_gates_against_mgcv(load_fixture, margin, name: str, case: int) -> None:
    fx = load_fixture(name)["cases"][case]
    data = _columns(fx)
    fit = _fit(fx, data)
    assert fit.converged
    assert list(fit.smooth_labels) == fx["labels"]
    assert fit.log_lambda.size == len(fx["sp"])
    assert fit.coef_full.size == fx["n_coef"]
    eta, se = fit.predict(data, se_fit=True)
    eta_diff = float(np.max(np.abs(eta - np.asarray(fx["eta"]))))
    se_diff = float(np.max(np.abs(se / np.asarray(fx["se"]) - 1.0)))
    item = "A mean far from 1, or an sp below 1e-2 (78)"
    margin(item, "eta, max abs", eta_diff, "1e-3", name)
    margin(item, "se, max relative", se_diff, "1e-2", name)
    assert eta_diff < ETA_ATOL
    assert se_diff < SE_RTOL
    for label, ref in zip(fx["labels"], fx["edf"], strict=True):
        margin(item, "edf per term, abs", abs(fit.edf_per_term[label] - ref), "0.05 or 1%", name)
        assert abs(fit.edf_per_term[label] - ref) <= max(0.05, 0.01 * abs(ref)), label


@pytest.mark.parametrize("case", range(5))
def test_the_inner_fit_at_mgcvs_sp_is_mgcvs(load_fixture, margin, case: int) -> None:
    fx = load_fixture(FAR)["cases"][case]
    data = _columns(fx)
    design = _fit(fx, data).design
    penalty = sum(sp * block for sp, block in zip(fx["sp"], design["penalty_blocks"], strict=True))
    family = resolve_family(*_family_link(fx["family"]))
    inner = penalized_irls_general(design["x"], data["y"], family=family, penalty=penalty)
    ref = np.asarray(fx["eta_fixed"])
    diff = float(np.max(np.abs(inner.eta - ref)) / np.max(np.abs(ref)))
    margin("P-IRLS at mgcv's sp (78a)", "eta, max relative", diff, "1e-8", FAR)
    assert diff < FIXED_SP_RTOL


def _family_link(written: str) -> tuple[str, str]:
    if written.startswith("Gamma"):
        return "Gamma", "log"
    return written, "identity" if written == "gaussian" else "log"


def _small_problem(mean):
    rng = np.random.default_rng(0)
    x = rng.uniform(-1.0, 1.0, 200)
    design = np.column_stack([np.ones_like(x), x, x**2, x**3])
    penalty = np.diag([0.0, 0.0, 1.0, 1.0])
    return rng, design, penalty, mean(0.3 * x + 0.2 * x**2)


@pytest.mark.parametrize(
    ("family", "mean", "draw"),
    [
        (poisson_log(), lambda e: np.exp(1.0 + e), lambda r, m: r.poisson(m)),
        (binomial_logit(), lambda e: 1 / (1 + np.exp(-e)), lambda r, m: r.binomial(1, m)),
        (binomial_cloglog(), lambda e: 1 - np.exp(-np.exp(e - 1)), lambda r, m: r.binomial(1, m)),
        (gamma_log(), lambda e: np.exp(e), lambda r, m: r.gamma(5.0, m / 5.0)),
        (gamma_inverse(), lambda e: 1 / (2 + e), lambda r, m: r.gamma(5.0, m / 5.0)),
        (gamma_identity(), lambda e: 3 + e, lambda r, m: r.gamma(5.0, m / 5.0)),
        (gaussian_identity(), lambda e: e, lambda r, m: m + r.normal(size=m.size)),
    ],
    ids=lambda v: f"{v.name}-{v.link.name}" if hasattr(v, "link") else "",
)
def test_both_recursions_reach_the_same_fit(family, mean, draw) -> None:
    rng, x, penalty, mu = _small_problem(mean)
    y = np.asarray(draw(rng, mu), dtype=np.float64)
    zero, one = np.zeros_like(y), np.ones_like(y)
    plain = gam_fit._plain_recursion(x, y, family, penalty, zero, one, False)
    ported = gam_fit._gam_fit3_recursion(x, y, family, penalty, zero, one)
    assert plain is not None
    # The penalized score equations hold at the ported fit for every link. The plain recursion's Fisher steps
    # close in on a non-canonical link's fit linearly, so its own stop is further out there.
    deta = family.link.mu_eta(ported.eta)
    score = x.T @ (deta * (y - ported.mu) / family.variance(ported.mu)) - penalty @ ported.coef
    assert np.max(np.abs(score)) < 1e-6
    canonical = (family.name, family.link.name) not in {
        ("binomial", "cloglog"),
        ("Gamma", "log"),
        ("Gamma", "identity"),
    }
    np.testing.assert_allclose(ported.eta, plain.eta, rtol=0, atol=1e-8 if canonical else 1e-5)


def test_a_fit_the_plain_recursion_reaches_does_not_use_the_other(monkeypatch) -> None:
    def refuse(*args):
        raise AssertionError("the plain recursion converges here")

    monkeypatch.setattr(gam_fit, "_gam_fit3_recursion", refuse)
    rng, x, penalty, mu = _small_problem(np.exp)
    y = rng.poisson(mu).astype(np.float64)
    fit = penalized_irls_general(x, y, family=poisson_log(), penalty=penalty)
    assert fit.n_iter < 20


def test_a_fit_neither_recursion_reaches_is_an_hgam_error() -> None:
    rng, x, penalty, mu = _small_problem(np.exp)
    y = rng.poisson(mu).astype(np.float64)
    y[0] = np.inf
    with pytest.raises(HgamComputationError, match="Penalized IRLS"):
        penalized_irls_general(x, y, family=poisson_log(), penalty=penalty)


def test_a_start_outside_the_family_is_an_hgam_error() -> None:
    rng, x, penalty, mu = _small_problem(np.exp)
    y = rng.poisson(mu).astype(np.float64)
    y[0] = -1.0  # log(mustart) is not a number, and no step towards the null model changes that
    with np.errstate(invalid="ignore"), pytest.raises(HgamComputationError, match="no valid starting values"):
        gam_fit._gam_fit3_recursion(x, y, poisson_log(), penalty, np.zeros_like(y), np.ones_like(y))


def test_a_selection_at_the_lower_bound_is_refused_by_name(load_fixture) -> None:
    """The domain now ends at 1e-8; narrowed to hold 78b's third case, it still refuses rather than return the
    clamped fit."""
    fx = load_fixture(LINES)["cases"][2]
    data = _columns(fx)
    model = _fit(fx, data).model
    with pytest.raises(HgamComputationError, match=r"LOWER bound.*ti\(x,z\).*smaller k"):
        fit_engine_gam(model, data, data["y"], bounds=(-2.0, 12.0))
