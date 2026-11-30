"""The Gamma family with the log link in a REML gam and in discrete bam, held to mgcv (``make_fixtures.R``
section 37).

mgcv counterpart: ``gam(method = "REML")`` with ``Gamma(link = "log")``, mgcv 1.9-4. The scale is free:
``gam.outer``/``newton`` (gam.fit3.r) estimate ``log(phi)`` as one more coordinate from the REML score
``Dp/(2 phi) - ls(phi) + K - Mp/2 log(2 pi phi)``, with ``fix.family.ls``'s Gamma ``ls``. hgam profiles
``phi`` out (:func:`hgam.engine.gam_reml.profiled_scale`) at the same optimum. ``sig2`` and ``Vp`` use
Fletcher's ``scale.est``; ``Vp`` uses the Fisher weights (gdi1's ``rV``), not the Newton weights the log
link's ``alpha = y/mu`` gives.

Discrete bam (37c, 37d), mgcv counterpart: ``bgam.fitd`` (bam.r) and ``Sl.fitChol`` (fast-REML.r), mgcv
1.9-4, at ``scale <= 0`` with ``additive = FALSE``: the beta step control is kept, ``X'WX``, ``X'Wz`` and
``y.norm2`` are re-formed each iteration, and ``log(phi)`` (from ``log(var(y) * .05)``) is appended to the
``log(sp)`` vector. hgam: :func:`hgam.frontend.bam_fitd.bam_fitd`.

Gates (``docs/PRIORITIES.md``): structure exact; eta 1e-3 absolute; per-term edf 0.05 absolute or 1%,
whichever is larger; se of eta 1% relative, on the data and on new data (x outside its range included).
The scale is reported and held at the se gate (1% relative): se is ``sqrt(scale)`` times a scale-free factor.
"""

import numpy as np
import pytest
from scipy.special import gammaln

from hgam.engine.gam_family import gamma_log, gaussian_identity
from hgam.engine.gam_reml import free_scale_ls, profiled_scale
from hgam.errors import HgamNotImplementedError, HgamValidationError
from hgam.frontend.api import gam

CASES = {
    # 37a: y37 ~ s(x, bs="cr") + s(z, bs="cr", k=6), Gamma(link="log"), REML gam.
    "gam_gamma_log_cr_reml": False,
    # 37b: 37a with select=TRUE.
    "gam_gamma_log_cr_select_reml": True,
}
DISCRETE_CASES = {
    # 37c: 37a as bam(method="fREML", discrete=TRUE).
    "bam_discrete_gamma_log_cr": False,
    # 37d: 37c with select=TRUE.
    "bam_discrete_gamma_log_cr_select": True,
}
FAMILY = 'Gamma(link="log")'


def _columns(rows: list[dict]) -> dict[str, np.ndarray]:
    return {name: np.asarray([r[name] for r in rows], dtype=np.float64) for name in rows[0]}


@pytest.mark.parametrize("name", list(CASES))
def test_gamma_fit_meets_the_gates(name: str, load_fixture, margin) -> None:
    fx = load_fixture(name)
    data = _columns(fx["data"])
    fit = gam(fx["formula"].replace("'", '"'), data, FAMILY, method="REML", select=CASES[name])
    assert fit.converged
    labels = fx["labels"]
    assert list(fit.smooth_labels) == labels
    assert fit.coef.size == fx["n_coef"] == fx["rank"]
    assert len(fit.lambda_) == len(fx["sp"]) == fx["n_penalties"]

    eta, se = fit.predict(data, se_fit=True)
    eta_err = float(np.max(np.abs(eta - np.asarray(fx["eta"]))))
    se_err = float(np.max(np.abs(se / np.asarray(fx["se"]) - 1.0)))
    ref_edf = np.asarray(fx["edf"], dtype=np.float64)
    got_edf = np.array([fit.edf_per_term[label] for label in labels])
    edf_ratio = float(np.max(np.abs(got_edf - ref_edf) / np.maximum(0.05, 0.01 * ref_edf)))
    eta_new, se_new = fit.predict(_columns(fx["newdata"]), se_fit=True)
    eta_new_err = float(np.max(np.abs(eta_new - np.asarray(fx["fit_new"]))))
    se_new_err = float(np.max(np.abs(se_new / np.asarray(fx["se_new"]) - 1.0)))
    scale_rel = abs(fit.estimated_scale() / fx["sig2"] - 1.0)
    summary_scale_rel = abs(fit.summary().scale / fx["sig2"] - 1.0)
    reml_abs = abs(fit.reml_score - fx["reml"])
    sp_rel = float(np.max(np.abs(np.asarray(fit.lambda_) / np.asarray(fx["sp"]) - 1.0)))

    margin("Gamma fit", "eta, max abs", eta_err, "1e-3 abs", name)
    margin("Gamma fit", "se, max rel", se_err, "1e-2 rel", name)
    margin("Gamma fit", "edf, fraction of gate", edf_ratio, "0.05 abs or 1%", name)
    margin("Gamma predict", "eta, max abs", eta_new_err, "1e-3 abs", name)
    margin("Gamma predict", "se, max rel", se_new_err, "1e-2 rel", name)
    margin("Gamma fit", "scale (sig2), rel", scale_rel, "1e-2 rel (se gate)", name)
    margin("Gamma summary", "scale, rel", summary_scale_rel, "1e-2 rel (se gate)", name)
    margin("Gamma fit", "REML score, abs (reported)", reml_abs, "not gated", name)
    margin("Gamma fit", "sp, max rel (reported)", sp_rel, "not gated", name)
    assert eta_err < 1e-3
    assert se_err < 1e-2
    assert edf_ratio <= 1.0, (got_edf, ref_edf)
    assert eta_new_err < 1e-3
    assert se_new_err < 1e-2
    assert scale_rel < 1e-2
    assert summary_scale_rel < 1e-2


@pytest.mark.parametrize("name", list(DISCRETE_CASES))
def test_discrete_gamma_fit_meets_the_gates(name: str, load_fixture, margin) -> None:
    """37c, 37d: structure, eta, se (data and new data), per-term edf, and the scale, Vp and Ve that
    carry it."""
    fx = load_fixture(name)
    data = _columns(fx["data"])
    fit = gam(
        fx["formula"].replace("'", '"'),
        data,
        FAMILY,
        method="fREML",
        discrete=True,
        select=DISCRETE_CASES[name],
    )
    assert fit.converged
    labels = fx["labels"]
    assert list(fit.smooth_labels) == labels
    assert fit.coef.size == fx["n_coef"] == fx["rank"]
    assert not fit.pivoted_columns
    assert list(fit.coefficient_names) == fx["coef_names"]
    assert len(fit.lambda_) == len(fx["sp"]) == fx["n_penalties"]

    eta, se = fit.predict(data, se_fit=True)
    eta_err = float(np.max(np.abs(eta - np.asarray(fx["eta"]))))
    se_err = float(np.max(np.abs(se / np.asarray(fx["se"]) - 1.0)))
    ref_edf = np.asarray(fx["edf"], dtype=np.float64)
    got_edf = np.array([fit.edf_per_term[label] for label in labels])
    edf_ratio = float(np.max(np.abs(got_edf - ref_edf) / np.maximum(0.05, 0.01 * ref_edf)))
    eta_new, se_new = fit.predict(_columns(fx["newdata"]), se_fit=True)
    eta_new_err = float(np.max(np.abs(eta_new - np.asarray(fx["fit_new"]))))
    se_new_err = float(np.max(np.abs(se_new / np.asarray(fx["se_new"]) - 1.0)))
    scale_rel = abs(fit.estimated_scale() / fx["sig2"] - 1.0)
    summary_scale_rel = abs(fit.summary().scale / fx["sig2"] - 1.0)
    vp_rel = float(np.max(np.abs(np.diag(fit.vcov()) / np.diag(np.asarray(fx["Vp"])) - 1.0)))
    ve_rel = float(np.max(np.abs(np.diag(fit.vcov(freq=True)) / np.diag(np.asarray(fx["Ve"])) - 1.0)))
    sp_rel = float(np.max(np.abs(np.asarray(fit.lambda_) / np.asarray(fx["sp"]) - 1.0)))

    margin("Gamma discrete fit", "eta, max abs", eta_err, "1e-3 abs", name)
    margin("Gamma discrete fit", "se, max rel", se_err, "1e-2 rel", name)
    margin("Gamma discrete fit", "edf, fraction of gate", edf_ratio, "0.05 abs or 1%", name)
    margin("Gamma discrete predict", "eta, max abs", eta_new_err, "1e-3 abs", name)
    margin("Gamma discrete predict", "se, max rel", se_new_err, "1e-2 rel", name)
    margin("Gamma discrete fit", "scale (sig2), rel", scale_rel, "1e-2 rel (se gate)", name)
    margin("Gamma discrete summary", "scale, rel", summary_scale_rel, "1e-2 rel (se gate)", name)
    margin("Gamma discrete vcov", "Vp diagonal, max rel", vp_rel, "1e-2 rel (se gate)", name)
    margin("Gamma discrete vcov", "Ve diagonal, max rel", ve_rel, "1e-2 rel (se gate)", name)
    margin("Gamma discrete fit", "sp, max rel (reported)", sp_rel, "not gated", name)
    assert eta_err < 1e-3
    assert se_err < 1e-2
    assert edf_ratio <= 1.0, (got_edf, ref_edf)
    assert eta_new_err < 1e-3
    assert se_new_err < 1e-2
    assert scale_rel < 1e-2
    assert summary_scale_rel < 1e-2
    assert vp_rel < 1e-2
    assert ve_rel < 1e-2


def test_gamma_ls_and_its_scale_derivatives() -> None:
    """``fix.family.ls``'s Gamma ``ls`` is the Gamma log-density at ``mu = y`` summed, and its two returned
    derivatives are its first and second derivatives in the scale (central differences), with weights."""
    rng = np.random.default_rng(37)
    y = rng.gamma(4.0, 0.5, 50)
    w = rng.uniform(0.5, 2.0, 50)
    fam = gamma_log()
    phi = 0.3
    shape = w / phi
    direct = float(np.sum(shape * np.log(shape / y) - gammaln(shape) + (shape - 1.0) * np.log(y) - shape))
    ls0, ls1, ls2 = free_scale_ls(fam, y, w, phi)
    np.testing.assert_allclose(ls0, direct, rtol=1e-12)
    h = 1e-5
    up, dn = free_scale_ls(fam, y, w, phi + h), free_scale_ls(fam, y, w, phi - h)
    np.testing.assert_allclose(ls1, (up[0] - dn[0]) / (2 * h), rtol=1e-7)
    np.testing.assert_allclose(ls2, (up[1] - dn[1]) / (2 * h), rtol=1e-7)


def test_profiled_scale_is_the_stationary_point() -> None:
    """``profiled_scale`` zeroes ``dV/dphi = -Dp/(2 phi^2) - ls1 - Mp/(2 phi)``; its curvature is
    ``2 phi^2 d2V/dphi2``."""
    rng = np.random.default_rng(370)
    y = rng.gamma(4.0, 0.5, 200)
    w = np.ones(200)
    fam = gamma_log()
    dp, mp = 55.0, 3.0
    phi, curv = profiled_scale(fam, y, w, dp, mp)
    _, ls1, ls2 = free_scale_ls(fam, y, w, phi)
    assert abs(-dp / (2 * phi**2) - ls1 - mp / (2 * phi)) < 1e-9 * dp / phi**2
    np.testing.assert_allclose(curv, 2 * phi**2 * (dp / phi**3 - ls2 + mp / (2 * phi**2)), rtol=1e-12)


def test_other_gamma_links_and_paths_are_refused_by_name() -> None:
    """All three of R's Gamma links are ported: ``log``, the default ``inverse`` (section 40,
    ``tests/test_gamma_inverse_fit.py``) and ``identity`` (section 41, ``tests/test_gamma_identity_fit.py``).
    A link R's ``Gamma()`` does not offer (``sqrt``; R stops there) is refused by name, in a REML gam and in
    discrete bam; so is ``free_scale_ls`` for a family other than Gamma."""
    rng = np.random.default_rng(37)
    x = rng.uniform(0.0, 10.0, 200)
    data = {"x": x, "y": rng.gamma(4.0, np.exp(0.3 * np.sin(x)) / 4.0)}
    for family in ('Gamma(link="sqrt")',):
        with pytest.raises(HgamNotImplementedError, match="Gamma"):
            gam('y ~ s(x, bs="cr")', data, family, method="REML")
        with pytest.raises(HgamNotImplementedError, match="Gamma"):
            gam('y ~ s(x, bs="cr")', data, family, method="fREML", discrete=True)
    with pytest.raises(HgamNotImplementedError, match="fix.family.ls"):
        free_scale_ls(gaussian_identity(), data["y"], np.ones(200), 1.0)


@pytest.mark.parametrize("bad", [0.0, -1.0])
@pytest.mark.parametrize("path", [{"method": "REML"}, {"method": "fREML", "discrete": True}])
def test_a_non_positive_response_is_refused_by_name(bad: float, path: dict) -> None:
    """``stats::Gamma()$initialize`` stops on ``y <= 0`` ("non-positive values not allowed for the 'Gamma'
    family"); hgam refuses the same input by name before fitting."""
    rng = np.random.default_rng(371)
    x = rng.uniform(0.0, 10.0, 200)
    y = rng.gamma(4.0, np.exp(0.3 * np.sin(x)) / 4.0)
    y[17] = bad
    with pytest.raises(HgamValidationError, match="non-positive values not allowed for the 'Gamma' family"):
        gam('y ~ s(x, bs="cr")', {"x": x, "y": y}, FAMILY, **path)
