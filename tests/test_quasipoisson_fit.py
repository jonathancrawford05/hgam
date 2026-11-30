"""The quasipoisson family (log link, free scale), held to mgcv (``make_fixtures.R`` section 38).

mgcv counterpart: ``gam(method = "REML")`` with ``quasipoisson``, mgcv 1.9-4: ``gam.outer``/``newton``
(gam.fit3.r) estimate ``log(phi)`` as one more coordinate, with ``fix.family.ls``'s quasi ``ls`` (extended
quasi-likelihood, ``-nobs/2 log(phi) + sum(log(w))/2``). Its stationary point in ``phi`` is ``Dp/(n - Mp)``,
the closed form hgam's profiled REML already uses (:mod:`hgam.engine.gam_reml`), so 38a and 38b are
measured with no change.

Discrete bam (38c, 38d): ``bgam.fitd`` (bam.r) and ``Sl.fitChol`` (fast-REML.r), mgcv 1.9-4, at
``scale <= 0`` with ``additive = FALSE``, as for Gamma (section 37), with ``quasipoisson()$initialize``'s
``mustart <- y + 0.1``. hgam: :func:`hgam.frontend.bam_fitd.bam_fitd`.

Gates (``docs/PRIORITIES.md``): structure exact; eta 1e-3 absolute; per-term edf 0.05 absolute or 1%,
whichever is larger; se of eta 1% relative, on the data and on new data (x outside its range included). The
scale and ``vcov`` are reported and held at the se gate (1% relative): se is ``sqrt(scale)`` times a
scale-free factor.
"""

import numpy as np
import pytest

from hgam.frontend.api import gam

CASES = {
    # 38a: y38 ~ s(x, bs="cr") + s(z, bs="cr", k=6), quasipoisson, REML gam.
    "gam_quasipoisson_cr_reml": {"method": "REML", "select": False},
    # 38b: 38a with select=TRUE.
    "gam_quasipoisson_cr_select_reml": {"method": "REML", "select": True},
    # 38c: 38a as bam(method="fREML", discrete=TRUE).
    "bam_discrete_quasipoisson_cr": {"method": "fREML", "discrete": True, "select": False},
    # 38d: 38c with select=TRUE.
    "bam_discrete_quasipoisson_cr_select": {"method": "fREML", "discrete": True, "select": True},
}
DISCRETE = ["bam_discrete_quasipoisson_cr", "bam_discrete_quasipoisson_cr_select"]


def _columns(rows: list[dict]) -> dict[str, np.ndarray]:
    return {name: np.asarray([r[name] for r in rows], dtype=np.float64) for name in rows[0]}


def _fit(fx: dict, name: str):  # type: ignore[no-untyped-def]
    return gam(fx["formula"].replace("'", '"'), _columns(fx["data"]), "quasipoisson", **CASES[name])


@pytest.mark.parametrize("name", list(CASES))
def test_quasipoisson_fit_meets_the_gates(name: str, load_fixture, margin) -> None:
    fx = load_fixture(name)
    data = _columns(fx["data"])
    fit = _fit(fx, name)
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
    sp_rel = float(np.max(np.abs(np.asarray(fit.lambda_) / np.asarray(fx["sp"]) - 1.0)))

    margin("quasipoisson fit", "eta, max abs", eta_err, "1e-3 abs", name)
    margin("quasipoisson fit", "se, max rel", se_err, "1e-2 rel", name)
    margin("quasipoisson fit", "edf, fraction of gate", edf_ratio, "0.05 abs or 1%", name)
    margin("quasipoisson predict", "eta, max abs", eta_new_err, "1e-3 abs", name)
    margin("quasipoisson predict", "se, max rel", se_new_err, "1e-2 rel", name)
    margin("quasipoisson fit", "scale (sig2), rel", scale_rel, "1e-2 rel (se gate)", name)
    margin("quasipoisson summary", "scale, rel", summary_scale_rel, "1e-2 rel (se gate)", name)
    margin("quasipoisson fit", "sp, max rel (reported)", sp_rel, "not gated", name)
    assert eta_err < 1e-3
    assert se_err < 1e-2
    assert edf_ratio <= 1.0, (got_edf, ref_edf)
    assert eta_new_err < 1e-3
    assert se_new_err < 1e-2
    assert scale_rel < 1e-2
    assert summary_scale_rel < 1e-2


@pytest.mark.parametrize("name", DISCRETE)
def test_discrete_quasipoisson_vcov(name: str, load_fixture, margin) -> None:
    """38c, 38d: ``vcov.gam``'s Vp (``PP * scale``) and Ve (``freq = TRUE``) carry bgam.fitd's
    estimated scale."""
    fx = load_fixture(name)
    fit = _fit(fx, name)
    vp_rel = float(np.max(np.abs(np.diag(fit.vcov()) / np.diag(np.asarray(fx["Vp"])) - 1.0)))
    ve_rel = float(np.max(np.abs(np.diag(fit.vcov(freq=True)) / np.diag(np.asarray(fx["Ve"])) - 1.0)))
    margin("quasipoisson vcov", "Vp diagonal, max rel", vp_rel, "1e-2 rel (se gate)", name)
    margin("quasipoisson vcov", "Ve diagonal, max rel", ve_rel, "1e-2 rel (se gate)", name)
    assert vp_rel < 1e-2
    assert ve_rel < 1e-2
