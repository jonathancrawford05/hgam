"""The gaussian family with the identity link, held to mgcv (``make_fixtures.R`` section 36).

mgcv counterpart: ``bgam.fitd`` (bam.r) and ``Sl.fitChol`` (fast-REML.r), mgcv 1.9-4, at ``scale <= 0`` with
``additive = TRUE``: ``X'WX`` and ``X'Wz`` are formed once (``mustart <- y``), ``log(phi)`` starts at
``log(var(y) * .05)`` and is appended to the ``log(sp)`` vector, ``Sl.fitChol`` steps it with the smoothing
parameters, and the iteration stops when the penalised deviance and the ``log(phi)`` step have both settled.
``Vp = PP * scale``. hgam: :func:`hgam.frontend.bam_fitd.bam_fitd`; the scale is carried as
``EngineGAMFit.scale_override`` (``object$sig2``).

``gam(method="REML")`` needed no change for gaussian: 36a and 36b are measured here as they stand.

Gates (``docs/PRIORITIES.md``): structure exact; eta 1e-3 absolute; per-term edf 0.05 absolute or 1%,
whichever is larger; se of eta 1% relative, on the data and on new data (x outside its range included). The
scale and ``vcov`` are reported and held at the se gate (1% relative): se is ``sqrt(scale)`` times a
scale-free factor."""

import numpy as np
import pytest

from hgam.errors import HgamNotImplementedError
from hgam.frontend.api import gam

CASES = {
    # 36a: y ~ s(x, bs="cr") + s(z, bs="cr", k=6), REML gam.
    "gam_gaussian_cr_reml": {"method": "REML", "select": False},
    # 36b: 36a with select=TRUE.
    "gam_gaussian_cr_select_reml": {"method": "REML", "select": True},
    # 36c: 36a as bam(method="fREML", discrete=TRUE).
    "bam_discrete_gaussian_cr": {"method": "fREML", "discrete": True, "select": False},
    # 36d: 36c with select=TRUE.
    "bam_discrete_gaussian_cr_select": {"method": "fREML", "discrete": True, "select": True},
}


def _columns(rows: list[dict]) -> dict[str, np.ndarray]:
    return {name: np.asarray([r[name] for r in rows], dtype=np.float64) for name in rows[0]}


@pytest.mark.parametrize("name", list(CASES))
def test_gaussian_fit_meets_the_gates(name: str, load_fixture, margin) -> None:
    fx = load_fixture(name)
    data = _columns(fx["data"])
    fit = gam(fx["formula"].replace("'", '"'), data, "gaussian", **CASES[name])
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
    sp_rel = float(np.max(np.abs(np.asarray(fit.lambda_) / np.asarray(fx["sp"]) - 1.0)))

    margin("gaussian fit", "eta, max abs", eta_err, "1e-3 abs", name)
    margin("gaussian fit", "se, max rel", se_err, "1e-2 rel", name)
    margin("gaussian fit", "edf, fraction of gate", edf_ratio, "0.05 abs or 1%", name)
    margin("gaussian predict", "eta, max abs", eta_new_err, "1e-3 abs", name)
    margin("gaussian predict", "se, max rel", se_new_err, "1e-2 rel", name)
    margin("gaussian fit", "scale (sig2), rel", scale_rel, "1e-2 rel (se gate)", name)
    margin("gaussian fit", "sp, max rel (reported)", sp_rel, "not gated", name)
    assert eta_err < 1e-3
    assert se_err < 1e-2
    assert edf_ratio <= 1.0, (got_edf, ref_edf)
    assert eta_new_err < 1e-3
    assert se_new_err < 1e-2
    assert scale_rel < 1e-2


@pytest.mark.parametrize("name", ["bam_discrete_gaussian_cr", "bam_discrete_gaussian_cr_select"])
def test_discrete_gaussian_vcov_and_scale(name: str, load_fixture, margin) -> None:
    """36c, 36d: ``vcov.gam``'s Vp (``PP * scale``) and Ve (``freq = TRUE``) of the discrete fit carry
    bgam.fitd's estimated scale, and ``summary()`` reports it."""
    fx = load_fixture(name)
    data = _columns(fx["data"])
    fit = gam(fx["formula"].replace("'", '"'), data, "gaussian", **CASES[name])
    vp_ref = np.asarray(fx["Vp"], dtype=np.float64)
    ve_ref = np.asarray(fx["Ve"], dtype=np.float64)
    vp_rel = float(np.max(np.abs(np.diag(fit.vcov()) / np.diag(vp_ref) - 1.0)))
    ve_rel = float(np.max(np.abs(np.diag(fit.vcov(freq=True)) / np.diag(ve_ref) - 1.0)))
    summary_scale_rel = abs(fit.summary().scale / fx["sig2"] - 1.0)
    margin("gaussian vcov", "Vp diagonal, max rel", vp_rel, "1e-2 rel (se gate)", name)
    margin("gaussian vcov", "Ve diagonal, max rel", ve_rel, "1e-2 rel (se gate)", name)
    margin("gaussian summary", "scale, rel", summary_scale_rel, "1e-2 rel (se gate)", name)
    assert vp_rel < 1e-2
    assert ve_rel < 1e-2
    assert summary_scale_rel < 1e-2


def test_discrete_bam_refuses_other_free_scale_families() -> None:
    """Only gaussian with the identity link has its scale-estimated branch ported in discrete bam;
    quasipoisson (free scale, not additive) stays refused by name."""
    rng = np.random.default_rng(36)
    x = rng.uniform(0.0, 10.0, 300)
    data = {"x": x, "y": np.exp(0.2 * np.sin(x)) + rng.uniform(0.0, 0.1, 300)}
    with pytest.raises(HgamNotImplementedError, match="gaussian/identity"):
        gam('y ~ s(x, bs="cr")', data, "quasipoisson", method="fREML", discrete=True)
