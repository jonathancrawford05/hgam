"""The Gamma family with the identity link, held to mgcv (``make_fixtures.R`` section 41).

mgcv counterpart: ``gam(method = "REML")`` and ``bam(method = "fREML", discrete = TRUE)`` with
``Gamma(link = "identity")``, mgcv 1.9-4: as section 37 (``tests/test_gamma_fit.py``) with the link
``make.link("identity")`` (stats) in place of ``log``. hgam: :func:`hgam.engine.gam_family.gamma_identity`
on the same paths as Gamma/log.

Gates (``docs/PRIORITIES.md``): structure exact; eta 1e-3 absolute; per-term edf 0.05 absolute or 1%,
whichever is larger; se of eta 1% relative, on the data and on new data (x outside its range included). The
scale and ``vcov`` are reported and held at the se gate (1% relative): se is ``sqrt(scale)`` times a
scale-free factor.
"""

import numpy as np
import pytest

from hgam.frontend.api import gam

CASES = {
    # 41a: y37 ~ s(x, bs="cr") + s(z, bs="cr", k=6), Gamma(link="identity"), REML gam.
    "gam_gamma_identity_cr_reml": {"method": "REML", "select": False},
    # 41b: 41a with select=TRUE.
    "gam_gamma_identity_cr_select_reml": {"method": "REML", "select": True},
    # 41c: 41a as bam(method="fREML", discrete=TRUE).
    "bam_discrete_gamma_identity_cr": {"method": "fREML", "discrete": True, "select": False},
    # 41d: 41c with select=TRUE.
    "bam_discrete_gamma_identity_cr_select": {"method": "fREML", "discrete": True, "select": True},
}
DISCRETE = ["bam_discrete_gamma_identity_cr", "bam_discrete_gamma_identity_cr_select"]


def _columns(rows: list[dict]) -> dict[str, np.ndarray]:
    return {name: np.asarray([r[name] for r in rows], dtype=np.float64) for name in rows[0]}


def _fit(fx: dict, name: str):  # type: ignore[no-untyped-def]
    return gam(fx["formula"].replace("'", '"'), _columns(fx["data"]), 'Gamma(link="identity")', **CASES[name])


@pytest.mark.parametrize("name", list(CASES))
def test_gamma_identity_fit_meets_the_gates(name: str, load_fixture, margin) -> None:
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

    margin("Gamma identity fit", "eta, max abs", eta_err, "1e-3 abs", name)
    margin("Gamma identity fit", "se, max rel", se_err, "1e-2 rel", name)
    margin("Gamma identity fit", "edf, fraction of gate", edf_ratio, "0.05 abs or 1%", name)
    margin("Gamma identity predict", "eta, max abs", eta_new_err, "1e-3 abs", name)
    margin("Gamma identity predict", "se, max rel", se_new_err, "1e-2 rel", name)
    margin("Gamma identity fit", "scale (sig2), rel", scale_rel, "1e-2 rel (se gate)", name)
    margin("Gamma identity summary", "scale, rel", summary_scale_rel, "1e-2 rel (se gate)", name)
    margin("Gamma identity fit", "sp, max rel (reported)", sp_rel, "not gated", name)
    assert eta_err < 1e-3
    assert se_err < 1e-2
    assert edf_ratio <= 1.0, (got_edf, ref_edf)
    assert eta_new_err < 1e-3
    assert se_new_err < 1e-2
    assert scale_rel < 1e-2
    assert summary_scale_rel < 1e-2


@pytest.mark.parametrize("name", DISCRETE)
def test_discrete_gamma_identity_vcov(name: str, load_fixture, margin) -> None:
    """41c, 41d: ``vcov.gam``'s Vp (``PP * scale``) and Ve (``freq = TRUE``) carry bgam.fitd's
    estimated scale."""
    fx = load_fixture(name)
    fit = _fit(fx, name)
    vp_rel = float(np.max(np.abs(np.diag(fit.vcov()) / np.diag(np.asarray(fx["Vp"])) - 1.0)))
    ve_rel = float(np.max(np.abs(np.diag(fit.vcov(freq=True)) / np.diag(np.asarray(fx["Ve"])) - 1.0)))
    margin("Gamma identity vcov", "Vp diagonal, max rel", vp_rel, "1e-2 rel (se gate)", name)
    margin("Gamma identity vcov", "Ve diagonal, max rel", ve_rel, "1e-2 rel (se gate)", name)
    assert vp_rel < 1e-2
    assert ve_rel < 1e-2
