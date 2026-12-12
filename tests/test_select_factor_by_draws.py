"""``select=True`` with a bare smooth beside a two-level factor ``by`` in a discrete ``bam``
(docs/PLAN.md 0.3, slice 8; gap 5).

mgcv counterpart: ``bgam.fitd`` (bam.r, mgcv 1.9-4), the discrete fREML performance iteration, which
hgam's discrete fit ports. ADR-258 refused ``select=TRUE`` with a smooth beside a factor-``by`` smooth
of its covariate after hgam's earlier REML outer search missed mgcv in 17 of 120 draws.
``make_fixtures.R`` section 70 (``select_factor_by_draws``) re-measures the discrete path: 20 draws,
each a 5000-row window of the production frame, of ``deaths ~ Smoke + s(age) + s(age, by=f, m=1) +
s(duration) + s(duration, by=f, m=1) + offset(log_exposure_adj)`` (all ``cr``), quasipoisson,
``weights = exposure_adj``, ``scale = 1.25``, with ``f`` the ordered ``Smoke_o`` (as production) and
the unordered ``Smoke``. Every draw must meet every key-result gate (docs/PRIORITIES.md): eta 1e-3
absolute, se 1% relative, per-term edf 0.05 or 1%, structure exact.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from hgam.errors import HgamNotImplementedError
from hgam.frontend.api import gam

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
FIXTURE = "select_factor_by_draws"
BY = {"ordered": "Smoke_o", "unordered": "Smoke"}


def _formula(by: str) -> str:
    return (
        f"deaths ~ Smoke + s(age, bs='cr') + s(age, by={by}, bs='cr', m=1) + s(duration, bs='cr')"
        f" + s(duration, by={by}, bs='cr', m=1) + offset(log_exposure_adj)"
    )


@pytest.fixture(scope="module")
def setup():
    from conftest import FIXTURES

    with (FIXTURES / f"{FIXTURE}.json").open() as fh:
        ref = json.load(fh)
    sys.path.insert(0, str(BENCH))
    try:
        import production_frame as pf
    finally:
        sys.path.remove(str(BENCH))
    w = int(ref["window"])
    big = pf.frame(20 * w, int(ref["companies"]), int(ref["treaties"]))
    return ref, pf, big


def _fit(pf, big, form: str, first: int, w: int, scale: float):
    data = {k: pf._rows(v, np.arange(first, first + w)) for k, v in big.items()}
    fit = gam(
        _formula(BY[form]),
        data,
        "quasipoisson",
        weights="exposure_adj",
        method="fREML",
        discrete=True,
        select=True,
        scale=scale,
    )
    return fit, data


@pytest.mark.parametrize("form", list(BY))
def test_every_draw_meets_the_gates_against_mgcv(setup, form, margin):
    ref, pf, big = setup
    w = int(ref["window"])
    draws = ref[form]
    assert len(draws) == 20
    misses = []
    for i, r in enumerate(draws):
        fit, data = _fit(pf, big, form, int(r["first_row"]), w, ref["scale_arg"])
        assert fit.converged
        assert list(fit.smooth_labels) == r["labels"] and fit.coef.size == r["n_coef"]
        assert fit.log_lambda.size == len(r["sp"])  # number of smoothing parameters, exact gate
        rows = np.asarray(r["rows"]) - 1
        _, se = fit.predict(data, se_fit=True)
        d_eta = float(np.max(np.abs(np.asarray(fit.eta)[rows] - np.asarray(r["eta"]))))
        d_se = float(np.max(np.abs(np.asarray(se)[rows] / np.asarray(r["se"]) - 1)))
        d_edf = max(abs(fit.edf_per_term[k] - v) / max(0.05, 0.01 * abs(v)) for k, v in r["edf"].items())
        label = f"select beside a {form} factor by, 20 draws"
        margin(label, "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
        margin(label, "se, max rel", d_se, "1% rel", FIXTURE)
        margin(label, "edf, fraction of gate", d_edf, "0.05 abs or 1%", FIXTURE)
        if not (d_eta < 1e-3 and d_se < 0.01 and d_edf <= 1.0):
            misses.append((i, d_eta, d_se, d_edf))
    assert misses == []


@pytest.mark.parametrize(
    ("formula", "kwargs"),
    [
        # the REML gam path keeps ADR-258's refusal (its outer search was not re-measured)
        ("deaths ~ Smoke + s(age, bs='cr') + s(age, by=Smoke, bs='cr')", {"method": "REML"}),
        # a second by smooth of the same covariate
        (
            "deaths ~ Smoke + s(age, bs='cr', by=Smoke) + s(age, by=Smoke_o, bs='cr')",
            {"method": "fREML", "discrete": True},
        ),
        # a bare tp smooth beside the by smooth
        ("deaths ~ Smoke + s(age) + s(age, by=Smoke, bs='cr')", {"method": "fREML", "discrete": True}),
        # cs is built as cr with shrink: not measured (PR #122 review)
        (
            "deaths ~ Smoke + s(age, bs='cs') + s(age, by=Smoke, bs='cs')",
            {"method": "fREML", "discrete": True},
        ),
        (
            "deaths ~ Smoke + s(age, bs='cr') + s(age, by=Smoke, bs='cs')",
            {"method": "fREML", "discrete": True},
        ),
        # no main effect of the by factor
        ("deaths ~ s(age, bs='cr') + s(age, by=Smoke, bs='cr')", {"method": "fREML", "discrete": True}),
        # a k other than section 70's default
        (
            "deaths ~ Smoke + s(age, bs='cr', k=6) + s(age, by=Smoke, bs='cr')",
            {"method": "fREML", "discrete": True},
        ),
        # another family
        (
            "deaths ~ Smoke + s(age, bs='cr') + s(age, by=Smoke, bs='cr')",
            {"method": "fREML", "family": "poisson"},
        ),
    ],
)
def test_unmeasured_forms_stay_refused(setup, formula, kwargs):
    _, pf, big = setup
    data = {k: pf._rows(v, np.arange(0, 2000)) for k, v in big.items()}
    kwargs = dict(kwargs)
    family = kwargs.pop("family", "quasipoisson")
    if kwargs["method"] == "fREML":
        kwargs["discrete"] = True
    with pytest.raises(HgamNotImplementedError, match="select=True with a factor-by smooth"):
        gam(formula, data, family, select=True, **kwargs)


def test_the_measured_form_and_the_production_main_effect_are_accepted(setup):
    """Section 70's setting: ``Smoke`` beside ``by=Smoke`` and beside ``by=Smoke_o`` (same codes)."""
    _, pf, big = setup
    data = {k: pf._rows(v, np.arange(0, 2000)) for k, v in big.items()}
    for by in BY.values():
        fit = gam(
            f"deaths ~ Smoke + s(age, bs='cr') + s(age, by={by}, bs='cr')",
            data,
            "quasipoisson",
            method="fREML",
            discrete=True,
            select=True,
        )
        assert fit.converged
