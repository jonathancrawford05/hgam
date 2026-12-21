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

Section 70c (``select_factor_by_grid_quasipoisson`` and ``select_factor_by_grid_quasibinomial``, PLAN 0.3.1)
repeats the 20 windows over ``k`` 5 to 20 on all four smooths, ordered and unordered ``by``: quasipoisson/log
at a fixed scale with mgcv's default knots and supplied knots placed even, uneven, denser (both dense at the
low end) and at quantiles, plus four mixes of 9 and 11; quasipoisson with an estimated scale and default
knots; and quasibinomial/logit (estimated scale) with default and supplied knots. The allowlist takes default
knots with quasipoisson at a fixed scale (and the mixes) or quasibinomial, and every draw of those meets every
gate; supplied knots, and quasipoisson with its scale estimated, miss in places and are refused (ADR 0005
amendment 1, PR #134 review). By
default the test fits the first and last draw of each accepted setting at ``k`` 5, 9, 10, 11, 12, 14 and 20
and of each mix; ``HGAM_ALL_DRAWS=1`` fits every draw.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from hgam.errors import HgamNotImplementedError
from hgam.frontend.api import gam

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
FIXTURE = "select_factor_by_draws"
FIXTURE_K = "select_factor_by_draws_k"
BY = {"ordered": "Smoke_o", "unordered": "Smoke"}


def _formula(by: str, k: tuple[int, int, int, int] | None = None) -> str:
    """Section 70's formula; ``k`` is ``(s(age), s(age, by), s(duration), s(duration, by))`` (section 70c)."""
    kk = ("", "", "", "") if k is None else tuple(f", k={v}" for v in k)
    return (
        f"deaths ~ Smoke + s(age, bs='cr'{kk[0]}) + s(age, by={by}, bs='cr', m=1{kk[1]})"
        f" + s(duration, bs='cr'{kk[2]}) + s(duration, by={by}, bs='cr', m=1{kk[3]})"
        " + offset(log_exposure_adj)"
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


def _fit(pf, big, form: str, first: int, w: int, scale: float, k: tuple[int, int, int, int] | None = None):
    data = {c: pf._rows(v, np.arange(first, first + w)) for c, v in big.items()}
    fit = gam(
        _formula(BY[form], k),
        data,
        "quasipoisson",
        weights="exposure_adj",
        method="fREML",
        discrete=True,
        select=True,
        scale=scale,
    )
    return fit, data


def _misses(pf, big, draws, form: str, w: int, scale: float, k, label: str, fixture: str, margin) -> list:
    """Fit every draw and return the ones outside a key-result gate; structure is gated exactly."""
    misses = []
    for i, r in enumerate(draws):
        fit, data = _fit(pf, big, form, int(r["first_row"]), w, scale, k)
        assert fit.converged
        assert list(fit.smooth_labels) == r["labels"] and fit.coef.size == r["n_coef"]
        assert fit.log_lambda.size == len(r["sp"])  # number of smoothing parameters, exact gate
        rows = np.asarray(r["rows"]) - 1
        _, se = fit.predict(data, se_fit=True)
        d_eta = float(np.max(np.abs(np.asarray(fit.eta)[rows] - np.asarray(r["eta"]))))
        d_se = float(np.max(np.abs(np.asarray(se)[rows] / np.asarray(r["se"]) - 1)))
        d_edf = max(abs(fit.edf_per_term[k] - v) / max(0.05, 0.01 * abs(v)) for k, v in r["edf"].items())
        margin(label, "eta, max abs", d_eta, "1e-3 abs", fixture)
        margin(label, "se, max rel", d_se, "1% rel", fixture)
        margin(label, "edf, fraction of gate", d_edf, "0.05 abs or 1%", fixture)
        if not (d_eta < 1e-3 and d_se < 0.01 and d_edf <= 1.0):
            misses.append((i, d_eta, d_se, d_edf))
    return misses


@pytest.mark.parametrize("form", list(BY))
def test_every_draw_meets_the_gates_against_mgcv(setup, form, margin):
    ref, pf, big = setup
    draws = ref[form]
    assert len(draws) == 20
    label = f"select beside a {form} factor by, 20 draws"
    w, scale = int(ref["window"]), ref["scale_arg"]
    assert _misses(pf, big, draws, form, w, scale, None, label, FIXTURE, margin) == []


GRID_FIXTURES = {f: f"select_factor_by_grid_{f}" for f in ("quasipoisson", "quasibinomial")}
ALL_DRAWS = bool(os.environ.get("HGAM_ALL_DRAWS"))


@pytest.fixture(scope="module")
def grid():
    from conftest import FIXTURES

    out = {}
    for fam, name in GRID_FIXTURES.items():
        with (FIXTURES / f"{name}.json").open() as fh:
            out[fam] = json.load(fh)
    return out


def _grid_formula(fam: str, by: str, k: list[int]) -> str:
    rhs = (
        f"Smoke + s(age, bs='cr', k={k[0]}) + s(age, by={by}, bs='cr', m=1, k={k[1]})"
        f" + s(duration, bs='cr', k={k[2]}) + s(duration, by={by}, bs='cr', m=1, k={k[3]})"
    )
    if fam == "quasipoisson":
        return f"deaths ~ {rhs} + offset(log_exposure_adj)"
    return f"deaths / lives ~ {rhs}"


def _grid_accepted(fam: str, setting) -> bool:
    """Whether ADR 0005's allowlist takes the setting without ``allow_unverified_select``: default knots,
    quasipoisson at a fixed scale or quasibinomial. Only these are held to the gates; the settings with
    supplied knots, and quasipoisson with its scale estimated, are recorded, refused, and not gated."""
    return setting["place"] == "default" and (fam == "quasibinomial" or setting.get("scale") == "fixed")


def _grid_fit(pf, big, fam: str, setting, draw, i: int, w: int, scale: float):
    first = i * w
    data = {c: pf._rows(v, np.arange(first, first + w)) for c, v in big.items()}
    data["lives"] = np.round(100 * np.asarray(data["exposure_adj"], dtype=np.float64))
    k = setting["k"]
    kw = {"knots": draw["knots"]} if draw.get("knots") else {}
    if fam == "quasipoisson":
        kw.update(weights="exposure_adj")
        if setting.get("scale") == "fixed":
            kw["scale"] = scale
    else:
        kw.update(weights="lives")
    fit = gam(
        _grid_formula(fam, setting["by"], k), data, fam, method="fREML", discrete=True, select=True, **kw
    )
    return fit, data


DEFAULT_K = {5, 9, 10, 11, 12, 14, 20}
"""Without ``HGAM_ALL_DRAWS``, the first and last draw of each accepted setting at these ``k`` (the ends of
the grid, the ``k`` production uses and 12) and of each mix; ``HGAM_ALL_DRAWS=1`` gates all 1,440 accepted
draws, which takes the better part of an hour."""


def _grid_cases(ref) -> list[tuple[int, int]]:
    cases = []
    for j, setting in enumerate(ref["settings"]):
        if ALL_DRAWS:
            cases += [(j, i) for i in range(len(setting["draws"]))]
        elif len(set(setting["k"])) > 1 or setting["k"][0] in DEFAULT_K:
            cases += [(j, 0), (j, len(setting["draws"]) - 1)]
    return cases


@pytest.mark.parametrize("fam", list(GRID_FIXTURES))
def test_grid_draws_meet_the_gates_against_mgcv(setup, grid, fam, margin):
    """Section 70c: the settings ADR 0005's allowlist takes now meet every gate, fitted without the switch."""
    _, pf, big = setup
    ref = grid[fam]
    w, rows = int(ref["window"]), np.asarray(ref["rows"]) - 1
    misses, fitted = [], 0
    for j, i in _grid_cases(ref):
        setting = ref["settings"][j]
        if not _grid_accepted(fam, setting):
            continue
        r = setting["draws"][i]
        fit, data = _grid_fit(pf, big, fam, setting, r, i, w, ref["scale_arg"])
        fitted += 1
        structure = (
            fit.converged
            and list(fit.smooth_labels) == setting["labels"]
            and fit.coef.size == r["n_coef"]
            and fit.log_lambda.size == len(r["sp"])
        )
        _, se = fit.predict(data, se_fit=True)
        d_eta = float(np.max(np.abs(np.asarray(fit.eta)[rows] - np.asarray(r["eta"]))))
        d_se = float(np.max(np.abs(np.asarray(se)[rows] / np.asarray(r["se"]) - 1)))
        d_edf = max(abs(fit.edf_per_term[kk] - v) / max(0.05, 0.01 * abs(v)) for kk, v in r["edf"].items())
        label = f"select beside a factor by, {fam}, k 5-20, the accepted knots and scales"
        margin(label, "eta, max abs", d_eta, "1e-3 abs", GRID_FIXTURES[fam])
        margin(label, "se, max rel", d_se, "1% rel", GRID_FIXTURES[fam])
        margin(label, "edf, fraction of gate", d_edf, "0.05 abs or 1%", GRID_FIXTURES[fam])
        if not (structure and d_eta < 1e-3 and d_se < 0.01 and d_edf <= 1.0):
            misses.append((setting["k"], setting["place"], setting["by"], i, d_eta, d_se, d_edf))
    assert fitted > 0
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
        # a k outside section 70c's 5 to 20, and an unmeasured mix of k
        (
            "deaths ~ Smoke + s(age, bs='cr', k=4) + s(age, by=Smoke, bs='cr', k=4)",
            {"method": "fREML", "discrete": True},
        ),
        (
            "deaths ~ Smoke + s(age, bs='cr', k=21) + s(age, by=Smoke, bs='cr', k=21)",
            {"method": "fREML", "discrete": True},
        ),
        (
            "deaths ~ Smoke + s(age, bs='cr', k=12) + s(age, by=Smoke, bs='cr', k=11)",
            {"method": "fREML", "discrete": True},
        ),
        # the REML gam path stays refused at the newly accepted k too
        ("deaths ~ Smoke + s(age, bs='cr', k=9) + s(age, by=Smoke, bs='cr', k=9)", {"method": "REML"}),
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
            scale=1.25,
        )
        assert fit.converged


def test_the_grid_k_and_knots_are_accepted_without_the_unverified_switch(setup):
    """Section 70c's accepted settings: k 5 to 20 with default knots for quasipoisson at a fixed scale and
    quasibinomial, and the measured mixes of 9 and 11."""
    _, pf, big = setup
    data = {k: pf._rows(v, np.arange(0, 2000)) for k, v in big.items()}
    data["lives"] = np.round(100 * np.asarray(data["exposure_adj"], dtype=np.float64))
    for fam, lhs, kb, kby, scale in [
        ("quasipoisson", "deaths", 5, 5, 1.25),
        ("quasipoisson", "deaths", 20, 20, 1.25),
        ("quasipoisson", "deaths", 9, 11, 1.25),
        ("quasibinomial", "deaths / lives", 20, 20, None),
    ]:
        fit = gam(
            f"{lhs} ~ Smoke + s(age, bs='cr', k={kb}) + s(age, by=Smoke_o, bs='cr', k={kby})",
            data,
            fam,
            weights="exposure_adj" if fam == "quasipoisson" else "lives",
            method="fREML",
            discrete=True,
            select=True,
            scale=scale,
        )
        assert fit.converged


def test_hgam_bam_passes_the_unverified_switch_through(setup):
    """``hgam.bam(allow_unverified_select=True)`` reaches the same switch as the front end's ``gam``: a form
    the allowlist refuses (cr smooths at ``k = 4``, outside section 70c's grid) fits only with it (PLAN
    0.3.1)."""
    import hgam

    _, pf, big = setup
    data = {k: pf._rows(v, np.arange(0, 2000)) for k, v in big.items()}
    formula = "deaths ~ Smoke + s(age, bs='cr', k=4) + s(age, by=Smoke, bs='cr', k=4)"
    with pytest.raises(HgamNotImplementedError, match="select=True with a factor-by smooth"):
        hgam.bam(formula, data, "quasipoisson", discrete=True, select=True)
    fit = hgam.bam(formula, data, "quasipoisson", discrete=True, select=True, allow_unverified_select=True)
    assert fit.converged
    with pytest.raises(Exception, match="allow_unverified_select must be True or False"):
        hgam.bam(formula, data, "quasipoisson", discrete=True, select=True, allow_unverified_select="yes")


@pytest.mark.parametrize(
    ("family", "k", "knots"),
    [
        # supplied knots under quasibinomial: draws miss at k as low as 8 (PR #134 review)
        ("quasibinomial", 8, True),
        # a link section 70c did not measure
        ('quasibinomial(link="cloglog")', 10, False),
    ],
)
def test_unmeasured_quasibinomial_forms_stay_refused(setup, family, k, knots):
    _, pf, big = setup
    data = {c: pf._rows(v, np.arange(0, 2000)) for c, v in big.items()}
    data["lives"] = np.round(100 * np.asarray(data["exposure_adj"], dtype=np.float64))
    kn = {"age": list(np.linspace(20, 75, k))} if knots else None
    with pytest.raises(HgamNotImplementedError, match="select=True with a factor-by smooth"):
        gam(
            f"deaths / lives ~ Smoke + s(age, bs='cr', k={k}) + s(age, by=Smoke, bs='cr', k={k})",
            data,
            family,
            weights="lives",
            method="fREML",
            discrete=True,
            select=True,
            knots=kn,
        )


@pytest.mark.parametrize(
    ("knots", "scale"),
    [
        # supplied knots at a fixed scale: knots dense at the low end missed at k 7 and 12 (section 70c)
        (True, 1.25),
        # supplied knots with the scale estimated (PR #134 review)
        (True, None),
        # default knots with the scale estimated: one of 640 draws missed, at k 12 (section 70c)
        (False, None),
    ],
)
def test_unmeasured_quasipoisson_forms_stay_refused(setup, knots, scale):
    _, pf, big = setup
    data = {c: pf._rows(v, np.arange(0, 2000)) for c, v in big.items()}
    formula = "deaths ~ Smoke + s(age, bs='cr', k=12) + s(age, by=Smoke, bs='cr', k=12)"
    kn = {"age": list(np.linspace(20, 75, 12))} if knots else None
    kw = {"weights": "exposure_adj", "method": "fREML", "discrete": True, "select": True, "knots": kn}
    with pytest.raises(HgamNotImplementedError, match="select=True with a factor-by smooth"):
        gam(formula, data, "quasipoisson", scale=scale, **kw)
    kw["allow_unverified_select"] = True
    assert gam(formula, data, "quasipoisson", scale=scale, **kw).converged
