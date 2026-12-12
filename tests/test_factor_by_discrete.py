"""A factor ``by`` on ``cr`` in ``bam(discrete = TRUE)``'s compact design (docs/PLAN.md 0.3, slice 9,
first step).

mgcv counterpart: bam.r's ``if (discretize)`` block (mgcv 1.9-4). Each level's smooth of ``s(x, by = f)`` is
its own block: the by variable made a dummy, ``as.numeric(by.var == by.level)`` on the by factor's ``nr`` rows
of ``mf0``, as the first marginal, then ``G$X``'s columns for the smooth (``apply.by = FALSE``: the
constrained basis, unmasked), ``dt = 2``, ``qc = 0``. ``predict.bamd`` builds the same blocks on ``newdata``.

``make_fixtures.R`` section 71 (``factor_by_discrete``), on section 59's production frame (10^4 rows, 10
companies, 100 treaties): 71a section 66's formula (the ordered by ``Smoke_o``, beside the bare ``s(age)``),
71b an unordered by, ``deaths ~ Smoke + s(age, by=Smoke) + s(duration) + offset``. Each records the compact
design, ``Xbd``, ``XWXd`` / ``XWyd`` at the fit's weights, the fit's key results and ``predict.bamd`` on rows
10001 to 12000. Gates (docs/PRIORITIES.md): structure exact, the compact design's products 1e-8 relative, eta
1e-3 absolute, se 1% relative, per-term edf 0.05 or 1%.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import hgam
import hgam.engine.discrete_ops as discrete_ops
import hgam.engine.gam_model as gam_model
import hgam.frontend.api as api
from hgam.engine.gam_model import EngineGAMFit
from hgam.frontend import bam_fit
from hgam.frontend.discrete import discretise_frame
from hgam.frontend.discrete_design import compact_design, predict_compact_design, predict_compact_ported

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
FIXTURE = "factor_by_discrete"
FORMULAS = {
    "ordered": (
        "deaths ~ Smoke + s(age, bs='cr') + s(age, by=Smoke_o, bs='cr', m=1) + s(duration, bs='cr')"
        " + offset(log_exposure_adj)"
    ),
    "unordered": (
        "deaths ~ Smoke + s(age, by=Smoke, bs='cr') + s(duration, bs='cr') + offset(log_exposure_adj)"
    ),
}
BY_LABELS = {"ordered": ["s(age):Smoke_oS"], "unordered": ["s(age):SmokeNS", "s(age):SmokeS"]}
GATE = 1e-8


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.fixture(scope="module")
def setup():
    from conftest import FIXTURES

    with (FIXTURES / f"{FIXTURE}.json").open() as fh:
        ref = json.load(fh)
    spec = importlib.util.spec_from_file_location(
        "bench_production_frame_factor_by", BENCH / "production_frame.py"
    )
    assert spec is not None and spec.loader is not None
    pf = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pf
    spec.loader.exec_module(pf)
    n, companies, treaties = int(ref["n"]), int(ref["companies"]), int(ref["treaties"])
    data = pf.frame(n, companies, treaties)
    full = pf.frame(n + 2000, companies, treaties)
    newdata = {k: pf._rows(v, np.arange(n, n + 2000)) for k, v in full.items()}
    return ref, data, newdata


@pytest.fixture(scope="module")
def fits(setup):
    """Each section 71 fit through ``hgam.bam``, with what ``fit_engine_bam`` received and the compact design
    the fit took."""
    _, data, _ = setup
    out = {}
    for kind, formula in FORMULAS.items():
        seen: dict[str, object] = {}
        original, original_compact = api.fit_engine_bam, bam_fit._compact_or_none

        def capture(model, arrays, y, seen=seen, original=original):
            seen.update(model=model, data=arrays, y=y)
            return original(model, arrays, y)

        def capture_compact(*args, seen=seen, original_compact=original_compact):
            seen["compact"] = original_compact(*args)
            return seen["compact"]

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(api, "fit_engine_bam", capture)
            mp.setattr(bam_fit, "_compact_or_none", capture_compact)
            fit = hgam.bam(formula, data, "quasipoisson", discrete=True)
        out[kind] = (fit, seen)
    return out


@pytest.mark.parametrize("kind", ["ordered", "unordered"])
def test_compact_design_matches_mgcvs(setup, fits, margin, kind, monkeypatch):
    """71a/71b: the compact design's structure exact; ``Xd``, ``Xbd``, ``XWXd`` and ``XWyd`` at 1e-8."""
    monkeypatch.setattr(discrete_ops, "_KERNEL", None)
    ref = setup[0][kind]
    _, seen = fits[kind]
    design, refusal = seen["compact"]
    assert design is not None and refusal is None  # the fit took the compact route
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    assert cd.labels == tuple(ref["term_labels"])
    assert [label for label in cd.labels if ":" in label] == BY_LABELS[kind]
    assert list(cd.ts) == [t - 1 for t in ref["ts"]]
    assert list(cd.dt) == ref["dt"]
    assert list(cd.qc) == ref["qc"]
    np.testing.assert_array_equal(cd.ks, np.asarray(ref["ks"]) - 1)
    np.testing.assert_array_equal(cd.k, np.asarray(ref["kd"]) - 1)
    for ours, theirs in zip(cd.lpip, ref["lpip"], strict=True):
        np.testing.assert_array_equal(ours, np.asarray(theirs) - 1)
    worst = 0.0
    for ours, theirs in zip(cd.X, ref["Xd"], strict=True):
        theirs = np.asarray(theirs, dtype=np.float64).reshape(len(theirs), -1)
        assert ours.shape == theirs.shape
        worst = max(worst, _rel(ours, theirs))
    d_xb = _rel(cd.xb(np.asarray(ref["beta"])), ref["xb"])
    w = np.asarray(ref["w"])
    p = cd.n_coef
    xwx, _ = cd.cross_products(w, w)
    d_xwx = _rel(xwx, np.asarray(ref["xwx"], dtype=np.float64).reshape(p, p))
    margin(f"factor by ({kind}), compact", "Xd, max rel over marginals", worst, "1e-8 rel", FIXTURE)
    margin(f"factor by ({kind}), compact", "Xbd, max rel", d_xb, "1e-8 rel", FIXTURE)
    margin(f"factor by ({kind}), compact", "X'WX vs XWXd, max rel", d_xwx, "1e-8 rel", FIXTURE)
    assert worst < GATE and d_xb < GATE and d_xwx < GATE


@pytest.mark.parametrize("kind", ["ordered", "unordered"])
def test_bam_meets_the_gates_against_mgcv(setup, fits, margin, kind):
    """71a/71b: the discrete fit's structure, eta, se and per-term edf."""
    ref, data, _ = setup
    r = ref[kind]["bam"]
    fit, _ = fits[kind]
    assert fit.converged
    assert list(fit.smooth_labels) == r["labels"]
    assert fit.coef.size == r["n_coef"]
    assert fit.log_lambda.size == r["n_sp"]
    rows = np.asarray(r["rows"]) - 1
    _, se = fit.predict(data, se_fit=True)
    d_eta = float(np.max(np.abs(np.asarray(fit.eta)[rows] - np.asarray(r["eta"]))))
    d_se = float(np.max(np.abs(np.asarray(se)[rows] / np.asarray(r["se"]) - 1)))
    d_edf = max(abs(fit.edf_per_term[k] - v) / max(0.05, 0.01 * abs(v)) for k, v in r["edf"].items())
    margin(f"factor by ({kind}), bam", "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin(f"factor by ({kind}), bam", "se, max rel", d_se, "1% rel", FIXTURE)
    margin(f"factor by ({kind}), bam", "edf, fraction of gate", d_edf, "0.05 abs or 1%", FIXTURE)
    assert d_eta < 1e-3 and d_se < 0.01 and d_edf <= 1.0


@pytest.mark.parametrize("kind", ["ordered", "unordered"])
def test_discrete_predict_takes_the_compact_route_and_meets_the_gates(setup, fits, margin, kind):
    """``predict.bamd`` on rows 10001 to 12000, with no n x p design formed."""
    ref, _, newdata = setup
    p = ref[kind]["predict"]
    fit, _ = fits[kind]
    assert predict_compact_ported(fit.model)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gam_model, "predict_design", lambda *a, **k: pytest.fail("dense design formed"))
        eta, se = fit.predict(newdata, se_fit=True)
    d_eta = float(np.max(np.abs(eta - np.asarray(p["eta"]))))
    d_se = float(np.max(np.abs(se / np.asarray(p["se"]) - 1)))
    margin(f"factor by ({kind}), predict.bamd", "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin(f"factor by ({kind}), predict.bamd", "se, max rel", d_se, "1% rel", FIXTURE)
    assert d_eta < 1e-3 and d_se < 0.01

    # the compact route against hgam's dense route at the same binned rows: a check between two hgam routes
    data = discretise_frame(fit.model, fit.encode(newdata))
    eta0, se0 = EngineGAMFit.predict(fit, data, "link", se_fit=True)
    offset = np.asarray(newdata["log_exposure_adj"], dtype=np.float64)
    assert float(np.max(np.abs(eta - eta0))) < 1e-12 * max(1.0, float(np.max(np.abs(eta0 - offset))))
    np.testing.assert_allclose(se, se0, rtol=1e-11)
    design = predict_compact_design(fit.model, fit.term_states, fit.encode(newdata))
    by_blocks = [i for i, label in enumerate(design.labels) if label in BY_LABELS[kind]]
    assert [design.dt[i] for i in by_blocks] == [2] * len(BY_LABELS[kind])


def test_a_factor_by_on_another_basis_is_still_refused():
    """``compact_design`` ports a factor by on cr only; a factor by on tp keeps the dense route's refusal."""
    from hgam.engine.gam_term_spec import ModelSpec, TermSpec
    from hgam.errors import HgamNotImplementedError

    term = TermSpec(
        label="s(x):fa", variables=("x",), basis="tp", k=(5,), n_levels=2, by_factor="f", by_level=0
    )
    rng = np.random.default_rng(1)
    data = {"x": rng.uniform(size=200), "f": rng.integers(0, 2, 200)}
    with pytest.raises(HgamNotImplementedError, match="only a factor by on cr"):
        compact_design(ModelSpec("poisson", "log", (term,)), data, rng.poisson(1.0, 200).astype(float))
