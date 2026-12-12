"""The production formula end to end at 10^5 rows (docs/PLAN.md 0.3, slice 9, second step).

``benchmarks/production_frame.fit`` is Jonathan's production specification as written:
``bam(discrete = TRUE, select = TRUE, scale = 1.25)``, quasipoisson, the offset, prior weights, the ordered
``by`` smooths, two ``ti`` terms and three ``re`` terms (100 companies, 1000 treaties). ``make_fixtures.R``
section 58b (``production_frame_1e5``) records mgcv's fit of the same frame. Gates (docs/PRIORITIES.md, "The
production specification"): structure exact, eta 1e-3 absolute, se 1% relative, per-term edf 0.05 or 1%. The
fit takes the compact design (no n x p matrix): it is 100000 x 1282, above the dense-design budget.

The ``summary`` smooth-term rows are not held here: 58b does not record them, and ``reTest`` with ``re`` terms
beside a smooth (``recov``'s ``re`` branch) is not ported, so hgam reports them as ``None``.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from hgam.frontend import bam_fit

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
FIXTURE = "production_frame_1e5"


@pytest.fixture(scope="module")
def setup():
    from conftest import FIXTURES

    with (FIXTURES / f"{FIXTURE}.json").open() as fh:
        ref = json.load(fh)
    spec = importlib.util.spec_from_file_location("bench_production_frame_fit", BENCH / "production_frame.py")
    assert spec is not None and spec.loader is not None
    pf = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pf
    spec.loader.exec_module(pf)
    assert (int(ref["companies"]), int(ref["treaties"])) == (100, 1000)
    data = pf.frame(int(ref["n"]), int(ref["companies"]), int(ref["treaties"]))
    seen: dict[str, object] = {}
    original = bam_fit._compact_or_none

    def capture(*args):
        seen["compact"] = original(*args)
        return seen["compact"]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bam_fit, "_compact_or_none", capture)
        fit = pf.fit(data)
    return ref, data, fit, seen


def test_the_production_fit_takes_the_compact_design(setup):
    _, _, _, seen = setup
    design, refusal = seen["compact"]
    assert design is not None and refusal is None


def test_the_production_fit_meets_the_gates_against_mgcv(setup, margin):
    """58b: structure exact; eta, se and per-term edf at their gates."""
    ref, data, fit, _ = setup
    assert ref["converged"] and not ref["scale_estimated"]
    assert fit.converged
    assert list(fit.smooth_labels) == ref["labels"]
    assert fit.coef.size == ref["n_coef"]
    assert fit.log_lambda.size == ref["n_sp"]
    rows = np.asarray(ref["rows"]) - 1
    _, se = fit.predict(data, se_fit=True)
    d_eta = float(np.max(np.abs(np.asarray(fit.eta)[rows] - np.asarray(ref["eta"]))))
    d_se = float(np.max(np.abs(np.asarray(se)[rows] / np.asarray(ref["se"]) - 1)))
    d_edf = max(abs(fit.edf_per_term[k] - v) / max(0.05, 0.01 * abs(v)) for k, v in ref["edf"].items())
    margin("production fit, 10^5", "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin("production fit, 10^5", "se, max rel", d_se, "1% rel", FIXTURE)
    margin("production fit, 10^5", "edf, fraction of gate", d_edf, "0.05 abs or 1%", FIXTURE)
    assert d_eta < 1e-3 and d_se < 0.01 and d_edf <= 1.0
