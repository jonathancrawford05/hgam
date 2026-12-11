"""The production-shaped benchmark (``benchmarks/production_frame.py``, docs/PLAN.md "0.3", slice 1).

``production_frame.py`` must build the frame ``production_frame.R`` builds, code for code, up to the 9e6-row
rung (``make_fixtures.R`` section 58a). mgcv's fit of the production formula at 10^5 (58b) is recorded for
slice 9, and two gaps of PLAN 0.3's table are measured (58c). Until slices 2 to 8 land, hgam refuses the
formula: :func:`test_hgam_refuses_each_gap_by_name` lists every refusal, one term at a time. Each case is
removed by the slice that ports it, with that slice's fixture test as the replacement (SETTINGS condition 5).
"""

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

import hgam
from hgam.errors import HgamNotImplementedError
from hgam.frontend.api import Factor

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"


@pytest.fixture(scope="module")
def production_frame() -> ModuleType:
    spec = importlib.util.spec_from_file_location("bench_production_frame", BENCH / "production_frame.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def small_frame(production_frame) -> dict:
    return production_frame.frame(3000, companies=10, treaties=40)


def test_frame_matches_r_exactly(production_frame, load_fixture):
    ref = load_fixture("production_frame_integers")
    ours = production_frame.frame_integers(np.asarray(ref["i"], dtype=np.int64))
    assert set(ours) == set(ref["codes"])
    for name, values in ref["codes"].items():
        np.testing.assert_array_equal(ours[name], np.asarray(values, dtype=np.int64), err_msg=name)
    small = ref["small"]
    ours = production_frame.frame_integers(
        np.arange(500, dtype=np.int64), small["companies"], small["treaties"]
    )
    for name, values in small["codes"].items():
        np.testing.assert_array_equal(ours[name], np.asarray(values, dtype=np.int64), err_msg=name)


def test_frame_columns_match_r(production_frame, load_fixture):
    head = load_fixture("production_frame_integers")["head"]
    ours = production_frame.frame(20)
    assert set(ours) == set(head)
    for name, values in head.items():
        col = ours[name]
        if isinstance(col, Factor | production_frame.OrderedFactor):
            assert list(np.asarray(col.values)) == values, name
        else:  # jsonlite writes 15 significant digits; the integer codes above are held exactly
            np.testing.assert_allclose(
                col, np.asarray(values, dtype=np.float64), rtol=1e-14, atol=0, err_msg=name
            )


def test_mgcv_record_at_1e5_has_the_production_structure(production_frame, load_fixture):
    """58b, for slice 9: the scale is fixed as production fixes it, the fit is full rank, and the terms are
    the formula's, in its order."""
    ref = load_fixture("production_frame_1e5")
    assert ref["converged"] and not ref["scale_estimated"]
    assert ref["scale"] == production_frame.DISP_GRAIN == ref["disp_grain"]
    assert ref["rank"] == ref["n_coef"] == 1282
    assert len(re.findall(r"\b(?:s|ti)\(", production_frame.FORMULA)) == len(ref["labels"])
    assert ref["labels"] == [
        "s(age)",
        "s(age):Smoke_oS",
        "s(duration)",
        "s(duration):Smoke_oS",
        "s(log_Face_C)",
        "ti(AA,Dur)",
        "ti(AA,log_Face_Ct)",
        "s(company)",
        "s(company):prefWO",
        "s(company_treaty)",
    ]
    assert len(ref["rows"]) == len(ref["eta"]) == len(ref["se"]) == 1000


def test_gap_measurements(load_fixture):
    """58c: mgcv's cr constructor never reads m (gap 2), and an ordered by keeps one difference smooth
    (gap 6), with its constraint (9 coefficients at k = 10)."""
    ref = load_fixture("production_gaps")
    assert ref["cr_m"] == {"X_diff": 0, "S_diff": 0, "eta_diff": 0}
    assert ref["ordered_by"]["labels"] == ["s(age)", "s(age):Smoke_oS", "s(duration)"]
    assert ref["ordered_by"]["term_coef"] == [9, 9, 9]


GAPS = [  # PLAN 0.3's gap number, the formula, the bam keywords, the refusal's text
    (
        "1 numeric slopes",
        "deaths ~ Smoke + Pfd_NTelite_Eff + s(age, bs='cr')",
        {},
        "the bare term 'Pfd_NTelite_Eff' is a numeric column",
    ),
    ("2 m on cr", "deaths ~ s(age, bs='cr', m=1)", {}, r"argument 'm' in s\(age, bs='cr', m=1\)"),
    (
        "3 by on re",
        "deaths ~ s(age, bs='cr') + s(company, bs='re', by=prefWO)",
        {},
        r"by= on a random-effect smooth s\(company, bs='re', by=prefWO\)",
    ),
    (
        "5 select with s(x) beside s(x, by=factor)",
        "deaths ~ Smoke + s(age, bs='cr') + s(age, by=Smoke, bs='cr')",
        {},
        "select=True with a factor-by smooth of 'age' and another smooth of 'age'",
    ),
    ("6 ordered by", "deaths ~ s(age, by=Smoke_o, bs='cr')", {}, "column 'Smoke_o' is an ordered factor"),
    (
        "7 offset with prior weights",
        "deaths ~ s(age, bs='cr') + offset(log_exposure_adj)",
        {"weights": "exposure_adj"},
        "an offset together with prior weights is not ported",
    ),
]


@pytest.mark.parametrize(("gap", "formula", "kwargs", "message"), GAPS, ids=[g[0] for g in GAPS])
def test_hgam_refuses_each_gap_by_name(small_frame, gap, formula, kwargs, message):
    with pytest.raises(HgamNotImplementedError, match=message):
        hgam.bam(formula, small_frame, "quasipoisson", discrete=True, select=True, **kwargs)


def test_hgam_refuses_a_fixed_scale(small_frame):
    """Gap 4: ``hgam.bam`` has no ``scale=`` (slice 6), and the front end refuses it by name."""
    with pytest.raises(TypeError, match="scale"):
        hgam.bam("deaths ~ s(age, bs='cr')", small_frame, "quasipoisson", discrete=True, scale=1.25)  # type: ignore[call-arg]
    from hgam.frontend.api import gam

    with pytest.raises(HgamNotImplementedError, match="scale="):
        gam(
            "deaths ~ s(age, bs='cr')", small_frame, "quasipoisson", method="fREML", discrete=True, scale=1.25
        )


def test_re_terms_are_refused_before_the_dense_design_at_1e5(production_frame):
    """Gap 0: ``compact_design`` does not port ``re`` (slice 2), and at 10^5 rows the dense design of the two
    random effects (100000 x 1110, 0.83 GiB) is over ``DENSE_DESIGN_BYTES``, so the fit stops by name."""
    data = production_frame.frame(100_000)
    with pytest.raises(HgamNotImplementedError, match=r"'s\(company\)' is basis='re'.*100000 x 1110"):
        hgam.bam(
            "deaths ~ s(age, bs='cr') + s(company, bs='re') + s(company_treaty, bs='re')",
            data,
            "quasipoisson",
            discrete=True,
            select=True,
        )


def test_the_production_fit_is_refused_today(production_frame, small_frame):
    with pytest.raises(TypeError, match="scale"):
        production_frame.fit(small_frame)
