"""The production-shaped benchmark of docs/PLAN.md ("0.3: the production specification"), hgam's side.

Usage: ``python benchmarks/production_frame.py --n N --out FILE [--companies C] [--treaties T]``

Builds the synthetic frame of ``n`` rows that ``benchmarks/production_frame.R`` builds in R (the same integer
codes, from exact integer arithmetic below 2^53, as ``large_frame`` does), with the production formula's
columns, and fits the production formula (:data:`FORMULA`) with ``hgam.bam(..., discrete=True,
select=True, scale=DISP_GRAIN, nthreads=1)``. It writes the JSON ``benchmarks/compare.py`` reads, as
``large_frame.py`` does.

Until PLAN 0.3's slices 2 to 8 are done, hgam refuses this formula: the script then exits non-zero with the
refusal. ``tests/test_production_frame.py`` lists each refusal by name.

The formula's exact text is Jonathan's (his gap report, not in this repository); :data:`FORMULA` is
reconstructed from PLAN 0.3's gap table and column list. The ``k`` values are mgcv's defaults.
"""

import argparse
import importlib.util
import json
import platform
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

import hgam
from hgam.frontend.api import Factor

P = 2147483647  # 2^31 - 1, prime; see large_frame.P for why every value stays exact

STREAMS = {  # name: (b, c, multiplier), as large_frame.STREAMS, with new constants
    "age": (31, 41, 48271),
    "dur": (37, 43, 16807),
    "face": (41, 47, 69621),
    "smoke": (43, 53, 39373),
    "pref": (47, 59, 40692),
    "treaty": (53, 61, 40014),
    "expo": (59, 67, 48271),
    "u": (61, 71, 16807),
    "comp": (67, 73, 69621),
    "comp_pw": (71, 79, 39373),
    "tr": (73, 83, 40692),
}

DISP_GRAIN = 1.25
"""The fixed dispersion production passes as ``scale = disp_grain``."""

FORMULA = (
    "deaths ~ Smoke + Pfd_NTelite_Eff + Pfd_NTpref_Eff + Pfd_TBpref_Eff"
    " + s(age, bs='cr') + s(age, by=Smoke_o, bs='cr', m=1)"
    " + s(duration, bs='cr') + s(duration, by=Smoke_o, bs='cr', m=1)"
    " + s(log_Face_C, bs='cr') + ti(AA, Dur, bs='cr') + ti(AA, log_Face_Ct, bs='cr')"
    " + s(company, bs='re') + s(company, bs='re', by=prefWO) + s(company_treaty, bs='re')"
    " + offset(log_exposure_adj)"
)
"""The production formula as reconstructed in ``docs/routines/CONTINUATION.md`` (0.3, slice 1)."""


def _hash(i: np.ndarray, stream: str) -> np.ndarray:
    b, c, a = STREAMS[stream]
    return ((i * i + b * i + c) % P) * a % P


def frame_integers(i: np.ndarray, companies: int = 100, treaties: int = 1000) -> dict[str, np.ndarray]:
    """The frame's integer codes at 0-based row indices ``i`` (int64). ``tests/test_production_frame.py``
    holds these to R's (``oracle/make_fixtures.R`` section 58). A treaty belongs to company ``treaty %
    companies``; the company and treaty effects hash the level, not the row."""
    i = np.asarray(i, dtype=np.int64)
    age = 20 + _hash(i, "age") % 56  # issue age, 20 .. 75
    dur = 1 + _hash(i, "dur") % 25  # policy year, 1 .. 25
    face = _hash(i, "face") % 41  # 10 * log_Face_C + 20, 0 .. 40
    smoke = (_hash(i, "smoke") % 5 == 0).astype(np.int64)  # 1 is "S", a fifth of rows
    pref = _hash(i, "pref") % 3  # 0 residual, 1 preferred, 2 elite (non-smokers); smokers: 1 or 2 is TBpref
    treaty = _hash(i, "treaty") % treaties
    company = treaty % companies
    expo = 50 + _hash(i, "expo") % 951  # 100 * exposure_adj, 50 .. 1000
    wear = np.maximum(0, 16 - dur)  # 15 * the preferred effects' wear-off weight, 0 .. 15
    elite = (1 - smoke) * (pref == 2)
    npref = (1 - smoke) * (pref == 1)
    tbpref = smoke * (pref >= 1)
    pref_wo = (pref >= 1).astype(np.int64)
    # Death rate per 1e7, an exact integer: each step multiplies by an integer ratio and floors.
    a40 = 40 * (age + dur - 1)
    r = (240_000_000 + a40**3) // 80_000  # Gompertz-like rise in attained age
    r = r * (7600 + smoke * (11400 - 2 * a40)) // 7600
    r = r * (150_000 - wear * (3000 * elite + 2000 * npref + 1500 * tbpref)) // 150_000
    r = r * (10_000 - 150 * (face - 20)) // 10_000
    r = r * (600 + 40 * np.minimum(dur, 10)) // 1000
    r = r * (800 + _hash(company, "comp") % 401) // 1000
    r = r * (1000 + pref_wo * (_hash(company, "comp_pw") % 301 - 150)) // 1000
    r = r * (900 + _hash(treaty, "tr") % 201) // 1000
    expected = expo * r  # deaths times 1e9
    deaths = (expected + _hash(i, "u") % 1_000_000_000) // 1_000_000_000  # stochastic rounding
    return {
        "age": age,
        "dur": dur,
        "face": face,
        "smoke": smoke,
        "elite": elite * wear,
        "npref": npref * wear,
        "tbpref": tbpref * wear,
        "pref_wo": pref_wo,
        "company": company,
        "treaty": treaty,
        "expo": expo,
        "deaths": deaths,
    }


def frame(n: int, companies: int = 100, treaties: int = 1000) -> dict[str, Any]:
    """The production-shaped frame of ``n`` rows, as ``hgam.bam`` takes it. Level labels are zero-padded, so
    R's and hgam's level orders agree."""
    z = frame_integers(np.arange(n, dtype=np.int64), companies, treaties)
    smoke = np.array(["NS", "S"])[z["smoke"]]
    face = (z["face"] - 20) / 10.0
    exposure = z["expo"] / 100.0
    company_levels = [f"C{j:04d}" for j in range(companies)]
    treaty_levels = [f"T{j:05d}" for j in range(treaties)]
    return {
        "age": z["age"].astype(np.float64),
        "duration": z["dur"].astype(np.float64),
        "AA": (z["age"] + z["dur"] - 1).astype(np.float64),
        "Dur": z["dur"].astype(np.float64),
        "log_Face_C": face,
        "log_Face_Ct": np.clip(face, -1.0, 1.5),
        "Smoke": Factor(smoke, levels=["NS", "S"]),
        "Smoke_o": Factor(smoke, levels=["NS", "S"], ordered=True),
        "Pfd_NTelite_Eff": z["elite"] / 15.0,
        "Pfd_NTpref_Eff": z["npref"] / 15.0,
        "Pfd_TBpref_Eff": z["tbpref"] / 15.0,
        "prefWO": z["pref_wo"].astype(np.float64),
        "company": Factor(np.array(company_levels)[z["company"]], levels=company_levels),
        "company_treaty": Factor(np.array(treaty_levels)[z["treaty"]], levels=treaty_levels),
        "exposure_adj": exposure,
        "log_exposure_adj": np.log(exposure),
        "deaths": z["deaths"].astype(np.float64),
    }


def fit(data: dict[str, Any], knots: dict[str, list[float]] | None = None, nthreads: int = 1) -> Any:
    """The production fit, with mgcv's default knots unless ``knots`` (``bam``'s ``knots=``, one list per
    covariate) is given. Every term is accepted since PLAN 0.3 slice 8 (``select=True`` beside the ordered by
    smooths, ``make_fixtures.R`` section 70)."""
    return hgam.bam(
        FORMULA,
        data=data,
        family="quasipoisson",
        weights="exposure_adj",
        knots=knots,
        method="fREML",
        discrete=True,
        select=True,
        scale=DISP_GRAIN,
        nthreads=nthreads,
    )


def _large_frame() -> ModuleType:
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("bench_large_frame", here / "large_frame.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _rows(col: Any, idx: np.ndarray) -> Any:
    if isinstance(col, Factor):
        return Factor(np.asarray(col.values)[idx], levels=col.levels, ordered=col.ordered)
    return col[idx]


def run(
    n: int, repeats: int = 3, companies: int = 100, treaties: int = 1000, nthreads: int = 1
) -> dict[str, Any]:
    """Time the production fit on the ``n``-row frame and record it as ``large_frame.run_data`` does."""
    lf = _large_frame()
    data = frame(n, companies, treaties)
    b, times = lf.timed(lambda: fit(data, nthreads=nthreads), repeats)
    rows = lf.sample_rows(n)
    at = {k: _rows(v, rows - 1) for k, v in data.items()}
    _, se = b.predict(at, se_fit=True)
    smooths = b.summary().smooths
    return {
        "side": "hgam",
        "version": hgam.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": lf.package_version("scipy"),
        "numba": lf.package_version("numba"),
        "setup": lf.setup_record(nthreads),
        "n": int(n),
        "frame": "production",
        "companies": companies,
        "treaties": treaties,
        "time_s": float(np.median(times)),
        "times_s": times,
        "peak_rss_mb": lf.peak_rss_mb(),
        "converged": bool(b.converged),
        "labels": list(b.smooth_labels),
        "n_coef": int(b.coef.size),
        "n_sp": int(b.log_lambda.size),
        "rank": int(b.coef_full.size - len(b.pivoted_columns)),
        "edf": {label: float(v) for label, v in b.edf_per_term.items()},
        "sp": [float(v) for v in np.exp(b.log_lambda)],
        "rows": [int(r) for r in rows],
        "eta": [float(v) for v in np.asarray(b.eta)[rows - 1]],
        "se": [float(v) for v in se],
        # summary()'s smooth-term rows as mgcv's s.table: edf, Ref.df, Chi.sq, p-value
        "s_names": [t.label for t in smooths],
        "s_table": [
            [float(t.edf), None if t.ref_df is None else float(t.ref_df), t.chi_sq, t.p_value]
            for t in smooths
        ],
        **lf.deviance_record(b),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--repeats", type=int, default=3, help="timed fits after the warm-up (default 3)")
    parser.add_argument("--companies", type=int, default=100)
    parser.add_argument("--treaties", type=int, default=1000)
    parser.add_argument(
        "--nthreads", type=int, default=1, help="bam's nthreads (needs hgam[threads] above 1)"
    )
    args = parser.parse_args(argv)
    if not 0 < args.companies <= args.treaties:
        parser.error("need 0 < --companies <= --treaties")
    result = run(args.n, args.repeats, args.companies, args.treaties, args.nthreads)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1)
    print(
        f"hgam n={args.n} time_s={result['time_s']:.3f} peak_rss_mb={result['peak_rss_mb']:.0f}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
