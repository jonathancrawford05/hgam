"""The large-frame benchmark scripts (``benchmarks/``, docs/PLAN.md "0.2: speed and large data", slice 1).

``benchmarks/large_frame.py`` must build the frame ``benchmarks/large_frame.R`` builds, value for value, at
every rung up to 3e7 rows; it must write every field ``benchmarks/compare.py`` reads; and on the 4000-row
frame its fit must meet the key-result gates against mgcv's record of the same fit (``make_fixtures.R``
section 51), judged by ``compare.py`` itself.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"

FIELDS = (
    "n",
    "time_s",
    "times_s",
    "peak_rss_mb",
    "converged",
    "labels",
    "n_coef",
    "n_sp",
    "rank",
    "edf",
    "sp",
    "rows",
    "eta",
    "se",
)
"""What docs/PLAN.md's benchmark contract lists (``n``, ``time_s``, ``peak_rss_mb``, ``edf``, ``sp``, ``eta``
and ``se`` at the sampled rows), and the structure and row fields ``compare.py`` checks."""


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"bench_{name}", BENCH / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def large_frame() -> ModuleType:
    return _load("large_frame")


@pytest.fixture(scope="module")
def compare() -> ModuleType:
    return _load("compare")


@pytest.fixture(scope="module")
def run_4000(large_frame, tmp_path_factory) -> dict:
    out = tmp_path_factory.mktemp("bench") / "hgam.json"
    assert large_frame.main(["--n", "4000", "--out", str(out), "--repeats", "1"]) == 0
    return json.loads(out.read_text())


def test_frame_matches_r_exactly(large_frame, load_fixture):
    ref = load_fixture("bench_frame_integers")
    codes = large_frame.frame_integers(np.asarray(ref["i"], dtype=np.int64))
    assert set(codes) == set(ref["codes"])
    for name, values in ref["codes"].items():
        np.testing.assert_array_equal(codes[name], np.asarray(values, dtype=np.int64), err_msg=name)
    # The codes the frame is built from stay in range at the far end too, and every row has deaths <=
    # exposure.
    assert (codes["deaths"] <= codes["expo"]).all() and (codes["deaths"] >= 0).all()


def test_sample_rows_are_rs(large_frame, load_fixture):
    ref = load_fixture("bench_large_frame_4000")
    assert large_frame.sample_rows(4000).tolist() == ref["rows"]


def test_large_frame_writes_every_field(run_4000):
    assert set(FIELDS) <= set(run_4000)
    assert run_4000["n"] == 4000 and len(run_4000["times_s"]) == 1
    assert len(run_4000["rows"]) == len(run_4000["eta"]) == len(run_4000["se"]) == 1000
    assert run_4000["time_s"] > 0 and run_4000["peak_rss_mb"] > 0


def test_large_frame_meets_key_results_against_mgcv(run_4000, compare, load_fixture, margin):
    ref = load_fixture("bench_large_frame_4000")
    rows = compare.key_result_rows(run_4000, ref)
    assert all(r.ok for r in rows), compare.table(rows)
    eta = np.max(np.abs(np.asarray(run_4000["eta"]) - np.asarray(ref["eta"])))
    se = np.max(np.abs(np.asarray(run_4000["se"]) / np.asarray(ref["se"]) - 1))
    edf = max(abs(run_4000["edf"][t] - v) for t, v in ref["edf"].items())
    margin("benchmark frame, n = 4000", "eta, max abs", eta, "1e-3 abs", "bench_large_frame_4000")
    margin("benchmark frame, n = 4000", "se, max rel", se, "1% rel", "bench_large_frame_4000")
    margin(
        "benchmark frame, n = 4000", "per-term edf, max abs", edf, "0.05 abs or 1%", "bench_large_frame_4000"
    )


def test_compare_exits_non_zero_on_a_miss(run_4000, compare, load_fixture, tmp_path):
    ref = dict(load_fixture("bench_large_frame_4000"), time_s=1e9, times_s=[1e9], peak_rss_mb=1.0)
    h_path, m_path = tmp_path / "h.json", tmp_path / "m.json"
    h_path.write_text(json.dumps(run_4000))
    m_path.write_text(json.dumps(ref))
    assert compare.main([str(h_path), str(m_path)]) == 0
    slow = dict(ref, time_s=run_4000["time_s"] / 2)
    m_path.write_text(json.dumps(slow))
    assert compare.main([str(h_path), str(m_path)]) == 1
    shifted = dict(ref, eta=[v + 2e-3 for v in ref["eta"]])
    m_path.write_text(json.dumps(shifted))
    assert compare.main([str(h_path), str(m_path)]) == 1
