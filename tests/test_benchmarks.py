"""The large-frame benchmark scripts (docs/PLAN.md, 0.2, slice 1): ``benchmarks/large_frame.py`` builds the
frame ``benchmarks/large_frame.R`` builds and writes every field ``benchmarks/compare.py`` reads, and its fit
meets the key-result gates against mgcv's fit of the same frame at n = 4000 (``make_fixtures.R`` section 51,
``large_frame_n4000``)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
FIELDS = {"side", "version", "n", "time_s", "times_s", "peak_rss_mb", "converged", "labels", "n_coef", "n_sp"}
FIELDS |= {"edf", "sp", "rows", "eta", "se", "frame_check"}


def _module(name: str):
    spec = importlib.util.spec_from_file_location(f"bench_{name}", BENCH / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


large_frame = _module("large_frame")
compare = _module("compare")


@pytest.fixture(scope="module")
def hgam_json(tmp_path_factory) -> dict:
    out = tmp_path_factory.mktemp("bench") / "hgam.json"
    assert large_frame.main(["--n", "4000", "--out", str(out), "--reps", "1"]) == 0
    return json.loads(out.read_text())


def test_large_frame_writes_every_field(hgam_json):
    assert FIELDS <= set(hgam_json)
    assert hgam_json["n"] == 4000 and len(hgam_json["times_s"]) == 1
    assert hgam_json["time_s"] > 0 and hgam_json["peak_rss_mb"] > 0
    assert len(hgam_json["rows"]) == len(hgam_json["eta"]) == len(hgam_json["se"]) == 1000
    assert len(hgam_json["sp"]) == hgam_json["n_sp"]


def test_frame_and_rows_are_rs(load_fixture):
    ref = load_fixture("large_frame_n4000")
    data = large_frame.build_frame(4000)
    assert large_frame.frame_check(data) == ref["frame_check"]
    assert large_frame.sample_rows(4000).tolist() == ref["rows"]
    # seq.default's arithmetic and round half to even, at sizes the ladder uses and one that is not round
    assert large_frame.sample_rows(500).tolist() == list(range(1, 501))
    for n in (100_000, 1_000_000, 30_000_000, 123_457):
        rows = large_frame.sample_rows(n)
        assert rows[0] == 1 and rows[-1] == n and rows.size == 1000 and np.all(np.diff(rows) > 0)


def test_large_frame_fit_meets_the_gates_against_mgcv(hgam_json, load_fixture, margin):
    ref = load_fixture("large_frame_n4000")
    # The fixture carries no timing (it is regenerated in CI); give it hgam's so only the key results decide.
    mgcv = {**ref, "version": ref["meta"]["mgcv"], "time_s": hgam_json["time_s"], "peak_rss_mb": 0.0}
    rows, ok = compare.compare(hgam_json, mgcv)
    assert ok, compare.markdown(rows, "large frame, n = 4000")
    eta = np.max(np.abs(np.asarray(hgam_json["eta"]) - ref["eta"]))
    se = np.max(np.abs(np.asarray(hgam_json["se"]) / np.asarray(ref["se"]) - 1))
    margin("large frame n=4000", "eta, max abs", eta, "1e-3 abs", "large_frame_n4000")
    margin("large frame n=4000", "se, max rel", se, "1% rel", "large_frame_n4000")


def test_compare_misses_and_refuses(hgam_json):
    worse = {
        **hgam_json,
        "eta": (np.asarray(hgam_json["eta"]) + 2e-3).tolist(),
        "time_s": 0.5 * hgam_json["time_s"],
    }
    rows, ok = compare.compare(hgam_json, worse)
    assert not ok
    missed = {quantity for quantity, _, _, passed in rows if passed is False}
    assert missed == {"eta, max abs difference", "wall time, median (s)"}


def test_compare_main_exit_status(hgam_json, tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(hgam_json))
    b.write_text(json.dumps(hgam_json))
    assert compare.main([str(a), str(b)]) == 0
    other = {**hgam_json, "frame_check": {**hgam_json["frame_check"], "DthCnt": -1}}
    b.write_text(json.dumps(other))
    assert compare.main([str(a), str(b)]) == 2
