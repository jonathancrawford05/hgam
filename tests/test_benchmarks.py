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
    # The default configuration (no kernel), so the time gate applies in CI's test-fast job too.
    h = dict(run_4000, kernel=False, kernel_all_rows=False, distinct_share=0.9, frame="synthetic")
    ref = dict(load_fixture("bench_large_frame_4000"), time_s=1e9, times_s=[1e9], peak_rss_mb=1.0)
    h_path, m_path = tmp_path / "h.json", tmp_path / "m.json"
    h_path.write_text(json.dumps(h))
    m_path.write_text(json.dumps(ref))
    assert compare.main([str(h_path), str(m_path)]) == 0
    # Synthetic frame: within 2.5x of mgcv passes, beyond it misses (PRIORITIES, revised on PR #105).
    m_path.write_text(json.dumps(dict(ref, time_s=h["time_s"] / 2)))
    assert compare.main([str(h_path), str(m_path)]) == 0
    m_path.write_text(json.dumps(dict(ref, time_s=h["time_s"] / 3)))
    assert compare.main([str(h_path), str(m_path)]) == 1
    shifted = dict(ref, eta=[v + 2e-3 for v in ref["eta"]])
    m_path.write_text(json.dumps(shifted))
    assert compare.main([str(h_path), str(m_path)]) == 1


def test_compare_time_rules_by_frame_and_configuration(run_4000, compare, load_fixture):
    ref = dict(load_fixture("bench_large_frame_4000"), peak_rss_mb=1.0)
    default = dict(run_4000, kernel=False, kernel_all_rows=False, distinct_share=0.9)

    def time_ok(h, ratio, m_frame=None):
        m = dict(ref, time_s=h["time_s"] / ratio)
        if m_frame is not None:
            m["frame"] = m_frame
        return compare.run_time_rows(h, m)[0].ok

    # Whole years and private data: no slower than mgcv.
    for frame in ("whole_years", "private"):
        h = dict(default, frame=frame)
        assert time_ok(h, 1.0) and not time_ok(h, 1.2), frame
        assert time_ok(dict(h, **{"setup": {"nthreads": 4}}), 1.2), frame
    # A record from before the field is the synthetic frame.
    legacy = {k: v for k, v in default.items() if k != "frame"}
    assert time_ok(legacy, 2.4) and not time_ok(legacy, 2.6)
    # [fast], kernel_all_rows, a distinct_share override or more threads: time and memory reported, not gated.
    threads = {"setup": {"nthreads": 4}}
    for override in ({"kernel": True}, {"kernel_all_rows": True}, {"distinct_share": 1.0}, threads):
        h = dict(default, frame="synthetic", n=30_000_000, peak_rss_mb=9000.0, **override)
        rows = compare.run_time_rows(h, dict(ref, time_s=h["time_s"] / 10))
        assert all(r.ok for r in rows) and "not gated" in rows[0].gate, override
    # [fast] on every row and four threads: no slower than mgcv at 10^6 and 10^7, reported elsewhere.
    four = dict(default, frame="synthetic", kernel=True, setup={"nthreads": 4})
    for every_row in ({"kernel_all_rows": True}, {"distinct_share": 1.0}):
        for n in (1_000_000, 10_000_000):
            h = dict(four, n=n, **every_row)
            assert time_ok(h, 1.0) and not time_ok(h, 1.1), (every_row, n)
    h = dict(four, n=1_000_000, kernel_all_rows=True)
    for other in (
        {"n": 100_000},
        {"kernel_all_rows": False},
        {"setup": {"nthreads": 2}},
        {"frame": "whole_years"},
    ):
        assert time_ok(dict(h, **other), 1.1), other
    # Default configuration at 3e7: the memory gate holds.
    h = dict(default, frame="synthetic", n=30_000_000, peak_rss_mb=9000.0)
    assert not compare.run_time_rows(h, dict(ref, time_s=h["time_s"]))[1].ok
    # The production frame (0.3): within 2.5x, and 8 GB from 9e6 rows (below that, reported).
    h = dict(default, frame="production")
    assert time_ok(h, 2.4, "production") and not time_ok(h, 2.6, "production")
    for n, ok in ((9_000_000, False), (1_000_000, True)):
        h = dict(default, frame="production", n=n, peak_rss_mb=9000.0)
        assert compare.run_time_rows(h, dict(ref, frame="production", time_s=h["time_s"]))[1].ok is ok, n
    # The two records must describe the same frame when both say which.
    rows = compare.key_result_rows(dict(default, frame="whole_years"), dict(ref, frame="synthetic"))
    assert not next(r for r in rows if r.quantity == "frame").ok


def test_compare_judges_time_on_the_median_pair(run_4000, compare, load_fixture, tmp_path, capsys):
    """Several pairs (docs/PLAN.md 0.6, slice 1): the gate is on the median of the per-pair ratios, and the
    key results, the set-up and hgam's largest peak are held on every pair."""
    setup = {
        "cpu": "a processor",
        "cores": 4,
        "nthreads": 1,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "blas": "some BLAS",
    }
    base = dict(run_4000, kernel=False, kernel_all_rows=False, distinct_share=0.9, frame="synthetic")
    h = dict(base, time_s=10.0, setup=setup)
    m = dict(load_fixture("bench_large_frame_4000"), peak_rss_mb=1.0, setup=dict(setup, blas="another"))

    def run(pairs) -> tuple[int, str]:
        files = []
        for i, records in enumerate(pairs):
            for side, record in zip("hm", records, strict=True):
                files.append(str(tmp_path / f"{side}{i}.json"))
                Path(files[-1]).write_text(json.dumps(record))
        code = compare.main(files)
        return code, capsys.readouterr().out

    def ratios(*values, **h_fields):
        return [(dict(h, **h_fields), dict(m, time_s=10.0 / r)) for r in values]

    # One slow pair does not miss the gate, and two do, whichever pairs they are.
    code, text = run(ratios(9.0, 1.0, 1.2))
    assert code == 0 and "1.20 (from 1.00 to 9.00)" in text
    assert run(ratios(1.0, 9.0, 3.0))[0] == 1
    # The key results of a later pair are held as the first's are.
    pairs = ratios(1.0, 1.0, 1.0)
    pairs[2] = (pairs[2][0], dict(pairs[2][1], eta=[v + 2e-3 for v in m["eta"]]))
    code, text = run(pairs)
    assert code == 1 and "missed: eta, max abs" in text
    # Unequal thread settings are not a comparison of the two programs; the BLAS is shown, not held.
    pairs = ratios(1.0, 1.0, 1.0)
    pairs[1] = (pairs[1][0], dict(pairs[1][1], setup=dict(setup, OMP_NUM_THREADS="4")))
    code, text = run(pairs)
    assert code == 1 and "missed: OMP_NUM_THREADS" in text
    # A record without its set-up is said to be unchecked, not passed over in silence.
    code, text = run([(h, {key: v for key, v in dict(m, time_s=10.0).items() if key != "setup"})])
    assert code == 0 and "not checked: mgcv's record has none" in text
    pairs = ratios(1.0, 1.0, 1.0)
    pairs[1] = (pairs[1][0], {key: v for key, v in pairs[1][1].items() if key != "setup"})
    code, text = run(pairs)
    assert code == 0 and "every gate met; machine and threads not checked: mgcv's record has none" in text
    # hgam's largest peak is the one the memory gate holds.
    big = [(dict(p, n=30_000_000), dict(q, n=30_000_000)) for p, q in ratios(1.0, 1.0, 1.0)]
    assert run(big)[0] == 0
    big[1] = (dict(big[1][0], peak_rss_mb=9000.0), big[1][1])
    code, text = run(big)
    assert code == 1 and "Missed: peak_rss_mb (hgam / mgcv)." in text
    # An odd number of files is not a list of pairs.
    assert compare.main(["one.json", "two.json", "three.json"]) == 2


def test_compare_hgam_alone(run_4000, compare, tmp_path, capsys):
    """A size mgcv cannot fit: hgam's convergence, rank and memory are held, and its time is reported."""
    h = dict(run_4000, kernel=False, kernel_all_rows=False, distinct_share=0.9, n=30_000_000)
    path = tmp_path / "h.json"
    for change, code in (({}, 0), ({"peak_rss_mb": 9000.0}, 1), ({"converged": False}, 1)):
        path.write_text(json.dumps(dict(h, **change)))
        assert compare.main(["--alone", str(path), str(path)]) == code, change
        text = capsys.readouterr().out
        assert "not fitted at this size" in text
        assert f"| processor | {h['setup']['cpu']} | reported | pass |" in text


def test_pairs_runs_the_two_sides_in_turn(tmp_path, capfd, load_fixture):
    """``pairs.py`` with a stand-in for ``Rscript`` that writes mgcv's committed record of the same frame: the
    order of the runs, one thread on both sides, and the table over the pairs."""
    pairs = _load("pairs")
    log = tmp_path / "log"
    stub = tmp_path / "rscript.py"
    fixture = tmp_path / "mgcv.json"
    record = dict(load_fixture("bench_large_frame_4000"), time_s=1e6, times_s=[1e6], peak_rss_mb=1.0)
    fixture.write_text(json.dumps(record))
    stub.write_text(
        "import os, pathlib, shutil, sys\n"
        "script, n, out, repeats = sys.argv[1:]\n"
        "assert not list(pathlib.Path(out).parent.glob('hgam-' + out.split('-')[-1]))\n"
        "line = ' '.join([script, n, repeats, os.environ['OMP_NUM_THREADS']]) + chr(10)\n"
        f"open({str(log)!r}, 'a').write(line)\n"
        f"shutil.copy({str(fixture)!r}, out)\n"
    )
    out = tmp_path / "out"
    code = pairs.main(
        ["--n", "4000", "--pairs", "2", "--out", str(out), "--rscript", f"{sys.executable} {stub}"]
    )
    text = capfd.readouterr().out
    assert code == 0, text
    assert log.read_text().splitlines() == ["benchmarks/large_frame.R 4000 1 1"] * 2
    assert sorted(p.name for p in out.iterdir()) == [
        "hgam-1.json",
        "hgam-2.json",
        "mgcv-1.json",
        "mgcv-2.json",
    ]
    h = json.loads((out / "hgam-2.json").read_text())
    assert len(h["times_s"]) == 1
    assert h["setup"]["OPENBLAS_NUM_THREADS"] == h["setup"]["OMP_NUM_THREADS"] == "1"
    assert "time ratio, median of 2 pairs" in text and "All gates met." in text
    with pytest.raises(SystemExit):
        pairs.main(["--n", "4000", "--out", str(out), "--frame", "production", "--whole-years"])


def test_pairs_passes_nthreads_to_both_sides(tmp_path, capfd, load_fixture):
    """``pairs.py --nthreads 2`` (docs/PLAN.md 0.6, slice 4): ``bam``'s ``nthreads`` on both sides, one BLAS
    thread on both, and the count in both records' setup."""
    pytest.importorskip("threadpoolctl")
    pairs = _load("pairs")
    stub = tmp_path / "rscript.py"
    fixture = tmp_path / "mgcv.json"
    setup = _load("large_frame").setup_record(nthreads=2)
    setup |= {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    record = dict(load_fixture("bench_large_frame_4000"), time_s=1e6, times_s=[1e6], peak_rss_mb=1.0)
    fixture.write_text(json.dumps(dict(record, setup=setup)))
    stub.write_text(
        "import os, shutil, sys\n"
        "assert sys.argv[4:] == ['1', 'nthreads=2'] and os.environ['OPENBLAS_NUM_THREADS'] == '1'\n"
        f"shutil.copy({str(fixture)!r}, sys.argv[3])\n"
    )
    out = tmp_path / "out"
    code = pairs.main(
        ["--n", "4000", "--pairs", "1", "--nthreads", "2", "--out", str(out)]
        + ["--rscript", f"{sys.executable} {stub}"]
    )
    text = capfd.readouterr().out
    assert code == 0, text
    h = json.loads((out / "hgam-1.json").read_text())
    assert h["setup"]["nthreads"] == 2 and h["setup"]["OPENBLAS_NUM_THREADS"] == "1"
    assert "| nthreads | 2 / 2 | equal | pass |" in text


def test_compare_summary_rows(compare):
    """The production records' smooth-term rows (0.3 slice 9, seventh step): Ref.df exact, Chi.sq 1% and
    the p-value gate on every row when mgcv's R zeroes chol's trailing rows; otherwise the re rows and the
    p-values are reported, not gated (as tests/test_production_fit.py does at 10^5)."""
    m = {
        "s_names": ["s(age)", "s(company)"],
        "s_table": [[3.1, 9.0, 120.0, 1e-6], [40.2, 99.0, 500.0, 0.2]],
        "random": [False, True],
        "chol_zeroes_trailing": True,
    }
    h = dict(m, s_table=[[3.1, 9.0, 120.6, 1.0e-6], [40.2, 99.0, 504.0, 0.2015]])
    assert compare.summary_rows({}, m) == []  # records without the rows (the other frames)
    assert all(r.ok for r in compare.summary_rows(h, m))
    # Chi.sq beyond 1% on a non-re row, Ref.df off by one, or a p-value beyond its gate: a miss.
    for bad in (
        [[3.1, 9.0, 122.0, 1e-6], [40.2, 99.0, 500.0, 0.2]],
        [[3.1, 8.0, 120.0, 1e-6], [40.2, 99.0, 500.0, 0.2]],
        [[3.1, 9.0, 120.0, 1e-6], [40.2, 99.0, 500.0, 0.21]],
    ):
        assert not all(r.ok for r in compare.summary_rows(dict(h, s_table=bad), m)), bad
    # From an R that keeps the trailing rows: the re row's Chi.sq and every p-value are reported only.
    m_old = dict(m, chol_zeroes_trailing=False)
    loose = [[3.1, 9.0, 120.0, 1e-6], [40.2, 98.0, 700.0, 0.5]]
    rows = compare.summary_rows(dict(h, s_table=loose), m_old)
    assert all(r.ok for r in rows) and any(r.gate == "reported" for r in rows)
    assert not all(
        r.ok for r in compare.summary_rows(dict(h, s_table=[[3.1, 9.0, 130.0, 1e-6], loose[1]]), m_old)
    )
    assert not compare.summary_rows(dict(h, s_names=["s(age)", "s(treaty)"]), m)[0].ok


# benchmarks/compare_private.py (docs/PLAN.md 0.2, slice 8): its reader and fit of a CSV against mgcv's reader
# and fit of the same frame (make_fixtures.R section 57, benchmarks/compare_private.R).


@pytest.fixture(scope="module")
def compare_private() -> ModuleType:
    return _load("compare_private")


def _write_csv(path: Path, data: dict, columns: list[str]) -> None:
    values = [np.asarray(data[c].values if hasattr(data[c], "levels") else data[c]) for c in columns]
    with open(path, "w", newline="") as fh:
        fh.write(",".join(columns) + "\n")
        for row in zip(*values, strict=True):
            fh.write(",".join(repr(float(v)) if isinstance(v, np.floating) else str(v) for v in row) + "\n")


@pytest.fixture(scope="module")
def private_csv(large_frame, tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("private") / "frame.csv"
    # An extra column the model does not read, and the columns in another order than the frame's.
    data = dict(large_frame.frame(4000), PolicyId=np.arange(4000, dtype=np.float64))
    _write_csv(
        path,
        data,
        ["PolicyId", "DthCnt", "Smoke", "AttdAge", "FaceSize", "PolYear", "ExposCnt", "StudyYear_C"],
    )
    return path


def test_private_reader_codes_factors_as_r(compare_private, private_csv, large_frame, load_fixture):
    ref = load_fixture("bench_private_csv_4000")
    data, n = compare_private.read_csv(private_csv)
    assert n == 4000 and "PolicyId" not in data
    for name, levels in ref["levels"].items():
        assert list(data[name].levels) == levels, name
    frame = large_frame.frame(4000)
    for name in compare_private.NUMERIC:
        np.testing.assert_array_equal(data[name], frame[name], err_msg=name)
    for name in compare_private.FACTORS:
        np.testing.assert_array_equal(data[name].values, frame[name].values, err_msg=name)


def test_private_fit_meets_key_results_against_mgcv(
    compare_private, private_csv, tmp_path, load_fixture, margin
):
    out = tmp_path / "hgam.json"
    assert (
        compare_private.main([str(private_csv), "--side", "hgam", "--out", str(out), "--repeats", "1"]) == 0
    )
    h, ref = json.loads(out.read_text()), load_fixture("bench_private_csv_4000")
    compare = _load("compare")
    rows = compare.key_result_rows(h, ref)
    assert all(r.ok for r in rows), compare.table(rows)
    eta = np.max(np.abs(np.asarray(h["eta"]) - np.asarray(ref["eta"])))
    se = np.max(np.abs(np.asarray(h["se"]) / np.asarray(ref["se"]) - 1))
    margin("private CSV, n = 4000", "eta, max abs", eta, "1e-3 abs", "bench_private_csv_4000")
    margin("private CSV, n = 4000", "se, max rel", se, "1% rel", "bench_private_csv_4000")
    # The report prints counts, differences, times and memory: none of the frame's values or levels.
    m = dict(ref, time_s=1.0, times_s=[1.0], peak_rss_mb=1.0)
    text, _ = compare_private.report(h, m)
    assert "## Private frame, n = 4000" in text
    for level in ("High", "Low", "NS"):
        assert level not in text.replace("hgam", ""), level
    for v in h["eta"][:5] + ref["eta"][:5]:
        assert f"{v:.4g}" not in text


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("AttdAge,PolYear\n1,2\n", "missing column"),
        (
            "AttdAge,PolYear,StudyYear_C,ExposCnt,DthCnt,FaceSize,Smoke\n1,2,0.5,100,,Low,NS\n",
            "missing value",
        ),
        (
            "AttdAge,PolYear,StudyYear_C,ExposCnt,DthCnt,FaceSize,Smoke\n1,2,0.5,100,NA,Low,NS\n",
            "missing value",
        ),
        (
            "AttdAge,PolYear,StudyYear_C,ExposCnt,DthCnt,FaceSize,Smoke\n1,x,0.5,100,0,Low,NS\n",
            "not a finite",
        ),
        ("AttdAge,PolYear,StudyYear_C,ExposCnt,DthCnt,FaceSize,Smoke\n", "no rows"),
        (
            "AttdAge,PolYear,StudyYear_C,ExposCnt,DthCnt,FaceSize,Smoke\n1,2,0.5,100,NaN,Low,NS\n",
            "not a finite",
        ),
        (
            "AttdAge,PolYear,StudyYear_C,ExposCnt,DthCnt,FaceSize,Smoke\n1,2,0.5,inf,0,Low,NS\n",
            "not a finite",
        ),
        ("AttdAge,PolYear,StudyYear_C,ExposCnt,DthCnt,FaceSize,Smoke\n1,2,0.5,100,0,Low\n", "missing value"),
        (
            "AttdAge,PolYear,StudyYear_C,ExposCnt,DthCnt,FaceSize,Smoke\n,,,,,,\n1,2,0.5,100,0,Low,NS\n",
            "missing value",
        ),
        (
            "AttdAge,PolYear,StudyYear_C,ExposCnt,DthCnt,FaceSize,Smoke\n  \n1,2,0.5,100,0,Low,NS\n",
            "not a finite",  # AttdAge's cell is "  "; the padded cells after it are empty
        ),
    ],
)
def test_private_reader_refuses_incomplete_files(compare_private, tmp_path, text, message):
    path = tmp_path / "bad.csv"
    path.write_text(text)
    with pytest.raises(SystemExit, match=message):
        compare_private.read_csv(path)


def test_private_reader_skips_blank_lines(compare_private, tmp_path):
    path = tmp_path / "blank.csv"
    path.write_text(
        "AttdAge,PolYear,StudyYear_C,ExposCnt,DthCnt,FaceSize,Smoke\n\n1,2,0.5,100,0,Low,NS\n\n\n"
    )
    data, n = compare_private.read_csv(path)
    assert n == 1 and data["DthCnt"].tolist() == [0.0]


def test_maxrss_is_read_in_its_platforms_unit(large_frame):
    # ru_maxrss is in KB on Linux and in bytes on macOS.
    assert large_frame.maxrss_mb(2048, "linux") == 2.0
    assert large_frame.maxrss_mb(2 * 1024 * 1024, "darwin") == 2.0


def test_large_frame_records_the_xwx_path_and_takes_a_distinct_share(large_frame, tmp_path, monkeypatch):
    from hgam.frontend import discrete_design

    monkeypatch.setattr(discrete_design, "DISTINCT_SHARE", discrete_design.DISTINCT_SHARE)  # restored after
    out = tmp_path / "h.json"
    assert (
        large_frame.main(["--n", "4000", "--out", str(out), "--repeats", "1", "--distinct-share", "1.0"]) == 0
    )
    h = json.loads(out.read_text())
    assert h["distinct_share"] == 1.0 and isinstance(h["kernel"], bool)
    with pytest.raises(SystemExit):
        large_frame.main(["--n", "4000", "--out", str(out), "--distinct-share", "0"])


def test_compare_deviance_rows(compare):
    """summary's deviance figures (0.4.0): reported as hgam / mgcv beside the key results, never gated, and
    left out when a record does not carry them."""
    m = {"deviance": 100.0, "null_deviance": 200.0, "dev_expl": 0.5, "r_sq": 0.3}
    h = {"deviance": 100.0, "null_deviance": 160.0, "dev_expl": 0.375, "r_sq": 0.3}
    assert compare.deviance_rows({}, m) == []
    rows = compare.deviance_rows(h, m)
    assert [r.quantity for r in rows] == [
        "deviance, rel",
        "null deviance, rel",
        "deviance explained, abs",
        "r.sq (adj), abs",
    ]
    assert all(r.ok and r.gate == "reported" for r in rows)
    assert "0.3750 / 0.5000" in rows[2].value
