"""``hgam.bam(..., kernel_all_rows=True)``: the opt-in compiled ``XWXd`` / ``XWyd`` kernel on every row
(Jonathan's 0.2 decision on PR #105; finding 0003, "Tier-3 re-dispatch after slice 5").

By default the kernel runs only where the distinct-row reduction is on (at most ``DISTINCT_SHARE`` of the
rows distinct). The switch puts it on every row. These tests hold that fit to mgcv's record of the
benchmark frame at the key-result gates (``make_fixtures.R`` section 51b, through
``benchmarks/compare.py``). They also check that the kernel actually runs, and that the switch is refused
rather than ignored: without Numba, for a model the compact design does not port, and for a value that is
not a bool. The Numba tests run in CI's ``test-fast`` job.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

import hgam
import hgam.engine.discrete_ops as discrete_ops
from hgam.engine import _xwxd_numba
from hgam.errors import HgamNotImplementedError, HgamValidationError
from hgam.frontend import discrete_design

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
needs_numba = pytest.mark.skipif(not _xwxd_numba.AVAILABLE, reason="needs Numba (the extra 'fast')")


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"bench_kernel_{name}", BENCH / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_kernel_all_rows_must_be_a_bool():
    with pytest.raises(HgamValidationError, match="kernel_all_rows"):
        hgam.bam(
            "y ~ s(x, bs='cr')",
            {"x": np.arange(10.0), "y": np.arange(10.0)},
            discrete=True,
            kernel_all_rows="yes",
        )


@pytest.mark.skipif(_xwxd_numba.AVAILABLE, reason="Numba is installed")
def test_kernel_all_rows_without_numba_is_refused():
    lf = _load("large_frame")
    with pytest.raises(HgamNotImplementedError, match=r"hgam\[fast\]"):
        lf.fit(lf.frame(4000), kernel_all_rows=True)


@needs_numba
def test_kernel_all_rows_meets_the_key_result_gates_and_runs_the_kernel(load_fixture, monkeypatch, margin):
    lf, compare = _load("large_frame"), _load("compare")
    calls = {"xwxd": 0}
    real = discrete_design.xwxd

    def spy(*args, **kwargs):
        calls["xwxd"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(discrete_design, "xwxd", spy)
    data = lf.frame(4000)
    # The benchmark frame is almost all distinct rows at n = 4000, so the default fit never takes the kernel.
    lf.fit(data)
    assert calls["xwxd"] == 0
    h = lf.run_data(data, 4000, repeats=1, kernel_all_rows=True)
    assert calls["xwxd"] > 0 and h["kernel"] and h["kernel_all_rows"]
    assert not discrete_design.kernel_all_rows()  # the switch is scoped to the fit
    ref = load_fixture("bench_large_frame_4000")
    rows = compare.key_result_rows(h, ref)
    assert all(r.ok for r in rows), compare.table(rows)
    eta = np.max(np.abs(np.asarray(h["eta"]) - np.asarray(ref["eta"])))
    se = np.max(np.abs(np.asarray(h["se"]) / np.asarray(ref["se"]) - 1))
    margin("kernel on every row, n = 4000", "eta, max abs", eta, "1e-3 abs", "bench_large_frame_4000")
    margin("kernel on every row, n = 4000", "se, max rel", se, "1% rel", "bench_large_frame_4000")


@needs_numba
def test_kernel_all_rows_refuses_a_model_without_a_compact_design():
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 1, 2000)
    y = np.sin(6 * x) + rng.normal(0, 0.2, 2000)
    with pytest.raises(HgamNotImplementedError, match="kernel_all_rows=True needs the compact design"):
        hgam.bam(
            "y ~ s(x, bs='tp', k=8)", {"x": x, "y": y}, method="fREML", discrete=True, kernel_all_rows=True
        )
    assert discrete_ops._KERNEL is not None
