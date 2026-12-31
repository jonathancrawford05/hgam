"""``hgam.bam(..., nthreads=)``: the threads a discrete fit runs its products on
(:mod:`hgam.frontend.threads`, :mod:`hgam.engine.parallel`; docs/PLAN.md 0.6, slice 3).

A fit and its predictions are the same bit for bit at 1, 2 and 4 threads, on every way hgam forms X'WX, and
meet their gates against mgcv. BLAS is held to one thread during the fit and restored after it, also when the
fit raises, and without ``threadpoolctl`` only one thread is accepted."""

import importlib.util
import sys
import threading
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import threadpoolctl

import hgam
import hgam.api as hgam_api
from hgam.engine import discrete_ops, parallel
from hgam.errors import HgamNotImplementedError, HgamValidationError
from hgam.frontend import bam_fitd
from hgam.frontend.api import GamFit
from hgam.frontend.threads import blas_thread_limit, resolve_nthreads

HGAM_FORMULA = (
    "DthCnt / ExposCnt ~ FaceSize + Smoke + FaceSize:Smoke"
    " + s(AttdAge, k=13, bs='cr') + s(PolYear, k=6, bs='cr')"
    " + ti(AttdAge, PolYear, k=c(13, 6), bs='cr')"
    " + s(FaceSize, AttdAge, bs='sz', k=13, xt=list(bs='cr'))"
    " + s(Smoke, AttdAge, bs='sz', k=13, xt=list(bs='cr'))"
    " + s(FaceSize, PolYear, bs='sz', k=6, xt=list(bs='cr'))"
    " + s(Smoke, PolYear, bs='sz', k=6, xt=list(bs='cr'))"
    " + s(AttdAge, by=StudyYear_C, k=13, bs='cr')"
)


def _blas_threads() -> list[int]:
    return [info["num_threads"] for info in threadpoolctl.threadpool_info() if info["user_api"] == "blas"]


def _exit_data(ref: dict) -> dict[str, np.ndarray]:
    rows = ref["data"]
    return {
        name: np.asarray([r[name] for r in rows])
        if isinstance(rows[0][name], str)
        else np.asarray([r[name] for r in rows], dtype=np.float64)
        for name in rows[0]
        if name != "p"
    }


def _assert_same_fit(a: GamFit, b: GamFit) -> None:
    """The two fits are equal bit for bit, not within a tolerance: PLAN asks for 1e-12."""
    for name in ("coef", "eta", "log_lambda", "xwx"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
    np.testing.assert_array_equal(a.vcov(), b.vcov())
    assert a.edf_per_term == b.edf_per_term and a.n_iterations == b.n_iterations


def _exit_fit(ref: dict, nthreads: int) -> GamFit:
    return hgam.bam(
        HGAM_FORMULA,
        data=_exit_data(ref),
        family="binomial",
        link="cloglog",
        weights="ExposCnt",
        knots=ref["knots"],
        discrete=True,
        select=True,
        nthreads=nthreads,
    )


def test_exit_fit_meets_its_gates_on_one_thread_and_on_four(load_fixture, margin):
    ref = load_fixture("bam_discrete_exit_formula")
    one = _exit_fit(ref, nthreads=1)
    four = _exit_fit(ref, nthreads=4)
    edf_ref = dict(zip(ref["labels"], ref["edf"], strict=True))
    edf_ref.update(zip(ref["param_labels"], ref["edf_param"], strict=True))
    for label, fit in (("nthreads=1", one), ("nthreads=4", four)):
        assert fit.converged
        eta_diff = float(np.max(np.abs(fit.eta - np.asarray(ref["eta"]))))
        margin(f"exit fit, {label}", "eta, max abs", eta_diff, "1e-3 abs", "bam_discrete_exit_formula")
        assert eta_diff < 1e-3
        for term, value in edf_ref.items():
            assert abs(fit.edf_per_term[term] - value) <= max(0.05, 0.01 * value), (label, term)
    _assert_same_fit(one, four)


@pytest.mark.parametrize("nthreads", [1, 2])
def test_cap_holds_during_the_fit_and_is_restored(monkeypatch, nthreads):
    before = _blas_threads()
    assert before, "no BLAS thread pool found"
    seen: list[list[int]] = []
    monkeypatch.setattr(hgam_api, "_frontend_gam", lambda *a, **k: seen.append(_blas_threads()))
    hgam.bam("y ~ s(x)", {}, discrete=True, nthreads=nthreads)
    assert seen == [[1] * len(before)]  # hgam's own threads each run BLAS on one
    assert _blas_threads() == before


def test_cap_is_restored_when_the_fit_raises(monkeypatch):
    before = _blas_threads()

    def boom(*args, **kwargs):
        assert _blas_threads() == [1] * len(before)
        raise RuntimeError("fit failed")

    monkeypatch.setattr(hgam_api, "_frontend_gam", boom)
    with pytest.raises(RuntimeError, match="fit failed"):
        hgam.bam("y ~ s(x)", {}, discrete=True)
    assert _blas_threads() == before


def test_without_threadpoolctl_only_one_thread_is_accepted(monkeypatch):
    before = _blas_threads()
    monkeypatch.setitem(sys.modules, "threadpoolctl", None)  # import now raises ImportError
    seen: list[list[int]] = []
    with blas_thread_limit(1):
        seen.append(_blas_threads())  # the module imported above still reads the pools
    assert seen == [before]  # BLAS left as the process set it
    with pytest.raises(HgamNotImplementedError, match=r"hgam\[threads\]"), blas_thread_limit(2):
        pass


def test_resolve_nthreads_follows_bam():
    assert resolve_nthreads(1) == 1
    assert resolve_nthreads(3) == 3
    assert resolve_nthreads(2.0) == 2
    assert resolve_nthreads(np.int64(2)) == 2
    # bam: a non-finite value or one below 1 becomes max(1, length(cluster)), 1 with no cluster
    assert resolve_nthreads(0) == 1
    assert resolve_nthreads(-2) == 1
    assert resolve_nthreads(float("nan")) == 1
    # the below-1 rule comes before the whole-number check: bam sends 0.5 to 1 (PR #34 nit)
    assert resolve_nthreads(0.5) == 1
    assert resolve_nthreads(-2.5) == 1
    # a length-1 vector is a scalar in R (bam's rep(nthreads, 2)), not the two-element form (PR #34 nit)
    assert resolve_nthreads([3]) == 3
    assert resolve_nthreads((0.5,)) == 1
    assert resolve_nthreads(np.array([2])) == 2
    assert resolve_nthreads(np.array(2)) == 2
    with pytest.raises(HgamNotImplementedError, match="two-element"):
        resolve_nthreads((2, 1))
    with pytest.raises(HgamNotImplementedError, match="two-element"):
        resolve_nthreads(np.array([2, 1]))
    for bad in (True, 2.5, "2"):
        with pytest.raises(HgamValidationError, match="whole number"):
            resolve_nthreads(bad)


def _large_frame() -> ModuleType:
    path = Path(__file__).resolve().parent.parent / "benchmarks" / "large_frame.py"
    spec = importlib.util.spec_from_file_location("bench_large_frame_threads", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("path", ["default", "kernel"])
@pytest.mark.parametrize("whole_years", [False, True])
def test_a_fit_and_its_predictions_do_not_depend_on_the_threads(whole_years, path, monkeypatch):
    """The benchmark frame at 20,000 rows, several blocks of rows, by the dense rows (the default install) and
    by the compiled loops on every row, on both frames."""
    if path == "kernel" and discrete_ops._KERNEL is None:
        pytest.skip("needs Numba (hgam[fast])")
    if path == "default":
        monkeypatch.setattr(discrete_ops, "_KERNEL", None)
    bench = _large_frame()
    data, new = bench.frame(20_000, whole_years), bench.frame(9_000, whole_years)
    fits = [
        hgam.bam(
            bench.FORMULA,
            data=data,
            family="binomial",
            link="cloglog",
            weights="ExposCnt",
            knots=bench.KNOTS,
            discrete=True,
            select=True,
            nthreads=n,
            kernel_all_rows=path == "kernel",
        )
        for n in (1, 2, 4)
    ]
    for other in fits[1:]:
        _assert_same_fit(fits[0], other)
    eta, se = fits[0].predict(new, se_fit=True, n_threads=1)
    for n in (2, 4):
        eta_n, se_n = fits[0].predict(new, se_fit=True, n_threads=n)
        np.testing.assert_array_equal(eta, eta_n)
        np.testing.assert_array_equal(se, se_n)
    np.testing.assert_allclose(fits[0].predict(new, se_fit=True)[1], se, rtol=1e-12)


def test_a_model_the_compact_design_refuses_runs_on_the_threads_too(monkeypatch):
    """A thin-plate smooth takes the dense route (``bam_fitd._weighted_cross_products``): its blocks of rows
    reach the pool, and the fit is the one-thread fit's (review of PR #145)."""
    rng = np.random.default_rng(145)
    n = 150_000  # three blocks of rows
    x, z = rng.uniform(0.0, 1.0, (2, n)).round(3)
    data = {"x": x, "z": z, "y": rng.poisson(np.exp(np.sin(6 * x) + z)).astype(np.float64)}
    pooled: list[int] = []
    ordered_map = parallel.ordered_map

    def spy(work, items, ahead=2):
        pooled.append(parallel.pool_size())
        return ordered_map(work, items, ahead)

    monkeypatch.setattr(bam_fitd, "ordered_map", spy)
    fits = []
    for k in (1, 4):
        pooled.clear()
        fits.append(
            hgam.bam("y ~ s(x, k=8) + s(z, k=8)", data=data, family="poisson", discrete=True, nthreads=k)
        )
        assert pooled and set(pooled) == {k}
    _assert_same_fit(*fits)


def test_random_effects_do_not_depend_on_the_threads():
    """The products accumulated by index column (``CompactDesign.indexed``), with and without a ``by``."""
    rng = np.random.default_rng(20261231)
    n = 20_000
    x, g = rng.uniform(0.0, 1.0, n), rng.integers(0, 30, n)
    z = rng.integers(0, 2, n).astype(np.float64)
    data = {"x": x, "z": z, "g": np.char.add("g", g.astype(str)), "h": np.char.add("h", (g % 7).astype(str))}
    data["y"] = rng.poisson(np.exp(np.sin(6 * x) + 0.02 * g)).astype(np.float64)
    formula = "y ~ s(x, bs='cr') + s(g, bs='re') + s(g, by=z, bs='re') + s(h, bs='re')"
    one, four = (hgam.bam(formula, data=data, family="poisson", discrete=True, nthreads=k) for k in (1, 4))
    _assert_same_fit(one, four)


def test_the_work_reaches_the_pool_in_bounded_batches():
    ran: list[tuple[int, str]] = []

    def work(i: int) -> int:
        ran.append((i, threading.current_thread().name))
        return i * i

    assert parallel.pool_size() == 1
    assert list(parallel.ordered_map(work, range(5))) == [0, 1, 4, 9, 16]
    assert {name for _, name in ran} == {threading.current_thread().name}
    ran.clear()
    with parallel.worker_threads(3):
        assert parallel.pool_size() == 3
        results = parallel.ordered_map(work, range(50), ahead=2)
        assert next(results) == 0
        assert len(ran) <= 6  # two per thread, the rest not yet submitted
        assert list(results) == [i * i for i in range(1, 50)]
        assert all(name.startswith("hgam") for _, name in ran)
        with pytest.raises(ZeroDivisionError):
            list(parallel.ordered_map(lambda i: 1 // i, range(3)))
    assert parallel.pool_size() == 1


def test_predict_refuses_threads_it_would_not_use(load_fixture):
    fit = _exit_fit(load_fixture("bam_discrete_exit_formula"), nthreads=1)
    data = _exit_data(load_fixture("bam_discrete_exit_formula"))
    with pytest.raises(HgamNotImplementedError, match="n_threads=2"):
        fit.predict(data, se_fit=True, discrete=False, n_threads=2)
    with pytest.raises(HgamNotImplementedError, match="needs se_fit=True"):
        fit.predict(data, n_threads=2)
    np.testing.assert_array_equal(fit.predict(data, n_threads=1), fit.predict(data))
    with pytest.raises(HgamValidationError, match="n_threads must be a whole number"):
        fit.predict(data, n_threads="two")
