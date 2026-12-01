"""The README's usage section runs as written, prints what it shows, and agrees with mgcv.

Every ```python block of README.md is executed in order in one namespace; a ```text block that follows one
is its expected standard output. The fits the README makes (``fit``, a REML gam, and ``big``, a discrete
fREML bam) are then held to mgcv on the same frame (``make_fixtures.R`` section 50:
``readme_gam_gaussian_sz_reml`` and ``readme_bam_discrete_gaussian_sz``) at the gates of
``docs/PRIORITIES.md``.
"""

import contextlib
import io
import re
from pathlib import Path

import numpy as np
import pytest

README = Path(__file__).resolve().parent.parent / "README.md"
_FENCE = re.compile(r"^```(\w+)\n(.*?)^```$", re.MULTILINE | re.DOTALL)


def _blocks() -> list[tuple[str, str, str | None]]:
    """(code, label, expected output or None) for each python block, in README order."""
    fences = [
        (m.group(1), m.group(2), README.read_text()[: m.start()].count("\n") + 1)
        for m in _FENCE.finditer(README.read_text())
    ]
    out = []
    for k, (lang, body, line) in enumerate(fences):
        if lang != "python":
            continue
        nxt = fences[k + 1] if k + 1 < len(fences) else None
        out.append((body, f"README.md:{line}", nxt[1] if nxt and nxt[0] == "text" else None))
    return out


@pytest.fixture(scope="module")
def readme_namespace() -> dict:
    namespace: dict = {}
    for code, label, expected in _blocks():
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exec(compile(code, label, "exec"), namespace)
        if expected is not None:
            assert buffer.getvalue() == expected, label
    return namespace


def test_readme_has_usage_blocks():
    blocks = _blocks()
    assert len(blocks) >= 3
    assert all(expected is not None for _, _, expected in blocks)


def test_readme_runs_and_prints_what_it_shows(readme_namespace):
    assert readme_namespace["fit"].converged


def test_readme_frame_is_mgcvs(readme_namespace, load_fixture):
    ref = load_fixture("readme_gam_gaussian_sz_reml")
    data = readme_namespace["data"]
    for name in ("x", "y"):
        np.testing.assert_allclose(data[name], [r[name] for r in ref["data"]], rtol=0, atol=1e-14)
    assert list(data["g"]) == [r["g"] for r in ref["data"]]


@pytest.mark.parametrize(
    ("name", "fixture", "eta_key"),
    [("fit", "readme_gam_gaussian_sz_reml", "eta"), ("big", "readme_bam_discrete_gaussian_sz", "eta")],
)
def test_readme_fits_agree_with_mgcv(readme_namespace, load_fixture, margin, name, fixture, eta_key):
    ref = load_fixture(fixture)
    fit = readme_namespace[name]
    new = readme_namespace["new"]

    # Structure: exact.
    assert list(fit.smooth_labels) == ref["labels"]
    assert fit.coef.size == ref["n_coef"]
    assert fit.log_lambda.size == len(ref["sp"])
    assert list(fit.coefficient_names) == ref["coef_names"]

    # Linear predictor at the estimated smoothing parameters: 1e-3 absolute.
    eta_diff = np.max(np.abs(fit.eta - np.asarray(ref[eta_key])))
    margin(f"README {name}", "eta, max abs", eta_diff, "1e-3 abs", fixture)
    assert eta_diff < 1e-3

    # Per-term edf: 0.05 absolute or 1%, whichever is larger.
    edf_diff = max(abs(fit.edf_per_term[t] - e) for t, e in zip(ref["labels"], ref["edf"], strict=True))
    margin(f"README {name}", "per-term edf, max abs", edf_diff, "0.05 abs or 1%", fixture)
    for term, edf in zip(ref["labels"], ref["edf"], strict=True):
        assert abs(fit.edf_per_term[term] - edf) <= max(0.05, 0.01 * edf), term

    # predict on the README's new rows, with standard errors: eta 1e-3 absolute, se 1% relative.
    eta_new, se_new = fit.predict(new, se_fit=True)
    new_diff = np.max(np.abs(eta_new - np.asarray(ref["fit_new"])))
    se_rel = np.max(np.abs(se_new / np.asarray(ref["se_new"]) - 1))
    margin(f"README {name}", "predict, max abs", new_diff, "1e-3 abs", fixture)
    margin(f"README {name}", "predict se, max rel", se_rel, "1% rel", fixture)
    assert new_diff < 1e-3
    np.testing.assert_allclose(se_new, ref["se_new"], rtol=1e-2)
