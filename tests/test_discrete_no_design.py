"""A discrete fit without the n x p design (0.2 slice 3c, step 1b, rest).

Where bam's compact design is ported, ``fit_engine_bam`` builds the penalties on ``discrete.mf``'s padded
frame ``mf0``, as ``gam.setup(..., data = mf0)`` does (bam.r), and reads ``X`` only through the compact
design: ``X beta`` by ``Xbd`` (``CompactDesign.xb``), the cross products, the rank pivot and the per-term
edf as in steps 1a and 1b. The penalties are held to mgcv's (section 54, deterministic pieces, 1e-8
relative). The fit's key results against mgcv stay with ``tests/test_exit.py`` and
``tests/test_bam_discrete_fixtures.py``, which run this route.
"""

import numpy as np
import pytest
from test_discrete_xwxd import exit_fit_steps  # noqa: F401  (module fixture)

import hgam.frontend.bam_fit as bam_fit
from hgam.engine.gam_basis_cr import constraint_frame
from hgam.engine.gam_model import ModelDesign, assemble_model_design, design_width, resolve_family
from hgam.errors import HgamValidationError
from hgam.frontend.bam_fitd import bam_fitd
from hgam.frontend.discrete import discrete_index, discretise_frame
from hgam.frontend.discrete_design import compact_design

GATE = 1e-8


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


def _term_penalties(design: ModelDesign) -> dict[str, list[np.ndarray]]:
    """Each term's penalties restricted to its own columns, in the order the fit carries them."""
    out: dict[str, list[np.ndarray]] = {}
    j = 0
    for tb in design["term_blocks"]:
        sl = slice(tb["start"], tb["end"])
        out[tb["label"]] = [design["penalty_blocks"][j + i][sl, sl] for i in range(tb["n_penalties"])]
        j += tb["n_penalties"]
    return out


@pytest.fixture(scope="module")
def compact_fit(exit_fit_steps):  # noqa: F811
    seen = exit_fit_steps
    rows: list[int] = []
    calls: list[object] = []
    assemble, fitd = bam_fit.assemble_model_design, bam_fit.bam_fitd

    def spy_assemble(model, data):
        design = assemble(model, data)
        rows.append(int(design["x"].shape[0]))
        return design

    def spy_fitd(x, *args, **kwargs):
        calls.append(x)
        return fitd(x, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bam_fit, "assemble_model_design", spy_assemble)
        mp.setattr(bam_fit, "bam_fitd", spy_fitd)
        fit = bam_fit.fit_engine_bam(seen["model"], seen["data"], seen["y"])
    return fit, rows, calls


def test_the_penalties_are_mgcvs_built_on_mf0(exit_fit_steps, compact_fit, load_fixture, margin):  # noqa: F811
    """Every smooth's penalties against ``G$smooth[[i]]$S`` of the same fit. On the data rows the ti term's
    ``scale.penalty`` step differs, so that route misses here; it is reported, not gated."""
    seen = exit_fit_steps
    fit, _, _ = compact_fit
    fx = load_fixture("bam_discrete_exit_penalties")
    ours = _term_penalties(fit.design)
    index = discrete_index(seen["model"], seen["data"], seen["y"])
    with constraint_frame(index.mf0):
        on_data = _term_penalties(
            assemble_model_design(seen["model"], discretise_frame(seen["model"], seen["data"]))
        )
    worst, worst_data = 0.0, 0.0
    assert len(fx["smooths"]) == sum(1 for tb in fit.design["term_blocks"] if tb["n_penalties"] > 0)
    for sm in fx["smooths"]:
        label = sm["label"]
        block = next(tb for tb in fit.design["term_blocks"] if tb["label"] == label)
        assert (block["start"], block["end"]) == (sm["first"] - 1, sm["last"])
        assert len(ours[label]) == len(sm["S"])
        for s_ours, s_data, s_mgcv in zip(ours[label], on_data[label], sm["S"], strict=True):
            ref = np.asarray(s_mgcv, dtype=np.float64)
            worst = max(worst, _rel(s_ours, ref))
            worst_data = max(worst_data, _rel(s_data, ref))
    margin("penalties", "S on mf0 vs mgcv, max rel", worst, "1e-8 rel", "bam_discrete_exit_penalties")
    margin(
        "penalties",
        "S on the data rows vs mgcv, max rel",
        worst_data,
        "reported",
        "bam_discrete_exit_penalties",
    )
    assert worst < GATE
    assert worst_data > 1e-3  # the fixture tells the two routes apart (1.7e-2 when this test was written)


def test_the_fit_never_forms_the_n_row_design(exit_fit_steps, compact_fit):  # noqa: F811
    """The design is assembled once, on ``mf0``'s rows; ``bam_fitd`` gets no ``x``; the fit carries none."""
    seen = exit_fit_steps
    fit, rows, calls = compact_fit
    index = discrete_index(seen["model"], seen["data"], seen["y"])
    n = int(np.asarray(seen["y"]).shape[0])
    assert rows == [int(next(iter(index.mf0.values())).shape[0])] and rows[0] < n
    assert calls == [None]
    assert "x" not in fit.design
    assert design_width(fit.design) == fit.coef.size == np.asarray(seen["x"]).shape[1]


def test_bam_fitd_on_the_compact_design_alone_is_the_fit_with_x(exit_fit_steps, compact_fit, margin):  # noqa: F811
    """The same inputs with and without ``x``: only ``X beta`` differs (``Xbd`` against ``x @ beta``)."""
    seen = exit_fit_steps
    fit, _, _ = compact_fit
    model = seen["model"]
    family = resolve_family(model.family, model.link)
    weights = np.asarray(seen["data"][model.weights_column], dtype=np.float64)
    compact = compact_design(model, seen["data"], seen["y"])
    pens = fit.design["penalty_blocks"]
    y = np.asarray(seen["y"], dtype=np.float64)
    alone = bam_fitd(None, pens, y, family, prior_weights=weights, compact=compact)
    with_x = bam_fitd(np.asarray(seen["x"]), pens, y, family, prior_weights=weights, compact=compact)
    diff = _rel(alone.eta, with_x.eta)
    margin("bam_fitd", "Xbd vs x @ beta route eta, max rel", diff, "1e-8 rel", "bam_discrete_exit_formula")
    assert diff < GATE
    assert alone.n_iter == with_x.n_iter
    np.testing.assert_allclose(alone.eta, fit.eta, rtol=0, atol=0)


def test_bam_fitd_needs_a_design_or_its_compact_form(exit_fit_steps):  # noqa: F811
    seen = exit_fit_steps
    family = resolve_family(seen["model"].family, seen["model"].link)
    with pytest.raises(HgamValidationError, match="give the design"):
        bam_fitd(None, (np.eye(2),), np.ones(3), family)


def test_design_width_with_and_without_x():
    blocks = ({"label": "s(x)", "start": 1, "end": 5, "n_penalties": 1},)
    pen = (np.eye(5),)
    assert design_width(ModelDesign(x=np.ones((3, 5)), penalty_blocks=pen, term_blocks=blocks)) == 5
    assert design_width(ModelDesign(penalty_blocks=pen, term_blocks=blocks)) == 5
    assert (
        design_width(ModelDesign(penalty_blocks=pen, term_blocks=blocks, kept_columns=(0, 1), full_width=5))
        == 5
    )
