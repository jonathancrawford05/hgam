"""A discrete fit refuses the dense n x p design above ``DENSE_DESIGN_BYTES`` (PLAN 0.3 slice 1).

``bam(discrete = TRUE)`` never forms the dense design in mgcv. hgam builds it only for a model whose compact
design is not ported yet (here a ``tp`` term; it was ``re`` until PLAN 0.3 slice 2 ported that), and only up
to 256 MiB; above that it refuses by name, with the estimated size, before any allocation that scales as n x p
(PRIORITIES, "The production specification"). Jonathan's production run allocated 77.7 GiB on this route
before it failed. hgam's guard, no mgcv counterpart, so no fixture: the refusal is the result.
"""

import numpy as np
import pytest

import hgam
import hgam.frontend.bam_fit as bam_fit
from hgam.frontend.api import Factor

FORMULA = 'y ~ s(x, bs="tp", k=6) + s(g, bs="re")'


def _frame(n: int, levels: int) -> dict[str, object]:
    i = np.arange(n)
    x = (i * 7919 % 997) / 997.0
    g = i * 104729 % levels
    eta = np.sin(2 * np.pi * x) + 0.3 * ((g % 5) - 2)
    y = eta + ((i * 6151 % 1009) / 1009.0 - 0.5)
    return {"y": y, "x": x, "g": Factor([f"g{j:04d}" for j in g], [f"g{j:04d}" for j in range(levels)])}


def _spied_fit(frame: dict[str, object]) -> tuple[list[int], object]:
    """Fit through ``hgam.bam``, recording the rows of every design ``fit_engine_bam`` builds."""
    rows: list[int] = []
    assemble = bam_fit.assemble_model_design

    def spy(model, data):
        design = assemble(model, data)
        rows.append(int(design["x"].shape[0]))
        return design

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bam_fit, "assemble_model_design", spy)
        try:
            out: object = hgam.bam(FORMULA, data=frame, family="gaussian", discrete=True)
        except NotImplementedError as exc:
            out = exc
    return rows, out


def test_a_dense_design_above_the_budget_is_refused_before_it_is_built():
    """1000 levels and 40 000 rows: the dense design would be 40 000 x 1006, 0.3 GiB. Refused by name, and no
    design with the data's rows is built (only the one on ``mf0``'s rows, to read p)."""
    n = 40_000
    rows, out = _spied_fit(_frame(n, 1000))
    assert isinstance(out, hgam.errors.HgamNotImplementedError)
    message = str(out)
    assert "s(x)" in message and "'tp'" in message
    assert f"dense {n} x 1006 design, 0.3 GiB" in message and "256 MiB" in message
    assert rows and max(rows) < n


def test_a_dense_design_inside_the_budget_still_fits():
    """The same model with 20 levels (40 000 x 26, 8 MB) keeps the dense route, as before the guard."""
    rows, out = _spied_fit(_frame(40_000, 20))
    assert not isinstance(out, Exception)
    assert max(rows) == 40_000
    assert np.all(np.isfinite(out.eta))


def test_the_budget_is_what_decides(monkeypatch):
    """At a budget below 8 MB the 20-level model is refused too: the size, not the term, decides."""
    monkeypatch.setattr(bam_fit, "DENSE_DESIGN_BYTES", 2**20)
    with pytest.raises(NotImplementedError, match=r"dense 40000 x 26 design, 0\.00775 GiB, above the 1 MiB"):
        hgam.bam(FORMULA, data=_frame(40_000, 20), family="gaussian", discrete=True)
