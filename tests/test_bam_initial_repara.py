"""``Sl.initial.repara`` in a discrete ``bam`` (section 82): few rows, and true effects that are straight.

The smoothing parameters then reach 1e9 and more. hgam 0.6.2 and earlier fitted in the smooths' own
coordinates, where ``X'WX`` is lost to rounding beside ``lambda S``, and dropped the line itself from the fit,
mostly without a warning."""

import warnings

import numpy as np
import pytest

from hgam import bam
from hgam.frontend.bam_fitd import initial_repara, penalty_block_structure

NAME = "bam_discrete_straight_lines"


@pytest.mark.parametrize("case", range(4))
def test_straight_line_effects_on_few_rows(load_fixture, margin, case: int) -> None:
    fx = load_fixture(NAME)["cases"][case]
    data = {k: np.array([row[k] for row in fx["data"]], dtype=np.float64) for k in fx["data"][0]}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = bam(fx["formula"].replace("'", '"'), data, fx["family"], method="fREML", discrete=True)
        eta, se = fit.predict(data, se_fit=True)
    assert fit.converged
    edf = np.array(list(fit.edf_per_term.values()))
    for what, got, gate in (
        ("eta, max abs", np.abs(eta - np.asarray(fx["eta"])), 1e-3),
        ("se, max relative", np.abs(se / np.asarray(fx["se"]) - 1.0), 1e-2),
        ("edf per smooth, max abs", np.abs(edf - np.asarray(fx["edf"])), 0.05),
        ("edf_total, abs", abs(fit.edf_total - fx["edf_total"]), 0.05),
    ):
        miss = float(np.max(got))
        margin("Straight lines on few rows (82)", what, miss, f"{gate:g}", NAME)
        assert miss < gate, what


def test_the_penalties_are_identities_in_the_new_coordinates() -> None:
    """``Sl.setup``: a lone penalty becomes a partial identity (diagonal or not), and two that overlap are
    projected onto the range of their sum. What they leave free gets exact zeros, and every quadratic form is
    unchanged."""
    rng = np.random.default_rng(82)
    d2 = np.diff(np.eye(5), n=2, axis=0)
    lone, left, right, diagonal = (np.zeros((14, 14)) for _ in range(4))
    lone[1:6, 1:6] = d2.T @ d2
    left[6:11, 6:11] = d2.T @ d2
    right[6:11, 6:11] = np.outer(np.arange(5) - 2.0, np.arange(5) - 2.0)
    diagonal[range(11, 14), range(11, 14)] = [4.0, 9.0, 0.25]
    penalties = (lone, left, right, diagonal)
    rep = initial_repara(penalties, penalty_block_structure(penalties))
    assert rep.structure.ranks == (3, 4, 3)
    np.testing.assert_array_equal(rep.penalty_blocks[0], np.diag([0.0, 1, 1, 1] + [0.0] * 10))
    np.testing.assert_array_equal(rep.penalty_blocks[3], np.diag([0.0] * 11 + [1.0] * 3))
    for s in rep.penalty_blocks[1:3]:
        assert np.count_nonzero(np.delete(s, range(6, 10), axis=0)) == 0
    beta = rng.standard_normal(14)
    for old, new, lam in zip(penalties, rep.penalty_blocks, (2.0, 3.0, 5.0, 7.0), strict=True):
        b = rep.coef(beta)
        np.testing.assert_allclose(beta @ new @ beta, b @ old @ b, atol=1e-12)
        rho = np.where([p is old for p in penalties], np.log(lam), -np.inf)
        root = rep.root_s_beta(rho, beta)
        np.testing.assert_allclose(root @ root, lam * (b @ old @ b), atol=1e-11)
    a = rng.standard_normal((20, 14))
    b = rep.coef(beta)
    np.testing.assert_allclose(beta @ rep.hessian(a.T @ a) @ beta, np.sum((a @ b) ** 2), rtol=1e-12)
    np.testing.assert_allclose(rep.score(a.T @ a[:, 0]) @ beta, a[:, 0] @ (a @ b), rtol=1e-10)
    np.testing.assert_allclose(rep.covariance(np.outer(beta, beta)), np.outer(b, b), atol=1e-12)
