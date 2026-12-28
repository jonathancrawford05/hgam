"""Predict at new rows for ``EngineGAMFit`` (preview epic Slice P1,
``docs/PLAN_gam_parity_preview.md``, ADR-249).

``mgcv`` keeps, per smooth, what it needs to rebuild the basis at new rows:
the knots, the identifiability constraint absorbed from the *training* design,
and the ``by``/factor metadata (``m$smooth[[i]]``, used by ``PredictMat``).
:class:`TermState` is that object here. :func:`fit_term_state` records it from
the training data; :func:`predict_term_design` evaluates a term at any rows from
the stored state alone; :func:`predict_design` assembles the full design
(intercept first, then each term in ``ModelSpec.terms`` order — the same layout
:func:`~hgam.engine.gam_model.assemble_model_design` uses).

**Nothing here is a new numeric formula.** Every call is the same basis function
:func:`~hgam.engine.gam_term_build.build_python_cr_term` (and its ``ti`` /
``sz`` / ``re`` / ``parametric`` / factor-``by`` siblings) already calls, applied
to the new rows with the *stored* knots and constraint instead of ones recomputed
from them. The training design rebuilt this way is bit-identical to
``assemble_model_design`` (pinned by ``tests/test_analytics/test_gam_predict.py``),
which is what makes predicting at the training rows a refactor check and not a
second implementation.

Out-of-range numeric covariates: ``mgcv`` extrapolates a ``cr`` smooth
LINEARLY along the end slope of the natural spline, in the training design and
in ``predict.gam`` alike. :func:`~hgam.engine.gam_basis_cr._cr_basis_raw`
does the same (ADR-249). A factor code outside ``[0, n_levels)`` is an unseen
level and is refused as not ported (``HgamNotImplementedError``): ``predict.gam``
warns and recodes it to ``NA``, and ``predict.bamd`` sets its dummies to zero.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from hgam.engine.gam_basis_cc import cc_bd, cc_predict_design
from hgam.engine.gam_basis_cr import (
    by_factor_mask_design,
    by_scale_design,
    constraint_rows,
    cr_basis,
    cr_default_knots,
    sum_to_zero_null_space,
    sz_basis,
)
from hgam.engine.gam_basis_fs import fs_basis, fs_predict_design
from hgam.engine.gam_basis_parametric import parametric_design
from hgam.engine.gam_basis_ps import ps_predict_design
from hgam.engine.gam_basis_re import re_basis
from hgam.engine.gam_basis_t2 import t2_raw_design
from hgam.engine.gam_basis_te import te_basis, tensor_prod_model_matrix
from hgam.engine.gam_basis_tp import TprsState, tp_predict
from hgam.engine.gam_term_build import (
    cc_term_basis,
    fs_frame,
    ps_term_basis,
    t2_term_basis,
    te_frame,
    tp_term_basis,
)
from hgam.engine.gam_term_spec import ModelSpec, TermSpec
from hgam.errors import HgamNotImplementedError, HgamValidationError

__all__ = [
    "TermState",
    "fit_term_state",
    "predict_design",
    "predict_term_design",
]


@dataclass(frozen=True)
class TermState:
    """What a term must remember from its training rows to be evaluated at new
    ones — the analogue of one ``m$smooth[[i]]``.

    ``knots`` and ``constraint`` carry one entry per smoothed margin (one for
    ``cr`` / ``sz``, two for ``ti``, none for ``re`` / ``parametric``).
    ``constraint[i]`` is margin ``i``'s sum-to-zero null-space basis ``Z`` from
    the *training* design, or absent where ``mgcv`` absorbs none (numeric-``by``,
    ``sz``, ``re``, ``parametric``).
    """

    term: TermSpec
    knots: tuple[np.ndarray, ...] = ()
    constraint: tuple[np.ndarray, ...] = ()
    tp: TprsState | None = None
    """A ``tp`` term's shift, distinct covariate values and ``UZ`` (``smooth$shift``,
    ``$Xu``, ``$UZ``); ``None`` for every other basis."""
    fs_p: np.ndarray | None = None
    """An ``fs`` term's ``nat.param`` re-parameterisation ``P`` (``smooth$P``), which
    ``Predict.matrix.fs.interaction`` applies to the base cr matrix; ``None`` for every other basis."""
    t2_p: tuple[np.ndarray, ...] = ()
    """A ``t2`` term's margin ``nat.param`` matrices (``smooth$P``); empty for every other basis."""
    deleted: tuple[int, ...] = ()
    """The columns :func:`~hgam.engine.gam_side.gam_side` deleted from the term
    (``attr(smooth, "del.index")``), which ``PredictMat`` (smooth.r) leaves out at new rows."""


def _knots_for(term: TermSpec, variable: str, k: int, x: np.ndarray) -> np.ndarray:
    supplied = term.knots_by_variable().get(variable)
    if supplied is not None:
        return np.asarray(supplied, dtype=np.float64)
    return cr_default_knots(x, k)


def _column(data: Mapping[str, np.ndarray], name: str, term: TermSpec) -> np.ndarray:
    try:
        return np.asarray(data[name])
    except KeyError:
        raise HgamValidationError(
            f"term {term.label!r} reads column {name!r}, which the data does not carry."
        ) from None


def _constraint_null_space(variable: str, x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """A cr margin's sum-to-zero null space ``Z``, as its builder took it.

    Inside a :func:`~hgam.engine.gam_basis_cr.constraint_frame` (``bam(discrete = TRUE)``) ``smoothCon``'s
    ``colMeans(X)`` is over ``discrete.mf``'s ``mf0`` rows (:func:`constraint_rows`), so only those rows are
    built: :func:`sum_to_zero_null_space` reads nothing but the width of the design it is given, and the
    n x k design on the data rows (0.4 GB per term at 4 x 10^6 rows) is never formed. Outside one (``gam()``)
    the constraint is over the data rows, built here."""
    rows = constraint_rows(variable, knots)
    if rows is not None:
        return sum_to_zero_null_space(rows[:0], rows)
    return sum_to_zero_null_space(cr_basis(x, knots)[0])


def fit_term_state(term: TermSpec, data: Mapping[str, np.ndarray]) -> TermState:
    """Record ``term``'s knots and absorbed constraint from the training ``data``.

    Uses the same default-knot rule and the same
    :func:`~hgam.engine.gam_basis_cr.sum_to_zero_null_space` the term's
    builder uses, so the stored objects are the ones the training design was
    built from.
    """
    if term.basis == "cr":
        x = np.asarray(_column(data, term.variables[0], term), dtype=np.float64)
        knots = _knots_for(term, term.variables[0], term.k[0], x)
        if term.by is not None:
            return TermState(term=term, knots=(knots,))
        z = _constraint_null_space(term.variables[0], x, knots)
        return TermState(term=term, knots=(knots,), constraint=(z,))
    if term.basis == "cc":
        # As build_python_cc_term builds it: on the data rows, or on discrete.mf's mf0 in a constraint frame.
        x = np.asarray(_column(data, term.variables[0], term), dtype=np.float64)
        _, _, knots, _, z = cc_term_basis(x, term)
        # A numeric by drops the constraint (smoothCon), as for cr, tp and ps.
        return TermState(term=term, knots=(knots,), constraint=() if term.by is not None else (z,))
    if term.basis == "ps":
        # As build_python_ps_term builds it: on the data rows, or on discrete.mf's mf0 in a constraint frame.
        x = np.asarray(_column(data, term.variables[0], term), dtype=np.float64)
        _, _, knots, z = ps_term_basis(x, term)
        # A numeric by drops the constraint (smoothCon), as for cr and tp.
        return TermState(term=term, knots=(knots,), constraint=() if term.by is not None else (z,))
    if term.basis == "tp":
        # As build_python_tp_term builds it: on the data rows, or on discrete.mf's mf0 in a constraint frame.
        x = np.asarray(_column(data, term.variables[0], term), dtype=np.float64)
        _, _, tp_state, z = tp_term_basis(x, term)
        # A numeric by drops the constraint (smoothCon), as for cr.
        return TermState(term=term, constraint=() if term.by is not None else (z,), tp=tp_state)
    if term.basis == "ti":
        margins = []
        for variable, k in zip(term.variables, term.k, strict=True):
            x = np.asarray(_column(data, variable, term), dtype=np.float64)
            knots = _knots_for(term, variable, k, x)
            margins.append((knots, _constraint_null_space(variable, x, knots)))
        return TermState(
            term=term,
            knots=tuple(m[0] for m in margins),
            constraint=tuple(m[1] for m in margins),
        )
    if term.basis == "te":
        # Predict.matrix.tensor.smooth (smooth.r): margins' cr designs, row tensor product, the fit's Z.
        xs = [np.asarray(_column(data, v, term), dtype=np.float64) for v in term.variables]
        # Supplied knots only: te_basis takes the defaults from the rows the term is built on (the data, or
        # discrete.mf's mf0 inside a constraint frame), as build_python_te_term does.
        supplied = term.knots_by_variable()
        knots = [
            None if supplied.get(v) is None else np.asarray(supplied[v], dtype=np.float64)
            for v in term.variables
        ]
        built = te_basis(xs, term.k, knots, frame=te_frame(term))
        return TermState(term=term, knots=built.knots, constraint=(built.z,))
    if term.basis == "t2":
        # The fit's parameterisation (gam: smoothCon's C, not Cp; bam: Cp over mf0): see build_python_t2_term.
        xs = [np.asarray(_column(data, v, term), dtype=np.float64) for v in term.variables]
        t2 = t2_term_basis(xs, term)
        return TermState(term=term, knots=t2.knots, constraint=(t2.z_fit,), t2_p=t2.margin_p)
    if term.basis == "sz":
        smoothed = term.variables[1]
        x = np.asarray(_column(data, smoothed, term), dtype=np.float64)
        return TermState(term=term, knots=(_knots_for(term, smoothed, term.k[0], x),))
    if term.basis == "fs":
        assert term.n_levels is not None
        factor_name, smoothed = term.variables
        x = np.asarray(_column(data, smoothed, term), dtype=np.float64)
        knots = _knots_for(term, smoothed, term.k[0], x)
        group = _codes(data, factor_name, term.n_levels, term)
        built = fs_basis(x, group, term.n_levels, knots, frame=fs_frame(term))
        return TermState(term=term, knots=(knots,), fs_p=built.p_mat)
    if term.basis in ("re", "parametric", "numeric"):
        return TermState(term=term)
    raise HgamValidationError(
        f"fit_term_state: TermSpec {term.label!r} has basis={term.basis!r}, which "
        "predict does not support — only 'cr', 'tp', 'ti', 'te', 't2', 'sz', 'fs', 're', 'parametric' "
        "and 'numeric'."
    )


def _codes(data: Mapping[str, np.ndarray], name: str, n_levels: int, term: TermSpec) -> np.ndarray:
    codes = np.asarray(_column(data, name, term), dtype=np.int64)
    if codes.size and (codes.min() < 0 or codes.max() >= n_levels):
        raise HgamNotImplementedError(
            f"predict: factor {name!r} (term {term.label!r}) has codes in "
            f"[{int(codes.min())}, {int(codes.max())}] but the fitted factor has "
            f"{n_levels} level(s) (codes 0..{n_levels - 1}). An unseen level is not ported: "
            "mgcv's predict.gam warns and recodes it to NA, and predict.bamd sets its dummies to zero."
        )
    return codes


def predict_term_design(state: TermState, data: Mapping[str, np.ndarray]) -> np.ndarray:
    """``state.term``'s design block evaluated at ``data``'s rows, less the columns ``gam.side`` deleted."""
    design = _term_design(state, data)
    return np.delete(design, state.deleted, axis=1) if state.deleted else design


def _term_design(state: TermState, data: Mapping[str, np.ndarray]) -> np.ndarray:
    term = state.term
    if term.basis == "cr":
        x = np.asarray(_column(data, term.variables[0], term), dtype=np.float64)
        design = cr_basis(x, state.knots[0])[0]
        if term.by_factor is not None:
            assert term.n_levels is not None and term.by_level is not None
            group = _codes(data, term.by_factor, term.n_levels, term)
            return by_factor_mask_design(design @ state.constraint[0], group, term.by_level)
        if term.by is not None:
            return by_scale_design(design, np.asarray(_column(data, term.by, term)))
        return np.asarray(design @ state.constraint[0], dtype=np.float64)
    if term.basis == "cc":
        # Predict.matrix.cyclic.smooth: BD is a function of the knots alone (getBD, solve), so it is rebuilt.
        x = np.asarray(_column(data, term.variables[0], term), dtype=np.float64)
        # Then smoothCon's by handling, as for ps.
        bd = cc_bd(state.knots[0])[2]
        design = cc_predict_design(x, state.knots[0], bd)
        if term.by is not None:
            return by_scale_design(design, np.asarray(_column(data, term.by, term)))
        design = design @ state.constraint[0]
        if term.by_factor is not None:
            assert term.n_levels is not None and term.by_level is not None
            return by_factor_mask_design(
                design, _codes(data, term.by_factor, term.n_levels, term), term.by_level
            )
        return np.asarray(design, dtype=np.float64)
    if term.basis == "ps":
        # Predict.matrix.pspline.smooth, then smoothCon's by handling as for tp.
        x = np.asarray(_column(data, term.variables[0], term), dtype=np.float64)
        design = ps_predict_design(x, state.knots[0])
        if term.by is not None:
            return by_scale_design(design, np.asarray(_column(data, term.by, term)))
        design = design @ state.constraint[0]
        if term.by_factor is not None:
            assert term.n_levels is not None and term.by_level is not None
            return by_factor_mask_design(
                design, _codes(data, term.by_factor, term.n_levels, term), term.by_level
            )
        return np.asarray(design, dtype=np.float64)
    if term.basis == "tp":
        if state.tp is None:
            raise HgamValidationError(
                f"predict_term_design: tp term {term.label!r} has no stored thin-plate state."
            )
        x = np.asarray(_column(data, term.variables[0], term), dtype=np.float64)
        design = tp_predict(x, state.tp)
        if term.by is not None:
            return by_scale_design(design, np.asarray(_column(data, term.by, term)))
        design = design @ state.constraint[0]
        if term.by_factor is not None:
            assert term.n_levels is not None and term.by_level is not None
            return by_factor_mask_design(
                design, _codes(data, term.by_factor, term.n_levels, term), term.by_level
            )
        return np.asarray(design, dtype=np.float64)
    if term.basis == "ti":
        x1 = np.asarray(_column(data, term.variables[0], term), dtype=np.float64)
        x2 = np.asarray(_column(data, term.variables[1], term), dtype=np.float64)
        d1 = cr_basis(x1, state.knots[0])[0] @ state.constraint[0]
        d2 = cr_basis(x2, state.knots[1])[0] @ state.constraint[1]
        return np.einsum("ij,ik->ijk", d1, d2).reshape(d1.shape[0], d1.shape[1] * d2.shape[1])
    if term.basis == "te":
        xs = [np.asarray(_column(data, v, term), dtype=np.float64) for v in term.variables]
        designs = [cr_basis(x, kn)[0] for x, kn in zip(xs, state.knots, strict=True)]
        return np.asarray(tensor_prod_model_matrix(designs) @ state.constraint[0], dtype=np.float64)
    if term.basis == "t2":
        xs = [np.asarray(_column(data, v, term), dtype=np.float64) for v in term.variables]
        return np.asarray(t2_raw_design(xs, state.knots, state.t2_p) @ state.constraint[0], dtype=np.float64)
    if term.basis == "sz":
        assert term.n_levels is not None
        factor_name, smoothed_name = term.variables
        x = np.asarray(_column(data, smoothed_name, term), dtype=np.float64)
        group = _codes(data, factor_name, term.n_levels, term)
        return sz_basis(x, group, term.n_levels, state.knots[0])[0]
    if term.basis == "fs":
        assert term.n_levels is not None
        if state.fs_p is None:
            raise HgamValidationError(f"predict_term_design: fs term {term.label!r} has no stored P.")
        factor_name, smoothed_name = term.variables
        x = np.asarray(_column(data, smoothed_name, term), dtype=np.float64)
        group = _codes(data, factor_name, term.n_levels, term)
        return fs_predict_design(x, group, term.n_levels, state.knots[0], state.fs_p)
    if term.basis == "re":
        assert term.n_levels is not None
        group = _codes(data, term.variables[0], term.n_levels, term)
        design = re_basis(group, term.n_levels)[0]
        if term.by is not None:
            # PredictMat (smooth.r): a numeric by multiplies the rows, as smoothCon does in the fit.
            design = design * np.asarray(_column(data, term.by, term), dtype=np.float64)[:, None]
        return design
    if term.basis == "parametric":
        assert term.levels is not None
        groups = tuple(_codes(data, v, n, term) for v, n in zip(term.variables, term.levels, strict=True))
        return parametric_design(groups, term.levels)
    if term.basis == "numeric":
        # model.matrix (predict.gam, mgcv.r): the column is newdata's value itself.
        return np.asarray(_column(data, term.variables[0], term), dtype=np.float64).reshape(-1, 1)
    raise HgamValidationError(
        f"predict_term_design: TermSpec {term.label!r} has basis={term.basis!r}, "
        "which predict does not support."
    )


def predict_design(
    model: ModelSpec, states: tuple[TermState, ...], data: Mapping[str, np.ndarray]
) -> np.ndarray:
    """The full design at ``data``'s rows: an intercept column, then each term's
    block in ``model.terms`` order."""
    if len(states) != len(model.terms):
        raise HgamValidationError(
            f"predict_design: {len(states)} stored term state(s) for {len(model.terms)} term(s)."
        )
    blocks = [predict_term_design(state, data) for state in states]
    n = blocks[0].shape[0]
    return np.hstack([np.ones((n, 1), dtype=np.float64), *blocks])
