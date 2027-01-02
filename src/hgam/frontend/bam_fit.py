"""``fit_engine_bam`` — a :class:`~hgam.engine.gam_model.EngineGAMFit` from
``bam(method="fREML", discrete=TRUE)``'s performance iteration (real-data readiness epic,
Slice R3 Stage B, ADR-260 amendments 2-4).

The design and penalties come from the SAME producers ``fit_engine_gam`` uses
(:func:`~hgam.engine.gam_model.assemble_model_design`); only the smoothing-parameter
selection differs: :func:`~hgam.frontend.bam_fitd.bam_fitd` replaces the Laplace-REML Newton
search. The smoothing parameters are therefore the *iteration's end state*, which is what
``bam`` reports and why exact-REML ``gam`` sits ~1e-2 from it on weak-signal cells.

The covariates are first discretised as ``discrete.mf`` (bam.r) does
(:func:`~hgam.frontend.discrete.discretise_frame`'s values, read from the index by
:func:`~hgam.frontend.discrete.binned_frame`), and every sum-to-zero constraint is taken over
``discrete.mf``'s padded frame (:func:`~hgam.frontend.discrete.discrete_model_frame`), as ``gam.setup``
takes it there. Without the binning the fit is mgcv's
``bam(discrete=FALSE)`` instead (``make_fixtures.R`` section 12 records both).

Gaussian/identity, Gamma/log, quasipoisson/log and quasibinomial/logit estimate their scale inside the
iteration (``bgam.fitd``'s ``scale <= 0`` branch, additive and not); the fit carries it as
:attr:`~hgam.engine.gam_model.EngineGAMFit.scale_override` (``object$sig2``).

``vcov(unconditional=True)`` is ``bgam.fitd``'s ``Vc``, from the iteration's last ``Sl.fitChol``.

**Not ported (refused by name).** Other free-scale families, other quasi families and ``gamma != 1``;
``summary()`` reports no REML score.
"""

import dataclasses
from collections.abc import Mapping

import numpy as np

from hgam.engine.gam_basis_cr import constraint_frame
from hgam.engine.gam_model import (
    EngineGAMFit,
    ModelDesign,
    _dispersion_or_nan,
    _per_term_edf,
    _warn_if_rank_deficient,
    assemble_model_design,
    design_width,
    edf_by_term,
    owned,
    pivot_design,
    resolve_family,
)
from hgam.engine.gam_predict import fit_term_state
from hgam.engine.gam_term_spec import ModelSpec
from hgam.errors import HgamComputationError, HgamNotImplementedError
from hgam.frontend.bam_fitd import bam_fitd
from hgam.frontend.discrete import DiscreteIndex, binned_frame, discrete_index
from hgam.frontend.discrete_design import CHUNK_BYTES, CompactDesign, compact_design, kernel_all_rows

__all__ = ["DENSE_DESIGN_BYTES", "DENSE_REFERENCE", "fit_engine_bam"]

DENSE_DESIGN_BYTES = 64 * CHUNK_BYTES
"""The largest n x p design (8 bytes a cell) a discrete fit builds for a model whose compact design is not
ported: 256 MiB. Above it ``fit_engine_bam`` refuses by name, with the estimated size, before building it
(PLAN 0.3 slice 1; PRIORITIES, "The production specification"). hgam's, no mgcv counterpart: mgcv never
forms the dense design in ``bam(discrete = TRUE)``. The largest such design in the test suite is 1.9 MB
(12 000 x 20, a t2 fit); the production formula's, before ``re`` was in the compact design, was 77.7 GiB
(8 953 783 x 1164)."""


_EPS = float(np.finfo(np.float64).eps)

DENSE_REFERENCE = False
"""hgam's reference route for tests, not an mgcv option: when ``True``, a model whose compact design is ported
is fitted from the n x p design on the data rows (``X beta``, the cross products and the rank pivot all read
it) with the same penalties, from ``mf0``. ``tests/test_discrete_xwxd.py`` and
``tests/test_discrete_rank_pivot.py`` hold the compact route to it."""


def fit_engine_bam(
    model: ModelSpec, data: Mapping[str, np.ndarray], y: np.ndarray, *, scale: float | None = None
) -> EngineGAMFit:
    """Fit ``model`` by the ``bgam.fitd`` performance iteration.

    Args:
        model: Poisson, binomial, gaussian/identity, Gamma/log, quasipoisson/log or quasibinomial/logit;
            terms ``cr`` / ``tp`` / ``ti`` / ``sz`` / ``re`` / parametric (``select`` as set on the model).
        data: covariate arrays keyed by name, plus the weights/offset columns if named.
        y: the response.
        scale: ``bam``'s ``scale > 0``, a fixed scale (:func:`~hgam.frontend.bam_fitd.bam_fitd`; quasipoisson
            only). ``None`` is ``bam``'s default ``scale = 0``.

    Raises:
        HgamValidationError: an unsupported family, term basis or a structurally
            rank-deficient design.
        HgamComputationError: propagated from the iteration.
    """
    family = resolve_family(model.family, model.link)
    gaussian_identity = family.name == "gaussian" and family.link.name == "identity"
    free_scale = (family.name, family.link.name) in (
        ("Gamma", "log"),
        ("Gamma", "inverse"),
        ("Gamma", "identity"),
        ("quasipoisson", "log"),
        ("quasibinomial", "logit"),
    )
    if not (
        gaussian_identity
        or free_scale
        or (family.dispersion_fixed and family.name in ("poisson", "binomial"))
    ):
        raise HgamNotImplementedError(
            f"gam(method='fREML', discrete=True): family {model.family!r} with link {family.link.name!r} "
            "is not supported — only poisson, binomial (the fixed-scale branch of bgam.fitd) and "
            "gaussian/identity (its additive, scale-estimated branch), Gamma/log, quasipoisson/log and "
            "quasibinomial/logit "
            "(its non-additive, scale-estimated branch). Other free-scale, quasi and "
            "extended families are different builds (ADR-260 amendment 2)."
        )
    # discrete.mf (bam.r): every numeric covariate is binned before the design is built, so the
    # fit, its edf and its term states (prediction) are at the discretised covariates.
    # gam.setup builds every smooth on discrete.mf's padded frame, so smoothCon's sum-to-zero
    # constraints are colMeans over its rows (discrete_model_frame), not over the data rows.
    # discrete_model_frame is discrete_index(...).mf0; the index is kept for bam's compact design.
    index = discrete_index(model, data, y)
    mf0 = index.mf0
    compact, refusal = _compact_or_none(model, data, y, index)
    if compact is None:
        _refuse_large_dense_design(model, mf0, int(np.asarray(y).shape[0]), refusal)
    raw = data
    # discretise_frame's binned covariates, read from the index (binned_frame: mf0[name][k[, name]], no second
    # compression). Where the compact design is ported the fit reads no covariate through them, so they are
    # gathered after bam_fitd (the fit's memory at 10^7, finding 0003); before it, only the prior weights'
    # and offset's columns are.
    binned_late = compact is not None and not DENSE_REFERENCE
    if binned_late:
        prior = frozenset(c for c in (model.weights_column, model.offset_column) if c is not None)
        data = binned_frame(model, raw, index, only=prior)
    else:
        data = binned_frame(model, raw, index)
    with constraint_frame(mf0):
        # gam.setup(..., data = mf0) (bam.r): where the compact design is ported, the penalties, their
        # scale.penalty step and the term layout come from the bases on mf0's rows, as in mgcv, and the fit
        # reads X only through the compact design, so the n x p matrix is never formed. A model with a term
        # compact_design refuses builds the dense design on the data rows, penalties included (DEFERRED: their
        # scale.penalty step is then over the data rows, not mf0's).
        if compact is None:
            full_design = assemble_model_design(model, data)
        else:
            full_design = _without_x(assemble_model_design(model, mf0))
            if DENSE_REFERENCE:
                full_design = ModelDesign(x=assemble_model_design(model, data)["x"], **full_design)
                compact = None
    # The rank pivot and the warning read X through bam's compact design where it is ported (TSQR of X N
    # over blocks of rows, CompactDesign.r_factor).
    xn_factor = None if compact is None else compact.r_factor
    design = pivot_design(full_design, xn_factor)
    # A structurally redundant coefficient (a bare s(x) beside s(x, by=f), ADR-256) is pivoted
    # out exactly as the REML path does, with the same warning: eta, edf_total and the Vp se are
    # pivot-invariant. bgam.fitd pivots its own Cholesky for the same direction, so the fitted
    # model is the same one; which coefficient is eliminated (per-term edf) is not identified.
    _warn_if_rank_deficient(full_design, design, stacklevel=3, xn_factor=xn_factor)
    weights = (
        None if model.weights_column is None else np.asarray(data[model.weights_column], dtype=np.float64)
    )
    offset = None if model.offset_column is None else np.asarray(data[model.offset_column], dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    kept = design.get("kept_columns")
    if compact is not None and kept is not None:
        # The columns the rank pivot removed carry no coefficient: Xbd inserts zeros there and the
        # cross products leave them out, as bam does with G$drop.
        dropped = np.setdiff1d(np.arange(int(design["full_width"])), np.asarray(kept, dtype=np.intp))
        compact = dataclasses.replace(compact, drop=dropped)
    res = bam_fitd(
        design.get("x"),
        design["penalty_blocks"],
        y,
        family,
        offset=offset,
        prior_weights=weights,
        compact=compact,
        **({} if scale is None else {"scale": scale}),
    )
    if binned_late:
        data = binned_frame(model, raw, index)
    eta, mu = res.eta, res.mu
    lam = np.exp(res.log_sp)
    penalty = np.zeros_like(design["penalty_blocks"][0])
    for lj, block in zip(lam, design["penalty_blocks"], strict=True):
        penalty = penalty + lj * block
    edf_total = float(np.sum(res.edf))
    with constraint_frame(mf0):
        term_states = tuple(fit_term_state(term, data) for term in model.terms)
    del data  # the binned columns are not read again (the fit's memory at 3 x 10^7, finding 0003)
    # Per-term edf at the final working weights, X'WX from the compact design's blocks when it is there.
    # bam_fitd's own xwx is at the last iteration's weights, before the final coefficient update, so it
    # is not reused.
    xtwx_of = None if compact is None else (lambda w: compact.cross_products(w, np.zeros_like(w))[0])
    edf_per_term = None
    if res.rank == res.edf.size or _identified(res.xwx, design["penalty_blocks"]):
        try:
            edf_per_term = _per_term_edf(design, family, eta, mu, penalty, weights, xtwx_of)
        except np.linalg.LinAlgError:  # almost no smoothing left, on fewer rows than coefficients
            pass
    if edf_per_term is None:
        # X'WX + S is singular, so solving with it again gives an error or noise. Sl.fitChol's pivoted
        # Cholesky has dropped such directions from the fit, and its diag(F) is what summary.gam reads.
        blocks = [t["label"] for t in design["term_blocks"] for _ in range(t["n_penalties"])]
        unpenalised = sorted({b for b, lj in zip(blocks, lam, strict=True) if lj == 0.0})
        if unpenalised:
            raise HgamComputationError(
                f"bam(): the smoothing parameter of {unpenalised} went to zero, so the smooth cannot be "
                "estimated. Most often every row it is fitted to has weight zero. Leave those rows out."
            )
        edf_per_term = edf_by_term(design, res.edf)
    return EngineGAMFit(
        model=model,
        design=design,
        coef=res.coef,
        eta=eta,
        log_lambda=res.log_sp / np.log(10.0),
        lambda_=lam,
        edf_total=edf_total,
        edf_per_term=edf_per_term,
        reml_score=float("nan"),
        converged=res.converged,
        n_function_evals=res.n_iter,
        n_rejected=sum(it.n_halvings for it in res.trace),
        at_bound=False,
        at_bound_blocks=(),
        dispersion=_dispersion_or_nan(y, mu, family, edf_total, weights),
        term_states=term_states,
        y=owned(y),
        prior_weights=owned(weights),
        offset=owned(offset),
        n_iterations=res.n_iter,
        vp_override=res.vp,
        xwx=res.xwx,
        outer_grad=res.grad,
        outer_hess=res.hess,
        db_drho=res.db_drho,
        fit_method="fREML-discrete",
        scale_override=None if family.dispersion_fixed else res.scale,
        scale_fixed=scale is not None,
    )


def _identified(xwx: np.ndarray, penalty_blocks: tuple[np.ndarray, ...]) -> bool:
    """Whether the weighted data and the penalties together determine every coefficient, whatever the
    smoothing parameters. They do not where only rows of weight zero inform one, as with a level of a factor.
    hgam's own: ``X'WX`` and each penalty are scaled to the same size, so that a rank ``Sl.fitChol`` lost only
    because a smoothing parameter is very large does not count."""
    total = xwx / np.linalg.norm(xwx)
    for block in penalty_blocks:
        total = total + block / np.linalg.norm(block)
    d = np.sqrt(np.diag(total))
    if not np.all(d > 0.0):
        return False
    ev = np.linalg.eigvalsh(total / d[:, None] / d[None, :])
    return bool(ev[0] > ev[-1] * _EPS**0.8)


def _without_x(design: ModelDesign) -> ModelDesign:
    """``design`` without its ``x`` (built on ``mf0``'s rows, so not the fit's design)."""
    return ModelDesign(penalty_blocks=design["penalty_blocks"], term_blocks=design["term_blocks"])


def _compact_or_none(
    model: ModelSpec, data: Mapping[str, np.ndarray], y: np.ndarray, index: DiscreteIndex
) -> tuple[CompactDesign | None, str | None]:
    """bam's compact design (:func:`~hgam.frontend.discrete_design.compact_design`) for ``bgam.fitd``'s
    products, or ``None`` and ``compact_design``'s refusal for a model with a term it does not port yet. Those
    models keep the dense design's ``X beta`` and cross products, which give the same results up to summation
    order (``tests/test_discrete_xwxd.py``), up to :data:`DENSE_DESIGN_BYTES`."""
    try:
        return compact_design(model, data, y, index=index), None
    except HgamNotImplementedError as exc:
        if kernel_all_rows():
            raise HgamNotImplementedError(
                "bam(): kernel_all_rows=True needs the compact design, which does not port this model "
                f"({exc})"
            ) from exc
        return None, str(exc)


def _refuse_large_dense_design(
    model: ModelSpec, mf0: Mapping[str, np.ndarray], n: int, refusal: str | None
) -> None:
    """Refuse, before it is built, an n x p dense design above :data:`DENSE_DESIGN_BYTES`. ``p`` is read from
    the design on ``mf0``'s rows (at most n, usually far fewer), which has the data design's columns."""
    with constraint_frame(mf0):
        p = design_width(assemble_model_design(model, mf0))
    size = 8 * n * p
    if size > DENSE_DESIGN_BYTES:
        raise HgamNotImplementedError(
            f"bam(discrete=True): {refusal} Without the compact design the fit would build the dense "
            f"{n} x {p} design, {size / 2**30:.3g} GiB, above the {DENSE_DESIGN_BYTES / 2**20:.0f} MiB the "
            "dense route is allowed; refused before any allocation of that size."
        )
