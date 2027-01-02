"""the hgam engine — the production path from a ``ModelSpec`` (mgcv-parity engine,
``docs/PLAN_mgcv_parity_engine.md`` slice 5b,
``docs/WORK_ORDER_multi_term_assembly.md``).

ADR-207 amended Anchor 7 to permit a production path built from the epic's
already tier-3-verified components. This module is that path, for the scope
the work order names: a model built from any mix of ``"cr"`` (with or without
a numeric ``by``) and ``"ti"`` terms, fitting itself and choosing its own
smoothing parameters.

**Nothing here is a new numeric formula.** :func:`assemble_model_design` is
the ``ModelSpec``-driven generalisation of
:func:`~hgam.engine.gam_multiterm_conformance.assemble_multiterm_design`'s
column/penalty-padding logic (that module now calls this one — the work
order's step 1, "extract the shared assembly so the harness and the engine
cannot drift"). :func:`fit_engine_gam` composes three already-independently-
verified pieces unchanged: the basis producers
(:func:`~hgam.engine.gam_term_build.build_python_cr_term` /
:func:`~hgam.engine.gam_term_build.build_python_ti_term` — ADR-194,
ADR-200, ADR-205), the smoothing-parameter search — by default (ADR-248) the
safeguarded Newton search
(:func:`~hgam.engine.gam_reml_newton.newton_select_lambdas`,
ADR-241..247), with the continuous L-BFGS-B search
(:func:`~hgam.engine.gam_reml_optimize.select_lambdas_continuous` —
ADR-199) kept as an opt-in diagnostic (``outer="lbfgsb"``) — and the general
penalized fitter it already calls internally
(:func:`~hgam.engine.gam_fit.penalized_irls_general` — ADR-195).

The paragraphs below record the L-BFGS-B search's history; they describe
``outer="lbfgsb"``, not the default.

**What this module does NOT do.** ``select = TRUE`` (PLAN slice 7) is
wired into :func:`assemble_model_design` — set ``ModelSpec.select = True``
and each term's own null-space penalty
(:func:`~hgam.engine.gam_select_penalty.null_space_penalty`, Stage-A
verified against ``mgcv``, ADR-217) is appended after its existing
block(s). :func:`fit_engine_gam`'s own outer search has now been measured
on the doubled (7-)block count this produces (PLAN slice 7b): single-start
disagrees badly with ``mgcv``'s own free-``sp`` selection on this structure
(worse than the N=4 non-``select`` case ever did), but ``multistart=True``
(:func:`~hgam.engine.gam_reml_optimize.select_lambdas_continuous_multistart`,
ADR-213) closes ``eta``/``edf`` agreement to the same order every other
Stage-B measurement in this epic has reached, leaving a raw ``log10(sp)``
residual on two of the three terms' own EXISTING blocks (not the null-space
ones) that a warm-start diagnostic shows is optimiser-convergence on a
weakly-identified surface, not a formula defect — see ADR-218. Nothing here
selects the extra smoothing parameters any differently from an ordinary
block. :func:`assemble_model_design` raises on any basis it does
not recognise rather than silently skipping a term. ``"sz"`` terms (slice 6b,
``docs/PLAN_mgcv_parity_engine.md``) ARE built by :func:`assemble_model_design`
via :func:`~hgam.engine.gam_term_build.build_python_sz_term` (ADR-215),
but :func:`fit_engine_gam`'s own outer search
(:func:`~hgam.engine.gam_reml_optimize.select_lambdas_continuous`)
has never been exercised on an ``sz``-shaped block structure (one smoothing
parameter per factor level) — slice 6b's own scope is the fixed-``sp``
assembly and fit, not extending the free-``sp`` search to this shape. It
does not touch ``experience_gam_penalized`` or ``experience_gam``
(PLAN Anchor 7) — those stay the production tensor-MI surface until a caller
is explicitly moved, which this module does not do on its own. It does not
compute an unconditional (Kass-Steffey / Wood-Pya-Saefken) covariance — the
work order's own §3 scope is ``eta``, selected ``log10(sp)``, and edf, not
uncertainty.

``"parametric"`` terms (capability ladder rung L4, ``docs/
PLAN_mgcv_capability_ladder.md`` slice 5) ARE built by
:func:`assemble_model_design`, via
:func:`~hgam.engine.gam_term_build.build_python_parametric_term`
(:mod:`~hgam.engine.gam_basis_parametric`) — an unpenalized main
effect or interaction of one or more factors, e.g. the target formula's own
``FaceSize + Smoke + FaceSize:Smoke``. It contributes zero penalty blocks
(``TermBlock.n_penalties == 0``), so it is never affected by
``model.select`` and needs no change to the smoothing-parameter search — the
existing block-padding logic in this function already handles a term with no
penalty at all, unchanged.
"""

import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from typing import Literal, NotRequired, TypedDict, overload

import numpy as np

from hgam.engine.gam_dispersion import DispersionEstimates, dispersion_estimates
from hgam.engine.gam_family import (
    Family,
    binomial_cloglog,
    binomial_logit,
    gamma_identity,
    gamma_inverse,
    gamma_log,
    gaussian_identity,
    poisson_log,
    quasibinomial_logit,
    quasipoisson_log,
)
from hgam.engine.gam_initial_sp import initial_log10_lambda
from hgam.engine.gam_predict import TermState, fit_term_state, predict_design
from hgam.engine.gam_rank_pivot import XNFactor, dense_xn_factor, directions_through, pivot_kept, pivot_out
from hgam.engine.gam_reml_newton import (
    MGCV_NEWTON_CONV_TOL,
    STEP_FAILURE_WARNING,
    NewtonLambdaSelection,
    newton_select_lambdas,
)
from hgam.engine.gam_reml_optimize import (
    ContinuousLambdaSelection,
    select_lambdas_continuous,
    select_lambdas_continuous_multistart,
)
from hgam.engine.gam_select_penalty import null_space_penalty
from hgam.engine.gam_side import gam_side
from hgam.engine.gam_term_build import (
    TermExtract,
    build_python_cc_term,
    build_python_cr_by_factor_term,
    build_python_cr_term,
    build_python_fs_term,
    build_python_numeric_term,
    build_python_parametric_term,
    build_python_ps_term,
    build_python_re_term,
    build_python_sz_term,
    build_python_t2_term,
    build_python_te_term,
    build_python_ti_term,
    build_python_tp_term,
)
from hgam.engine.gam_term_spec import ModelSpec, TermSpec
from hgam.engine.gam_vcov import (
    CoefficientCovariance,
    coefficient_covariance,
    linear_predictor_se,
    performance_iteration_covariance,
)
from hgam.errors import (
    HgamComputationError,
    HgamError,
    HgamNotImplementedError,
    HgamRankDeficiencyWarning,
    HgamValidationError,
)

__all__ = [
    "NEWTON_LOG10_BOUNDS",
    "TP_LOG10_BOUNDS",
    "ModelDesign",
    "EngineGAMFit",
    "TermBlock",
    "assemble_model_design",
    "design_width",
    "fit_engine_gam",
    "pivot_design",
    "resolve_family",
]

_FAMILY_LINKS: dict[tuple[str, str], Callable[[], Family]] = {
    ("gaussian", "identity"): gaussian_identity,
    ("poisson", "log"): poisson_log,
    ("quasipoisson", "log"): quasipoisson_log,
    ("quasibinomial", "logit"): quasibinomial_logit,
    ("binomial", "logit"): binomial_logit,
    ("binomial", "cloglog"): binomial_cloglog,
    ("Gamma", "log"): gamma_log,
    ("Gamma", "inverse"): gamma_inverse,
    ("Gamma", "identity"): gamma_identity,
}
"""Every ``(family, link)`` pair this module resolves.
``ModelSpec.family``/``.link`` are free-text strings (Anchor 3), but this module
only ever resolves them to one of these — deliberately no "unknown but assume
Poisson-shaped" fallback, since a silently-wrong family would fail nowhere near
where the mistake was made.

**All five pairs are verified against ``mgcv``, but not to the same reach**, and
the fault line is **the free scale**, not the count/binary divide:

* **All five** — penalized IRLS at **fixed ``sp``**. Slice 3 / ADR-195 for the
  four count/binary pairs; ladder rung L1 / ADR-229 for ``gaussian``/``identity``.
* **``quasipoisson``/``log`` and ``gaussian``/``identity`` stop there**, and for
  the same reason: both carry ``dispersion_fixed=False``, and
  ``reml_score_general`` raises on a free scale until rung **L5**. So **L5
  unblocks two families, not one**.
* **Free-``sp`` selection** is measured on ``binomial``/``cloglog`` — the target
  formula's own family — by the REML and selection work (ADR-210, ADR-217/218,
  slices 5b/7b), *not* by ADR-195, which is the fixed-``sp`` result.

``gaussian``/``identity`` is *also* verified against **closed forms** —
unpenalized IRLS against ``lstsq``, penalized against ``(X'X + S)^-1 X'y``, both
to ``1e-12`` (``tests/test_analytics/test_gam_family.py``) — which is real
verification and is not the same claim as mgcv parity.

``docs/MGCV_FEATURE_COVERAGE.md`` §2.2 is the authority on the Stage B column;
this docstring exists so the reach travels with the code rather than only with
the table.

``gaussian``/``identity`` is listed first because it is the simplest: constant
variance and a linear link collapse IRLS to one weighted least-squares solve,
which is what makes it the ladder's diagnostic floor."""


PRODUCTION_LOG10_BOUNDS = (-2.0, 12.0)
""":func:`fit_engine_gam`'s own default search domain for
:func:`~hgam.engine.gam_reml_optimize.select_lambdas_continuous` —
deliberately wider than that module's own
``DEFAULT_LOG10_BOUNDS = (-2.0, 8.0)``.

**Measured, not guessed (PR #212 review [P1]):** on the target formula's own
three-term `cr`+`by`+`ti` structure, `mgcv`'s own free-sp REML selection
reaches `log10(sp) ~ 9.87` on the by-term's block —
outside `DEFAULT_LOG10_BOUNDS` entirely. A caller fitting this exact model
shape with the module default would have its search silently clamped at 8,
short of where the criterion's own minimum lies (or at least short of where
`mgcv`'s optimiser lands — see ADR-208 for what that comparison does and
does not establish). `gam_model_conformance._SEARCH_BOUNDS = (-2, 11)`
already widened the comparator's own search to reach this region;
this constant gives `fit_engine_gam` itself the same headroom (plus a
margin) by default, rather than leaving every caller to discover the clamp
independently. `select_lambdas_continuous`'s own default is untouched
(PLAN Anchor 7 — that module and its constant are ADR-199's tier-3-verified
artifact)."""


TP_LOG10_BOUNDS = (-8.0, 12.0)
""":func:`fit_engine_gam`'s default search domain for a model with a ``tp`` term (Slice R4,
ADR-261): the lower edge is widened from ``-2`` to ``-8``.

**Measured, not guessed:** with ``mgcv``'s own ``scale.penalty`` (which the ``tp`` basis
reproduces, :mod:`~hgam.engine.gam_basis_tp`), ``mgcv``'s REML optimum for a plain
``s(x)`` sits at ``sp = 4.9e-3`` (``log10 = -2.3``) on a 300-row smooth signal, already below
the ``cr``-era lower edge; the guard that rejects a lower-bound selection as "always a
conditioning defect" would then reject ``mgcv``'s own answer. The widening moves the search
domain, not a tolerance or an acceptance criterion, and a selection at the new lower edge is
still reported by the same guard."""


NEWTON_LOG10_BOUNDS = (-8.0, 12.0)
""":func:`fit_engine_gam`'s default search domain for ``outer="newton"``, whatever the bases.

mgcv's ``newton`` (gam.fit3.r, mgcv 1.9-4) has no bounds: its ``lsp.max`` is switched off. On ``s(x) +
s(z) + ti(x, z)`` with data on two lines of the plane only, its optimum for one ti margin reaches
``log10(sp)`` -5.2 (make_fixtures.R section 78b), which the former lower edge of -2 refused.
``outer="lbfgsb"`` starts from the centre of its domain, so it keeps :data:`PRODUCTION_LOG10_BOUNDS` and
:data:`TP_LOG10_BOUNDS`."""

NEWTON_SECOND_LOG10_BOUNDS = (-2.0, 12.0)
"""The domain :func:`fit_engine_gam` searches once more when the first search stops at the lower end of
:data:`NEWTON_LOG10_BOUNDS`. It is hgam 0.6.0's only domain. See :func:`_second_search`."""


def _second_search(
    first: NewtonLambdaSelection, search: Callable[..., NewtonLambdaSelection]
) -> NewtonLambdaSelection:
    """``first``, or the minimum a second search finds away from zero smoothing.

    hgam's own; mgcv's ``newton`` (gam.fit3.r, mgcv 1.9-4) has one start and no bounds. On a very small grid
    the REML score can keep falling as the fit closes in on every value, and have a proper minimum elsewhere.
    The first search then ends at its lower bound, a fit that is refused, where mgcv itself mostly ends in a
    step failure. Held to log10(lambda) above -2 the same search from the same start turns to the proper
    minimum, which is mgcv's fit too when ``newton`` starts nearer it (make_fixtures.R section 80).

    The second result counts only if it ends inside that domain and ``converged``, mgcv's ``conv``. That
    includes a step failure, which the caller warns about as mgcv does: on the 16-row grid of section 80
    rounding makes the last steps fail at the minimum on some processors and not on others. Otherwise
    ``first`` is returned, to be refused as before. A fit whose first search does not end at the lower bound
    never gets here."""
    if not np.any(np.isclose(first.log_lambda, NEWTON_LOG10_BOUNDS[0])):
        return first
    try:
        second = search(bounds=NEWTON_SECOND_LOG10_BOUNDS, warn=False)
    except (HgamError, np.linalg.LinAlgError):
        return first
    inside = not np.any(np.isclose(second.log_lambda, NEWTON_SECOND_LOG10_BOUNDS[0]))
    if not (inside and second.converged):
        return first
    return replace(
        second,
        n_function_evals=first.n_function_evals + second.n_function_evals,
        n_rejected=first.n_rejected + second.n_rejected,
    )


def resolve_family(family: str, link: str) -> Family:
    """The ``(family, link)`` -> :class:`Family` lookup every ``ModelSpec``-driven
    fit needs. Raises rather than guessing on an unrecognised pair."""
    try:
        return _FAMILY_LINKS[(family, link)]()
    except KeyError:
        raise HgamNotImplementedError(
            f"resolve_family: no Family/Link constructor for family={family!r}, "
            f"link={link!r}. Supported combinations: "
            f"{sorted(_FAMILY_LINKS)}."
        ) from None


class TermBlock(TypedDict):
    """One term's column span in the assembled design, and how many
    independently-scaled penalty blocks it contributed (1 for ``cr``, 2 for
    ``ti`` — ADR-205 decision 2)."""

    label: str
    start: int
    end: int
    n_penalties: int


class ModelDesign(TypedDict):
    """The assembled design and every independently-scaled penalty block, in
    ``ModelSpec.terms`` order — the same convention
    :class:`~hgam.engine.gam_multiterm_conformance.MultiTermDesign`
    already used, generalised from exactly three fixed terms to any
    ``ModelSpec`` built from ``"cr"``/``"ti"`` terms."""

    x: NotRequired[np.ndarray]
    """The n-row design. Absent on a discrete fit whose compact design is ported
    (:func:`~hgam.frontend.bam_fit.fit_engine_bam`): that fit reads ``X`` only through the compact design,
    so the n x p matrix is never formed (0.2 slice 3c).
    :func:`design_width` gives the column count either way."""
    penalty_blocks: tuple[np.ndarray, ...]
    term_blocks: tuple[TermBlock, ...]
    penalty_ranks: NotRequired[tuple[int | None, ...]]
    """Per penalty block, the rank its basis states (``smooth$rank``), which the block's eigenvalues need not
    show where the knots are far apart. ``None`` for a block that :func:`pivot_design` took a column from."""
    kept_columns: NotRequired[tuple[int, ...]]
    """Present only on a design :func:`pivot_design` reduced (Slice 9): the retained
    column indices of the FULL layout. Then ``x`` and ``penalty_blocks`` carry only
    these columns, while ``term_blocks`` keeps describing the full layout (``mgcv``'s
    ``last.para - first.para + 1`` counts the pivoted-out coefficients too)."""
    full_width: NotRequired[int]
    """The full column count, present with ``kept_columns``."""


def _build_term_extract(term: TermSpec, data: Mapping[str, np.ndarray]) -> TermExtract:
    if term.basis == "cr":
        x = np.asarray(data[term.variables[0]], dtype=np.float64)
        if term.by_factor is not None:
            group = np.asarray(data[term.by_factor], dtype=np.int64)
            return build_python_cr_by_factor_term(x, group, term)
        by = None if term.by is None else np.asarray(data[term.by], dtype=np.float64)
        return build_python_cr_term(x, term, by=by)
    if term.basis == "cc":
        return build_python_cc_term(
            np.asarray(data[term.variables[0]], dtype=np.float64),
            term,
            by=None if term.by is None else np.asarray(data[term.by], dtype=np.float64),
            group=None if term.by_factor is None else np.asarray(data[term.by_factor], dtype=np.int64),
        )
    if term.basis == "ps":
        return build_python_ps_term(
            np.asarray(data[term.variables[0]], dtype=np.float64),
            term,
            by=None if term.by is None else np.asarray(data[term.by], dtype=np.float64),
            group=None if term.by_factor is None else np.asarray(data[term.by_factor], dtype=np.int64),
        )
    if term.basis == "tp":
        return build_python_tp_term(
            np.asarray(data[term.variables[0]], dtype=np.float64),
            term,
            by=None if term.by is None else np.asarray(data[term.by], dtype=np.float64),
            group=None if term.by_factor is None else np.asarray(data[term.by_factor], dtype=np.int64),
        )
    if term.basis == "ti":
        x1 = np.asarray(data[term.variables[0]], dtype=np.float64)
        x2 = np.asarray(data[term.variables[1]], dtype=np.float64)
        return build_python_ti_term(x1, x2, term)
    if term.basis == "te":
        return build_python_te_term([np.asarray(data[v], dtype=np.float64) for v in term.variables], term)
    if term.basis == "t2":
        return build_python_t2_term([np.asarray(data[v], dtype=np.float64) for v in term.variables], term)
    if term.basis == "sz":
        # TermSpec's own documented order for basis="sz": (factor_name, smoothed_name).
        factor_name, smoothed_name = term.variables
        x = np.asarray(data[smoothed_name], dtype=np.float64)
        group = np.asarray(data[factor_name], dtype=np.int64)
        if term.n_levels is None:
            raise HgamValidationError(
                f"assemble_model_design: TermSpec {term.label!r} is basis='sz' "
                "with n_levels=None — the factor-level count is an input "
                "(Anchor 4), not derived from a sample's own observed group "
                "codes. Set TermSpec.n_levels explicitly."
            )
        return build_python_sz_term(x, group, term.n_levels, term)
    if term.basis == "fs":
        factor_name, smoothed_name = term.variables
        return build_python_fs_term(
            np.asarray(data[smoothed_name], dtype=np.float64),
            np.asarray(data[factor_name], dtype=np.int64),
            term,
        )
    if term.basis == "re":
        factor_name = term.variables[0]
        group = np.asarray(data[factor_name], dtype=np.int64)
        if term.n_levels is None:
            raise HgamValidationError(
                f"assemble_model_design: TermSpec {term.label!r} is basis='re' "
                "with n_levels=None — the factor-level count is an input "
                "(Anchor 4), not derived from a sample's own observed group "
                "codes. Set TermSpec.n_levels explicitly."
            )
        by = None if term.by is None else np.asarray(data[term.by], dtype=np.float64)
        return build_python_re_term(group, term.n_levels, term, by=by)
    if term.basis == "parametric":
        groups = tuple(np.asarray(data[variable], dtype=np.int64) for variable in term.variables)
        return build_python_parametric_term(groups, term)
    if term.basis == "numeric":
        return build_python_numeric_term(np.asarray(data[term.variables[0]], dtype=np.float64), term)
    raise HgamNotImplementedError(
        f"assemble_model_design: TermSpec {term.label!r} has basis={term.basis!r}, "
        "which the hgam engine does not build yet — only 'cr', 'tp', 'ti', 'sz', 'fs', 're' and "
        "'parametric' and 'numeric' are wired. 'raw' supplies its own design/penalty directly "
        "and has no recipe for this function to build from."
    )


def assemble_model_design(model: ModelSpec, data: Mapping[str, np.ndarray]) -> ModelDesign:
    """Build the full design and every penalty block from a ``ModelSpec`` and
    the covariate data it names — never from ``mgcv``'s own ``X``/``coef``
    (there is none in ``data`` to read).

    An unpenalized intercept column comes first (``mgcv``'s own convention
    for a formula with no explicit parametric terms), then each term's own
    columns in ``model.terms`` order. Each penalty block is padded with zeros
    outside its own term's columns — the same convention
    polaris-re's ``analytics.experience_mgcv_conformance.DesignExport``
    and
    :func:`~hgam.engine.gam_multiterm_conformance.assemble_multiterm_design`
    (now built on this function) already use.

    Args:
        model: every term must be ``basis="cr"``, ``basis="ti"``, ``basis="sz"``,
            ``basis="re"`` or ``basis="parametric"`` — see
            :func:`_build_term_extract`. When ``model.select`` is ``True`` (PLAN
            slice 7), each term's own null-space penalty
            (:func:`~hgam.engine.gam_select_penalty.null_space_penalty`)
            is appended after that term's own existing block(s) — skipped for
            a term whose existing blocks are already full rank (nothing left
            to penalise, which is always true of a ``"parametric"`` term:
            it starts with zero penalty blocks, so there is nothing for
            ``select`` to double), never padded in as an all-zero block.
        data: covariate arrays keyed by name, e.g. ``{"AttdAge": ..., "PolYear":
            ..., "StudyYear_C": ...}`` — a numeric-``by`` term reads its scaling
            variable from here via ``term.by``, a ``ti`` term reads both of
            ``term.variables`` from here, an ``sz`` term reads its factor's
            0-indexed level codes (``term.variables[0]``) and its smoothed
            margin's values (``term.variables[1]``) from here, a ``re``
            term reads its single factor's 0-indexed level codes
            (``term.variables[0]``) from here, and a ``parametric`` term reads
            one 0-indexed level-code array per entry of ``term.variables``
            (one for a main effect, two or more for an interaction).

    Raises:
        HgamValidationError: if a term names a basis this function does not
            build, or if ``data`` is missing a variable a term names.
    """
    extracts = [(term, _build_term_extract(term, data)) for term in model.terms]
    n = extracts[0][1].design.shape[0]

    intercept = np.ones((n, 1), dtype=np.float64)
    columns = [intercept]
    term_blocks: list[TermBlock] = []
    raw_blocks: list[tuple[int, np.ndarray]] = []
    ranks: list[int] = []
    col = 1
    for term, extract in extracts:
        width = extract.design.shape[1]
        columns.append(extract.design)
        term_s = list(extract.s)
        ranks.extend(extract.rank)
        if model.select and extract.s:
            # A term with NO existing penalty block (a "parametric" term,
            # module docstring — the only basis this function builds with
            # zero blocks) has no null space to penalise, and
            # null_space_penalty raises on an empty input rather than
            # returning None for it (its own docstring: "at least one
            # penalty block"). This is the term-level generalisation of the
            # existing "already full rank -> None -> skip" branch below, for
            # the degenerate zero-block case that branch cannot reach on its
            # own.
            null_result = null_space_penalty(extract.s)
            if null_result is not None:
                term_s.append(null_result[0])
                ranks.append(null_result[1])
        term_blocks.append(TermBlock(label=term.label, start=col, end=col + width, n_penalties=len(term_s)))
        raw_blocks.extend((col, block) for block in term_s)
        col += width

    x = np.hstack(columns)
    p_total = x.shape[1]

    def _pad(start: int, block: np.ndarray) -> np.ndarray:
        width = block.shape[0]
        padded = np.zeros((p_total, p_total), dtype=np.float64)
        padded[start : start + width, start : start + width] = block
        return padded

    penalty_blocks = tuple(_pad(start, block) for start, block in raw_blocks)
    return ModelDesign(
        x=x, penalty_blocks=penalty_blocks, term_blocks=tuple(term_blocks), penalty_ranks=tuple(ranks)
    )


def design_width(design: ModelDesign) -> int:
    """The full column count of ``design`` (the intercept and every term), with or without ``x``."""
    if "full_width" in design:
        return int(design["full_width"])
    if "x" in design:
        return int(design["x"].shape[1])
    return int(design["term_blocks"][-1]["end"]) if design["term_blocks"] else 1


def pivot_design(design: ModelDesign, xn_factor: XNFactor | None = None) -> ModelDesign:
    """Eliminate the coefficients the data cannot identify (Slice 9, ``mgcv``'s pivoting).

    Returns ``design`` unchanged when it is identified; otherwise a design whose ``x``
    and ``penalty_blocks`` carry only the retained columns, with ``kept_columns`` and
    ``full_width`` recording the full layout. See :mod:`~hgam.engine.gam_rank_pivot`
    for why the fitted function space, ``eta``, edf and ``log|S|_+`` are unchanged.

    ``xn_factor``, when given, is how the pivot reads ``X`` (a discrete fit's compact design,
    :func:`~hgam.engine.gam_rank_pivot.pivot_kept`); the decision is then taken without ``design["x"]``,
    which is only subset, or left out when ``design`` carries none.
    """
    full_width = design_width(design)
    if xn_factor is None:
        x_kept, blocks_kept, kept = pivot_out(design["x"], design["penalty_blocks"])
    else:
        kept = pivot_kept(design["penalty_blocks"], xn_factor, full_width)
    if len(kept) == full_width:
        return design
    lost = np.setdiff1d(np.arange(full_width), np.asarray(kept, dtype=np.intp))
    ranks = tuple(
        None if b[lost].any() else r
        for b, r in zip(
            design["penalty_blocks"],
            design.get("penalty_ranks", (None,) * len(design["penalty_blocks"])),
            strict=True,
        )
    )
    if xn_factor is not None:
        idx = np.asarray(kept, dtype=np.intp)
        blocks_kept = tuple(np.ascontiguousarray(b[np.ix_(idx, idx)]) for b in design["penalty_blocks"])
        if "x" not in design:
            return ModelDesign(
                penalty_blocks=blocks_kept,
                term_blocks=design["term_blocks"],
                penalty_ranks=ranks,
                kept_columns=kept,
                full_width=full_width,
            )
        x_kept = np.ascontiguousarray(design["x"][:, idx])
    return ModelDesign(
        x=x_kept,
        penalty_blocks=blocks_kept,
        term_blocks=design["term_blocks"],
        penalty_ranks=ranks,
        kept_columns=kept,
        full_width=full_width,
    )


def _warn_if_rank_deficient(
    full: ModelDesign, pivoted: ModelDesign, *, stacklevel: int, xn_factor: XNFactor | None = None
) -> None:
    """Warn, once per fit, when the specification has unidentified coefficients (ADR-256).

    This is the single choke point: ``gam()`` and every direct ``fit_engine_gam`` call
    assemble and pivot here, and the test is the structural one the pivot itself uses
    (``S_j v = 0`` for every penalty and ``X v = 0``), so it does not depend on the response
    or the smoothing parameters. The terms named are those the redundant direction runs
    through, not the (arbitrary) column that was eliminated. ``xn_factor`` is as in
    :func:`pivot_design`.
    """
    if pivoted.get("kept_columns") is None:
        return
    p = design_width(full)
    v = directions_through(full["penalty_blocks"], xn_factor or dense_xn_factor(full["x"]), p)
    n_dir = v.shape[1]
    involved = np.abs(v).max(axis=1) > 1e-8
    labels = [b["label"] for b in full["term_blocks"] if bool(involved[b["start"] : b["end"]].any())]
    warnings.warn(
        f"The model specification has {n_dir} redundant direction(s) the data cannot identify, "
        f"running through the terms {labels}. Typical causes: a smooth and a by-factor smooth of "
        "the same covariate share a null space (fix: drop the bare s(x) and fit f + s(x, by=f)); "
        "or a factor's contrasts lie in the null space of an sz smooth of that factor, which "
        "happens with a factor main effect beside s(f, x, bs='sz') or with two sz smooths of one "
        "factor (mgcv keeps such models; matching its per-term edf there is not yet ported). "
        "The fit is valid: fitted values, edf_total and the Vp-based standard errors are well "
        "defined. Per-term edf, and for a REML fit the unconditional covariance (Vc), depend on "
        "which coefficient is eliminated and are NOT identified (ADR-256): a REML fit's Vc is "
        "refused and per-term edf should not be interpreted.",
        HgamRankDeficiencyWarning,
        stacklevel=stacklevel,
    )


def owned(a: np.ndarray | None) -> np.ndarray | None:
    """``a`` as the fit stores it: a read-only array is a view of the caller's column (the front end
    borrows float64 columns, ``hgam.frontend.api._numeric``), so the fit keeps its own copy; any other
    array is kept as it is. hgam's helper; no mgcv counterpart (R's model frame always holds copies)."""
    return a.copy() if a is not None and not a.flags.writeable else a


def _per_term_edf(
    design: ModelDesign,
    family: Family,
    eta: np.ndarray,
    mu: np.ndarray,
    penalty: np.ndarray,
    weights: np.ndarray | None,
) -> dict[str, float]:
    """``tr(F)`` restricted to each term's own columns, at the final IRLS
    working weights — the same identity
    ``experience_gam_penalized.PenalizedTensorMIModel.fit``'s ``edf_tensor``/
    ``edf_factors`` split uses (``f_diag[:n_tensor].sum()`` etc.), generalised
    from two fixed blocks to any number of named terms.

    Deliberately excludes the intercept column, matching ``mgcv``'s own
    ``summary.gam``'s per-smooth-term ``edf`` column — a reader summing this
    dict's values gets the *smooth* terms' total, not
    :attr:`EngineGAMFit.edf_total` (which also counts the intercept and would
    be off by approximately 1).
    """
    n = mu.shape[0]
    w = np.ones(n, dtype=np.float64) if weights is None else weights
    deta_dmu = family.link.mu_eta(eta)
    irls_weights = w * deta_dmu**2 / family.variance(mu)
    del deta_dmu  # not held while X'WX is formed (the fit's memory at 3 x 10^7, finding 0003)
    x = design["x"]
    xtwx = x.T @ (irls_weights[:, None] * x)
    return edf_by_term(design, np.diag(np.linalg.solve(xtwx + penalty, xtwx)))


def edf_by_term(design: ModelDesign, diag: np.ndarray) -> dict[str, float]:
    """Each term's edf from ``diag(F)``, one value per retained column: ``summary.gam``'s
    ``sum(object$edf[start:stop])`` (mgcv.r, mgcv 1.9-4)."""
    kept = design.get("kept_columns")
    if kept is not None:
        # a pivoted-out coefficient is fixed at zero and carries no degrees of freedom
        full = np.zeros(design["full_width"], dtype=np.float64)
        full[np.asarray(kept, dtype=np.intp)] = diag
        diag = full
    return {tb["label"]: float(diag[tb["start"] : tb["end"]].sum()) for tb in design["term_blocks"]}


def _dispersion_or_nan(
    y: np.ndarray,
    mu: np.ndarray,
    family: Family,
    edf_total: float,
    weights: np.ndarray | None,
) -> DispersionEstimates:
    """The fit's dispersion diagnostic, which must never block the fit: a
    near-saturated fit (no residual df) or a saturated binomial ``mu`` (``V = 0``)
    reports NaN estimates instead of raising. The standalone
    :func:`dispersion_estimates` keeps raising on no residual df."""
    nan = float("nan")
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            return dispersion_estimates(y, mu, family, edf_total, weights=weights)
    except HgamValidationError:
        return DispersionEstimates(
            pearson=nan,
            fletcher=nan,
            deviance=nan,
            s_bar=nan,
            residual_df=float(y.size) - edf_total,
        )


@dataclass(frozen=True)
class EngineGAMFit:
    """A ``ModelSpec`` fitted to data, with its own selected smoothing
    parameters. No coefficient is ever the object of a parity comparison
    (Anchor 2) — this dataclass carries ``coef`` because a caller needs it to
    predict, not because it is meant to be compared against ``mgcv``'s."""

    model: ModelSpec
    design: ModelDesign
    coef: np.ndarray
    eta: np.ndarray
    log_lambda: np.ndarray
    """``log10(lambda)``, one entry per penalty block, in
    ``design["penalty_blocks"]`` order (:class:`TermBlock` order, and within a
    term, its penalties in the order its basis producer returned them)."""
    lambda_: np.ndarray
    edf_total: float
    """``tr(F)`` over the WHOLE design, intercept included — Anchor 4's EDF
    definition, unchanged from
    :func:`~hgam.engine.gam_reml_optimize.select_lambdas_continuous`."""
    edf_per_term: dict[str, float]
    """See :func:`_per_term_edf` — excludes the intercept, matching ``mgcv``'s
    own per-smooth-term convention."""
    reml_score: float
    converged: bool
    n_function_evals: int
    n_rejected: int
    at_bound: bool
    """Whether any penalty block's selected ``log10(lambda)`` sits at the
    UPPER bound of the search — see :func:`fit_engine_gam`'s ``strict``
    parameter. The lower bound is never reported here:
    :func:`fit_engine_gam` raises on a selection there."""
    at_bound_blocks: tuple[str, ...]
    """Term labels whose selected ``log10(lambda)`` sits at the upper bound
    — a term ``mgcv``'s own ``select = TRUE`` would routinely shrink to its
    null space (PLAN slice 7), not necessarily a defect. Empty unless
    :attr:`at_bound` is ``True``."""
    dispersion: DispersionEstimates
    """Pearson / Fletcher / deviance dispersion estimates at the fitted ``mu``
    (slice 3c). **Reported, never acted on**: no threshold or default is
    attached. ``dispersion.fletcher`` is what ``mgcv`` reports as ``m$scale``
    for a free-scale quasi-family under REML. For a ``dispersion_fixed`` family
    (Poisson, binomial) these are overdispersion diagnostics, not the model's
    own scale — read ``dispersion.pearson`` off a Poisson fit to supply as
    ``gamma=`` to a second fit (the optional, non-standard two-stage route; see
    :mod:`hgam.engine.gam_dispersion`). NaN estimates mean the
    diagnostic was undefined for this fit (no residual degrees of freedom, or a
    saturated ``mu`` with ``V = 0``) — it never blocks the fit itself."""
    term_states: tuple[TermState, ...] = ()
    """Per-term knots and absorbed constraints from the TRAINING rows — what
    ``mgcv`` keeps in ``m$smooth`` — so :meth:`predict` can rebuild each basis at
    new rows (ADR-249). Empty only on a fit built by hand rather than by
    :func:`fit_engine_gam`; :meth:`predict` then raises."""
    y: np.ndarray | None = None
    """The training response, kept so :meth:`vcov` can rebuild the observed
    information (ADR-250). ``None`` only on a fit built by hand."""
    prior_weights: np.ndarray | None = None
    """The training prior weights (``None`` = all one)."""
    offset: np.ndarray | None = None
    """The training offset (``None`` = zero)."""
    n_iterations: int | None = None
    """Newton iterations the outer search took (``None`` for ``outer="lbfgsb"`` and
    for a fit built by hand). Reported by ``GamFit.summary()`` (preview Slice P4)."""
    max_abs_projected_gradient: float | None = None
    """``max |g^P|`` of the REML score at the stop, natural-log units (Newton only)."""
    gradient_tolerance: float | None = None
    """The bound ``max |g^P|`` was tested against (Newton only): ``conv_tol * (1 + |score|)`` for
    hgam's iteration, ``5 * score.scale * conv_tol`` for the port of mgcv's ``newton``
    (:attr:`~hgam.engine.gam_reml_newton.NewtonLambdaSelection.gradient_tolerance`)."""
    conv_tol: float | None = None
    """The Newton search's ``conv.tol`` (Newton only): ``gradient_tolerance / conv_tol`` is the scale
    the gradient was measured on, so ``summary()`` reports the test the search ran."""
    vp_override: np.ndarray | None = None
    """A coefficient covariance ``Vp`` supplied by the fitter, in the fit's (pivoted) column layout.
    Set only by the ``bam`` path: ``bgam.fitd``'s ``Vp = PP * scale`` uses the EXPECTED (Fisher)
    working weights, which differ from the observed-information weights :meth:`vcov` otherwise
    rebuilds for a non-canonical link (cloglog). ``None`` everywhere else."""
    xwx: np.ndarray | None = None
    """``X'WX`` at the fitter's last working weights (``crossprod(object$R)``), in the fit's
    (pivoted) column layout. Set only by the ``bam`` path; ``summary()``'s smooth-term tests
    (``reTest``) read it. ``None`` everywhere else."""
    outer_grad: np.ndarray | None = None
    """``bgam.fitd``'s ``object$outer.info$grad`` (the fREML gradient in ``log(sp)`` at the last
    update). Set only by the ``bam`` path; ``gam_check`` prints it. ``None`` everywhere else."""
    outer_hess: np.ndarray | None = None
    """``bgam.fitd``'s ``object$outer.info$hess``, beside :attr:`outer_grad`."""
    db_drho: np.ndarray | None = None
    """``bgam.fitd``'s ``object$db.drho``, ``d(beta)/d(log sp)`` at the last update, ``(p, M)`` in the fit's
    (pivoted) column layout. Set only by the ``bam`` path; with :attr:`outer_hess` it gives ``Vc``."""
    fit_method: str = "REML"
    """``"REML"`` for :func:`fit_engine_gam`'s Laplace-REML search; ``"fREML-discrete"`` for
    the ``gam`` package's ``fit_engine_bam`` (``bam(method="fREML", discrete=TRUE)``'s
    performance iteration, which does NOT minimise the exact REML — the smoothing parameters
    are the iteration's end state). Its ``Vc`` is ``bgam.fitd``'s, from the iteration's last
    update, and its ``reml_score`` is NaN (not ported): check this field before reading
    ``reml_score``."""
    scale_override: float | None = None
    """The scale the fitter estimated (``object$sig2``), when it is not Fletcher's estimate from the
    fit. Set only by the ``bam`` path for a free-scale family (gaussian): ``bgam.fitd`` estimates
    ``log(phi)`` by fREML with the smoothing parameters. ``None`` everywhere else."""

    scale_fixed: bool = False
    """``not object$scale.estimated`` for a free-scale family whose scale the caller fixed (``bam(...,
    scale = phi)`` with ``phi > 0``): :attr:`scale_override` is then that ``phi``, and ``summary`` treats the
    scale as known (``p.table``'s z and ``pnorm``), as ``summary.gam`` does when ``scale.estimated`` is
    FALSE. ``False`` everywhere else."""

    @property
    def scale_estimated(self) -> bool:
        """``object$scale.estimated``: False for a fixed-scale family or a scale the caller fixed."""
        family = resolve_family(self.model.family, self.model.link)
        return not (family.dispersion_fixed or self.scale_fixed)

    def estimated_scale(self) -> float:
        """``object$sig2``: 1 for a fixed-scale family; the fitter's own estimate when it made one
        (:attr:`scale_override`); otherwise Fletcher's estimate (``gam.fit3``'s ``scale.est``)."""
        if self.scale_override is not None:
            return float(self.scale_override)
        family = resolve_family(self.model.family, self.model.link)
        return 1.0 if family.dispersion_fixed else float(self.dispersion.fletcher)

    def vcov(self, unconditional: bool = False) -> np.ndarray:
        """The coefficient covariance (``mgcv``'s ``vcov(m)``), ``(p, p)``.

        ``unconditional=False`` is ``Vp = phi (XᵀWX + S_lambda)⁻¹`` (the Bayesian
        posterior covariance, scaled by the fit's dispersion); ``True`` adds the
        Wood-Pya-Säfken smoothing-parameter-uncertainty correction (``Vc``) as mgcv's
        ``gam.fit3.post.proc`` forms it, using the exact REML Hessian, or for a discrete ``bam``
        as ``bgam.fitd`` does, from the performance iteration's last update. Coefficient
        covariances are basis-dependent (Anchor 2): compare ``mgcv`` through :meth:`predict`'s
        ``se_fit``, which is not. See :mod:`hgam.engine.gam_vcov`.
        """
        cov = self._covariance(unconditional)
        v = cov.vc if unconditional else cov.vp
        kept = self.design.get("kept_columns")
        if kept is None:
            return v
        # Slice 9: expand to the full layout; a pivoted-out coefficient is fixed at zero,
        # so its variance and covariances are zero (this engine's convention: mgcv's own
        # vcov has no zero row here, and mgcv's coefficients are a different basis, Anchor 2).
        idx = np.asarray(kept, dtype=np.intp)
        full = np.zeros((self.design["full_width"],) * 2, dtype=np.float64)
        full[np.ix_(idx, idx)] = v
        return full

    @property
    def coef_full(self) -> np.ndarray:
        """``coef`` in the full column layout (``mgcv``'s ``coef(m)``): zero at the
        coefficients pivoted out of a structurally rank-deficient design (Slice 9)."""
        kept = self.design.get("kept_columns")
        if kept is None:
            return self.coef
        full = np.zeros(self.design["full_width"], dtype=np.float64)
        full[np.asarray(kept, dtype=np.intp)] = self.coef
        return full

    @property
    def pivoted_columns(self) -> tuple[int, ...]:
        """Full-layout indices of the coefficients eliminated as unidentified (Slice 9);
        empty for an identified design."""
        kept = self.design.get("kept_columns")
        if kept is None:
            return ()
        return tuple(sorted(set(range(self.design["full_width"])) - set(kept)))

    def _covariance(self, unconditional: bool) -> CoefficientCovariance:
        if self.vp_override is not None:
            if unconditional:
                if self.db_drho is None or self.outer_hess is None:
                    raise HgamValidationError(
                        "EngineGAMFit.vcov: this fit carries a Vp but not the db_drho and outer_hess its Vc "
                        "is built from (it was not built by bam)."
                    )
                return performance_iteration_covariance(
                    self.vp_override, self.db_drho, self.outer_hess, self.estimated_scale()
                )
            # bgam.fitd's Vp = PP * scale already carries the scale (1, or the estimated sig2).
            return CoefficientCovariance(
                vp=self.vp_override, first_order=None, second_order=None, scale=self.estimated_scale()
            )
        if self.y is None:
            raise HgamValidationError(
                "EngineGAMFit.vcov: this fit carries no training response "
                "(it was not built by fit_engine_gam)."
            )
        if unconditional and self.pivoted_columns:
            raise HgamComputationError(
                "EngineGAMFit.vcov: the unconditional covariance (Vc) is refused for a fit "
                f"with pivoted-out coefficients {list(self.pivoted_columns)} (Slice 9). Vp, "
                "eta, edf and the Vp-based se are pivot-invariant, but eq. (7)'s V'' term "
                "depends on the square root of V_beta, hence on which coefficient is "
                "eliminated: re-fitting one design with different pivots moved Vc se by "
                "1.8e-2..9.5e-2 against mgcv (tier 1, ADR-255). Use unconditional=False."
            )
        fs_terms = [t.label for t in self.model.terms if t.basis == "fs"]
        if unconditional and fs_terms:
            raise HgamComputationError(
                "EngineGAMFit.vcov: the unconditional covariance (Vc) is refused for a REML fit with an fs "
                f"term ({', '.join(fs_terms)}). Rounding decides the order of an fs smooth's two null-space "
                "columns, in mgcv as here, and Vc's second-order term depends on the coefficients' order: "
                "swapping the two moved the unconditional se by up to 17% on make_fixtures.R section 24, "
                "with eta, edf and the Vp-based se unchanged. Use unconditional=False."
            )
        if "x" not in self.design:
            raise HgamNotImplementedError(
                "EngineGAMFit.vcov: this fit carries no n x p design (a discrete fit reads X only through "
                "its compact design), so the covariance cannot be rebuilt from it; the fitter's own Vp "
                "(vp_override) is the one served."
            )
        family = resolve_family(self.model.family, self.model.link)
        scale = 1.0 if family.dispersion_fixed else float(self.dispersion.fletcher)
        return coefficient_covariance(
            y=self.y,
            x=self.design["x"],
            family=family,
            penalty_blocks=self.design["penalty_blocks"],
            log10_lambda=self.log_lambda,
            coef=self.coef,
            offset=self.offset,
            weights=self.prior_weights,
            scale=scale,
            unconditional=unconditional,
        )

    @overload
    def predict(
        self,
        newdata: Mapping[str, np.ndarray],
        type: Literal["link", "response"] = "link",
        *,
        se_fit: Literal[False] = False,
        unconditional: bool = False,
    ) -> np.ndarray: ...

    @overload
    def predict(
        self,
        newdata: Mapping[str, np.ndarray],
        type: Literal["link", "response"] = "link",
        *,
        se_fit: Literal[True],
        unconditional: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def predict(
        self,
        newdata: Mapping[str, np.ndarray],
        type: Literal["link", "response"] = "link",
        *,
        se_fit: bool = False,
        unconditional: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """The fitted model evaluated at ``newdata``'s rows (``predict.gam``).

        With ``se_fit=True`` returns ``(fit, se)`` — ``predict.gam(se.fit=TRUE)``:
        ``se = sqrt(rowSums((X_new @ V) * X_new))`` with ``V`` from :meth:`vcov`
        (``unconditional`` selects ``Vc``); on ``type="response"`` the delta method
        scales it by ``|dmu/deta|``. The offset contributes no variance.

        ``newdata`` carries the same columns the fit read (numeric covariates,
        0-indexed factor codes, and the offset column if the model has one written
        in the formula — ``predict.gam`` also requires it; an offset given as
        ``offset=`` is ignored here, as ``predict.gam`` ignores it). ``type="link"``
        returns ``eta = offset + X beta``; ``"response"`` applies the inverse
        link. Numeric covariates outside the training range extrapolate
        linearly, as ``mgcv``'s ``cr`` does (ADR-249); a factor code the fit did
        not see is refused as not ported (``HgamNotImplementedError``).
        """
        if type not in ("link", "response"):
            raise HgamValidationError(
                f"EngineGAMFit.predict: type must be 'link' or 'response', got {type!r}."
            )
        if not self.term_states:
            raise HgamValidationError(
                "EngineGAMFit.predict: this fit carries no stored term states "
                "(it was not built by fit_engine_gam)."
            )
        x_new = predict_design(self.model, self.term_states, newdata)
        kept = self.design.get("kept_columns")
        if kept is not None:
            x_new = x_new[:, np.asarray(kept, dtype=np.intp)]
        eta = x_new @ self.coef
        # predict.gam (mgcv.r) adds an offset written in the formula and ignores gam's offset= argument.
        if self.model.offset_column is not None and self.model.offset_in_formula:
            if self.model.offset_column not in newdata:
                raise HgamValidationError(
                    f"EngineGAMFit.predict: the model has offset column "
                    f"{self.model.offset_column!r}; newdata must carry it."
                )
            eta = eta + np.asarray(newdata[self.model.offset_column], dtype=np.float64)
        family = resolve_family(self.model.family, self.model.link)
        fit_values = (
            np.asarray(eta, dtype=np.float64)
            if type == "link"
            else np.asarray(family.link.linkinv(eta), dtype=np.float64)
        )
        if not se_fit:
            return fit_values
        cov = self._covariance(unconditional)
        se = linear_predictor_se(x_new, cov.vc if unconditional else cov.vp)
        if type == "response":
            se = se * np.abs(np.asarray(family.link.mu_eta(eta), dtype=np.float64))
        return fit_values, se


def fit_engine_gam(
    model: ModelSpec,
    data: Mapping[str, np.ndarray],
    y: np.ndarray,
    *,
    gamma: float = 1.0,
    x0: np.ndarray | None = None,
    bounds: tuple[float, float] | None = None,
    gtol: float = 1.0e-8,
    maxiter: int = 200,
    strict: bool = False,
    multistart: bool = False,
    n_starts: int = 9,
    analytic_gradient: bool = False,
    max_gtol_restarts: int = 0,
    step_halving: bool = False,
    initial_sp_start: bool = False,
    outer: Literal["lbfgsb", "newton"] = "newton",
    conv_tol: float = MGCV_NEWTON_CONV_TOL,
    newton_iteration: Literal["hgam", "mgcv"] | None = None,
    warn_stacklevel: int = 2,
) -> EngineGAMFit:
    """Fit ``model`` to ``data``/``y``, selecting every smoothing parameter by
    REML — by default the safeguarded Newton search
    (:func:`~hgam.engine.gam_reml_newton.newton_select_lambdas`, one
    ``initial.spg`` start; ADR-248), or with ``outer="lbfgsb"`` the continuous
    search (:func:`~hgam.engine.gam_reml_optimize.select_lambdas_continuous`,
    or :func:`~hgam.engine.gam_reml_optimize.select_lambdas_continuous_multistart`
    when ``multistart=True``).

    Args:
        conv_tol: the Newton search's relative gradient tolerance, mgcv's
            ``gam.control(newton = list(conv.tol = ))`` (mgcv.r, mgcv 1.9-4; default
            ``1e-6``). Only for ``outer="newton"``.
        newton_iteration: ``"mgcv"`` (what ``None``, the default, selects for ``outer="newton"``), the
            port of mgcv's ``newton`` (gam.fit3.r), or ``"hgam"``, hgam's own safeguarded iteration:
            :func:`~hgam.engine.gam_reml_newton.newton_select_lambdas`'s ``iteration``. Only for
            ``outer="newton"``; any other value with ``outer="lbfgsb"`` is refused. The port is the
            default since PR #51's Q1 (option (a)): on a flat REML ridge a default-tolerance fit is
            gated against mgcv's default fit.
        warn_stacklevel: ``warnings.warn`` stack level, relative to the caller of this
            function (2 = the caller); a wrapper such as ``gam()`` passes 3 so the
            rank-deficiency warning points at *its* caller (ADR-256).
        model: family/link/terms/weights/offset (Anchor 5 — both may be set
            at once, and neither is inferred from the other).
        data: covariate arrays keyed by name, read by
            :func:`assemble_model_design`, plus (if named on ``model``) the
            weights and/or offset columns.
        y: the response, ``(n,)`` — not part of ``ModelSpec`` (which
            describes the model, not one particular fit's data), so it is a
            required argument here rather than another ``data`` lookup by
            convention.
        gamma, x0, bounds, gtol, maxiter: ``gamma``, ``bounds`` and ``maxiter``
            reach whichever search runs; ``x0`` and ``gtol`` are L-BFGS-B-only
            (``outer="lbfgsb"``). For that search they are passed through to
            :func:`~hgam.engine.gam_reml_optimize.select_lambdas_continuous`
            unchanged, except ``bounds`` defaults (``None``) to
            :data:`NEWTON_LOG10_BOUNDS` for the Newton search (with a second search where that one
            ends at its lower end, :func:`_second_search`), and for this one to
            :data:`PRODUCTION_LOG10_BOUNDS` — or :data:`TP_LOG10_BOUNDS` when the model has a
            ``tp`` term — rather than that module's own (narrower) default — see their
            docstrings. ``x0`` applies only when
            ``multistart=False`` (the default) —
            :func:`~hgam.engine.gam_reml_optimize.select_lambdas_continuous_multistart`
            has no ``x0`` parameter of its own (its first start is always
            the bounds-centre, by design); supplying both raises rather than
            silently dropping ``x0`` (PR #223 review [P2-1]).
        strict: whether a selection at the UPPER bound also raises. Default
            ``False`` — PLAN slice 7 (``select = TRUE``) is built around
            penalising a term to nothing, and ``mgcv``'s own free-``sp``
            selection routinely lands a term at very large `lambda` when it
            carries no signal (PR #212 review [P1-new], `docs/DEV_SESSION_LOG_
            2026-08-25_mgcv_parity_slice5b_polarisgam.md` "PR #212 review
            response, round 2"); a hard raise there collided with that case
            head-on rather than reporting it. Pass ``True`` for a caller that
            wants a bound hit anywhere to fail loudly.
            :func:`~hgam.engine.gam_model_conformance.fit_free_sp_case`
            — the conformance/harness use this guard was originally written
            for — deliberately stays non-strict (PR #222 review [P1-1]):
            its own CI step does not guard the call in a ``try``/``except``,
            so ``strict=True`` there would turn an occasional bound hit into
            an uncaught crash that loses the whole diagnostic, rather than
            the graceful degradation ``compare_free_sp_case`` already gives —
            ``FreeSpCaseComparison.at_bound`` still surfaces the condition,
            and its own ``max_abs_log10_sp_diff < 1e-2`` gate already fails
            loudly on a clamped selection (a bound of 11 against `mgcv`'s own
            ~9.87 misses by two orders of magnitude more than the tolerance).
        multistart: when ``True``, selects lambda via
            :func:`~hgam.engine.gam_reml_optimize.select_lambdas_continuous_multistart`
            (best-of-``n_starts``, ADR-213) instead of the single
            bounds-centre start
            :func:`~hgam.engine.gam_reml_optimize.select_lambdas_continuous`
            defaults to. Default ``False`` — every existing caller's
            behaviour is unchanged. **Measured, not a general
            recommendation** (PLAN slice 7b, ADR-218): on a
            ``ModelSpec.select=True`` fit (7 blocks from a 3-term model),
            single-start disagreed with ``mgcv``'s own free-``sp`` selection
            by up to 5.1 decades on ``log10(sp)``; ``multistart=True``
            (9 starts) brought that to 1.5 decades while closing ``eta``
            agreement from 0.45 to 0.0027 and ``edf_total`` agreement from
            2.42 to 0.11 — a warm-start diagnostic confirmed the residual is
            optimiser convergence on a weakly-identified surface (`mgcv`'s
            own point is reachable and scores better under our own
            criterion), not a formula defect. Costs ``n_starts`` times a
            single search's own function evaluations (ADR-213).
        n_starts: passed through to
            :func:`~hgam.engine.gam_reml_optimize.select_lambdas_continuous_multistart`
            when ``multistart=True``; ignored otherwise.
        analytic_gradient: passed through to whichever search runs (PLAN
            slice 7d). Default ``False`` — every existing caller's behaviour
            is unchanged. Measured on the N=4 fixture
            (``tests/fixtures/gam_reml_optimize_near_flat_direction.json``):
            a single-start search with ``analytic_gradient=True`` reaches a
            REML score BETTER than the finite-difference default reaches
            (``612.610032`` vs ``612.610092``) in 20 function evaluations
            against 120 — see the slice 7d ADR for the full measurement,
            including the ``select=True`` 7-block structure.
        max_gtol_restarts: passed through to whichever search runs (PLAN
            slice 7f, ADR-222). Default ``0`` — off, and the default path is
            unchanged: at ``0`` the restart block is unreachable. **Requires
            ``analytic_gradient=True`` and raises otherwise**, rather than
            being a silent no-op. A measured PARTIAL mitigation, never a
            closure: on slice 7f's own N=7 fixture it takes the KKT residual
            from ``2.09`` to ``4.9e-01`` and stops there, because the
            remaining obstruction is the inner IRLS's own non-convergent
            neighbourhood rather than any stopping rule.
        step_halving: passed through to whichever search runs (PLAN slice 7g
            direction 1, ADR-222). Default ``False`` — every existing
            caller's behaviour is unchanged. Directly targets the
            non-convergent neighbourhood ``max_gtol_restarts`` above was
            working around: on the same ``select=True`` N=7 fixture, closes
            the restart plateau's own KKT residual ``0.049335 -> 0.001125``
            (~44x) and removes the non-convergent neighbourhood entirely.

        initial_sp_start: when ``True``, the single search starts from
            ``mgcv``'s own data-based ``initial.spg`` smoothing parameters
            (:func:`~hgam.engine.gam_initial_sp.initial_log10_lambda`)
            instead of the bounds-centre (ladder slice 3d). Default ``False`` —
            every existing caller's behaviour is unchanged. One start, one
            search's cost (no ``n_starts`` multiple). Measured, not assumed: on
            two overdispersed quasi-Poisson draws where the bounds-centre start
            settles in a worse stationary point of the same criterion, this
            start reaches ``mgcv``'s point (see ADR-239). Mutually exclusive
            with ``x0`` and ``multistart``.

        outer: which outer search selects the smoothing parameters.
            ``"newton"`` (**the default since ADR-248**) is the safeguarded
            Newton search of :mod:`~hgam.engine.gam_reml_newton`
            (outer-solver epic, ADR-241..248): analytic gradient, exact
            Hessian, step cap, step halving, and ``mgcv``'s own stopping test
            (projected gradient <= ``conv.tol * (1 + |score|)``,
            ``conv.tol = 1e-6`` — the tolerance ADR-248 ratified as the
            convergence certificate's ``eps_rel``), started from ``mgcv``'s
            ``initial.spg`` (its ONLY start). Deterministic: no random start,
            no multistart. From that one start it meets ADR-221 against
            ``mgcv`` on every gauntlet case (ADR-245/246) and is
            BLAS-thread reproducible (ADR-247). Mutually exclusive with
            ``x0``, ``multistart``, ``analytic_gradient``,
            ``max_gtol_restarts`` and ``initial_sp_start``; ``gtol`` is not
            used. ``"lbfgsb"`` is the previous SciPy search, kept as an opt-in
            DIAGNOSTIC together with those options (and every recorded
            L-BFGS-B conformance claim passes it explicitly) — it is not the
            recommended path: from a single start it can stop on a plateau or
            on a function-reduction test that is not a stationarity test
            (ADR-241).

    Raises:
        HgamValidationError: propagated from :func:`assemble_model_design`
            or :func:`resolve_family`; or raised here if both ``multistart``
            and ``x0`` are supplied — ``select_lambdas_continuous_multistart``
            has no ``x0`` of its own to receive it, so silently ignoring a
            caller-supplied starting point would misreport what search
            actually ran (PR #223 review [P2-1]).
        HgamComputationError: propagated from
            :func:`~hgam.engine.gam_reml_optimize.select_lambdas_continuous`
            if every trial smoothing-parameter point is rejected; or raised
            here if the search's own selection sits at the LOWER bound of
            ``bounds`` (always: mgcv has no bounds, so its own selection lies
            further out), or at the
            UPPER bound with ``strict=True`` — a clamped smoothing parameter
            is not necessarily the criterion's minimum, and returning it
            silently as though it were would misreport `edf`/`eta`
            downstream without any signal that the search domain, not the
            criterion, was the limiting factor. Widen ``bounds`` and refit
            rather than reading a lower-bound selection.
    """
    if multistart and x0 is not None:
        raise HgamValidationError(
            "fit_engine_gam: x0 was supplied together with multistart=True. "
            "select_lambdas_continuous_multistart has no x0 parameter of its "
            "own -- its first start is always the bounds-centre by design -- "
            "so x0 would be silently dropped rather than used. Pass one or "
            "the other."
        )
    if initial_sp_start and (x0 is not None or multistart):
        raise HgamValidationError(
            "fit_engine_gam: initial_sp_start=True is mutually exclusive with x0 and "
            "multistart=True (it IS the single start)."
        )
    if outer not in ("lbfgsb", "newton"):
        raise HgamValidationError(f"fit_engine_gam: outer must be 'lbfgsb' or 'newton', got {outer!r}.")
    if outer == "newton" and (
        x0 is not None or multistart or analytic_gradient or max_gtol_restarts or initial_sp_start
    ):
        raise HgamValidationError(
            "fit_engine_gam: outer='newton' is mutually exclusive with x0, multistart, "
            "analytic_gradient, max_gtol_restarts and initial_sp_start -- it always uses the "
            "analytic gradient and its one start is mgcv's initial.spg."
        )
    if outer != "newton" and newton_iteration is not None:
        raise HgamValidationError(
            f"fit_engine_gam: newton_iteration={newton_iteration!r} selects the Newton search's "
            f"iteration; outer={outer!r} does not use it."
        )
    if outer != "newton" and conv_tol != MGCV_NEWTON_CONV_TOL:
        raise HgamValidationError(
            f"fit_engine_gam: conv_tol={conv_tol!r} is the Newton search's tolerance; outer={outer!r} "
            "does not use it."
        )
    if not (np.isfinite(conv_tol) and conv_tol > 0.0):
        raise HgamValidationError(f"fit_engine_gam: conv_tol must be finite and positive, got {conv_tol!r}.")
    default_bounds = bounds is None
    if bounds is None:
        if outer == "newton":
            bounds = NEWTON_LOG10_BOUNDS
        else:
            bounds = (
                TP_LOG10_BOUNDS
                if any(term.basis == "tp" for term in model.terms)
                else PRODUCTION_LOG10_BOUNDS
            )
    full_design, deleted = gam_side(model, assemble_model_design(model, data))
    design = pivot_design(full_design)
    _warn_if_rank_deficient(full_design, design, stacklevel=warn_stacklevel + 1)
    family = resolve_family(model.family, model.link)
    weights = (
        None if model.weights_column is None else np.asarray(data[model.weights_column], dtype=np.float64)
    )
    offset = None if model.offset_column is None else np.asarray(data[model.offset_column], dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if family.name == "Gamma" and bool(np.any(y <= 0.0)):
        # stats::Gamma()$initialize: stop("non-positive values not allowed for the 'Gamma' family")
        raise HgamValidationError(
            f"fit_engine_gam: non-positive values not allowed for the 'Gamma' family "
            f"({int(np.sum(y <= 0.0))} response value(s) <= 0)."
        )

    def initial_start() -> np.ndarray:
        # estimate.gam (mgcv.r) calls initial.spg on the whole of G$X; gdi1 (gdi.c) drops a redundant
        # coefficient later, inside each fit. initial.sp scales every start by 10 until a mean over the
        # coefficients passes a threshold, so a start from the pivoted design can be a decade away in every
        # coordinate (make_fixtures.R section 77a). What gam.side deleted is in neither design (77c).
        start = initial_log10_lambda(
            y, full_design["x"], family, full_design["penalty_blocks"], weights=weights
        )
        return np.clip(start, bounds[0], bounds[1])

    if initial_sp_start:
        x0 = initial_start()

    n_function_evals: int
    selection: ContinuousLambdaSelection | NewtonLambdaSelection
    if outer == "newton":
        search = partial(
            newton_select_lambdas,
            y,
            design["x"],
            family,
            design["penalty_blocks"],
            x0=initial_start(),
            offset=offset,
            weights=weights,
            gamma=gamma,
            maxiter=maxiter,
            conv_tol=conv_tol,
            step_halving=step_halving,
            iteration="mgcv" if newton_iteration is None else newton_iteration,
        )
        selection = search(bounds=bounds, warn=False)
        if default_bounds:
            selection = _second_search(selection, search)
        if selection.message == "step failed":  # of the search whose result is used
            warnings.warn(STEP_FAILURE_WARNING, UserWarning, stacklevel=1)
        n_function_evals = selection.n_function_evals
    elif multistart:
        multi = select_lambdas_continuous_multistart(
            y,
            design["x"],
            family,
            design["penalty_blocks"],
            offset=offset,
            weights=weights,
            gamma=gamma,
            bounds=bounds,
            gtol=gtol,
            maxiter=maxiter,
            n_starts=n_starts,
            analytic_gradient=analytic_gradient,
            max_gtol_restarts=max_gtol_restarts,
            step_halving=step_halving,
        )
        selection = multi.best
        n_function_evals = multi.total_function_evals
    else:
        selection = select_lambdas_continuous(
            y,
            design["x"],
            family,
            design["penalty_blocks"],
            offset=offset,
            weights=weights,
            gamma=gamma,
            x0=x0,
            bounds=bounds,
            gtol=gtol,
            maxiter=maxiter,
            analytic_gradient=analytic_gradient,
            max_gtol_restarts=max_gtol_restarts,
            step_halving=step_halving,
        )
        n_function_evals = selection.n_function_evals
    if selection.at_bound:
        # One log_lambda entry per penalty BLOCK; a term with more than one
        # penalty (ti carries two, ADR-205) owns a run of consecutive entries.
        block_labels = [tb["label"] for tb in design["term_blocks"] for _ in range(tb["n_penalties"])]
        lo, hi = bounds
        lower_bound_blocks = [
            (label, float(log_lam))
            for label, log_lam in zip(block_labels, selection.log_lambda, strict=True)
            if np.isclose(log_lam, lo)
        ]
        upper_bound_blocks = [
            (label, float(log_lam))
            for label, log_lam in zip(block_labels, selection.log_lambda, strict=True)
            if np.isclose(log_lam, hi) and not np.isclose(log_lam, lo)
        ]
        if lower_bound_blocks:
            raise HgamComputationError(
                f"fit_engine_gam: the smoothing-parameter search selected log10(lambda) "
                f"at a bound (the LOWER bound) of {bounds} for {lower_bound_blocks} "
                "-- this is the search domain's edge, not the REML criterion's minimum: the "
                "data ask for almost no penalty there, as where a smooth can pass through every "
                "value. Use a smaller k for that term, or a simpler one."
            )
        if upper_bound_blocks and strict:
            raise HgamComputationError(
                f"fit_engine_gam: the smoothing-parameter search selected log10(lambda) "
                f"at a bound (the UPPER bound) of {bounds} for {upper_bound_blocks} with "
                "strict=True -- pass strict=False (the default) to accept a term smoothed "
                "to its null space, which mgcv's own select=TRUE routinely selects for a "
                "term with no signal, or widen `bounds` if this is not expected for this "
                "model."
            )
    else:
        upper_bound_blocks = []

    eta = (np.zeros_like(y) if offset is None else offset) + design["x"] @ selection.coef
    mu = family.link.linkinv(eta)
    penalty = np.zeros_like(design["penalty_blocks"][0])
    for log_lam, block in zip(selection.log_lambda, design["penalty_blocks"], strict=True):
        penalty = penalty + (10.0**log_lam) * block
    edf_per_term = _per_term_edf(design, family, eta, mu, penalty, weights)

    return EngineGAMFit(
        model=model,
        design=design,
        coef=selection.coef,
        eta=eta,
        log_lambda=selection.log_lambda,
        lambda_=selection.lambda_,
        edf_total=selection.edf_total,
        edf_per_term=edf_per_term,
        reml_score=selection.reml_score,
        converged=selection.converged,
        n_function_evals=n_function_evals,
        n_rejected=selection.n_rejected,
        at_bound=bool(upper_bound_blocks),
        at_bound_blocks=tuple(label for label, _ in upper_bound_blocks),
        dispersion=_dispersion_or_nan(y, mu, family, selection.edf_total, weights),
        term_states=tuple(
            replace(fit_term_state(term, data), deleted=cut)
            for term, cut in zip(model.terms, deleted, strict=True)
        ),
        y=owned(y),
        prior_weights=owned(weights),
        offset=owned(offset),
        n_iterations=selection.n_iterations if isinstance(selection, NewtonLambdaSelection) else None,
        max_abs_projected_gradient=(
            selection.max_abs_projected_gradient if isinstance(selection, NewtonLambdaSelection) else None
        ),
        gradient_tolerance=(
            selection.gradient_tolerance if isinstance(selection, NewtonLambdaSelection) else None
        ),
        conv_tol=conv_tol if isinstance(selection, NewtonLambdaSelection) else None,
    )
