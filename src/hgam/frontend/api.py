"""``gam()`` — the formula front end to the moved GAM engine (from polaris-re's ``gam/api.py``).

A thin typed facade: parse a formula **string** from the verified subset
(:mod:`hgam.frontend.formula`), encode a mapping of columns the way R does, build the
:class:`~hgam.engine.gam_term_spec.ModelSpec` the verified engine takes, and
call :func:`~hgam.engine.gam_model.fit_engine_gam` with **no solver
options** (its default is the deterministic Newton search, ADR-248). Nothing here is a
new numeric formula.

**Refusal is part of the contract.** Every construct outside the verified subset
raises :class:`~hgam.errors.HgamValidationError` naming the
construct and the ``MGCV_FEATURE_COVERAGE.md`` row that says why. Two refusals are
not about syntax:

* ``select=True`` is refused only when a bare smooth of a covariate sits beside a
  factor-``by`` smooth of the same covariate (the free-``sp`` search stops at a point
  ``mgcv`` scores lower on that shape, ADR-258); ``cr``, numeric-``by``, factor-``by``
  (``f + s(x, by=f)`` and ``s(x, by=f)``), ``ti``, ``re`` and the parametric block are
  accepted (ADR-217/218, ADR-252, ADR-258);
* a design whose **unpenalised null space is not identified by the data** (the
  structural condition behind ``rank(X) < p``, ADR-250) — most commonly
  ``s(x) + s(x, by=f)`` on one covariate — is **accepted** since parity-engine
  Slice 9: the unidentified coefficient is pivoted out of the fit as ``mgcv`` does
  (:mod:`~hgam.engine.gam_rank_pivot`; :attr:`GamFit.pivoted_columns`).
  A rank loss that depends on the weights is not structural and is not handled.

**Factor coding reproduces R's** (``factor()``, ``contr.treatment``): levels sorted
as R sorts them, the first level the reference. R sorts strings by the session's
``LC_COLLATE``; :data:`ORACLE_COLLATION` pins the rule for the oracle image and
``scripts/gam_formula_probe.R`` reports the image's own ordering so a mismatch is a
measured result. A :class:`Factor` column keeps its declared order (``factor(x,
levels=...)``). Only string arrays and :class:`Factor` columns are factors; a numeric
column used as a factor is refused rather than guessed at.

**Data.** ``data`` is a mapping from column name to a one-dimensional array (a ``dict`` of
NumPy arrays, or anything with ``name in data`` and ``data[name]``). polars was the data
frame in polaris-re; it is not a core dependency here (core stays at NumPy and SciPy).
"""

import contextlib
import os
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, overload

import numpy as np

from hgam.engine.gam_basis_cr import CS_SHRINK
from hgam.engine.gam_basis_tp import TS_SHRINK
from hgam.engine.gam_model import EngineGAMFit, fit_engine_gam, resolve_family
from hgam.engine.gam_rank_pivot import unidentified_directions
from hgam.engine.gam_reml_newton import MGCV_NEWTON_CONV_TOL
from hgam.engine.gam_term_spec import ModelSpec, TermSpec, factor_by_terms
from hgam.engine.gam_vcov import variance_se
from hgam.errors import HgamInterpolationWarning, HgamNotImplementedError, HgamValidationError
from hgam.frontend.bam_fit import fit_engine_bam
from hgam.frontend.discrete import discretise_frame
from hgam.frontend.discrete_design import predict_compact_design, predict_compact_ported
from hgam.frontend.formula import (
    FsCall,
    ParametricCall,
    ParsedFormula,
    SzCall,
    TensorCall,
    parse_formula,
)
from hgam.frontend.gam_check import GamCheckReport, KCheckRow, gam_check, k_check
from hgam.frontend.summary import GamSummary, build_summary
from hgam.frontend.threads import fit_threads, resolve_nthreads

__all__ = [
    "ORACLE_COLLATION",
    "Factor",
    "GamFit",
    "gam",
    "parametric_coefficient_names",
    "r_factor_levels",
    "structural_rank_deficiency",
]

ORACLE_COLLATION: Literal["C", "en_US"] = "en_US"
"""``LC_COLLATE`` rule used to sort string levels. Pinned to what the oracle image
reports (``scripts/gam_formula_probe.R`` -> ``collate``); see ADR-251."""

_COVERAGE = "docs/MGCV_FEATURE_COVERAGE.md"

_DEFAULT_LINK = {
    "gaussian": "identity",
    "poisson": "log",
    "quasipoisson": "log",
    "quasibinomial": "logit",
    "binomial": "logit",
    "Gamma": "inverse",  # R's default; "inverse", "log" and "identity" resolve (all three of R's Gamma links)
}


MIN_RESIDUAL_DF = 1.25
"""Residual degrees of freedom (rows with weight, less the effective degrees of freedom) below which
a fit that estimates its scale gives :class:`~hgam.errors.HgamInterpolationWarning`. hgam's own, measured on
made-up grids whose true curve is known (``docs/findings/0007-very-small-grids.md``)."""

_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _warn_if_interpolating(fit: EngineGAMFit) -> None:
    """Warn when the scale is estimated and under :data:`MIN_RESIDUAL_DF` is left to estimate it from.

    hgam's own; no mgcv counterpart. A known scale (Poisson, binomial, or ``scale=``) gives no warning: the
    standard errors do not go to zero there. Rows of prior weight 0 do not inform the fit, so they are left
    out here, though the scale estimate counts them, as mgcv's does."""
    rows = fit.y.size if fit.prior_weights is None else int(np.count_nonzero(fit.prior_weights))
    if not fit.scale_estimated or rows - fit.edf_total >= MIN_RESIDUAL_DF:
        return
    warnings.warn(
        f"The fit passes through almost every value: it uses {fit.edf_total:.1f} effective degrees of "
        f"freedom on {rows} rows, which leaves almost nothing to estimate the scale from. Its standard "
        "errors, intervals and p-values can be far too small, so do not rely on them. Use a smaller k, fewer "
        "terms or more rows.",
        HgamInterpolationWarning,
        skip_file_prefixes=(_PACKAGE_DIR,),
    )


def _collation_key(value: str, collation: str) -> tuple[object, ...]:
    if collation == "C":
        return (value,)
    if collation == "en_US":
        if not all(ch.isascii() and (ch.isalnum() or ch == "_") for ch in value):
            raise HgamNotImplementedError(
                f"gam(): level {value!r} has characters outside [A-Za-z0-9_]; its sort "
                "position under en_US collation is not reproduced here. Use a Factor "
                "column to state the level order explicitly."
            )

        # Measured on the oracle image (ADR-251, tier 3): '_' < digits < letters;
        # letters compare case-insensitively, lowercase before uppercase on a tie.
        def weight(ch: str) -> tuple[int, str]:
            if ch == "_":
                return (0, ch)
            return (1, ch) if ch.isdigit() else (2, ch.lower())

        return (
            tuple(weight(ch) for ch in value),
            tuple(ch.isupper() for ch in value),
        )
    raise HgamValidationError(f"gam(): unknown collation {collation!r}.")


def r_factor_levels(values: Sequence[str], collation: Literal["C", "en_US"] | None = None) -> tuple[str, ...]:
    """The level order R's ``factor(values)`` gives: ``sort(unique(values))`` under
    ``collation`` (default :data:`ORACLE_COLLATION`)."""
    rule = ORACLE_COLLATION if collation is None else collation
    unique = sorted(set(values), key=lambda v: _collation_key(v, rule))
    return tuple(unique)


@dataclass(frozen=True)
class Factor:
    """A factor column with a stated level order: R's ``factor(values, levels=levels)``, or with
    ``ordered=True`` R's ``factor(values, levels=levels, ordered=TRUE)``.

    A plain string array is also a factor, with levels sorted as R sorts them
    (:func:`r_factor_levels`); use this type only to fix the order yourself, or to mark a factor
    ordered. An ordered factor is ported only as a smooth's ``by`` (ADR 0004): ``smoothCon``'s
    factor-``by`` branch (smooth.r, mgcv 1.9-4) makes no smooth for its first level. Anywhere else
    (a parametric term, a ``re``, ``fs`` or ``sz`` factor) R codes it with ``contr.poly``, which is not
    ported, so it is refused by name."""

    values: Sequence[str] | np.ndarray
    levels: Sequence[str]
    ordered: bool = False


Column = np.ndarray | Factor
"""One column as :func:`_column` returns it: a 1-D array, or a :class:`Factor`."""


def _strings(col: Column, name: str) -> list[str]:
    values = col.values if isinstance(col, Factor) else col
    out = list(np.asarray(values, dtype=object).ravel())
    if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in out):
        raise HgamValidationError(f"gam(): column {name!r} contains nulls.")
    return [str(v) for v in out]


@dataclass(frozen=True)
class _FactorCoding:
    levels: tuple[str, ...]

    def encode(self, column: Column, name: str, *, at_predict: bool = False) -> np.ndarray:
        """Integer codes of ``column`` under the fitted levels.

        At fit time a value outside a :class:`Factor`'s stated levels is a data error (R's
        ``factor(values, levels=)`` would make it ``NA``, and missing values are refused).
        At predict time (``at_predict=True``) a level the fit did not see is refused as not ported:
        ``predict.gam`` (mgcv.r, mgcv 1.9-4) warns "factor levels ... not in original fit" and
        recodes the value to ``NA``, and ``predict.bamd`` (bam.r) then sets that factor's dummies
        to zero. Neither is followed here."""
        text = _strings(column, name)
        unseen = sorted(set(text) - set(self.levels))
        if unseen and at_predict:
            raise HgamNotImplementedError(
                f"predict: column {name!r} has level {unseen[0]!r}, not seen when the model was "
                f"fitted ({list(self.levels)}). mgcv does not refuse it: predict.gam warns "
                '"factor levels ... not in original fit" and recodes it to NA, and predict.bamd '
                "sets that factor's dummies to zero. That handling is not ported."
            )
        if unseen:
            raise HgamValidationError(
                f"gam(): column {name!r} has value {unseen[0]!r}, which is not one of its stated "
                f"levels ({list(self.levels)}); R's factor() would make it NA, and missing values "
                "are refused."
            )
        index = {lv: i for i, lv in enumerate(self.levels)}
        return np.array([index[v] for v in text], dtype=np.int32)  # as R's factor codes


@dataclass(frozen=True)
class GamFit(EngineGAMFit):
    """A :class:`~hgam.engine.gam_model.EngineGAMFit` that also remembers
    the formula and the factor coding, so :meth:`predict` takes the same kind of data as :func:`gam`."""

    formula: str = ""
    response: str = ""
    factor_levels: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    numeric_columns: tuple[str, ...] = ()
    smooth_labels: tuple[str, ...] = ()
    """``mgcv``-style labels of the smooth terms (``s(x)``, ``s(x):w``, ``s(x):fa``,
    ``ti(x,z)``, ``s(f)``), in coefficient order after the parametric block."""
    smooth_bs_dim: tuple[int, ...] = ()
    """``mgcv``'s ``smooth$bs.dim`` per smooth: ``k`` for ``cr``, ``prod(k)`` for
    ``ti``, the level count for ``re``."""
    n_parametric: int = 0
    """``mgcv``'s ``m$nsdf``: the intercept plus the parametric block's columns."""
    parametric_names: tuple[str, ...] = ()
    """``mgcv``'s ``names(coef(m))[1:nsdf]``: ``(Intercept)``, then each parametric term's
    ``model.matrix`` column names (:func:`parametric_coefficient_names`)."""

    def summary(self) -> GamSummary:
        """mgcv counterpart: ``summary.gam`` (mgcv.r; ``bam`` fits use it too), mgcv 1.9-4, in part.

        The parametric table (``p.table``), per-smooth edf and ``log10(sp)``, scale, REML score
        (not for a ``discrete=True`` fit: bam's fREML score is not ported), deviance explained,
        ``n`` and the outer search's convergence report. For a ``discrete=True`` fit, fully penalised
        smooths carry ``reTest``'s ``Ref.df``, ``Chi.sq`` and p-value (``psum.chisq``), other ``re``
        terms treated as random (``recov``); ``testStat`` is not ported. ``print(fit.summary())``
        renders it."""
        self._refuse_t2_coefficients("summary()")
        return build_summary(self, self.formula, self.smooth_labels, self.n_parametric, self.parametric_names)

    @property
    def coefficient_names(self) -> tuple[str, ...]:
        """``names(coef(m))``, which ``vcov.gam`` takes as dimnames (``names(object$edf)``): the
        parametric names, then each smooth's label with ``.1``, ``.2``, ... over its coefficients,
        as ``gam.setup`` names them (``paste(label, 1:ncol(X), sep = ".")``)."""
        names = list(self.parametric_names)
        if len(names) != self.n_parametric:
            raise HgamValidationError(
                f"coefficient_names: {len(names)} parametric name(s) for {self.n_parametric} parametric "
                "coefficients (this fit was not built by gam())."
            )
        blocks = {b["label"]: b for b in self.design["term_blocks"]}
        for label in sorted(self.smooth_labels, key=lambda lab: int(blocks[lab]["start"])):
            block = blocks[label]
            if int(block["start"]) != len(names):
                raise HgamValidationError(
                    f"coefficient_names: smooth {label!r} starts at column {block['start']}, "
                    f"not {len(names)}; the smooth blocks do not follow the parametric block in order."
                )
            names.extend(f"{label}.{i}" for i in range(1, int(block["end"]) - int(block["start"]) + 1))
        if len(names) != self.coef_full.size:
            raise HgamValidationError(
                f"coefficient_names: {len(names)} names for {self.coef_full.size} coefficients."
            )
        return tuple(names)

    def vcov(
        self,
        unconditional: bool = False,
        *,
        freq: bool = False,
        dispersion: float | None = None,
        sandwich: bool = False,
    ) -> np.ndarray:
        """mgcv counterpart: ``vcov.gam`` (mgcv.r), mgcv 1.9-4.

        ``Vp`` (the Bayesian posterior covariance) by default; ``freq=True`` gives ``Ve``, the
        frequentist covariance, which for a ``discrete=True`` fit is ``Sl.postproc``'s (bam.r)
        ``F %*% Vp`` with ``F = PP %*% X'WX``, i.e. ``Vp X'WX Vp / sig2``; ``unconditional=True``
        gives ``Vc``, which adds the uncertainty of the smoothing parameters: ``gam.fit3.post.proc``'s
        for a REML fit (refused with an ``fs`` term or a rank-deficient design, where it is not
        identified), ``bgam.fitd``'s for a ``discrete=True`` fit. ``dispersion`` rescales as ``dispersion * vc
        / sig2``. Rows and columns follow :attr:`coefficient_names` (``vcov.gam``'s dimnames). ``Ve`` is only
        ported for a ``discrete=True`` fit, which carries ``X'WX``; ``sandwich=True`` (``gam.sandwich``)
        is refused.

        Raises:
            HgamNotImplementedError: ``sandwich=True``; ``freq=True`` on a fit without ``X'WX``;
                a fit with a ``t2`` term; both ``freq`` and ``unconditional``.
            HgamComputationError: ``unconditional=True`` on a REML fit with an ``fs`` term or
                pivoted-out coefficients.
            HgamValidationError: ``dispersion`` not a positive finite number.
        """
        if sandwich:
            raise HgamNotImplementedError("vcov(): sandwich=True (gam.sandwich, mgcv.r) is not ported.")
        self._refuse_t2_coefficients("vcov()")
        if freq and unconditional:
            raise HgamNotImplementedError(
                "vcov(): freq=True with unconditional=True is not ported as a combination "
                "(vcov.gam ignores unconditional when freq=True); pass one of them."
            )
        sig2 = self.estimated_scale()
        if freq:
            if self.xwx is None or self.vp_override is None:
                raise HgamNotImplementedError(
                    "vcov(): freq=True (Ve) is ported only for a discrete=True fit, which carries X'WX "
                    "(bgam.fitd's Sl.postproc); the REML gam path's Ve (gam.fit3.post.proc) is not ported."
                )
            vp = self.vp_override
            vc = vp @ self.xwx @ vp / sig2
            vc = self._expand((vc + vc.T) / 2.0)
        else:
            vc = super().vcov(unconditional)
        if dispersion is not None:
            d = float(dispersion)
            if not np.isfinite(d) or d <= 0.0:
                raise HgamValidationError(
                    f"vcov(): dispersion must be a positive finite number, got {dispersion!r}."
                )
            vc = d * vc / sig2
        return vc

    def _refuse_t2_coefficients(self, what: str) -> None:
        """mgcv reports a fit with a t2 term in ``gam.setup``'s prediction parameterisation (``G$P``, applied
        to coefficients, ``Vp`` and ``Ve`` by ``estimate.gam``, mgcv.r); hgam keeps the fit one
        (``build_python_t2_term``), so a quantity read off the coefficients would not be mgcv's. In a
        ``discrete=True`` fit the two parameterisations are one (``modCon = 2``), but coefficient-level
        output for a t2 term is not measured there, so it is refused too."""
        t2 = [t.label for t in self.model.terms if t.basis == "t2"]
        if t2 and self.fit_method == "fREML-discrete":
            raise HgamNotImplementedError(
                f"{what}: the fit has {', '.join(t2)}; coefficient-level output for a t2 term in "
                "bam(discrete=True) is not measured against mgcv yet, so it is refused."
            )
        if t2:
            raise HgamNotImplementedError(
                f"{what}: the fit has {', '.join(t2)}; mgcv reports it in the prediction parameterisation "
                "(gam.setup's G$P), which is not ported, so coefficient-level output is refused."
            )

    def _expand(self, v: np.ndarray) -> np.ndarray:
        """``v`` from the fit's (pivoted) column layout to the full one, zero at pivoted-out columns."""
        kept = self.design.get("kept_columns")
        if kept is None:
            return v
        idx = np.asarray(kept, dtype=np.intp)
        full = np.zeros((self.design["full_width"],) * 2, dtype=np.float64)
        full[np.ix_(idx, idx)] = v
        return full

    def k_check(
        self, data: Mapping[str, object], *, seed: int, subsample: int = 5000, n_rep: int = 400
    ) -> tuple[KCheckRow, ...]:
        """mgcv counterpart: ``k.check`` (plots.r), mgcv 1.9-4, after ``set.seed(seed)``; see
        :func:`hgam.frontend.gam_check.k_check`. ``data`` is the training frame."""
        return k_check(self, data, seed=seed, subsample=subsample, n_rep=n_rep)

    def gam_check(
        self,
        data: Mapping[str, object],
        *,
        seed: int,
        type: str = "deviance",
        k_sample: int = 5000,
        k_rep: int = 200,
    ) -> GamCheckReport:
        """mgcv counterpart: ``gam.check`` (plots.r), mgcv 1.9-4, without the plots, after
        ``set.seed(seed)``; see :func:`hgam.frontend.gam_check.gam_check`. ``print()`` the result for
        the text report."""
        return gam_check(self, data, seed=seed, type=type, k_sample=k_sample, k_rep=k_rep)

    def encode(self, newdata: Mapping[str, object]) -> dict[str, np.ndarray]:
        """``newdata`` as the arrays :meth:`EngineGAMFit.predict` reads."""
        out: dict[str, np.ndarray] = {}
        for name in self.numeric_columns:
            out[name] = _numeric(newdata, name)
        for name, levels in self.factor_levels.items():
            out[name] = _FactorCoding(levels).encode(_column(newdata, name), name, at_predict=True)
        return out

    @overload
    def predict(
        self,
        newdata: Mapping[str, np.ndarray],
        type: Literal["link", "response"] = "link",
        *,
        se_fit: Literal[False] = False,
        unconditional: bool = False,
        encoded: bool = False,
        discrete: bool = True,
        n_threads: int | None = None,
    ) -> np.ndarray: ...

    @overload
    def predict(
        self,
        newdata: Mapping[str, np.ndarray],
        type: Literal["link", "response"] = "link",
        *,
        se_fit: Literal[True],
        unconditional: bool = False,
        encoded: bool = False,
        discrete: bool = True,
        n_threads: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def predict(
        self,
        newdata: Mapping[str, object],
        type: Literal["link", "response"] = "link",
        *,
        se_fit: bool = False,
        unconditional: bool = False,
        encoded: bool = False,
        discrete: bool = True,
        n_threads: int | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """mgcv counterpart: ``predict.gam`` (mgcv.r); for a ``discrete=True`` fit, ``predict.bam`` and
        ``predict.bamd`` (bam.r), mgcv 1.9-4.

        ``newdata`` is encoded with the fitted factor coding (string levels in, offset column
        included when the offset was written in the formula; an ``offset=`` argument is ignored, as
        ``predict.gam`` ignores it), unless ``encoded=True`` says it already holds the integer codes
        and floats :meth:`EngineGAMFit.predict` takes.

        For a fit made with ``discrete=True`` and ``discrete=True`` here (``predict.bam``'s default),
        ``predict.bamd`` runs ``discrete.mf`` on ``newdata`` itself: each smooth covariate (and numeric
        ``by``) of ``newdata`` is compressed on its own by ``compress.df`` at ``m = NULL``, so above 1000
        unique values it is snapped to 1000 points over ``newdata``'s own range, and the prediction is
        made at those values. Where every term is one :func:`~hgam.frontend.discrete_design.compact_design`
        ports (:func:`~hgam.frontend.discrete_design.predict_compact_ported`), eta and se come as in
        ``predict.bamd``: ``Xbd`` and ``diagXVXd(Vp)^0.5`` over the marginal matrices of ``newdata``'s
        compact design (:func:`~hgam.frontend.discrete_design.predict_compact_design`), with the fit's
        dropped columns as ``drop``, so no ``n x p`` matrix is formed. Other models keep the model matrix
        at the discretised rows (:func:`~hgam.frontend.discrete.discretise_frame`), which gives the same eta
        and se up to rounding. ``discrete=False`` predicts at the
        covariates as given (``predict.bam`` falling through to ``predict.gam``). Parametric covariates
        need no binning: only factors are accepted there. A factor level the fit did not see is refused
        as not ported (``predict.gam`` warns and recodes it to ``NA``; ``predict.bamd`` sets its
        dummies to zero). ``se_fit=True`` with ``unconditional=True`` on a REML fit with a ``t2`` term is
        refused: mgcv's ``estimate.gam`` maps ``Vp`` and ``Ve`` through ``G$P`` but not ``Vc``, so
        ``predict.gam`` forms ``Xp Vc Xp'`` with ``Vc`` still in the fit parameterisation; ``G$P`` is not
        ported.

        On a ``discrete=True`` fit ``unconditional=True`` gives the standard errors from ``Vc``, as calling
        mgcv's ``predict.gam`` on the ``bam`` object does. mgcv's own ``predict`` there ignores the argument:
        ``predict.bam`` and ``predict.bamd`` drop the object's ``Vc`` first and return the ``Vp`` ones.

        ``n_threads`` is ``predict.bam``'s ``n.threads``, for the standard errors of a ``discrete=True`` fit:
        blocks of rows on that many threads, with BLAS on one, as ``hgam.bam``'s ``nthreads``. The result is
        the same bit for bit whatever the number. ``None`` (the default) runs in this thread and leaves BLAS
        as it is. More than one needs ``hgam[threads]``, and is refused on a prediction it would not speed
        up, one without ``se_fit=True`` included (``predict.bam`` takes ``n.threads`` there and ignores
        it)."""
        if se_fit and unconditional and self.fit_method != "fREML-discrete":
            self._refuse_t2_coefficients("predict(se_fit=True, unconditional=True)")
        threads = None if n_threads is None else resolve_nthreads(n_threads, "predict(): n_threads")
        data = newdata if encoded else self.encode(newdata)
        bamd = discrete and self.fit_method == "fREML-discrete"
        if threads is not None and threads > 1:
            if not se_fit:
                raise HgamNotImplementedError(
                    f"predict(): n_threads={threads} speeds up the standard errors only, so it needs "
                    "se_fit=True."
                )
            if not (bamd and predict_compact_ported(self.model)):
                raise HgamNotImplementedError(
                    f"predict(): n_threads={threads} is ported only for a discrete=True bam fit whose terms "
                    "the compact design ports (predict.bamd), predicted with discrete=True."
                )
        if bamd:
            if predict_compact_ported(self.model):
                with contextlib.nullcontext() if threads is None else fit_threads(threads):
                    return self._predict_bamd(data, type, se_fit=se_fit, unconditional=unconditional)
            data = discretise_frame(self.model, data)
        if se_fit:
            return super().predict(data, type, se_fit=True, unconditional=unconditional)
        return super().predict(data, type, se_fit=False, unconditional=unconditional)

    def _predict_bamd(
        self,
        data: Mapping[str, np.ndarray],
        type: Literal["link", "response"],
        *,
        se_fit: bool,
        unconditional: bool,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """mgcv counterpart: ``predict.bamd`` (bam.r), mgcv 1.9-4, ``type = "link"`` or ``"response"``, one
        linear predictor, no ``terms`` / ``exclude``. Every row at once, as ``predict.bamd`` (its
        ``block.size`` reaches only ``predict.gam(type = "newdata")``).

        ``fit <- Xbd(Xd, coefficients, kd, ...) + offset``; ``se.fit <- diagXVXd(Xd, Vp, kd, ...)^.5``
        (``Vc`` for ``unconditional=True``, which ``predict.bamd`` ignores: :meth:`predict`);
        on ``type = "response"``, ``se.fit * abs(mu.eta(fit))`` and ``linkinv(fit)``. ``data`` is encoded and
        not yet binned (:func:`~hgam.frontend.discrete_design.predict_index` bins it). The coefficients and
        ``Vp`` are the fit's kept ones, and ``drop`` is every other column, as ``dinfo$drop``."""
        if type not in ("link", "response"):
            raise HgamValidationError(f"predict: type must be 'link' or 'response', got {type!r}.")
        kept = self.design.get("kept_columns")
        drop = None
        if kept is not None:
            drop = np.setdiff1d(np.arange(self.design["full_width"]), np.asarray(kept, dtype=np.intp))
        design = predict_compact_design(self.model, self.term_states, data, drop=drop)
        eta = design.xb(self.coef)
        if self.model.offset_column is not None and self.model.offset_in_formula:
            if self.model.offset_column not in data:
                raise HgamValidationError(
                    f"predict: the model has offset column {self.model.offset_column!r}; newdata must "
                    "carry it."
                )
            eta = eta + np.asarray(data[self.model.offset_column], dtype=np.float64)
        family = resolve_family(self.model.family, self.model.link)
        fit = eta if type == "link" else np.asarray(family.link.linkinv(eta), dtype=np.float64)
        if not se_fit:
            return fit
        cov = self._covariance(unconditional)
        se = variance_se(design.diag_xvx(cov.vc if unconditional else cov.vp))
        if type == "response":
            se = se * np.abs(np.asarray(family.link.mu_eta(eta), dtype=np.float64))
        return fit, se


def parametric_coefficient_names(
    terms: Sequence[TermSpec], factor_levels: Mapping[str, tuple[str, ...]]
) -> tuple[str, ...]:
    """The names R's ``model.matrix`` gives the parametric block under ``contr.treatment``:
    ``(Intercept)``, then per factor term its non-reference levels pasted to the variable name
    (``FaceSizeHigh``), per numeric term the column's name (``Pfd_NTelite_Eff``), and per interaction
    ``a:b`` the products, first-named variable fastest
    (``FaceSizeHigh:SmokeS``), as :func:`~hgam.engine.gam_basis_parametric.parametric_design`
    orders the columns."""
    names = ["(Intercept)"]
    for term in terms:
        if term.basis == "numeric":
            names.append(term.variables[0])  # model.matrix names a numeric column by the column
            continue
        if term.basis != "parametric":
            continue
        combos: list[list[str]] = [[]]
        for v in term.variables:
            combos = [[*c, f"{v}{lv}"] for lv in factor_levels[v][1:] for c in combos]
        names.extend(":".join(c) for c in combos)
    return tuple(names)


def _column(df: Mapping[str, object], name: str) -> Column:
    if name not in df:
        raise HgamValidationError(f"gam(): the data has no column {name!r} (columns: {list(df)}).")
    col = df[name]
    if isinstance(col, Factor):
        return col
    if (
        getattr(col, "ordered", False) is True
        or getattr(getattr(col, "dtype", None), "ordered", False) is True
    ):
        # An ordered categorical (pandas' Categorical(ordered=True)) is R's ordered factor; np.asarray would
        # silently make it an unordered factor. Only hgam's own Factor(..., ordered=True) is read as one.
        raise HgamNotImplementedError(
            f"gam(): column {name!r} is an ordered categorical of another library; pass it as "
            "hgam.frontend.api.Factor(values, levels, ordered=True) (an ordered factor is ported as a "
            "smooth's by= only)."
        )
    arr = np.asarray(col)
    if arr.ndim != 1:
        raise HgamValidationError(f"gam(): column {name!r} must be one-dimensional, got shape {arr.shape}.")
    return arr


def _dtype_name(col: Column) -> str:
    return "Factor" if isinstance(col, Factor) else str(col.dtype)


def _is_factor(col: Column) -> bool:
    return isinstance(col, Factor) or col.dtype.kind in "USO"


def _numeric(df: Mapping[str, object], name: str) -> np.ndarray:
    col = _column(df, name)
    if isinstance(col, Factor) or col.dtype.kind not in "iuf":
        raise HgamValidationError(
            f"gam(): column {name!r} has dtype {_dtype_name(col)}, but the formula uses it as a number."
        )
    if col.dtype == np.float64:
        # Borrowed, not copied: a float64 column is read through a read-only view, so the fit holds no
        # second copy of it (8 bytes a row per column; the fit's memory at 3 x 10^7, finding 0003) and
        # nothing in hgam can write into the caller's array. The fit keeps its own copy of what it stores
        # (GamFit.y, prior_weights, offset: hgam.engine.gam_model.owned).
        values = col.view()
        values.flags.writeable = False
    else:
        values = col.astype(np.float64)
    if not np.all(np.isfinite(values)):
        raise HgamValidationError(f"gam(): column {name!r} contains nulls or non-finite values.")
    return values


def _factor_coding(df: Mapping[str, object], name: str) -> _FactorCoding:
    """The fitted coding of factor column ``name``.

    mgcv counterpart: ``model.frame(..., drop.unused.levels = TRUE)`` as ``gam`` (mgcv.r) and ``bam``
    (bam.r) call it, mgcv 1.9-4 (``drop.unused.levels`` defaults to ``TRUE`` in both). A
    :class:`Factor`'s stated level with no rows is dropped, keeping the stated order of the rest, so the
    reference level is the first stated level that has data and a factor-``by`` smooth has no copy for
    an empty level. A string column's levels are its values, so it has none to drop. A value outside
    the stated levels stays a data error (R's ``factor(values, levels=)`` makes it ``NA``)."""
    col = _column(df, name)
    if not _is_factor(col):
        raise HgamValidationError(
            f"gam(): column {name!r} has dtype {_dtype_name(col)}; factors must be string "
            "arrays or Factor columns (a numeric or Boolean column is never silently "
            "treated as a factor — convert it to strings, or to a Factor to fix the level order)."
        )
    text = _strings(col, name)
    if isinstance(col, Factor):
        levels = tuple(str(lv) for lv in col.levels)
        if len(set(levels)) != len(levels):
            raise HgamValidationError(f"gam(): Factor {name!r} lists a level twice: {list(levels)}.")
        _FactorCoding(levels).encode(col, name)  # a value outside the stated levels is refused here
        present = set(text)
        levels = tuple(lv for lv in levels if lv in present)
    else:
        levels = r_factor_levels(text)
    if len(levels) < 2:
        raise HgamValidationError(
            f"gam(): factor {name!r} has {len(levels)} level(s); mgcv needs at least 2."
        )
    return _FactorCoding(levels)


def _family(family: str) -> tuple[str, str]:
    text = family.strip()
    link = None
    if "(" in text:
        name, _, rest = text.partition("(")
        inner = rest.rstrip(")").strip()
        text = name.strip()
        if inner:
            key, _, value = inner.partition("=")
            if key.strip() != "link":
                raise HgamNotImplementedError(
                    f"gam(): family argument {inner!r} is not supported; "
                    "only link=... is (e.g. 'binomial(link=\"cloglog\")')."
                )
            link = value.strip().strip("'\"")
    if text not in _DEFAULT_LINK:
        raise HgamNotImplementedError(
            f"gam(): family {text!r} is not supported — verified families are "
            f'{sorted(_DEFAULT_LINK)} ({_COVERAGE} §2.2; Gamma with link="log" only; nb, tw and '
            "the extended families are not verified)."
        )
    return text, link or _DEFAULT_LINK[text]


def structural_rank_deficiency(x: np.ndarray, penalty_blocks: Sequence[np.ndarray]) -> int:
    """Number of unpenalised directions the data do not identify.

    Takes the null space ``N`` of ``S = sum_j S_j`` (the directions no penalty
    touches) and counts the rank deficiency of ``X N``. A coefficient direction in
    that null space that ``X`` cannot see is not estimable at *any* smoothing
    parameter — the structural form of ``rank(X) < p`` (ADR-250). It does not depend
    on ``y`` or on the fitted smoothing parameters.
    """
    return int(unidentified_directions(x, penalty_blocks).shape[1])


_SELECT_FACTOR_BY_K = range(5, 21)
"""The ``k`` the bare and by ``cr`` smooths of one covariate may share in ADR 0005's accepted ``select=True``
setting: ``make_fixtures.R`` section 70c measured 5 to 20 with default knots, for quasipoisson at a fixed
scale and quasibinomial with its scale estimated, and every draw met every gate (PLAN 0.4.0)."""

_SELECT_FACTOR_BY_K_MIXED = frozenset({(9, 11), (11, 9)})
"""``(k of the bare smooth, k of the by smooth)`` pairs at different ``k`` that section 70c measured (default
knots, quasipoisson)."""

_SELECT_FACTOR_BY_FAMILIES = frozenset({("quasipoisson", "log"), ("quasibinomial", "logit")})
"""The family and link section 70c measured."""

_SELECT_FACTOR_BY_SCALES = frozenset({("quasipoisson", True), ("quasibinomial", False)})
"""``(family, fixed scale)`` pairs where every section 70c draw met every gate. Quasipoisson with its scale
estimated missed in one of 640 draws (``k = 12``) and is refused. Supplied knots are refused for both
families: no ``k`` or placement separates the draws that pass from those that miss (quasipoisson at a fixed
scale missed with knots dense at the low end at ``k`` 7 and 12; quasibinomial at ``k`` 8 to 20; PR #134
review)."""


def _refuse_select_with_bare_and_factor_by(
    smooth: Sequence[TermSpec],
    *,
    discrete: bool = False,
    family: str | None = None,
    parametric: Sequence[TermSpec] = (),
    data: Mapping[str, np.ndarray] | None = None,
    link: str | None = None,
    fixed_scale: bool = False,
) -> None:
    """Allow ``select=TRUE`` with a factor-``by`` smooth only when it is the ONLY smooth of its covariate
    (Slice R1, ADR-258, pre-registered handling R1-d; an allowlist, review P1), or, in a discrete ``bam``
    (``discrete=True``), in the setting sections 70 and 70c measured: one bare smooth beside it, both ``cr``
    without shrinkage (``bs="cs"`` is built as ``cr`` with ``shrink`` and stays refused), at one ``k`` from 5
    to 20 (or the measured mixes of 9 and 11), a two-level factor (ordered or not) whose main effect (that
    factor, or a factor with the same codes, as production's ``Smoke`` beside ``by=Smoke_o``) is in the
    formula, mgcv's default knots, and quasipoisson/log at a fixed ``scale`` or quasibinomial/logit (PR #122
    and #134 reviews; PLAN 0.4.0).

    That discrete case (PLAN 0.3 slice 8, gap 5) was re-measured on today's ported search (``bgam.fitd``):
    ``make_fixtures.R`` section 70, 20 draws each with an ordered and an unordered two-level ``by`` on the
    production frame's smooth structure (``s(age) + s(age, by=f) + s(duration) + s(duration, by=f)``,
    quasipoisson, offset and weights, ``scale = 1.25``), meets every key-result gate in 40 of 40 draws
    (``tests/test_select_factor_by_draws.py``; ADR 0005). Section 70c repeats the draws over ``k`` 5 to 20
    (ADR 0005 amendment 1): every draw of the settings accepted here meets every gate; draws with supplied
    knots, and quasipoisson with its scale estimated, miss in places and stay refused. ADR-258's misses below
    were measured on hgam's earlier REML outer search, which ``gam(method="REML")`` still uses, so that path
    keeps the refusal, as do a factor with more levels, a second ``by`` smooth and a ``ti`` (not re-measured).

    Measured and agreeing with ``mgcv``: ``f + s(x, by=f)`` and ``s(x, by=f)`` (120 of 120
    draws over two independent sets). A bare smooth beside the ``by`` smooth disagreed in 17 of
    120 draws, and a second ``by`` smooth (poisson) in 11 of 120. ``select=TRUE`` penalises the
    null space of every smooth, the null spaces overlap in one direction, and the data separate
    the four-or-more penalties that share it only weakly, so the Newton search stops, converged
    by its own test, at a point ``mgcv``'s REML scores lower (a plateau, mechanism class iii).
    A ``ti`` involving the covariate beside a factor ``by`` agreed in 59 of 60 draws but the one
    miss (a flat ridge, ``eta`` 3.5e-02) is a recorded disagreement, so it is refused to the same
    standard (zero misses in the accepted forms). A numeric ``by`` beside a factor ``by`` agreed
    in 60 of 60 draws and is accepted. A recorded limitation, not something to tune around.
    """
    groups: dict[str, set[str]] = {}
    by_levels: dict[str, int] = {}
    bases: dict[str, set[str]] = {}
    ks: dict[str, dict[str, int]] = {}
    with_knots: dict[str, bool] = {}
    for t in smooth:
        if t.basis == "ti":
            # a tensor interaction involving the covariate counts as another smooth of it
            for v in t.variables:
                groups.setdefault(v, set()).add(f"smooth:{t.label}")
            continue
        if len(t.variables) != 1 or t.basis not in ("cr", "tp", "ps", "cc"):
            continue
        if t.by is not None and t.by_factor is None:
            continue  # a numeric by smooth beside a factor by: 60 of 60 draws agree (ADR-258)
        key = f"by={t.by_factor}" if t.by_factor is not None else f"smooth:{t.label}"
        groups.setdefault(t.variables[0], set()).add(key)
        bases.setdefault(t.variables[0], set()).add("cr" if t.basis == "cr" and t.shrink is None else "other")
        ks.setdefault(t.variables[0], {})["by" if t.by_factor is not None else "bare"] = int(t.k[0])
        with_knots[t.variables[0]] = with_knots.get(t.variables[0], False) or bool(t.knots)
        if t.by_factor is not None:
            by_levels[t.by_factor] = t.n_levels or 0
    for var, keys in sorted(groups.items()):
        has_factor_by = any(k.startswith("by=") for k in keys)
        if discrete and len(keys) == 2 and has_factor_by and any(k.startswith("smooth:") for k in keys):
            by = next(k[3:] for k in keys if k.startswith("by="))
            # the factor's main effect: a one-factor parametric term coding the same partition of the rows
            # (production writes Smoke beside by=Smoke_o, its ordered copy)
            main_effect = data is not None and any(
                t.basis == "parametric"
                and len(t.variables) == 1
                and np.array_equal(data[t.variables[0]], data[by])
                for t in parametric
            )
            k_bare, k_by = ks[var].get("bare", 0), ks[var].get("by", 0)
            mixed = (k_bare, k_by) in _SELECT_FACTOR_BY_K_MIXED
            k_measured = (k_bare == k_by and k_bare in _SELECT_FACTOR_BY_K) or (
                mixed and family == "quasipoisson"
            )
            fam_measured = (family, link or _DEFAULT_LINK.get(family or "")) in _SELECT_FACTOR_BY_FAMILIES
            scale_measured = (family, fixed_scale) in _SELECT_FACTOR_BY_SCALES
            measured = k_measured and fam_measured and scale_measured and not with_knots[var]
            if by_levels[by] == 2 and bases[var] == {"cr"} and main_effect and measured:
                continue  # sections 70 and 70c: every draw meets every gate on bgam.fitd
        if has_factor_by and len(keys) > 1:
            raise HgamNotImplementedError(
                f"gam(): select=True with a factor-by smooth of {var!r} and another smooth of "
                f"{var!r} (a bare smooth, a second by-smooth or a ti term) "
                "is not "
                "supported (a thin-plate s(x) counts as a bare smooth, ADR-261 amendment 2) — "
                "measured against mgcv, the free-sp search stops at a point its REML "
                "scores lower in about 1 draw in 7 with a bare smooth and 1 in 11 with a second "
                "by-smooth (poisson), and for a ti term an equal-score ridge with a different "
                "eta (ADR-258, R1-d). Use one smooth of "
                f'{var!r}: f + s({var}, by=f, bs="cr"), or fit without select=True '
                f"({_COVERAGE} §2.3 select row)."
            )


def _refuse_te(call: TensorCall, parsed: ParsedFormula) -> None:
    """``te(x, z, bs="cr")`` is ported for ``gam(method="REML")`` and ``bam(discrete=TRUE)`` on its own
    covariates, with or without ``select=TRUE`` (smoothCon's ``null.space.penalty`` ``need.full`` branch,
    which ``null_space_penalty`` follows). Refused by name: a te beside another smooth of one of its
    covariates. That last one is not verified: for some such smooths mgcv's ``gam.side`` (mgcv.r) removes
    nested columns (smooths with ``side.constrain``, matched on ``term`` with ``by`` appended), for others
    (fs, sz, re, or a ``by`` smooth) it does nothing. ``hgam.engine.gam_side`` ports it, held to mgcv for
    ``ti`` beside its main effects; neither case is measured for te."""
    mine = set(call.variables)
    for other in parsed.terms:
        if other is call or isinstance(other, ParametricCall):
            continue
        shared = mine & set(_smooth_variables(other))
        if shared:
            raise HgamNotImplementedError(
                f"gam(): {call.text} beside {other.text}, which also smooths {sorted(shared)}: a "
                f"{call.kind} term beside another smooth of its covariates is not verified against mgcv "
                "(gam.side, mgcv.r). Use ti() for the interaction beside main-effect smooths."
            )


def _refuse_t2(call: TensorCall, parsed: ParsedFormula) -> None:
    """``t2(x, z, bs="cr")`` is ported for ``gam(method="REML")`` and ``bam(discrete=TRUE)`` on its own
    covariates, with or without ``select=TRUE`` (smoothCon's ``null.space.penalty`` ``need.full`` branch,
    which ``null_space_penalty`` follows; make_fixtures.R section 27d). In a REML gam with ``select=TRUE``
    the rn block's smoothing parameter lies on a flat REML ridge (27d3), so the fit follows mgcv's own
    ``newton`` path (the port, the default outer iteration) and is held to mgcv's default fit
    (``tests/test_mgcv_newton.py``), and at ``conv.tol = 1e-12`` to mgcv's tight refit.

    Refused: a t2 beside another smooth of one of its covariates (``gam.side``, as for te:
    :func:`_refuse_te`). In a discrete bam a t2 is not ``tero``-reordered (it is not a
    ``tensor.smooth.spec``) and its covariates are compressed jointly."""
    _refuse_te(call, parsed)


def _smooth_variables(call: object) -> tuple[str, ...]:
    """Every covariate a parsed smooth call reaches, its ``by`` included."""
    names: list[str] = []
    for attr in ("variables", "variable", "factor", "smoothed", "by"):
        value = getattr(call, attr, None)
        if isinstance(value, str):
            names.append(value)
        elif isinstance(value, tuple):
            names.extend(value)
    return tuple(names)


def _tero(call: TensorCall) -> TensorCall:
    """mgcv counterpart: ``tero`` (bam.r), read from mgcv 1.9-1.

    ``mgcv:::tero`` (applied by ``bam(discrete=TRUE)``): swap the margin with the largest
    ``bs.dim`` (the last one on ties) into the last position. For two margins that is a swap
    exactly when ``k[0] > k[1]``. ``te`` and ``ti`` alike (both are ``tensor.smooth.spec``); the label
    keeps the function written. Deterministic, no RNG; it changes the coefficient order, the
    penalty order and the label (``ti(age,dur)`` with ``k=c(13,6)`` becomes ``ti(dur,age)``), and
    through the path-dependent iteration, the answer."""
    ks = call.k
    maxi, maxd = 0, -1
    for i, kk in enumerate(ks):
        if kk >= maxd:
            maxi, maxd = i, kk
    last = len(ks) - 1
    if maxi >= last:
        return call
    order = list(range(len(ks)))
    order[maxi], order[last] = order[last], order[maxi]
    return TensorCall(
        variables=tuple(call.variables[i] for i in order), k=tuple(ks[i] for i in order), kind=call.kind
    )


def _supplied_knots(knots: Mapping[str, Sequence[float]] | None) -> dict[str, tuple[float, ...]]:
    """``knots=`` as ``{variable: locations}``, mgcv's ``knots = list(x = c(...))``."""
    if knots is None:
        return {}
    if not isinstance(knots, Mapping):
        raise HgamValidationError("gam(): knots= must be a mapping from variable name to knot locations.")
    out: dict[str, tuple[float, ...]] = {}
    for name, locations in knots.items():
        try:
            values = np.asarray(locations, dtype=np.float64)
        except (TypeError, ValueError) as err:
            raise HgamValidationError(
                f"gam(): knots[{name!r}] must be a 1-D sequence of finite numbers."
            ) from err
        if values.ndim != 1 or not np.all(np.isfinite(values)):
            raise HgamValidationError(f"gam(): knots[{name!r}] must be a 1-D sequence of finite numbers.")
        out[str(name)] = tuple(float(v) for v in values)
    return out


def _build_model(
    parsed: ParsedFormula,
    df: Mapping[str, object],
    family: str,
    link: str,
    weights: str | None,
    offset: str | None,
    select: bool,
    allow_unverified_select: bool = False,
    tero: bool = False,
    knots: Mapping[str, Sequence[float]] | None = None,
    discrete: bool = False,
    fixed_scale: bool = False,
) -> tuple[ModelSpec, dict[str, np.ndarray], dict[str, _FactorCoding], list[tuple[str, int]]]:
    data: dict[str, np.ndarray] = {}
    supplied = _supplied_knots(knots)
    used_knots: set[str] = set()

    def cr_knots(variable: str, k: int, where: str) -> tuple[tuple[str, tuple[float, ...]], ...] | None:
        """mgcv's ``smooth.construct.cr.smooth.spec`` reads ``knots[[term]]`` and stops when its
        length is not ``k``."""
        if variable not in supplied:
            return None
        used_knots.add(variable)
        if len(supplied[variable]) != k:
            raise HgamValidationError(
                f"gam(): {where}: number of supplied knots for {variable!r} "
                f"({len(supplied[variable])}) != k ({k}) for a cr smooth (mgcv stops here too)."
            )
        return ((variable, supplied[variable]),)

    def cc_knots(variable: str, k: int, where: str) -> tuple[tuple[str, tuple[float, ...]], ...] | None:
        """mgcv's ``smooth.construct.cc.smooth.spec`` reads ``knots[[term]]``: two values are a range placed
        with the data (``place.knots(c(k, x), nk)``), otherwise it stops when the length is not ``k``."""
        if variable not in supplied:
            return None
        used_knots.add(variable)
        if len(supplied[variable]) not in (2, k):
            raise HgamValidationError(
                f"gam(): {where}: number of supplied knots for {variable!r} "
                f"({len(supplied[variable])}) != k ({k}) for a cc smooth, and not a two-value range "
                "(mgcv stops here too)."
            )
        return ((variable, supplied[variable]),)

    def ps_knots(variable: str, k: int, where: str) -> tuple[tuple[str, tuple[float, ...]], ...] | None:
        """mgcv's ``smooth.construct.ps.smooth.spec`` reads ``knots[[term]]``: two values are a range the
        knots are placed over, otherwise it stops when the length is not ``nk + 2 * m[1] + 2`` (``k + 4``
        at ``m = c(2, 2)``)."""
        if variable not in supplied:
            return None
        used_knots.add(variable)
        if len(supplied[variable]) not in (2, k + 4):
            raise HgamValidationError(
                f"gam(): {where}: there should be {k + 4} supplied knots for {variable!r}, not "
                f"{len(supplied[variable])}, and it is not a two-value range (mgcv stops here too)."
            )
        return ((variable, supplied[variable]),)

    def tp_knots(variable: str) -> tuple[tuple[str, tuple[float, ...]], ...] | None:
        """mgcv's ``smooth.construct.tp.smooth.spec`` reads ``knots[[term]]`` and builds the basis on them
        (from ``k`` to the number of rows; :func:`~hgam.engine.gam_basis_tp.tp_construct` checks)."""
        if variable not in supplied:
            return None
        used_knots.add(variable)
        return ((variable, supplied[variable]),)

    by_knots = {"cr": cr_knots, "cc": cc_knots, "ps": ps_knots, "tp": lambda v, k, where: tp_knots(v)}

    def refuse_knots(variable: str, where: str) -> None:
        if variable in supplied:
            raise HgamNotImplementedError(
                f"gam(): knots= for {variable!r} reaches {where}; supplied knots are ported for "
                'bs="cr", bs="cc", bs="ps", bs="tp" and bs="ts" smooths and ti(bs="cr") margins only.'
            )

    codings: dict[str, _FactorCoding] = {}

    def need_numeric(name: str, where: str) -> None:
        col = _column(df, name)
        if _is_factor(col):
            raise HgamValidationError(
                f"gam(): {where} uses {name!r} as a number, but it is a factor column "
                '(write s(f, bs="re") for a random effect).'
            )
        data[name] = _numeric(df, name)

    def need_factor(name: str, where: str, *, ordered_by: bool = False) -> _FactorCoding:
        col = _column(df, name)
        if isinstance(col, Factor) and col.ordered and not ordered_by:
            # R codes an ordered factor with contr.poly (model.matrix, and the re / fs / sz constructors'
            # model.matrix calls); only smoothCon's factor-by branch is ported for it (ADR 0004).
            raise HgamNotImplementedError(
                f"gam(): {where} uses the ordered factor {name!r}; an ordered factor is ported only as a "
                "smooth's by= (R codes it with contr.poly elsewhere, which is not ported). Pass it unordered."
            )
        if name not in codings:
            codings[name] = _factor_coding(df, name)
            data[name] = codings[name].encode(_column(df, name), name)
        return codings[name]

    parametric: list[TermSpec] = []
    smooth: list[TermSpec] = []
    smooth_meta: list[tuple[str, int]] = []
    parametric_vars = [t for t in parsed.terms if isinstance(t, ParametricCall)]
    mains = {t.variables[0] for t in parametric_vars if len(t.variables) == 1}
    # R's terms() orders the parametric terms by degree, keeping the written order within one degree, and
    # model.matrix lays the columns out in that order (gam.setup, mgcv.r): main effects, factor or numeric, as
    # written, then the interactions.
    parametric_vars.sort(key=lambda t: len(t.variables))
    for pt in parametric_vars:
        if len(pt.variables) == 1 and not _is_factor(_column(df, pt.variables[0])):
            if _column(df, pt.variables[0]).dtype.kind == "b":
                raise HgamNotImplementedError(
                    f"gam(): the bare term {pt.text!r} is a logical column (dtype bool); R's model.matrix "
                    f"codes it as one column {pt.text}TRUE, which is not ported. Convert it to strings for a "
                    "factor, or to 0/1 numbers."
                )
            # mgcv counterpart: model.matrix in gam.setup (mgcv.r), mgcv 1.9-4: a bare numeric column is one
            # unpenalized column of the parametric block, the value itself.
            need_numeric(pt.variables[0], pt.text)
            parametric.append(TermSpec(label=pt.text, variables=pt.variables, basis="numeric"))
            continue
        for v in pt.variables:
            if not _is_factor(_column(df, v)):
                raise HgamNotImplementedError(
                    f"gam(): the interaction {pt.text!r} names a numeric column ({v!r}, dtype "
                    f"{_dtype_name(_column(df, v))}); a numeric main effect is ported, an interaction with "
                    f"a numeric column is not — only factor interactions a:b ({_COVERAGE} §2.1 parametric "
                    "row)."
                )
        coding = [need_factor(v, pt.text) for v in pt.variables]
        if len(pt.variables) == 2 and not set(pt.variables) <= mains:
            raise HgamNotImplementedError(
                f"gam(): the interaction {pt.text} needs both main effects "
                f"({pt.variables[0]} and {pt.variables[1]}) in the formula; R's default "
                "coding of an interaction without them is not reproduced "
                f"({_COVERAGE} §2.1 parametric row)."
            )
        parametric.append(
            TermSpec(
                label=pt.text,
                variables=pt.variables,
                basis="parametric",
                levels=tuple(len(c.levels) for c in coding),
            )
        )

    for call in parsed.terms:
        if isinstance(call, ParametricCall):
            continue
        if isinstance(call, TensorCall):
            for v in call.variables:
                need_numeric(v, call.text)
            if call.kind == "te":
                _refuse_te(call, parsed)
            if call.kind == "t2":
                _refuse_t2(call, parsed)
            call = _tero(call) if tero and call.kind != "t2" else call
            margin_knots = tuple(
                pair
                for v, k in zip(call.variables, call.k, strict=True)
                for pair in (cr_knots(v, k, call.text) or ())
            )
            smooth.append(
                TermSpec(
                    label=call.text,
                    variables=call.variables,
                    basis=call.kind,
                    k=call.k,
                    knots=margin_knots or None,
                )
            )
            smooth_meta.append((call.text, int(np.prod(call.k))))
        elif isinstance(call, SzCall):
            # mgcv counterpart: smooth.construct.sz.smooth.spec (smooth.r, mgcv 1.9-4), cr base. The factor
            # columns of the design come first whatever the written order, but only s(f, x) is measured.
            factor_name, smoothed = call.variables
            if not _is_factor(_column(df, factor_name)):
                raise HgamNotImplementedError(
                    f"gam(): {call.text}: bs='sz' is ported with the factor written first, s(f, x, ...); "
                    f"{factor_name!r} is not a factor column."
                )
            need_numeric(smoothed, call.text)
            levels = need_factor(factor_name, call.text).levels
            # select=True: smoothCon's null.space.penalty need.full branch (smooth.r, mgcv 1.9-4) appends U U'
            # for the null space of the summed per-level penalties; the engine's null_space_penalty builds it.
            smooth.append(
                TermSpec(
                    label=call.text,
                    variables=(factor_name, smoothed),
                    basis="sz",
                    k=(call.k,),
                    knots=cr_knots(smoothed, call.k, call.text),
                    n_levels=len(levels),
                )
            )
            # mgcv's bs.dim for sz: prod(nf - 1) * the base smooth's bs.dim.
            smooth_meta.append((call.text, call.k * (len(levels) - 1)))
        elif isinstance(call, FsCall):
            # mgcv counterpart: smooth.construct.fs.smooth.spec (smooth.r, mgcv 1.9-4), cr base, the non-gamm
            # branch. The factor is found by type, so either written order is accepted; the label keeps the
            # written order. Only the base term reads knots= (object$term without the factor). In a discrete
            # bam the term is built on discrete.mf's mf0 (fs_frame); the model matrix is the same per-level
            # copies of Xb as the tensor.smooth.spec branch's two margins give.
            is_factor = [_is_factor(_column(df, v)) for v in call.variables]
            if sum(is_factor) != 1:
                raise HgamNotImplementedError(
                    f"gam(): {call.text}: bs='fs' is ported for exactly one factor and one numeric "
                    f"covariate; {sum(is_factor)} of {list(call.variables)} are factor columns "
                    "(mgcv stops on two factors and builds a plain base smooth on none)."
                )
            # select=True: smoothCon's null.space.penalty need.full branch (smooth.r, mgcv 1.9-4). fs's
            # penalties sum to full rank, so mgcv appends nothing to this term, and neither does
            # null_space_penalty (make_fixtures.R section 24e: mgcv's fit is the select=FALSE one).
            factor_name = call.variables[is_factor.index(True)]
            smoothed = call.variables[is_factor.index(False)]
            need_numeric(smoothed, call.text)
            levels = need_factor(factor_name, call.text).levels
            smooth.append(
                TermSpec(
                    label=call.text,
                    variables=(factor_name, smoothed),
                    basis="fs",
                    k=(call.k,),
                    knots=cr_knots(smoothed, call.k, call.text),
                    n_levels=len(levels),
                    margin_order=call.variables,
                )
            )
            # smooth.construct.fs.smooth.spec: bs.dim is ncol(X), the base bs.dim times nf.
            smooth_meta.append((call.text, call.k * len(levels)))
        elif call.basis == "re":
            refuse_knots(call.variable, call.text)
            levels = need_factor(call.variable, call.text).levels
            re_label = call.text
            if call.by is not None:
                # smoothCon (smooth.r), numeric by: the indicator's rows times the by values, labelled
                # "<label>:<by>". A factor by on re (one re per level) is not ported.
                if _is_factor(_column(df, call.by)):
                    raise HgamNotImplementedError(
                        f"gam(): a factor by= on a random-effect smooth {call.text} is not ported; only a "
                        "numeric by is."
                    )
                need_numeric(call.by, call.text)
                re_label = f"{call.text}:{call.by}"
            smooth.append(
                TermSpec(
                    label=re_label, variables=(call.variable,), basis="re", n_levels=len(levels), by=call.by
                )
            )
            smooth_meta.append((re_label, len(levels)))
        else:
            assert call.k is not None
            need_numeric(call.variable, call.text)
            # the by= branches below build a ts smooth as tp with smooth.construct.ts.smooth.spec's shrink
            # and a cs smooth as cr with smooth.construct.cs.smooth.spec's
            by_basis = {"ts": "tp", "cs": "cr"}.get(call.basis, call.basis)
            by_shrink = {"ts": TS_SHRINK, "cs": CS_SHRINK}.get(call.basis)
            if call.basis == "ts" and call.by is None:
                # smooth.construct.ts.smooth.spec (smooth.r): the tp constructor with attr(object, "shrink").
                # A ts smooth with by= takes the by branches below, as tp with shrink=TS_SHRINK.
                smooth.append(
                    TermSpec(
                        label=call.text,
                        variables=(call.variable,),
                        basis="tp",
                        k=(call.k,),
                        knots=tp_knots(call.variable),
                        shrink=TS_SHRINK,
                    )
                )
                smooth_meta.append((call.text, call.k))
            elif call.basis == "cc" and call.by is None:
                # smooth.construct.cc.smooth.spec; with by= it takes the by branches below.
                smooth.append(
                    TermSpec(
                        label=call.text,
                        variables=(call.variable,),
                        basis="cc",
                        k=(call.k,),
                        knots=cc_knots(call.variable, call.k, call.text),
                    )
                )
                smooth_meta.append((call.text, call.k))
            elif call.basis == "ps" and call.by is None:
                # smooth.construct.ps.smooth.spec at m = c(2, 2); with by= it takes the by branches below.
                smooth.append(
                    TermSpec(
                        label=call.text,
                        variables=(call.variable,),
                        basis="ps",
                        k=(call.k,),
                        knots=ps_knots(call.variable, call.k, call.text),
                    )
                )
                smooth_meta.append((call.text, call.k))
            elif call.basis == "cs" and call.by is None:
                # smooth.construct.cs.smooth.spec (smooth.r): the cr constructor with attr(object, "shrink").
                # A cs smooth with by= takes the by branches below, as cr with shrink=CS_SHRINK.
                smooth.append(
                    TermSpec(
                        label=call.text,
                        variables=(call.variable,),
                        basis="cr",
                        k=(call.k,),
                        knots=cr_knots(call.variable, call.k, call.text),
                        shrink=CS_SHRINK,
                    )
                )
                smooth_meta.append((call.text, call.k))
            elif call.basis == "tp" and call.by is None:
                smooth.append(
                    TermSpec(
                        label=call.text,
                        variables=(call.variable,),
                        basis="tp",
                        k=(call.k,),
                        knots=tp_knots(call.variable),
                    )
                )
                smooth_meta.append((call.text, call.k))
            elif call.by is None:
                smooth.append(
                    TermSpec(
                        label=call.text,
                        variables=(call.variable,),
                        basis="cr",
                        k=(call.k,),
                        knots=cr_knots(call.variable, call.k, call.text),
                    )
                )
                smooth_meta.append((call.text, call.k))
            elif _is_factor(_column(df, call.by)):
                # smoothCon (smooth.r) expands by= alike for every basis; ts is tp and cs is cr, shrunk.
                levels = need_factor(call.by, call.text, ordered_by=True).levels
                by_col = _column(df, call.by)
                # smoothCon: "if (is.ordered(by)&&length(lev)>1) lev <- lev[-1]", no smooth for the first
                # (reference) level of an ordered by; the rest keep their level index and label.
                first = 1 if isinstance(by_col, Factor) and by_col.ordered and len(levels) > 1 else 0
                for spec in factor_by_terms(
                    base_label=call.text,
                    variable=call.variable,
                    k=call.k,
                    by_factor=call.by,
                    n_levels=len(levels),
                    knots=dict(by_knots[by_basis](call.variable, call.k, call.text) or ()).get(call.variable),
                    level_labels=tuple(f"{call.by}{lv}" for lv in levels),
                    basis=by_basis,
                    shrink=by_shrink,
                )[first:]:
                    smooth.append(spec)
                    smooth_meta.append((spec.label, call.k))
            else:
                need_numeric(call.by, call.text)
                label = f"{call.text}:{call.by}"
                smooth.append(
                    TermSpec(
                        label=label,
                        variables=(call.variable,),
                        basis=by_basis,
                        k=(call.k,),
                        knots=by_knots[by_basis](call.variable, call.k, call.text),
                        by=call.by,
                        shrink=by_shrink,
                    )
                )
                smooth_meta.append((label, call.k))

    unused = sorted(set(supplied) - used_knots)
    if unused:
        raise HgamValidationError(
            f"gam(): knots= names {unused}, which no cr smooth, cc smooth, ps smooth, tp or ts smooth "
            "or ti margin in the formula uses. "
            "mgcv ignores such entries; hgam refuses rather than ignore an argument."
        )
    if not smooth:
        # gam.setup (mgcv.r) with no smooth leaves no smoothing parameter, and gam fits the parametric
        # model by gam.fit3 without an outer search; that path is not ported.
        raise HgamNotImplementedError(
            "gam(): the formula has no smooth term; mgcv fits a purely parametric model without a smoothing "
            "parameter search, which is not ported. Add a smooth or fit it as a GLM elsewhere."
        )
    if select and not allow_unverified_select:
        _refuse_select_with_bare_and_factor_by(
            smooth,
            discrete=discrete,
            family=family,
            parametric=parametric,
            data=data,
            link=link,
            fixed_scale=fixed_scale,
        )
    if weights is not None:
        need_numeric(weights, "weights=")
    if offset is not None:
        need_numeric(offset, "offset")
    model = ModelSpec(
        family=family,
        link=link,
        terms=(*parametric, *smooth),
        weights_column=weights,
        offset_column=offset,
        select=select,
        offset_in_formula=parsed.offset is not None,
    )
    return model, data, codings, smooth_meta


def _newton_conv_tol(control: Mapping[str, object] | None, *, discrete: bool) -> float:
    """mgcv counterpart: ``gam.control(newton = list(conv.tol = ))`` (mgcv.r, mgcv 1.9-4), whose default is
    ``newton$conv.tol <- 1e-6`` (``MGCV_NEWTON_CONV_TOL``). ``gam(method = "REML")`` hands it to ``newton``
    (gam.fit3.r) as its relative gradient tolerance; hgam hands it to its own Newton search
    (:func:`~hgam.engine.gam_reml_newton.newton_select_lambdas`), whose stopping test is not mgcv's (that
    port is PLAN step 3's follow-up (b)). ``control`` is written as mgcv names it:
    ``{"newton": {"conv.tol": 1e-12}}``; ``{}``, like mgcv's ``control = list()``, keeps every default. Every
    other ``gam.control`` entry, and the option on ``bam(discrete=TRUE)`` (whose performance iteration does
    not run ``newton``), is refused by name. Not ported: ``newton`` also tightens the inner P-IRLS tolerance,
    ``control$epsilon <- conv.tol/100`` when larger (gam.fit3.r:1308); hgam's stays at ``_IRLS_TOL``."""
    if control is None:
        return MGCV_NEWTON_CONV_TOL
    if not isinstance(control, Mapping):
        raise HgamValidationError(
            f"gam(): control must be a mapping such as {{'newton': {{'conv.tol': 1e-12}}}}, got {control!r}."
        )
    other = sorted(set(control) - {"newton"})
    if other:
        raise HgamNotImplementedError(
            f"gam(): control entries {other} are not ported; only "
            "control={'newton': {'conv.tol': ...}} is."
        )
    if "newton" not in control:
        # mgcv's ``control = list()`` means every gam.control default, so an empty mapping sets nothing.
        return MGCV_NEWTON_CONV_TOL
    if discrete:
        raise HgamNotImplementedError(
            "gam(): control={'newton': ...} sets the REML Newton search's tolerance; bam(method='fREML', "
            "discrete=True) does not run newton, and its own controls are not ported."
        )
    newton = control.get("newton")
    if not isinstance(newton, Mapping):
        raise HgamValidationError(
            f"gam(): control['newton'] must be a mapping such as {{'conv.tol': 1e-12}}, got {newton!r}."
        )
    other = sorted(set(newton) - {"conv.tol"})
    if other:
        raise HgamNotImplementedError(
            f"gam(): gam.control(newton = list(...)) entries {other} are not ported; only 'conv.tol' is."
        )
    if "conv.tol" not in newton:
        return MGCV_NEWTON_CONV_TOL
    value = newton["conv.tol"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HgamValidationError(f"gam(): control['newton']['conv.tol'] must be a number, got {value!r}.")
    tol = float(value)
    if not (np.isfinite(tol) and tol > 0.0):
        raise HgamValidationError(
            f"gam(): control['newton']['conv.tol'] must be finite and positive, got {tol!r}."
        )
    return tol


def gam(
    formula: str,
    data: Mapping[str, object],
    family: str,
    *,
    weights: str | None = None,
    offset: str | None = None,
    select: bool = False,
    scale: float | None = None,
    allow_unverified_select: bool = False,
    method: str = "REML",
    discrete: bool = False,
    knots: Mapping[str, Sequence[float]] | None = None,
    control: Mapping[str, object] | None = None,
) -> GamFit:
    """Fit an ``mgcv`` GAM formula from the verified subset by REML (or fREML, ``discrete=True``).

    Args:
        formula: e.g. ``'y ~ g + s(x, bs="cr", k=8) + ti(x, z, bs="cr", k=c(6, 5))'``.
            Supported: a bare ``s(x, k=)`` / ``s(x, bs="tp", k=)`` (thin-plate, ``mgcv``'s
            default, ADR-261), ``s(x, bs="cr", k=, by=)`` (numeric or factor ``by``),
            ``s(f, bs="re")``, ``s(f, x, bs="sz", k=, xt=list(bs="cr"))``,
            ``s(x, f, bs="fs", k=, xt="cr")``,
            ``ti(x, z, bs="cr", k=)``, factors ``a``, ``a:b``
            (with both main effects), ``offset(col)``. Anything else is refused by
            name (:class:`~hgam.errors.HgamValidationError`).
        data: a mapping from column name to a 1-D array. String arrays and
            :class:`Factor` columns are factors; no nulls.
        family: ``"gaussian"``, ``"poisson"``, ``"quasipoisson"``, ``"quasibinomial"``, ``"binomial"``,
            optionally with ``link=`` (``'binomial(link="cloglog")'``).
        weights: name of a prior-weights column.
        offset: name of an offset column (alternative to ``offset(col)`` in the
            formula; not both).
        select: ``mgcv``'s ``select=TRUE``. Refused only when a bare smooth of the same covariate
            sits beside a factor-``by`` smooth (ADR-258). Accepted with ``sz`` smooths (one null-space
            penalty per sz term, ``make_fixtures.R`` section 9).
        allow_unverified_select: a DIAGNOSTIC switch. Skips the ADR-258 refusal of ``select=True``
            with a factor-``by`` smooth beside another smooth of its covariate, so the fit runs
            although ~1 draw in 7 disagrees with ``mgcv`` (outer-search plateau). For measuring
            that limitation; never for results anyone relies on. Not needed for the setting ADR 0005
            accepts in a discrete ``bam``: a bare ``cr`` smooth beside one two-level factor-``by`` ``cr``
            smooth at one ``k`` from 5 to 20, with the factor's main effect and default knots,
            quasipoisson/log at a fixed ``scale`` or quasibinomial/logit (sections 70 and 70c).
        scale: ``bam``'s ``scale > 0``, a fixed dispersion: accepted with ``method="fREML",
            discrete=True`` for quasipoisson (``bgam.fitd``'s known-scale branch, ``make_fixtures.R`` section
            68); ``summary``, ``vcov`` and ``predict`` use it. ``None`` (mgcv's ``scale = 0``) estimates a
            free scale. Refused with ``method="REML"`` (``gam``'s known-scale REML is not ported) and for
            other families.
        method, discrete: ``method="REML"`` (the default) is the exact Laplace REML search.
            ``method="fREML", discrete=True`` is ``bam(method="fREML", discrete=TRUE)``'s
            performance iteration (``hgam.frontend.bam_fitd``, ADR-260 amendments 2-4) on the
            covariates binned as ``discrete.mf`` bins them (``make_fixtures.R`` section 12; ``predict``
            re-bins new data as ``predict.bam`` does, section 15),
            for poisson, binomial, gaussian/identity (section 36), Gamma/log (section 37) and
            quasipoisson (section 38) and quasibinomial (section 39); the
            smoothing parameters are the iteration's end state, so they differ from ``method="REML"``'s
            by design. The pair is accepted only together; every other combination is refused by name.
        knots: ``mgcv``'s ``knots = list(x = c(...))``: knot locations per variable, used as given by
            every ``bs="cr"`` smooth of that variable, every ``ti`` margin on it and every ``sz`` or ``fs``
            smooth of it (mgcv counterpart: ``smooth.construct.cr.smooth.spec``, smooth.r, mgcv 1.9-4, which
            stops when the count is not ``k``), every ``bs="cc"`` smooth of it, where two values are a
            range placed with the data (``smooth.construct.cc.smooth.spec``), and every ``bs="ps"`` smooth of
            it, where two values are the range the knots are spaced over and otherwise ``k + 4`` are needed
            (``smooth.construct.ps.smooth.spec``), and every ``bs="tp"`` or ``bs="ts"`` smooth of it, which
            builds its basis on them (``smooth.construct.tp.smooth.spec``; from ``k`` to ``n`` knots).
            Knots for a variable reached only by an ``re`` term are refused, and so are names no smooth uses
            (mgcv ignores those).
        control: ``mgcv``'s ``control = gam.control(...)``, as a mapping. Only
            ``{"newton": {"conv.tol": value}}`` is ported (:func:`_newton_conv_tol`), for
            ``method="REML"``; anything else is refused by name.

    Returns:
        a :class:`GamFit` (a :class:`~hgam.engine.gam_model.EngineGAMFit`
        whose ``predict`` encodes new data with the fitted factor coding). The smoothing parameters come
        from the deterministic Newton REML search; its one option is ``control``'s ``conv.tol``.
    """
    if scale is not None and not discrete:
        raise HgamNotImplementedError(
            "gam(): scale= (a fixed dispersion) with method='REML' is not ported (gam's known-scale REML for "
            "a free-scale family); it is ported for method='fREML', discrete=True (bgam.fitd's scale > 0 "
            "branch, quasipoisson)."
        )
    if (method, discrete) not in (("REML", False), ("fREML", True)):
        raise HgamNotImplementedError(
            f"gam(): method={method!r}, discrete={discrete!r} is not a supported pair. "
            "Supported: method='REML' with discrete=False (exact Laplace REML), or "
            "method='fREML' with discrete=True (bam's performance iteration, ADR-260)."
        )
    conv_tol = _newton_conv_tol(control, discrete=discrete)
    if not (isinstance(data, Mapping) or hasattr(data, "columns")):
        raise HgamValidationError("gam(): data must be a mapping from column name to array.")
    parsed = parse_formula(formula)
    if offset is not None and parsed.offset is not None:
        raise HgamValidationError("gam(): both offset= and offset(.) in the formula were given; use one.")
    family_name, link = _family(family)
    model, arrays, codings, smooth_meta = _build_model(
        parsed,
        data,
        family_name,
        link,
        weights,
        offset or parsed.offset,
        select,
        allow_unverified_select,
        tero=discrete,
        knots=knots,
        discrete=discrete,
        fixed_scale=scale is not None and scale > 0,
    )
    y = _numeric(data, parsed.response)
    if parsed.response_denominator is not None:
        denominator = _numeric(data, parsed.response_denominator)
        if np.any(denominator == 0):
            raise HgamValidationError(
                f"gam(): the response divides by column {parsed.response_denominator!r}, which has zeros."
            )
        y = y / denominator
    if discrete:
        # scale is passed only when fixed, so a caller's stand-in for fit_engine_bam keeps its signature.
        fit = fit_engine_bam(model, arrays, y, **({} if scale is None else {"scale": scale}))
    else:
        fit = fit_engine_gam(model, arrays, y, conv_tol=conv_tol, warn_stacklevel=3)
    if not fit.converged:
        warnings.warn(
            "gam(): the "
            + ("performance iteration" if discrete else "REML search")
            + " did not meet its convergence criterion; treat the fit "
            "with caution (fit.converged is False).",
            stacklevel=2,
        )
    _warn_if_interpolating(fit)
    nsdf = 1 + sum(
        b["end"] - b["start"]
        for b in fit.design["term_blocks"]
        if any(t.label == b["label"] and t.basis in ("parametric", "numeric") for t in model.terms)
    )
    used = {v for t in model.terms for v in (*t.variables, t.by) if v is not None}
    if model.offset_column is not None and model.offset_in_formula:
        # predict.gam reads a formula offset from newdata; an offset= argument is ignored there.
        used.add(model.offset_column)
    numeric_columns = tuple(sorted(used - set(codings)))
    return GamFit(
        **{f: getattr(fit, f) for f in EngineGAMFit.__dataclass_fields__},
        formula=formula,
        response=parsed.response
        + ("" if parsed.response_denominator is None else f" / {parsed.response_denominator}"),
        factor_levels={name: c.levels for name, c in codings.items()},
        numeric_columns=numeric_columns,
        smooth_labels=tuple(label for label, _ in smooth_meta),
        smooth_bs_dim=tuple(dim for _, dim in smooth_meta),
        n_parametric=nsdf,
        parametric_names=parametric_coefficient_names(
            model.terms, {name: c.levels for name, c in codings.items()}
        ),
    )
