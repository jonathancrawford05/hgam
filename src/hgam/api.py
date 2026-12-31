"""Public entry points. mgcv counterparts: ``gam`` (mgcv.r) and ``bam`` (bam.r), mgcv 1.9-4.

Both forward to :func:`hgam.frontend.api.gam`, which holds the verified subset: ``gam`` fits by exact
Laplace REML (``method="REML"``), ``bam`` by ``bgam.fitd``'s performance iteration on discretised
covariates (``method="fREML", discrete=TRUE``). Anything outside that subset is refused by name there.
"""

import numbers
from collections.abc import Mapping, Sequence

import numpy as np

from hgam.errors import HgamNotImplementedError, HgamValidationError
from hgam.frontend.api import GamFit
from hgam.frontend.api import gam as _frontend_gam
from hgam.frontend.discrete_design import kernel_on_every_row
from hgam.frontend.threads import fit_threads, resolve_nthreads

__all__ = ["bam", "gam"]


def _family_with_link(family: str, link: str | None) -> str:
    """``family`` as the front end reads it: ``binomial`` with ``link="cloglog"`` becomes
    ``'binomial(link="cloglog")'``, as mgcv writes ``binomial(link = "cloglog")``."""
    if link is None:
        return family
    if "(" in family:
        raise HgamValidationError(
            f"link={link!r} was given beside a family that already names its arguments ({family!r}); use one."
        )
    return f'{family}(link="{link}")'


def gam(
    formula: str,
    data: Mapping[str, object],
    family: str = "gaussian",
    *,
    link: str | None = None,
    weights: str | None = None,
    offset: str | None = None,
    select: bool = False,
    knots: Mapping[str, Sequence[float]] | None = None,
    method: str = "GCV.Cp",
    control: Mapping[str, object] | None = None,
) -> GamFit:
    """Fit a GAM by REML. mgcv counterpart: ``gam`` (mgcv.r), mgcv 1.9-4.

    Arguments are mgcv's where they exist (``family`` as a string such as ``'binomial(link="cloglog")'``,
    or ``family="binomial", link="cloglog"``; ``weights`` and ``offset`` name columns of ``data``). Only
    ``method="REML"`` is ported for ``gam``, so it must be written out: mgcv's default, ``method="GCV.Cp"``,
    is refused by name rather than fitted by REML.

    ``control`` is mgcv's ``control = gam.control(...)`` as a mapping; only
    ``{"newton": {"conv.tol": value}}`` is ported (default ``1e-6``, as ``gam.control``), and every other
    entry is refused by name.
    """
    if method != "REML":
        raise HgamNotImplementedError(
            f"hgam.gam(): method={method!r} is not ported; only method='REML' is, and it must be given "
            "explicitly (mgcv's default is method='GCV.Cp'). Use hgam.bam for fREML."
        )
    return _frontend_gam(
        formula,
        data,
        _family_with_link(family, link),
        weights=weights,
        offset=offset,
        select=select,
        knots=knots,
        method="REML",
        discrete=False,
        control=control,
    )


def bam(
    formula: str,
    data: Mapping[str, object],
    family: str = "gaussian",
    *,
    link: str | None = None,
    weights: str | None = None,
    offset: str | None = None,
    select: bool = False,
    knots: Mapping[str, Sequence[float]] | None = None,
    method: str = "fREML",
    discrete: bool = False,
    scale: float = 0.0,
    nthreads: int = 1,
    kernel_all_rows: bool = False,
    allow_unverified_select: bool = False,
) -> GamFit:
    """Fit a large GAM by fREML. mgcv counterpart: ``bam`` (bam.r), mgcv 1.9-4.

    Arguments as :func:`gam`. Only ``method="fREML", discrete=True`` is ported (``bgam.fitd`` on
    covariates binned as ``discrete.mf`` bins them); mgcv's default ``discrete=FALSE`` path
    (``bgam.fit``) is refused by name.

    ``scale`` is mgcv's: ``0`` (the default) estimates a free scale and fixes poisson's and binomial's at 1; a
    positive value fixes it (``bgam.fitd``'s ``scale > 0`` branch), ported for quasipoisson only. A negative
    value (mgcv: estimate the scale even for poisson or binomial) is refused.

    ``nthreads`` (default 1, as in ``bam``) is the number of threads that form X'WX and X'Wz, through the
    optional extra ``hgam[threads]`` (:mod:`hgam.frontend.threads`). The fit is the same bit for bit whatever
    the number. The work is split by term pair or by blocks of rows, so a fit of few rows gains little or
    nothing. BLAS is held to one thread while the fit runs, process-wide, and restored afterwards. Without
    the extra, ``nthreads=1`` leaves BLAS as the process set it and other values are refused; the
    two-element form is refused.

    ``kernel_all_rows`` (default ``False``; hgam's option, not mgcv's) takes X'WX and X'Wz through the
    compiled ``XWXd`` / ``XWyd`` kernel on every data row. It needs the optional extra ``hgam[fast]``
    (Numba) and is refused without it. By default the kernel runs only where at most 90% of the rows are
    distinct after binning, as in experience data with whole-year ages. On mostly distinct data at 10^7
    rows it roughly halved the fit, at about 70% more memory (README, "Speed and memory"). The results
    differ from the default path only in summation order, inside every key-result gate.

    ``allow_unverified_select`` (default ``False``; hgam's option, not mgcv's) is a DIAGNOSTIC switch, as on
    :func:`hgam.frontend.api.gam`: it skips the refusal of ``select=True`` with a factor-``by`` smooth beside
    another smooth of its covariate outside the setting ADR 0005 accepts (measured by ``make_fixtures.R``
    sections 70 and 70c). Fits it lets through are not held to an mgcv fixture, so it is for measuring a form
    against mgcv, never for results anyone relies on.
    """
    if not isinstance(allow_unverified_select, bool):
        raise HgamValidationError(
            f"hgam.bam(): allow_unverified_select must be True or False; got {allow_unverified_select!r}."
        )
    if (method, discrete) != ("fREML", True):
        raise HgamNotImplementedError(
            f"hgam.bam(): method={method!r}, discrete={discrete!r} is not ported; only method='fREML' with "
            "discrete=True is (bgam.fitd). bam's discrete=FALSE path (bgam.fit) is not ported."
        )
    if not isinstance(kernel_all_rows, bool):
        raise HgamValidationError(
            f"hgam.bam(): kernel_all_rows must be True or False; got {kernel_all_rows!r}."
        )
    if not isinstance(scale, numbers.Real) or isinstance(scale, bool) or not np.isfinite(float(scale)):
        raise HgamValidationError(f"hgam.bam(): scale must be a finite number; got {scale!r}.")
    scale = float(scale)
    if scale < 0:
        raise HgamNotImplementedError(
            f"hgam.bam(): scale={scale!r} is not ported; give 0 (estimate a free scale) or a positive fixed "
            "scale (quasipoisson only). mgcv's negative scale (estimate it for poisson or binomial) is not."
        )
    n_threads = resolve_nthreads(nthreads)
    with fit_threads(n_threads), kernel_on_every_row(kernel_all_rows):
        return _frontend_gam(
            formula,
            data,
            _family_with_link(family, link),
            weights=weights,
            offset=offset,
            select=select,
            knots=knots,
            method="fREML",
            discrete=True,
            scale=scale if scale > 0 else None,
            allow_unverified_select=allow_unverified_select,
        )
