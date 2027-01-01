"""Exceptions and warnings raised by hgam.

These replace polaris-re's ``PolarisValidationError``, ``PolarisComputationError`` and
``PolarisRankDeficiencyWarning``, which the engine used when it lived there.
"""

__all__ = [
    "HgamComputationError",
    "HgamError",
    "HgamInterpolationWarning",
    "HgamNotImplementedError",
    "HgamRankDeficiencyWarning",
    "HgamValidationError",
]


class HgamError(Exception):
    """Base class for hgam errors."""


class HgamValidationError(HgamError, ValueError):
    """An input or specification is invalid: bad arguments, inconsistent shapes, an impossible model."""


class HgamNotImplementedError(HgamError, NotImplementedError):
    """A term, family, option or combination that has not been ported (or not verified against mgcv).

    The input may be valid mgcv; hgam refuses it by name rather than approximate it (CLAUDE.md)."""


class HgamComputationError(HgamError, ArithmeticError):
    """A numerical computation failed: no convergence, a singular system, a non-finite result."""


class HgamRankDeficiencyWarning(UserWarning):
    """A model contains coefficients the data cannot identify.

    The fit is valid and its fitted values, total edf and ``Vp``-based standard errors are well defined,
    but quantities that depend on which redundant coefficient is eliminated (per-term edf, the
    unconditional covariance) are not identified; mgcv itself does not reproduce them between runs.
    """


class HgamInterpolationWarning(UserWarning):
    """The fit passes through almost every value, in a family whose scale is estimated from what is left.

    Almost nothing is left, so the scale, the standard errors and every test built on them can come out far
    too small, and do not say how well the curve is known. It happens on very small grids, nearly always where
    the model has at least as many coefficients as there are rows.
    """
