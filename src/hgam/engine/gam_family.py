"""Exponential-family / link abstraction for the ``mgcv``-parity GAM engine.

``docs/PLAN_mgcv_parity_engine.md`` slice 3: the existing penalized IRLS core
(polaris-re's ``analytics.experience_gam_penalized``) is hardcoded to the Poisson
log-link with an offset — correct for the tensor MI surface, and left untouched
(PLAN Anchor 7: the existing engine stays). The target formula needs binomial
``cloglog``/``logit`` on a proportion response with **prior weights**, and
quasi-Poisson with an estimated dispersion. This module is the family/link
abstraction :mod:`hgam.engine.gam_fit` builds a *new*, general IRLS
around, rather than widening the old module's own hardcoded Poisson recursion.

**Weights are not an offset (PLAN Anchor 5).** A prior weight scales how much a row
counts in the likelihood (``ExposCnt`` for a binomial proportion response); an
offset is a *fixed* addition to the linear predictor (``log(exposure * q_base)``
for the tensor surface's absolute idiom). Both are supported here, orthogonally,
because the target formula uses weights and the existing engine uses an offset.

The IRLS recursion implemented here is the standard generalized-linear-model
working-response/working-weight update (Wood, *Generalized Additive Models: An
Introduction with R*, 2nd ed., §3.1.2) — textbook GLM theory, not ``mgcv``-internal
machinery, so it needs no R-source archaeology the way the ``cr`` basis did
(ADR-194 decision 1). ``mgcv`` fits every family named here through exactly this
recursion (its family objects expose the same ``linkfun``/``linkinv``/``mu.eta``/
``variance`` slots R's own ``stats::binomial``/``stats::poisson`` do), which is what
makes an INDEPENDENT Stage-B comparison of ``eta`` meaningful (PLAN slice 3,
ADR-193) rather than two implementations of the same formula transcribed from one
source.

For each family/link the working weight at coefficient estimate ``eta`` is::

    w_i = prior_weight_i * (dmu/deta)^2 / V(mu_i)

and the working response is::

    z_i = eta_i - offset_i + (y_i - mu_i) / (dmu/deta)_i

which reduces to the Poisson log-link recursion already verified in
``experience_gam_penalized._penalized_irls`` when ``family=poisson_log()`` and
every prior weight is 1 — a property :mod:`tests.test_analytics.test_gam_family`
checks directly, so the generalisation is provably a superset rather than a
rewrite that might have silently changed the already-verified case.
"""

from collections.abc import Callable

import numpy as np

from hgam.errors import HgamValidationError

type _VectorFn = Callable[[np.ndarray], np.ndarray]
type _DevianceTermsFn = Callable[[np.ndarray, np.ndarray], np.ndarray]

__all__ = [
    "Family",
    "Link",
    "binomial_cloglog",
    "binomial_logit",
    "gamma_identity",
    "gamma_inverse",
    "gamma_log",
    "gaussian_identity",
    "poisson_log",
    "quasibinomial_logit",
    "quasipoisson_log",
    "validate_family_inputs",
]

_CLOGLOG_LOG1M_FLOOR = -700.0
"""Clip on ``log(1 - mu)`` before exponentiating back, matching the ``[-700, 700]``
guard the existing Poisson recursion already uses on ``exp`` arguments — the
double-precision underflow floor, not a tuned constant."""


class Link:
    """A GLM link function: ``eta = linkfun(mu)``, ``mu = linkinv(eta)``.

    Args:
        name: matches ``mgcv``'s own link name (``"log"``, ``"logit"``,
            ``"cloglog"``), so a case built against this module reads the same in
            the R harness that fits the mirrored ``mgcv`` family/link call.
        linkinv: ``eta -> mu``, vectorized.
        mu_eta: ``eta -> dmu/deta``, vectorized. The IRLS working weight and
            working response are both stated in terms of this derivative rather
            than the link's own derivative (``deta/dmu``), which is the
            numerically stable direction the recursion actually uses.
        d2mu_deta2: ``eta -> d^2 mu / d eta^2``, vectorized. Needed only for
            Wood (2011) Section 3.2's OBSERVED-Hessian weight
            (:meth:`Family.observed_information_weight`, PLAN slice 5c
            Defect B) — not used by the IRLS recursion itself, which only
            ever needs the first derivative. Stated in ``eta``, the same
            variable :meth:`mu_eta` is stated in, rather than in ``mu``,
            because it is always evaluated at an ``eta`` already on hand and
              chain-ruling through ``mu`` a second time would reintroduce the
            numerical-stability problem :meth:`mu_eta` was written to avoid.
    """

    def __init__(self, name: str, linkinv: _VectorFn, mu_eta: _VectorFn, d2mu_deta2: _VectorFn) -> None:
        self.name = name
        self._linkinv = linkinv
        self._mu_eta = mu_eta
        self._d2mu_deta2 = d2mu_deta2

    def linkinv(self, eta: np.ndarray) -> np.ndarray:
        return self._linkinv(eta)

    def mu_eta(self, eta: np.ndarray) -> np.ndarray:
        return self._mu_eta(eta)

    def d2mu_deta2(self, eta: np.ndarray) -> np.ndarray:
        return self._d2mu_deta2(eta)


class Family:
    """An exponential-family distribution paired with a :class:`Link`.

    Args:
        name: matches ``mgcv``'s own family name (``"poisson"``, ``"binomial"``,
            ``"quasipoisson"``).
        link: the paired :class:`Link`.
        variance: ``mu -> V(mu)``, the mean-variance relationship (Poisson:
            ``mu``; binomial: ``mu * (1 - mu)``).
        variance_prime: ``mu -> V'(mu)``, needed only for the OBSERVED-Hessian
            weight (:meth:`observed_information_weight`, Wood (2011) Section 3.2,
            PLAN slice 5c Defect B) — the IRLS recursion and the REML score's
            other terms never need it.
        dispersion_fixed: ``True`` when the family holds the scale at 1 (Poisson,
            binomial); ``False`` when it is estimated from the Pearson residuals
            (quasi-Poisson) — mirrors ``mgcv``'s own ``family$family`` distinction
            between ``"poisson"`` (``m$scale.estimated == FALSE``) and
            ``"quasipoisson"`` (``TRUE``).
        deviance_terms: ``(y, mu) -> per-observation deviance contribution``
            (unsigned, before the ``sign(y - mu)`` that turns it into a residual) —
            used for the IRLS convergence criterion, matching
            ``experience_gam_penalized._penalized_irls``'s own deviance-based stop
            rather than a coefficient-shift criterion (that module's docstring:
            coefficients rattle at round-off in penalty-dominated directions long
            after the deviance has settled).
    """

    def __init__(
        self,
        name: str,
        link: Link,
        variance: _VectorFn,
        variance_prime: _VectorFn,
        *,
        dispersion_fixed: bool,
        deviance_terms: _DevianceTermsFn,
    ) -> None:
        self.name = name
        self.link = link
        self._variance = variance
        self._variance_prime = variance_prime
        self.dispersion_fixed = dispersion_fixed
        self._deviance_terms = deviance_terms

    def variance(self, mu: np.ndarray) -> np.ndarray:
        return self._variance(mu)

    def variance_prime(self, mu: np.ndarray) -> np.ndarray:
        """``V'(mu)`` — ``mgcv``'s ``family$dvar``; read by Fletcher's dispersion
        estimator (:mod:`hgam.engine.gam_dispersion`) as well as the
        observed-information weight."""
        return self._variance_prime(mu)

    def observed_information_weight(self, y: np.ndarray, eta: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """The OBSERVED-Hessian IRLS weight, Wood (2011) Section 3.2 —
        ``w_i^o = alpha_i * w_i^F`` where ``w_i^F`` is the ordinary
        EXPECTED (Fisher) weight this family's IRLS recursion already uses
        and::

            alpha_i = 1 + (y_i - mu_i) * (V'(mu_i)/V(mu_i) + g''(mu_i)/g'(mu_i))

        Wood states ``alpha_i`` in terms of the link's derivatives in
        ``mu`` (``g'``, ``g''``); this evaluates the algebraically
        equivalent form in ``eta`` instead, since chain-ruling
        ``g''(mu)/g'(mu) = -d2mu_deta2(eta) / mu_eta(eta)**2`` needs only
        quantities the fit already has at ``eta`` and avoids re-deriving
        ``mu``-space derivatives that :class:`Link` deliberately does not
        expose (see :meth:`Link.d2mu_deta2`'s docstring).

        For a CANONICAL link, ``alpha_i == 1`` identically — verified
        analytically for both canonical cases this module defines
        (:mod:`tests.test_analytics.test_gam_family`,
        ``TestObservedInformationWeight``): the observed and expected
        Hessians coincide there, which is the textbook reason Fisher scoring
        and Newton's method are the same algorithm for a canonical link.
        Wood flags the NON-canonical case explicitly (Section 3.2): using
        the expected Hessian there "gave worse performance than GCV" — the
        target formula's ``binomial(link="cloglog")`` is exactly that case.
        """
        mu = self.link.linkinv(eta)
        fisher_weight = weights * self.link.mu_eta(eta) ** 2 / self.variance(mu)
        g_double_over_g_prime = -self.link.d2mu_deta2(eta) / self.link.mu_eta(eta) ** 2
        alpha = 1.0 + (y - mu) * (self._variance_prime(mu) / self.variance(mu) + g_double_over_g_prime)
        return alpha * fisher_weight

    def dev_resids(self, y: np.ndarray, mu: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """R counterpart: ``family$dev.resids(y, mu, wt)`` (stats), the per-observation deviance
        ``2 * w_i * d_i``; :meth:`deviance` is its sum."""
        return 2.0 * weights * self._deviance_terms(y, mu)

    def deviance(self, y: np.ndarray, mu: np.ndarray, weights: np.ndarray) -> float:
        """The weighted deviance ``D = 2 * sum(w_i * d_i(y_i, mu_i))`` — the
        standard definition (matching R's own ``family$dev.resids``, e.g.
        ``stats::poisson()$dev.resids``, which multiplies by ``wt`` before
        summing). ``weights`` is required rather than defaulted, so a caller
        cannot silently reproduce the unweighted bug this signature exists to
        prevent (PR #202 review [P2]: an earlier revision omitted the prior
        weight here while the IRLS working weights correctly included it —
        harmless for convergence monitoring on this slice's cases, since the
        fixed point is set by the weighted normal equations and the criterion
        is a relative one, but wrong as a general deviance and load-bearing
        once slice 4's REML score needs the weighted definition)."""
        terms = np.asarray(self._deviance_terms(y, mu), dtype=np.float64)
        if np.broadcast_shapes(np.shape(weights), terms.shape) != terms.shape or any(
            np.may_share_memory(terms, a) for a in (y, mu, weights)
        ):
            return float(2.0 * np.sum(weights * terms))
        # weights * terms written over terms: the same products and the same sum, one n-vector fewer.
        return float(2.0 * np.sum(np.multiply(weights, terms, out=terms)))


# R's link functions (stats::make.link, and family.c's logit_linkinv / logit_mu_eta, R 4.3 to 4.5), which
# every mgcv family uses unchanged. They keep mu strictly inside the family's range and d mu / d eta at least
# DBL_EPSILON, so a P-IRLS step that overshoots to an extreme eta still gives a finite deviance and bam's step
# halving can recover.
_DBL_EPS = float(np.finfo(np.float64).eps)
_LOGIT_THRESH = 30.0
_LOGIT_MTHRESH = -30.0
_LOGIT_INVEPS = 1.0 / _DBL_EPS


def _logit_linkinv(eta: np.ndarray) -> np.ndarray:
    """R counterpart: ``logit_linkinv`` (stats family.c): ``tmp = eta < -30 ? DBL_EPSILON : (eta > 30 ?
    1/DBL_EPSILON : exp(eta))``, then ``tmp / (1 + tmp)``."""
    eta = np.asarray(eta, dtype=np.float64)
    with np.errstate(over="ignore"):
        tmp = np.where(
            eta < _LOGIT_MTHRESH,
            _DBL_EPS,
            np.where(eta > _LOGIT_THRESH, _LOGIT_INVEPS, np.exp(np.clip(eta, _LOGIT_MTHRESH, _LOGIT_THRESH))),
        )
    return tmp / (1.0 + tmp)


def _logit_mu_eta(eta: np.ndarray) -> np.ndarray:
    """R counterpart: ``logit_mu_eta`` (stats family.c): ``opexp = 1 + exp(eta)``, then ``DBL_EPSILON`` where
    ``eta > 30`` or ``eta < -30``, else ``exp(eta) / opexp^2``."""
    eta = np.asarray(eta, dtype=np.float64)
    e = np.exp(np.clip(eta, _LOGIT_MTHRESH, _LOGIT_THRESH))
    return np.where((eta > _LOGIT_THRESH) | (eta < _LOGIT_MTHRESH), _DBL_EPS, e / ((1.0 + e) * (1.0 + e)))


def _logit_d2mu_deta2(eta: np.ndarray) -> np.ndarray:
    """``-d2link(mu) * mu.eta(eta)^3``, with ``fix.family.link``'s logit ``d2link = 1/(1 - mu)^2 - 1/mu^2``
    (gam.fit3.r, mgcv 1.9-4) at R's bounded ``mu`` and ``mu.eta``, so ``-d2mu_deta2 / mu_eta^2`` is gam.fit3's
    ``d2link(mu) * mu.eta(eta)`` everywhere, the bounds included."""
    mu = _logit_linkinv(eta)
    me = _logit_mu_eta(eta)
    return -(1.0 / (1.0 - mu) ** 2 - 1.0 / mu**2) * me**3


def _cloglog_linkinv(eta: np.ndarray) -> np.ndarray:
    """R counterpart: ``make.link("cloglog")$linkinv``:
    ``pmax(pmin(-expm1(-exp(eta)), 1 - .Machine$double.eps), .Machine$double.eps)``."""
    # The same operations in place on one n-vector (the fit's memory at 10^7, finding 0003).
    if np.ndim(eta) == 0:
        return _cloglog_linkinv(np.reshape(eta, 1))[0]
    with np.errstate(over="ignore"):
        t = np.exp(np.asarray(eta, dtype=np.float64))
    np.negative(t, out=t)
    np.expm1(t, out=t)
    np.negative(t, out=t)
    return np.clip(t, _DBL_EPS, 1.0 - _DBL_EPS, out=t)


def _cloglog_mu_eta(eta: np.ndarray) -> np.ndarray:
    """R counterpart: ``make.link("cloglog")$mu.eta``: ``eta <- pmin(eta, 700)``, then ``pmax(exp(eta) *
    exp(-exp(eta)), .Machine$double.eps)``."""
    if np.ndim(eta) == 0:
        return _cloglog_mu_eta(np.reshape(eta, 1))[0]
    e = np.minimum(np.asarray(eta, dtype=np.float64), 700.0)
    np.exp(e, out=e)
    t = np.negative(e)
    np.exp(t, out=t)
    np.multiply(e, t, out=t)
    return np.maximum(t, _DBL_EPS, out=t)


def _log_linkinv(eta: np.ndarray) -> np.ndarray:
    """R counterpart: ``make.link("log")$linkinv`` and ``$mu.eta`` (the same function): ``pmax(exp(eta),
    .Machine$double.eps)``."""
    with np.errstate(over="ignore"):
        return np.maximum(np.exp(np.asarray(eta, dtype=np.float64)), _DBL_EPS)


def _gaussian_variance(mu: np.ndarray) -> np.ndarray:
    """``V(mu) = 1`` — the whole point of the Gaussian case.

    A constant variance function is what collapses IRLS to a single weighted
    least-squares solve: the weights do not depend on ``mu``, so they do not
    change between iterations and there is nothing to iterate.
    """
    return np.ones_like(mu)


def _gaussian_variance_prime(mu: np.ndarray) -> np.ndarray:
    """``V(mu) = 1``, so ``V'(mu) = 0`` everywhere.

    With ``V' = 0`` and the identity link's ``g'' = 0``, Wood (2011) §3.2's
    ``alpha_i = 1 + (y - mu)(V'/V + g''/g')`` is identically 1, so the observed
    and expected Hessians coincide — as they must for a canonical link.
    """
    return np.zeros_like(mu)


def _gaussian_deviance_terms(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """``0.5 * (y - mu)^2`` per observation.

    **Corrected, PLAN slice 3 (L5 scale-estimated REML), ADR-231.** An earlier
    revision returned bare ``(y - mu)^2`` with a comment claiming the ``2 *``
    :meth:`Family.deviance` applies "cancels against the Gaussian's own
    ``1/2``" to reproduce ``mgcv``'s convention — that arithmetic is backwards:
    bare ``(y-mu)^2`` times :meth:`Family.deviance`'s ``2 *`` gives
    ``2 * sum(w (y-mu)^2)``, TWICE ``mgcv``'s own
    ``gam(family=gaussian())$deviance`` (measured directly against ``mgcv``,
    tier 1: ``m$deviance`` equals the plain RSS, not ``2 * RSS`` —
    ``docs/CONFORMANCE_LEDGER.md``). The standard exponential-family deviance
    ``D = 2*phi*(l_sat - l(mu))`` reduces to exactly ``sum(w (y-mu)^2)`` for
    Gaussian (the likelihood's own ``-0.5(y-mu)^2/phi`` already carries the
    ``1/2`` that must be halved-and-doubled away), so this function must
    supply the missing ``0.5 *`` itself rather than rely on an external factor
    that never arrives.

    This was harmless everywhere the deviance was previously used **only** for
    the IRLS convergence test (a positive scalar's own constant multiple is
    inert there) — which is why it shipped unnoticed at ADR-229 (L1, fixed
    `sp` only, where the REML score never runs for Gaussian). It became
    load-bearing the moment :func:`~hgam.engine.gam_reml.reml_score_general`
    started using ``family.deviance`` as Wood (2011) eq. (4)'s ``D(beta_hat)``
    for a free-scale family: a wrong-by-2x deviance feeds a wrong-by-2x
    penalized deviance into ``phi_hat = Dp / (n - Mp)``, corrupting every
    downstream term.
    """
    residual = y - mu
    return np.asarray(0.5 * residual * residual, dtype=np.float64)


def gaussian_identity() -> Family:
    """Gaussian, identity link — the simplest family in the library, and L1 of
    the capability ladder (``docs/PLAN_mgcv_capability_ladder.md``).

    **Why this one first.** At Gaussian identity the penalized fit is a *single
    linear solve*: ``V(mu) = 1`` and ``g'(mu) = 1``, so the IRLS weights are
    constant and the working response is ``y`` itself. The **first** step already
    lands on the exact solution — measured, unpenalized against ``lstsq`` and
    penalized against the closed-form ridge ``(X'X + S)^-1 X'y``, both to
    ``~1e-15``; :func:`~hgam.engine.gam_fit.penalized_irls_general`
    reports ``n_iter == 2`` because it takes a second pass to *observe* that
    nothing moved, not because it refines anything.

    That makes it the one regime where a basis or penalty disagreement against
    ``mgcv`` cannot hide behind a convergence artifact — which is what makes
    every rung above it cheaper to diagnose.

    **Note the scale.** ``dispersion_fixed=False``: the Gaussian variance
    ``sigma^2`` is estimated, not held at 1. This is the blocker
    ``PLAN_mgcv_capability_ladder.md`` §2.2 names — ``gam_reml.reml_score_general``
    raises on a free scale, so this family can be verified at **fixed** ``sp``
    and nothing more until L5 lands. Slice 1's acceptance criteria say so rather
    than claiming a rung it did not climb.
    """
    identity_link = Link(
        "identity",
        linkinv=lambda eta: eta,
        mu_eta=lambda eta: np.ones_like(eta),
        # g(mu) = mu is linear, so the second derivative vanishes identically.
        d2mu_deta2=lambda eta: np.zeros_like(eta),
    )
    return Family(
        "gaussian",
        identity_link,
        _gaussian_variance,
        _gaussian_variance_prime,
        dispersion_fixed=False,
        deviance_terms=_gaussian_deviance_terms,
    )


def _poisson_variance(mu: np.ndarray) -> np.ndarray:
    return np.clip(mu, 1e-300, None)


def _poisson_variance_prime(mu: np.ndarray) -> np.ndarray:
    """``V(mu) = mu``, so ``V'(mu) = 1`` everywhere — needed only for
    :meth:`Family.observed_information_weight` (PLAN slice 5c Defect B)."""
    return np.ones_like(mu)


def _poisson_deviance_terms(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.where(y > 0.0, y * np.log(np.where(y > 0.0, y / mu, 1.0)), 0.0)
    return log_ratio - (y - mu)


def poisson_log() -> Family:
    """Poisson, log link. The tensor MI surface's own family — reproduced here
    (not imported from ``experience_gam_penalized``, which stays untouched per
    Anchor 7) so :func:`hgam.engine.gam_fit.penalized_irls_general` can
    be checked against that module's already-verified ``_penalized_irls`` on the
    ``S=0``, ``weights=1`` case."""
    log_link = Link(
        "log",
        linkinv=_log_linkinv,
        mu_eta=_log_linkinv,
        # d/deta[exp(eta)] = exp(eta) again — the log link's mu_eta and
        # d2mu_deta2 are the identical function (PLAN slice 5c Defect B).
        d2mu_deta2=_log_linkinv,
    )
    return Family(
        "poisson",
        log_link,
        _poisson_variance,
        _poisson_variance_prime,
        dispersion_fixed=True,
        deviance_terms=_poisson_deviance_terms,
    )


def quasipoisson_log() -> Family:
    """Poisson mean/variance and log link, but with the dispersion **estimated**
    rather than held at 1 (``mgcv``'s ``quasipoisson()``). The estimating
    equations for ``mu`` are identical to :func:`poisson_log` — dispersion scales
    the variance of the coefficients, not the score equation that determines
    them — so this shares :func:`poisson_log`'s IRLS recursion exactly and differs
    only in :attr:`Family.dispersion_fixed`, which
    :mod:`hgam.engine.gam_fit` reads to decide whether to estimate
    ``phi`` from the Pearson residuals.
    """
    base = poisson_log()
    return Family(
        "quasipoisson",
        base.link,
        base.variance,
        _poisson_variance_prime,
        dispersion_fixed=False,
        deviance_terms=_poisson_deviance_terms,
    )


def _binomial_variance(mu: np.ndarray) -> np.ndarray:
    if np.ndim(mu) == 0:
        return _binomial_variance(np.reshape(mu, 1))[0]
    t = np.subtract(1.0, mu)
    np.multiply(mu, t, out=t)
    return np.clip(t, 1e-300, None, out=t)


def _binomial_variance_prime(mu: np.ndarray) -> np.ndarray:
    """``V(mu) = mu*(1-mu)``, so ``V'(mu) = 1 - 2*mu`` — needed only for
    :meth:`Family.observed_information_weight` (PLAN slice 5c Defect B)."""
    return 1.0 - 2.0 * mu


def _binomial_deviance_terms(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """``y log(y / mu) + (1 - y) log((1 - y) / (1 - mu))``, each part 0 where its ``y`` factor is 0 (R's
    ``binomial()$dev.resids`` before ``2 * wt``). The operations are R's in R's order, done in place on
    three n-vectors (the fit's memory at 10^7, finding 0003)."""
    if np.ndim(y) == 0 and np.ndim(mu) == 0:
        return _binomial_deviance_terms(np.reshape(y, 1), np.reshape(mu, 1))[0]
    y = np.asarray(y, dtype=np.float64)
    m = np.clip(mu, 1e-300, 1.0 - 1e-300)
    shape = np.broadcast_shapes(y.shape, np.shape(m))
    if y.shape != shape:  # a scalar or broadcast y, as R's recycling: the in-place forms need full vectors
        y = np.broadcast_to(y, shape)
    if np.shape(m) != shape:
        m = np.broadcast_to(m, shape).copy()
    m = m if m.dtype == np.float64 else m.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        pos = y > 0.0
        term_1 = np.divide(y, m, out=np.ones_like(m), where=pos)
        np.log(term_1, out=term_1)
        np.multiply(y, term_1, out=term_1)
        term_1[~pos] = 0.0
        del pos
        lt1 = y < 1.0
        one_minus_y = np.subtract(1.0, y)
        np.subtract(1.0, m, out=m)
        np.divide(one_minus_y, m, out=m, where=lt1)
        m[~lt1] = 1.0
        np.log(m, out=m)
        np.multiply(one_minus_y, m, out=m)
        m[~lt1] = 0.0
    term_1 += m
    return term_1


def binomial_logit() -> Family:
    """Binomial, logit link — the canonical link, so the log-likelihood is
    concave in the coefficients (Wood §3.1.2), matching the strict-concavity
    argument ADR-189 decision 1 makes for the Poisson log-link case."""

    logit_link = Link(
        "logit",
        linkinv=_logit_linkinv,
        mu_eta=_logit_mu_eta,
        # -g''(mu) * (dmu/deta)^3 with fix.family.link's logit d2link (1/(1-mu)^2 - 1/mu^2) at R's bounded mu
        # and mu.eta: (1-2mu) * mu(1-mu) inside the bounds, and gam.fit3's d2link(mu) * mu.eta on them.
        d2mu_deta2=_logit_d2mu_deta2,
    )
    return Family(
        "binomial",
        logit_link,
        _binomial_variance,
        _binomial_variance_prime,
        dispersion_fixed=True,
        deviance_terms=_binomial_deviance_terms,
    )


def quasibinomial_logit() -> Family:
    """Binomial variance and deviance with the logit link, the scale estimated (``stats::quasibinomial()``).

    mgcv counterpart: ``quasibinomial()`` (R's stats family, used unchanged by mgcv 1.9-4), with
    ``fix.family.ls``'s quasi ``ls`` (gam.fit3.r). As :func:`quasipoisson_log` is to :func:`poisson_log`: the
    estimating equations for ``mu`` are binomial's, so this shares :func:`binomial_logit`'s link, variance and
    deviance and differs only in :attr:`Family.dispersion_fixed`. ``quasibinomial()$initialize`` is
    binomial's (``mustart <- (weights * y + 0.5) / (weights + 1)``), without its non-integer warning.
    """
    base = binomial_logit()
    return Family(
        "quasibinomial",
        base.link,
        _binomial_variance,
        _binomial_variance_prime,
        dispersion_fixed=False,
        deviance_terms=_binomial_deviance_terms,
    )


def binomial_cloglog() -> Family:
    """Binomial, complementary log-log link: ``eta = log(-log(1 - mu))``.

    **Not the canonical link for the binomial family** — unlike
    :func:`binomial_logit`, concavity of the log-likelihood in the coefficients
    is not guaranteed by the general canonical-link argument, so the "every
    disagreement is our arithmetic" reasoning ADR-189 decision 1 makes does not
    transfer automatically to this link. Marked here rather than assumed
    (CLAUDE.md: mark uncertainty rather than guess); the target formula uses
    this link because it is the standard survival-analysis link for a discrete
    hazard from a continuous force of mortality, not because it is convenient
    to verify.

    ``linkinv`` and ``mu_eta`` are R's (``make.link("cloglog")``): ``mu = -expm1(-exp(eta))`` held inside
    ``[eps, 1 - eps]``, and ``dmu/deta = exp(eta) * exp(-exp(eta))`` floored at ``eps``. Without the bounds a
    step to a large eta gives ``mu = 1`` exactly and an infinite deviance where mgcv's stays finite (0.2,
    whole-year frame, 2026-12-05).
    """

    linkinv = _cloglog_linkinv
    mu_eta = _cloglog_mu_eta

    def d2mu_deta2(eta: np.ndarray) -> np.ndarray:
        """``d2mu/deta2 = -g''(mu) * (dmu/deta)^3``, with ``mu`` and ``dmu/deta`` R's bounded ones and ``g''``
        ``fix.family.link``'s cloglog ``d2link`` (gam.fit3.r, mgcv 1.9-4): ``l1m = log1p(-mu)``, ``-1/((1 -
        mu)^2 l1m) (1 + 1/l1m)``. Then :meth:`Family.observed_information_weight`'s ``g''/g' = -d2mu_deta2 /
        mu_eta^2 = d2link(mu) * mu.eta(eta)``, gam.fit3's own expression, also where ``mu`` or ``mu.eta`` sits
        on its bound (PR #95 review)."""
        mu = _cloglog_linkinv(eta)
        me = _cloglog_mu_eta(eta)
        l1m = np.log1p(-mu)
        d2link = -1.0 / ((1.0 - mu) ** 2 * l1m) * (1.0 + 1.0 / l1m)
        return -d2link * me**3

    cloglog_link = Link("cloglog", linkinv=linkinv, mu_eta=mu_eta, d2mu_deta2=d2mu_deta2)
    return Family(
        "binomial",
        cloglog_link,
        _binomial_variance,
        _binomial_variance_prime,
        dispersion_fixed=True,
        deviance_terms=_binomial_deviance_terms,
    )


def _gamma_variance(mu: np.ndarray) -> np.ndarray:
    return np.clip(mu * mu, 1e-300, None)


def _gamma_variance_prime(mu: np.ndarray) -> np.ndarray:
    """``V(mu) = mu^2``, so ``V'(mu) = 2 mu`` (``fix.family.var``'s ``dvar``)."""
    return 2.0 * mu


def _gamma_deviance_terms(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """``-log(ifelse(y == 0, 1, y/mu)) + (y - mu)/mu``, half of ``Gamma()$dev.resids`` per unit weight."""
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log(np.where(y == 0.0, 1.0, y / mu))
    return np.asarray(-log_ratio + (y - mu) / mu, dtype=np.float64)


def gamma_log() -> Family:
    """Gamma, log link (``stats::Gamma(link = "log")``), the scale estimated.

    R counterpart: ``Gamma()`` (stats): ``variance = mu^2``, ``dev.resids = 2 * wt * (-log(ifelse(y == 0, 1,
    y/mu)) + (y - mu)/mu)``, ``mustart <- y``; ``dvar = 2 mu`` from ``fix.family.var`` (gam.fit3.r, mgcv
    1.9-4). The log link is not Gamma's canonical link (``inverse``), so the observed Hessian weight's
    ``alpha = y/mu`` is not 1. The scale's saturated log-likelihood (``fix.family.ls``) is
    :func:`hgam.engine.gam_reml.free_scale_ls`.
    """
    log_link = poisson_log().link
    return Family(
        "Gamma",
        log_link,
        _gamma_variance,
        _gamma_variance_prime,
        dispersion_fixed=False,
        deviance_terms=_gamma_deviance_terms,
    )


def gamma_inverse() -> Family:
    """Gamma, inverse link (``stats::Gamma()``, R's default link), the scale estimated.

    R counterpart: ``Gamma()`` with ``make.link("inverse")`` (stats): ``linkfun = 1/mu``, ``linkinv = 1/eta``,
    ``mu.eta = -1/eta^2``; mgcv 1.9-4 uses it unchanged (``fix.family.link`` adds the higher link
    derivatives, gam.fit3.r). Variance, deviance, ``mustart`` and ``ls`` are :func:`gamma_log`'s. The inverse
    link is canonical up to sign, so the observed Hessian weight's ``alpha`` is 1. ``eta`` stays positive on
    the fits measured (section 40); ``valideta``'s ``eta != 0`` step control is not ported.
    """

    def _inv(eta: np.ndarray) -> np.ndarray:
        return np.asarray(1.0 / eta, dtype=np.float64)

    inverse_link = Link(
        "inverse",
        linkinv=_inv,
        mu_eta=lambda eta: np.asarray(-1.0 / (eta * eta), dtype=np.float64),
        d2mu_deta2=lambda eta: np.asarray(2.0 / (eta * eta * eta), dtype=np.float64),
    )
    return Family(
        "Gamma",
        inverse_link,
        _gamma_variance,
        _gamma_variance_prime,
        dispersion_fixed=False,
        deviance_terms=_gamma_deviance_terms,
    )


def gamma_identity() -> Family:
    """Gamma, identity link (``stats::Gamma(link = "identity")``), the scale estimated.

    R counterpart: ``Gamma(link = "identity")`` with ``make.link("identity")`` (stats): ``mu = eta``,
    ``mu.eta = 1``; mgcv 1.9-4 uses it unchanged (``fix.family.link``, gam.fit3.r). Variance, deviance,
    ``mustart`` and ``ls`` are :func:`gamma_log`'s; the link is :func:`gaussian_identity`'s. The link is not
    canonical, so the observed Hessian weight's ``alpha`` is ``1 + 2 (y - mu) / mu``. ``mu`` stays positive on
    the fits measured (section 41); ``validmu``'s step control for ``mu <= 0`` is not ported.
    """
    return Family(
        "Gamma",
        gaussian_identity().link,
        _gamma_variance,
        _gamma_variance_prime,
        dispersion_fixed=False,
        deviance_terms=_gamma_deviance_terms,
    )


def validate_family_inputs(x: np.ndarray, y: np.ndarray, weights: np.ndarray, offset: np.ndarray) -> None:
    """Shape/sign checks shared by every caller of a family's IRLS recursion
    (:mod:`hgam.engine.gam_fit`) — one place for the boundary
    validation CLAUDE.md's error-handling section asks for, rather than
    duplicated per fitter."""
    n = x.shape[0]
    for name, arr in (("y", y), ("weights", weights), ("offset", offset)):
        if arr.shape != (n,):
            raise HgamValidationError(f"{name} has shape {arr.shape}, expected ({n},) to match x's {n} rows.")
    if np.any(weights < 0.0):
        raise HgamValidationError("Prior weights must be non-negative.")
