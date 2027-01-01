"""General penalized IRLS — Stage B of the ``mgcv``-parity GAM engine.

``docs/PLAN_mgcv_parity_engine.md`` slice 3. :func:`penalized_irls_general`
generalizes ``experience_gam_penalized._penalized_irls`` (Poisson log-link only,
offset only) to any :class:`~hgam.engine.gam_family.Family` / prior-weight
combination, at a caller-supplied (fixed) penalty — the outer smoothing-parameter
optimiser is slice 4's scope, not this one. The old module is untouched (PLAN
Anchor 7); this is new code the tensor MI surface does not depend on.

**Fixed sp only.** PLAN slice 3's acceptance criterion is "at fixed sp on a shared
design, eta matches for each family/link/weight combination" — REML selection for
non-Poisson families is explicitly slice 4's scope (N-dimensional (f)REML), not
generalised here.

**Anchor 2, applied to this module specifically.** ``mgcv`` reparameterises and a
fitted GLM's coefficients are convention-dependent (which parametrisation of the
binomial deviance, which QR pivoting) in ways the fitted surface is not. So the
Stage-B comparison this module feeds is on ``eta``, never on ``beta`` — the same
rule Stage A's own acceptance criteria state explicitly, restated here because this
is the module where it would be easiest to reach for the more familiar "compare
the coefficients" and be wrong.
"""

import numpy as np
from scipy.linalg import LinAlgError as SciPyLinAlgError
from scipy.linalg import cho_factor, cho_solve

from hgam.engine.gam_family import Family, validate_family_inputs
from hgam.engine.gam_initial_sp import initial_mu, linkfun
from hgam.errors import HgamComputationError

__all__ = [
    "GeneralIRLSFit",
    "effective_degrees_of_freedom",
    "pearson_dispersion",
    "penalized_irls_general",
]

_MAX_IRLS_ITER = 100
_IRLS_TOL = 1e-10
"""Matches ``experience_gam_penalized``'s own constants — same convergence
regime, no reason for this generalisation to be looser or tighter."""

_MAX_STEP_HALVINGS = 30
"""PLAN slice 7g direction 1 (ADR-222's own registered follow-up): ``mgcv``'s
``gam.control(mgcv.half=...)`` exists for the identical failure mode — a
Newton/IRLS step that makes the PENALIZED OBJECTIVE (deviance + coef'Scoef,
not deviance alone — see :func:`penalized_irls_general`'s ``step_halving``
docstring) worse or non-finite — and this is this module's analogue."""


_GAM_FIT3_MAXIT = 200
"""``gam.control()$maxit``."""

_GAM_FIT3_HALVINGS = 100
"""The step halvings ``gam.fit3`` allows before "inner loop 3; can't correct step size"."""

_GAM_FIT3_SHRINKS = 20
"""The steps towards ``null.coef`` before ``gam.fit3`` stops with "Can't find valid starting values"."""

_GAM_FIT3_EPSILON = 1e-8
"""``gam.fit3``'s ``control$epsilon`` under ``newton``: ``conv.tol / 100``."""


class GeneralIRLSFit:
    """The result of :func:`penalized_irls_general`."""

    __slots__ = ("coef", "eta", "mu", "n_iter")

    def __init__(self, coef: np.ndarray, eta: np.ndarray, mu: np.ndarray, n_iter: int) -> None:
        self.coef = coef
        self.eta = eta
        self.mu = mu
        self.n_iter = n_iter


def penalized_irls_general(
    x: np.ndarray,
    y: np.ndarray,
    *,
    family: Family,
    penalty: np.ndarray,
    offset: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    step_halving: bool = False,
) -> GeneralIRLSFit:
    """Penalized IRLS at a fixed penalty, for an arbitrary :class:`Family`.

    Solves ``(XᵀWX + S)β = XᵀWz`` to convergence on the deviance (not the
    coefficient shift — see ``experience_gam_penalized._penalized_irls``'s
    docstring for why: in penalty-dominated directions the coefficients rattle
    at round-off long after the deviance has settled).

    Args:
        x: design matrix, ``(n, p)``.
        y: response — counts for Poisson/quasi-Poisson, a proportion in
            ``[0, 1]`` for binomial.
        family: the distribution/link pair (:mod:`hgam.engine.gam_family`).
        penalty: the (fixed) penalty matrix ``S``, ``(p, p)``, positive
            semi-definite. Pass ``np.zeros((p, p))`` for an unpenalized fit.
        offset: a fixed addition to the linear predictor, ``(n,)``. Defaults to
            all-zero. Orthogonal to ``weights`` (PLAN Anchor 5) — both may be
            supplied at once.
        weights: prior weights, ``(n,)``, non-negative. Defaults to all-one.
        step_halving: PLAN slice 7g direction 1 (ADR-222's own registered
            follow-up). When ``True``, a Newton step that would otherwise
            leave the PENALIZED OBJECTIVE (``deviance + coef'Scoef`` — what
            this solver actually descends on, not deviance alone) worse or
            non-finite is halved (mirrors ``mgcv``'s own
            ``gam.control(mgcv.half=...)``), up to :data:`_MAX_STEP_HALVINGS`
            times, before being accepted. Measured on the ACTUAL
            ``select=TRUE`` N=7 structure ADR-222 found non-convergent
            neighbours on: closes the KKT residual at the search's own
            restart plateau ``0.049335 -> 0.001125`` (~44x) and removes the
            non-convergent neighbourhood entirely — every point a central-
            difference probe found raising :class:`HgamComputationError`
            before this option converges after (`docs/DEV_SESSION_LOG_
            2026-09-07_mgcv_parity_slice7g_step_halving.md`).

            **Default `False` — every existing caller's behaviour is
            unchanged, and this is deliberate, not merely cautious (PLAN
            Anchor 7).** Gating the halving on the penalized OBJECTIVE
            rather than raw deviance is itself load-bearing (an earlier
            version gated on deviance alone and landed a well-conditioned
            closed-form fixture, `TestPoissonReducesToTheVerifiedRecursion`,
            on a DIFFERENT stationary point 0.0089 away from the true
            minimum — confirmed off the true optimum independently via
            `scipy.optimize.minimize` on `deviance + coef'Scoef`) — but even
            with that fixed, enabling this unconditionally still perturbs
            several already-verified closed-form/finite-difference tests at
            the ``1e-6`` to ``1e-8`` level (`test_gam_derivatives.py`,
            `TestFiniteDiffStep`): whenever a plain Newton step transiently
            increases the objective — a normal, self-correcting property of
            full-step Newton/IRLS near a well-conditioned optimum, not a
            defect — halving takes a different (still correct) path to the
            same fixed point, and that changes exactly how many iterations
            it takes to get there. A handful of this repo's own tests
            resolve the fitted surface finely enough (comparing an analytic
            derivative against a central difference at `h=1e-4`, expecting
            agreement to `1e-8`) to be sensitive to that path, not just the
            destination. So this stays opt-in: :mod:`gam_reml_optimize`'s
            own search functions thread it through as their own
            ``step_halving`` parameter, defaulting to ``False`` there too.

    Returns:
        :class:`GeneralIRLSFit` with the converged coefficients, linear
        predictor and mean.
    """
    n = x.shape[0]
    offset = np.zeros(n, dtype=np.float64) if offset is None else np.asarray(offset, dtype=np.float64)
    weights = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    validate_family_inputs(x, y, weights, offset)

    # The plain recursion first, so a fit it reaches stays bit for bit what it was; where it overflows or
    # runs out of iterations, gam.fit3's own start and step control.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):  # the overflow is the signal here
        fit = _plain_recursion(x, y, family, penalty, offset, weights, step_halving)
    return _gam_fit3_recursion(x, y, family, penalty, offset, weights) if fit is None else fit


def _plain_recursion(
    x: np.ndarray,
    y: np.ndarray,
    family: Family,
    penalty: np.ndarray,
    offset: np.ndarray,
    weights: np.ndarray,
    step_halving: bool,
) -> GeneralIRLSFit | None:
    """:func:`penalized_irls_general`'s recursion from ``coef = 0`` with full steps (halved only with
    ``step_halving``). ``None`` where a step leaves the working weights or the working response without finite
    values, or the iterations run out."""
    p = x.shape[1]
    link = family.link
    coef = np.zeros(p, dtype=np.float64)
    previous_deviance = np.inf
    previous_objective = np.inf
    eta = offset.copy()
    # gam.fit3 (gam.fit3.r, mgcv 1.9-4) starts from family$initialize's mustart with eta = linkfun(mustart),
    # not from coef = 0. Only Gamma's inverse and identity links need it here (eta = 0 is mu = Inf, or mu = 0
    # where Gamma's variance mu^2 is 0); every other link keeps the zero start its fixtures were measured on.
    # Gamma()$initialize: mustart <- y.
    start_from_mustart = link.name in ("inverse", "identity") and family.name == "Gamma"
    mu = y.copy() if start_from_mustart else link.linkinv(eta)
    for iteration in range(1, _MAX_IRLS_ITER + 1):
        if start_from_mustart and iteration == 1:
            mu = y.copy()
            eta = 1.0 / mu if link.name == "inverse" else mu.copy()
        else:
            eta = offset + x @ coef
            mu = link.linkinv(eta)
        deta_dmu = link.mu_eta(eta)
        irls_weights = weights * deta_dmu**2 / family.variance(mu)
        z = (eta - offset) + (y - mu) / deta_dmu

        lhs = x.T @ (irls_weights[:, None] * x) + penalty
        rhs = x.T @ (irls_weights * z)
        if not (np.all(np.isfinite(lhs)) and np.all(np.isfinite(rhs))):
            return None
        candidate = _solve_normal_equations(lhs, rhs)

        new_coef = candidate
        new_eta = offset + x @ new_coef
        new_mu = link.linkinv(new_eta)
        new_deviance = family.deviance(y, new_mu, weights)

        if step_halving:
            # Halve the distance from `coef` (the previous accepted point)
            # towards `candidate` (the full Newton step) until the PENALIZED
            # OBJECTIVE — not deviance alone, see this function's own
            # ``step_halving`` docstring for why — stops getting worse.
            step = candidate - coef
            new_objective = new_deviance + float(new_coef @ penalty @ new_coef)
            halvings = 0
            while (
                not np.isfinite(new_objective) or new_objective > previous_objective
            ) and halvings < _MAX_STEP_HALVINGS:
                halvings += 1
                step = step * 0.5
                new_coef = coef + step
                new_eta = offset + x @ new_coef
                new_mu = link.linkinv(new_eta)
                new_deviance = family.deviance(y, new_mu, weights)
                new_objective = new_deviance + float(new_coef @ penalty @ new_coef)
            # PR #230 review [P2-A]: if the cap above is exhausted, the
            # still-worsened point is accepted here rather than raised —
            # `mgcv`'s own `mgcv.half` warns/errors on halving exhaustion,
            # which this does not. Not a defect on any fixture measured
            # (8-9 iterations against a cap of 30); left as a documented,
            # not-yet-closed gap rather than an untested behaviour change.
            previous_objective = new_objective

        coef = new_coef
        eta = new_eta
        mu = new_mu
        deviance = new_deviance
        if abs(deviance - previous_deviance) < _IRLS_TOL * (abs(deviance) + 0.1):
            return GeneralIRLSFit(coef=coef, eta=eta, mu=mu, n_iter=iteration)
        previous_deviance = deviance
    return None


def _solve_normal_equations(lhs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    try:
        return np.asarray(cho_solve(cho_factor(lhs, lower=True), rhs), dtype=np.float64)
    except (SciPyLinAlgError, np.linalg.LinAlgError):
        return np.asarray(np.linalg.lstsq(lhs, rhs, rcond=None)[0], dtype=np.float64)


def _valid_mean(family: Family, eta: np.ndarray, mu: np.ndarray) -> bool:
    """R counterpart: ``family$validmu(mu) && family$valideta(eta)`` (stats family.c and family.R)."""
    if family.name == "gaussian":
        return True
    if not (np.all(np.isfinite(mu)) and np.all(mu > 0.0)):
        return False
    if family.name in ("binomial", "quasibinomial") and not np.all(mu < 1.0):
        return False
    return family.link.name != "inverse" or bool(np.all(np.isfinite(eta)) and np.all(eta != 0.0))


def _gam_fit3_recursion(
    x: np.ndarray,
    y: np.ndarray,
    family: Family,
    penalty: np.ndarray,
    offset: np.ndarray,
    weights: np.ndarray,
) -> GeneralIRLSFit:
    """mgcv counterpart: ``gam.fit3``'s main loop (gam.fit3.r), mgcv 1.9-4, with ``get.null.coef``'s
    ``null.coef`` (mgcv.r).

    Ported: the start at ``linkfun(mustart)`` from ``family$initialize``; the penalized deviance at
    ``null.coef`` (the least squares fit of ``linkfun(mean(y))``) as the first step's yardstick; a step to a
    non-finite deviance, or outside ``validmu`` / ``valideta``, halved back towards the previous coefficients;
    a step that raises the penalized deviance by more than ``10 (0.1 + |old.pdev|) eps^.5`` halved until it
    does not; and the convergence test on the penalized deviance and its gradient.
    The weights are Newton's (Fisher's for a canonical link, where the two are the same), and Fisher's for a
    step whose penalized Hessian is not positive definite.
    Differences: the normal equations by Cholesky, not ``pls_fit1``'s pivoted QR; each evaluation of the outer
    search starts here afresh, not from the last accepted coefficients; the change in the penalized deviance
    is tested at the plain recursion's 1e-10, tighter than ``control$epsilon`` (1e-8, ``newton``'s ``conv.tol
    / 100``), which the gradient is tested at; and ``scale`` is 1 in both tests.

    Raises:
        HgamComputationError: no valid start, no finite step, or no convergence in
            ``gam.control()$maxit`` iterations.
    """
    link = family.link
    label = f"Penalized IRLS ({family.name}/{link.name})"
    null_coef = np.linalg.lstsq(x, linkfun(family, np.full_like(y, np.mean(y))), rcond=None)[0]
    null_eta = offset + x @ null_coef

    def penalized_deviance(coef: np.ndarray, mu: np.ndarray) -> float:
        with np.errstate(over="ignore", invalid="ignore"):
            return family.deviance(y, mu, weights) + float(coef @ penalty @ coef)

    coef_old, eta_old = null_coef, null_eta
    pdev_old = penalized_deviance(null_coef, link.linkinv(null_eta))
    eta = linkfun(family, initial_mu(family, y, weights))
    mu = link.linkinv(eta)
    shrinks = 0
    while not _valid_mean(family, eta, mu):  # "shrink towards null.coef if immediately invalid"
        if shrinks == _GAM_FIT3_SHRINKS:
            raise HgamComputationError(f"{label}: no valid starting values.")
        shrinks += 1
        eta = 0.9 * eta + 0.1 * null_eta
        mu = link.linkinv(eta)

    for iteration in range(1, _GAM_FIT3_MAXIT + 1):
        deta_dmu = link.mu_eta(eta)
        fisher = weights * deta_dmu**2 / family.variance(mu)
        newton = family.observed_information_weight(y, eta, weights)  # Fisher's for a canonical link
        for irls_weights in (newton, fisher):
            # X'Wz as X'W(eta - offset) + X'(w_F (y - mu) / mu.eta), which needs no division by alpha
            lhs = x.T @ (irls_weights[:, None] * x) + penalty
            rhs = x.T @ (irls_weights * (eta - offset) + fisher * (y - mu) / deta_dmu)
            if not (np.all(np.isfinite(lhs)) and np.all(np.isfinite(rhs))):
                raise HgamComputationError(f"{label}: non-finite working weights at iteration {iteration}.")
            try:
                coef = np.asarray(cho_solve(cho_factor(lhs, lower=True), rhs), dtype=np.float64)
                break
            except (SciPyLinAlgError, np.linalg.LinAlgError):  # "likelihood indefinite - switch to Fisher"
                coef = np.asarray(np.linalg.lstsq(lhs, rhs, rcond=None)[0], dtype=np.float64)
        eta = offset + x @ coef
        mu = link.linkinv(eta)
        pdev = penalized_deviance(coef, mu)
        threshold = 10.0 * (0.1 + abs(pdev_old)) * np.sqrt(np.finfo(np.float64).eps)
        halvings = 0
        while not (np.isfinite(pdev) and _valid_mean(family, eta, mu) and pdev - pdev_old <= threshold):
            if halvings == _GAM_FIT3_HALVINGS:
                raise HgamComputationError(f"{label}: step halving failed at iteration {iteration}.")
            halvings += 1
            coef = 0.5 * (coef + coef_old)
            eta = 0.5 * (eta + eta_old)
            mu = link.linkinv(eta)
            pdev = penalized_deviance(coef, mu)
        if abs(pdev - pdev_old) < _IRLS_TOL * (1.0 + abs(pdev)):
            gradient = 2.0 * (lhs @ coef - rhs)
            if np.max(np.abs(gradient)) <= _GAM_FIT3_EPSILON * (1.0 + abs(pdev)):
                return GeneralIRLSFit(coef=coef, eta=eta, mu=mu, n_iter=iteration)
        coef_old, eta_old, pdev_old = coef, eta, pdev
    raise HgamComputationError(
        f"{label} did not converge in {_GAM_FIT3_MAXIT} iterations (penalized deviance {pdev_old:.6g})."
    )


def effective_degrees_of_freedom(
    x: np.ndarray,
    family: Family,
    eta: np.ndarray,
    mu: np.ndarray,
    penalty: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    """``tr(F)`` at the converged fit — Anchor 4's EDF definition
    (``experience_gam_penalized.fit``'s own ``edf_total = trace(hat)``,
    verified against ``mgcv``'s ``sum(m$edf)`` to 7.2e-13, ADR-189 amendment 1),
    generalized from the Poisson-only IRLS weight to an arbitrary
    :class:`Family`.

    ``F = (XᵀWX + S)⁻¹XᵀWX`` at the final IRLS working weights ``W``. At
    ``penalty = 0`` with full column rank ``X``, ``F`` is the identity and
    ``tr(F) == p`` exactly — the closed-form check
    ``tests.test_analytics.test_gam_fit`` uses before trusting this on a
    penalized case.
    """
    n = mu.shape[0]
    weights = np.ones(n, dtype=np.float64) if weights is None else weights
    deta_dmu = family.link.mu_eta(eta)
    irls_weights = weights * deta_dmu**2 / family.variance(mu)
    xtwx = x.T @ (irls_weights[:, None] * x)
    try:
        inv = np.linalg.inv(xtwx + penalty)
    except np.linalg.LinAlgError as exc:  # pragma: no cover - singular design
        raise HgamComputationError("Normal equations are singular at edf time.") from exc
    hat = inv @ xtwx
    return float(np.trace(hat))


def pearson_dispersion(
    y: np.ndarray, mu: np.ndarray, weights: np.ndarray, family: Family, edf: float
) -> float:
    """The Pearson-residual dispersion estimate ``mgcv`` uses for
    ``family$dispersion_estimated`` families (quasi-Poisson here): ``phi = sum(w
    * (y - mu)^2 / V(mu)) / (n - edf)``.

    For a fixed-dispersion family (Poisson, binomial) this is diagnostic only —
    ``mgcv`` holds the scale at 1 regardless of what this returns, matching
    ``m$scale.estimated == FALSE`` — so callers should read
    :attr:`~hgam.engine.gam_family.Family.dispersion_fixed` to decide
    whether the fitted scale is ``1.0`` or this value.
    """
    n = y.shape[0]
    dof_resid = max(n - edf, 1.0)
    pearson_sq = weights * (y - mu) ** 2 / family.variance(mu)
    return float(np.sum(pearson_sq) / dof_resid)
