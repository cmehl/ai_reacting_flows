"""
Weights of the training loss based on the increments of the species (learning.loss_weighting_p, loss_weighting_eps,
loss_weighting_q, loss_weighting_min_count, loss_weighting_per_species), and solver-like weights based on the mass
fractions (learning.loss_weighting_Y_star, solver_weights).

WORK IN PROGRESS: these weights have not yet improved the tests of the networks (0D ignition, burnt gases). The
options and their defaults may still change.

With output_omegas and log_transform_Y: 1, the target of species k at point i is the increment
omega_ik = ln Y_k(t+dt) - ln Y_k(t) [-], scaled by the standard deviation sigma_k of the cluster. If all species of a
point have the same relative error e_i, the MSE loss of the point is e_i^2 Omega_i^2, with the norm of the scaled increments

    Omega_i^2 = sum_k (omega_ik / sigma_k)^2

For the same relative error, points with small increments (burnt gases) count much less than points with large ones
(reaction zone), and bins of Omega with many points count more than rare ones. The weights, one per point (same for
all its species),

    w_i = (Omega_i + eps)^(-p) * max(N_bin(i), min_count)^(-q) / mean_train(...)

correct both: p = 0 is the usual loss, p = 1 gives the same gradient drive (sum of w_i ||r_i||) to the same relative
error, p = 2 the same loss (relative error above eps, absolute error below); N_bin(i) is the number
of training points in the bin of log10(max(Omega_i, eps)) of point i, q = 1 gives each bin the same share of points,
as an undersampling on Omega (LearningDatabase.undersample_Omega) without discarding points. eps [-] is in units of
sigma_k; min_count bounds the weights of rare bins. Weights are normalized to a mean of 1 on the training points.

With loss_weighting_per_species, one weight per point and per species (species_increment_weights): the same formula
with |omega_ik| / sigma_k instead of Omega_i, bins and normalization (mean 1) per species. It prices the relative error
of each species on its own increment, without the assumption of the same relative error for all species of a point.
See docs/theory.md (Loss weighting).
"""

import numpy as np

import ai_reacting_flows.tools.utilities as utils

# Floor of Omega before its logarithm, only avoids log(0) [-]
OMEGA_FLOOR = 1.0e-12


def increment_norm(omega, sigma):
    """Norm Omega [-] (n_points) of the increments omega (n_points, n_species) scaled by their standard deviations
    sigma (n_species): sqrt(sum_k (omega_k / sigma_k)^2). The mean of the increments is not removed: Omega = 0 means
    no change of the state."""

    return np.sqrt(np.sum((omega / sigma)**2, axis=1))


def increment_weights(Omega, p, eps, q=0.0, min_count=1, ref=None):
    """Loss weights (n_points), and the reference of the training points used (dict: bin edges and numbers of
    points of log10(Omega), mean of the weights before normalization).

    Omega: norm of the scaled increments of each point (increment_norm) (n_points)
    p [-], eps [-]: exponent and floor of the increment factor
    q [-], min_count: exponent of the density factor, and floor of the numbers of points per bin
    ref: reference of the training points, None to compute it (training points)
    """

    log_Omega = np.log10(np.maximum(Omega, eps))

    # Bins of log10(Omega) of the training points (Freedman-Diaconis width, as undersample_1D)
    if ref is None:
        binwidth = utils.smart_binwidth(log_Omega)
        edges = np.arange(log_Omega.min(), log_Omega.max() + binwidth, binwidth)
        counts, _ = np.histogram(log_Omega, bins=edges)
        ref = {"edges": edges, "counts": counts}

    # Number of training points in the bin of each point (points outside the bins: first or last bin)
    i_bin = np.clip(np.digitize(log_Omega, ref["edges"][1:-1]), 0, len(ref["counts"]) - 1)
    N_bin = np.maximum(ref["counts"][i_bin], min_count)

    w = (Omega + eps) ** (-p) * N_bin.astype(float) ** (-q)

    # Normalization: mean 1 on the training points
    if "mean" not in ref:
        ref["mean"] = np.mean(w)

    return w / ref["mean"], ref


def species_increment_weights(omega, sigma, p, eps, q=0.0, min_count=1, refs=None):
    """Loss weights (n_points, n_species), one per point and per species, and the references of the training points
    (list, one per species, as increment_weights).

    Weights of species k: increment_weights of |omega_k| / sigma_k, so (|omega_ik| / sigma_k + eps)^(-p) times the
    density factor of the bins of species k, normalized to a mean of 1 on the training points of species k.

    omega: increments of ln Y_k [-] (n_points, n_species), sigma: their standard deviations [-] (n_species)
    p [-], eps [-] (units of sigma_k), q [-], min_count: as increment_weights
    refs: references of the training points, None to compute them (training points)
    """

    n_species = omega.shape[1]
    if refs is None:
        refs = [None] * n_species

    w = np.empty_like(omega)
    for k in range(n_species):
        w[:, k], refs[k] = increment_weights(np.abs(omega[:, k]) / sigma[k], p, eps, q, min_count, refs[k])

    return w, refs


def solver_weights(Y, sigma, Y_star, density=None, ref=None, trace_only=False):
    """Loss weights (n_points, n_species) of the solver-like error (learning.loss_weighting_Y_star), and the reference of
    the training points used (dict: mean of the weights before normalization).

    The loss is the error of an integrator as CVODE measures it, with the same relative tolerance for all species and
    an absolute tolerance atol = rtol Y_star: (delta Y_k / (Y_k + Y_star))^2. With increments of ln Y as outputs,
    scaled by sigma_k, delta Y_k ~ Y_k sigma_k delta u_k, so the weight of the squared scaled error delta u_k is

        w_ik = (sigma_k Y_ik / (Y_ik + Y_star))^2

    Relative error on Y_k for Y_ik >> Y_star (same tolerance for all species), absolute error for Y_ik << Y_star
    (weight -> 0: trace species no longer count).

    With trace_only (learning.loss_weighting_trace_only), sigma_k is dropped: w_ik = (Y_ik / (Y_ik + Y_star))^2. The
    usual loss is kept for the species present (weight 1 on the scaled error, i.e. error relative to the increments of
    the species), only the traces are switched off. Optionally multiplied by the density factor of each point
    (increment_weights with p = 0: max(N_bin(i), min_count)^(-q), from loss_weighting_q). Normalized to a mean of 1
    over all points and species of the training set (one mean, so that the balance between species is kept). See
    docs/theory.md (Solver-like loss).

    Y: reference mass fractions at t+dt [-] (n_points, n_species), sigma: standard deviations of the scaled outputs
    [-] (n_species), Y_star [-]: mass fraction below which the error becomes absolute (Cantera defaults:
    atol / rtol = 1e-15 / 1e-9 = 1e-6), density: density factors [-] (n_points, 1), None for none, ref: reference of
    the training points, None to compute it (training points), trace_only: drop sigma_k (see above)
    """

    # Traces switched off, usual loss for the species present
    if trace_only:
        w = (Y / (Y + Y_star))**2

    # Error of the solver: relative error on Y_k, same tolerance for all species
    else:
        w = (sigma * Y / (Y + Y_star))**2

    # Density factor of loss_weighting_q (same for all species of a point)
    if density is not None:
        w = w * density

    # Normalization: mean 1 on the training points
    if ref is None:
        ref = {"mean": np.mean(w)}

    return w / ref["mean"], ref


def Omega_decades(Omega):
    """Decade of each point, floor(log10(Omega)) (n_points), Omega [-] floored at OMEGA_FLOOR."""

    return np.floor(np.log10(np.maximum(Omega, OMEGA_FLOOR))).astype(int)


def error_per_decade(Omega, err, w=None):
    """Errors per decade of Omega, list of (decade, number of points, median of err, median of err / Omega, share of the
    weighted loss, relative error of the decade e_decade).

    Omega [-] (n_points): norm of the scaled increments (increment_norm), err [-] (n_points): norm of the error of the
    scaled network outputs, in the same units, w [-] (n_points): loss weights (None: weights 1). The error levels off at
    small Omega: this plateau is the error the network can reach, which gives the order of magnitude of
    loss_weighting_eps. Share of the loss: sum of w err^2 of the decade over all points. Relative error of the decade:
    e_decade = sqrt(sum err^2 / sum Omega^2), so that the unweighted loss of the decade is e_decade^2 sum Omega^2 (mean
    of the relative errors err / Omega weighted by Omega^2: points with Omega close to 0 count little).
    """

    if w is None:
        w = np.ones_like(err)

    Omega_floored = np.maximum(Omega, OMEGA_FLOOR)
    decades = Omega_decades(Omega)

    total_loss = np.sum(w * err**2)

    rows = []
    for decade in np.unique(decades):
        in_decade = decades == decade
        rows.append((int(decade), int(in_decade.sum()), float(np.median(err[in_decade])),
                     float(np.median(err[in_decade] / Omega_floored[in_decade])),
                     float(np.sum(w[in_decade] * err[in_decade]**2) / total_loss),
                     float(np.sqrt(np.sum(err[in_decade]**2) / np.sum(Omega_floored[in_decade]**2)))))

    return rows


def effective_fraction(w):
    """Effective fraction of points of weights w [-]: (sum w)^2 / (n sum w^2), 1 for equal weights."""

    return float(np.sum(w)**2 / (w.size * np.sum(w**2)))
