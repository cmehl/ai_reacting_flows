"""
Diagnostics of the balance of the training (learning.omega_diagnostics_epochs, with output_omegas: true): errors of
the validation points per decade of the norm Omega of their scaled increments, and shares of the points, of the loss
and of its gradient per decade of Omega and per bin of progress variable c.

Called by NN_manager.train_model at the selected epochs and for the model kept after training. Outputs, with the tag of
the epoch at the end of the names:
    - training/cluster_<i>/: Omega_points, Omega_absolute_error, Omega_relative_error;
    - training/cluster_<i>/shares/: Omega_loss_share, loss_share_progvar, gradient_share_<Omega|progvar>,
      gradient_cosines_<Omega|progvar>;
    - log lines ERROR_VS_OMEGA, GRADIENT_VS_OMEGA, GRADIENT_VS_PROGVAR.

See tools/loss_weighting.py (Omega, errors per decade), tools/gradient_shares.py (gradients per bin) and docs/theory.md
(Loss weighting, balance of the training).
"""

import os

import numpy as np
import matplotlib.pyplot as plt
import torch

import ai_reacting_flows.tools.transforms as transforms
from ai_reacting_flows.tools.loss_weighting import increment_norm, error_per_decade, Omega_decades
from ai_reacting_flows.tools.gradient_shares import bin_gradients

# Number of bins of progress variable, over the range of c of the cluster
N_PROGVAR_BINS = 20


def increment_diagnostics(folder, log, i_cluster, model, X_val, Y_val, Yscaler_mean, Yscaler_std, W_val, progvar, tag):
    """All the diagnostics of one model, for outputs that are increments.

    folder: training/cluster_<i> of the model, log: function writing a line in the training log
    X_val, Y_val: scaled inputs and outputs of the validation points (tensors), Yscaler_mean, Yscaler_std: scalers of
    the outputs (tensors), W_val: loss weights (n, 1) or (n, n_species), None for the usual loss
    progvar: progress variable [-] of the validation points (n), None if not stored in training_data.h5
    tag: epoch of the model, in the log lines and the names of the plots (e.g. epoch00100, or best_epoch00480)
    """

    os.makedirs(f"{folder}/shares", exist_ok=True)

    # Error of the network output, in units of the standard deviations of the outputs
    model.eval()
    with torch.no_grad():
        r = model(X_val) - Y_val
    model.train()
    err = torch.linalg.norm(r, dim=1).cpu().numpy()

    std = Yscaler_std.cpu().numpy()
    omega = transforms.unscale(Y_val.cpu().numpy(), Yscaler_mean.cpu().numpy(), std)

    # Weight of each point in the shares of the loss: w err^2 = sum_k w_k r_k^2 (one weight per species or per point)
    w = None
    if W_val is not None:
        w = torch.sum(W_val * r**2, dim=1).cpu().numpy() / np.maximum(err**2, np.finfo(float).tiny)

    # Errors per decade of Omega
    Omega = increment_norm(omega, std)
    rows = error_per_decade(Omega, err, w)
    log_error_per_decade(log, i_cluster, err, rows, tag)
    plot_error_vs_Omega(folder, rows, tag)

    # Gradients of the loss per decade of Omega
    decades = Omega_decades(Omega)
    gradient_shares(folder, log, i_cluster, model, X_val, Y_val, W_val, decades,
                    {d: str(d) for d in np.unique(decades)}, "Omega", tag)

    # Shares of points, of the loss and of its gradient per bin of progress variable
    if progvar is not None:
        bins_c, edges = progvar_bins(progvar)
        loss = err**2 if w is None else w * err**2
        plot_loss_share_vs_progvar(folder, bins_c, edges, loss, tag)
        gradient_shares(folder, log, i_cluster, model, X_val, Y_val, W_val, bins_c,
                        {j: f"{0.5 * (edges[j] + edges[j + 1]):.3g}" for j in range(N_PROGVAR_BINS)}, "progvar", tag)


def log_error_per_decade(log, i_cluster, err, rows, tag):
    """Lines ERROR_VS_OMEGA (printed and in the training log): median error of all points, and per decade of Omega
    (rows of error_per_decade)."""

    msg = f"ERROR_VS_OMEGA cluster={i_cluster}, {tag}, median_error={np.median(err):.3e}"
    print(f"    >> {msg}")
    log(msg)

    for decade, n_points, median_err, median_ratio, loss_share, e_decade in rows:
        msg = (f"ERROR_VS_OMEGA cluster={i_cluster}, {tag}, log10_Omega={decade}, n={n_points}, "
               f"median_error={median_err:.3e}, median_error_over_Omega={median_ratio:.3e}, e_decade={e_decade:.3e}, "
               f"loss_share={loss_share:.3f}")
        print(f"    >> {msg}")
        log(msg)


def progvar_bins(progvar):
    """Bin of each point (n) among N_PROGVAR_BINS equal bins of progress variable c [-] (clipped to [0, 1]) over the
    range of c of the points, and the edges of the bins (N_PROGVAR_BINS + 1)."""

    c = np.clip(progvar, 0.0, 1.0)
    edges = np.linspace(c.min(), c.max(), N_PROGVAR_BINS + 1)
    bins_c = np.clip(np.searchsorted(edges, c, side="right") - 1, 0, N_PROGVAR_BINS - 1)

    return bins_c, edges


def plot_error_vs_Omega(folder, rows, tag):
    """Plots per decade of Omega (rows of error_per_decade), in folder: numbers of points (Omega_points_<tag>.png),
    shares of points and of the loss (shares/Omega_loss_share_<tag>.png), median absolute error, in units of the
    standard deviations of the outputs (Omega_absolute_error_<tag>.png), median relative error and relative error of
    the decade e_decade (Omega_relative_error_<tag>.png)."""

    decades, n_points, median_err, median_ratio, loss_share, e_decade = map(np.array, zip(*rows))
    x = np.arange(len(decades))     # One position per decade present (no gap for Omega = 0, at the floor)

    # Numbers of points
    fig, ax = plt.subplots()
    ax.bar(x, n_points, color="grey")
    ax.set_yscale("log")
    ax.set_ylabel("Validation points")
    ax.set_xticks(x, decades)
    ax.set_xlabel(r"Decade of $\log_{10}\Omega$")
    fig.tight_layout()
    fig.savefig(f"{folder}/Omega_points_{tag}.png")
    plt.close(fig)

    # Shares of points and of the loss (as trained: weighted if loss weights are used)
    fig, ax = plt.subplots()
    ax.bar(x - 0.2, n_points / n_points.sum(), 0.4, color="grey", label="Points")
    ax.bar(x + 0.2, loss_share, 0.4, color="r", label="Loss")
    ax.set_yscale("log")
    ax.set_ylabel("Share [-]")
    ax.legend()
    ax.set_xticks(x, decades)
    ax.set_xlabel(r"Decade of $\log_{10}\Omega$")
    fig.tight_layout()
    fig.savefig(f"{folder}/shares/Omega_loss_share_{tag}.png")
    plt.close(fig)

    # Absolute error of each decade: its plateau at small Omega is the error the network can reach
    fig, ax = plt.subplots()
    ax.plot(x, median_err, color="k", marker="o")
    ax.set_yscale("log")
    ax.set_ylabel(r"Median of $\|r\|$ [-] (units of $\sigma_k$)")
    ax.set_xticks(x, decades)
    ax.set_xlabel(r"Decade of $\log_{10}\Omega$")
    fig.tight_layout()
    fig.savefig(f"{folder}/Omega_absolute_error_{tag}.png")
    plt.close(fig)

    # Relative error of each decade
    fig, ax = plt.subplots()
    ax.plot(x, median_ratio, color="b", marker="o", label=r"Median of $\|r\|\,/\,\Omega$")
    ax.plot(x, e_decade, color="r", marker="s", label=r"$e_{decade} = \sqrt{\sum \|r\|^2 / \sum \Omega^2}$")
    ax.axhline(1.0, ls="--", color="k")
    ax.set_yscale("log")
    ax.set_ylabel("Relative error [-]")
    ax.legend()
    ax.set_xticks(x, decades)
    ax.set_xlabel(r"Decade of $\log_{10}\Omega$")
    fig.tight_layout()
    fig.savefig(f"{folder}/Omega_relative_error_{tag}.png")
    plt.close(fig)


def plot_loss_share_vs_progvar(folder, bins_c, edges, loss, tag):
    """Shares of the validation points and of their loss (as trained: weighted if loss weights are used) per bin of
    progress variable (progvar_bins), in shares/loss_share_progvar_<tag>.png. loss: loss of each point (n), sum over
    its species of w r^2."""

    points_share = np.bincount(bins_c, minlength=N_PROGVAR_BINS)
    loss_share = np.bincount(bins_c, weights=loss, minlength=N_PROGVAR_BINS)

    fig, ax = plt.subplots()
    centers = 0.5 * (edges[1:] + edges[:-1])
    width = 0.4 * (edges[1] - edges[0])
    ax.bar(centers - width / 2, points_share / points_share.sum(), width, color="grey", label="Points")
    ax.bar(centers + width / 2, loss_share / loss_share.sum(), width, color="r", label="Loss")
    ax.set_yscale("log")
    ax.set_ylabel("Share [-]")
    ax.set_xlabel("Progress variable c [-]")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{folder}/shares/loss_share_progvar_{tag}.png")
    plt.close(fig)


def gradient_shares(folder, log, i_cluster, model, X_val, Y_val, W_val, labels, bin_names, variable, tag):
    """Log and plot the gradients of the loss of the validation points per bin (tools/gradient_shares.py), in
    shares/: shares of the points, of the loss and of the norms of the gradients, cosine of the gradient of each bin
    with the total gradient (gradient_share_<variable>_<tag>.png), cosines between bins
    (gradient_cosines_<variable>_<tag>.png). labels (n): bin of each point, bin_names: name of each bin,
    variable: Omega or progvar (log lines GRADIENT_VS_OMEGA, GRADIENT_VS_PROGVAR)."""

    bins, n_points, losses, norms, cos_total, cos_bins = bin_gradients(model, X_val, Y_val, W_val, labels)
    names = [bin_names[b] for b in bins]
    points_share = n_points / n_points.sum()
    loss_share = losses / losses.sum()
    grad_share = norms / norms.sum()

    for name, n, ls, gs, ct in zip(names, n_points, loss_share, grad_share, cos_total):
        log(f"GRADIENT_VS_{variable.upper()} cluster={i_cluster}, {tag}, bin={name}, n={n}, loss_share={ls:.3f}, "
            f"gradient_share={gs:.3f}, cos_total={ct:+.3f}")

    xlabel = r"Decade of $\log_{10}\Omega$" if variable == "Omega" else "Progress variable c [-] (bin centre)"
    x = np.arange(len(bins))

    # Shares of points, loss and gradient norms, and cosine with the total gradient
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x - 0.27, points_share, 0.27, color="grey", label="Points")
    ax.bar(x, loss_share, 0.27, color="r", label="Loss")
    ax.bar(x + 0.27, grad_share, 0.27, color="b", label=r"Gradient norm $\|g_b\|$")
    ax.set_yscale("log")
    ax.set_ylabel("Share [-]")
    ax.set_xticks(x, names, rotation=45 if variable == "progvar" else 0)
    ax.set_xlabel(xlabel)
    ax2 = ax.twinx()
    ax2.plot(x, cos_total, color="k", marker="o", label=r"$\cos(g_b, g)$")
    ax2.axhline(0.0, ls="--", color="k", lw=0.8)
    ax2.set_ylim(-1.05, 1.05)
    ax2.set_ylabel(r"Cosine with the total gradient $\cos(g_b, g)$")
    handles = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    ax.legend(handles=handles, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{folder}/shares/gradient_share_{variable}_{tag}.png")
    plt.close(fig)

    # Cosines between the gradients of the bins: < 0, bins competing for the same parameters
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cos_bins, vmin=-1.0, vmax=1.0, cmap="RdBu_r")
    ax.set_xticks(x, names, rotation=90)
    ax.set_yticks(x, names)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(xlabel)
    fig.colorbar(im, ax=ax, label=r"$\cos(g_a, g_b)$")
    fig.tight_layout()
    fig.savefig(f"{folder}/shares/gradient_cosines_{variable}_{tag}.png")
    plt.close(fig)
