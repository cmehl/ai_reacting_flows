"""
Plots of the tests of NNTesting (NN_testing.py): ANN compared to the reference (CVODE).
"""

import os
import re
import shutil

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LogNorm

from ai_reacting_flows.tools.loss_weighting import OMEGA_FLOOR

# Colors: reference (CVODE) in black, ANN in blue, equilibrium and thresholds in red (seaborn colorblind palette)
COLOR_REF = "k"
COLOR_ANN = sns.color_palette("colorblind")[0]
COLOR_LIMIT = sns.color_palette("colorblind")[3]

# Floor of T or Y_k before the logarithm of the changes per step (zero or negative ANN mass fractions)
LOG_FLOOR = 1.0e-30

# Changes per step of ln x plotted on a linear scale below this value, on a log scale above [-]
LOG_CHANGE_LINTHRESH = 1.0e-8


def set_paper_style():
    """Seaborn style of the figures, for a scientific paper: white background with ticks inside, no top and right
    axes, no legend frame, colorblind palette, PNG at 400 dpi.

    Called by each plot function: other modules of the package set their own seaborn style when imported.
    """

    sns.set_theme(context="paper", style="ticks", palette="colorblind", font_scale=1.4,
                  rc={"figure.figsize": (6.4, 4.8), "lines.linewidth": 2.0, "legend.frameon": False,
                      "axes.spines.top": False, "axes.spines.right": False,
                      "xtick.direction": "in", "ytick.direction": "in",
                      "savefig.dpi": 400, "savefig.bbox": "tight"})


def species_math(spec):
    """Species name for math text, numbers as subscripts: H2O -> \\mathrm{H_{2}O}."""

    return r"\mathrm{" + re.sub(r"(\d+)", r"_{\1}", spec) + "}"


def new_folder(folder):
    """Create folder, removing it first if it exists."""

    if os.path.isdir(folder):
        shutil.rmtree(folder)
    os.makedirs(folder)


def plot_0D_case(result, folder, spec_to_plot, species_names, remove_N2, eps=None, drift_species=()):
    """Plots of a 0D reactor case (result of NNTesting._run_0D_case) in folder.

    Temperature [K] and mass fractions [-] of spec_to_plot versus time [ms] for CVODE and ANN,
    sum of the ANN mass fractions, and ANN element mass fractions (C, H, O, N).
    If the stability steps were run (stability_factor > 0), temperature [K] until their end, ANN and CVODE continued,
    with the HP equilibrium temperature of the initial mixture (Temperature_stability.png), and the same for the mass
    fractions [-] of drift_species (Y<species>_stability.png).
    Changes per step ln T(t+dt) - ln T(t) and ln Y_k(t+dt) - ln Y_k(t) of spec_to_plot [-], until the end
    of the stability steps for the ANN, in the subfolder log_changes (see plot_0D_log_changes).
    log10 of the norm Omega of the scaled increments of each step, CVODE and ANN (log10_Omega.png, see plot_log_Omega),
    with the floor eps [-] of the loss weights of the model (None: not drawn).
    species_names: names of the columns 1: of the states (all species of the mechanism).
    """

    set_paper_style()

    time_vect = result["time_vect"]
    states_cvode = result["states_ref"]
    states_ann = result["states_ann"]
    sumYs = result["sumYs"]
    atomic_cons = result["atomic_cons"]

    new_folder(folder)

    # Temperature
    fig, ax = plt.subplots(1, 1)
    ax.plot(time_vect, states_cvode[:,0], ls="--", color=COLOR_REF, label="CVODE")
    ax.plot(time_vect, states_ann[:,0], ls="-", color=COLOR_ANN, lw=1.5, marker="o", ms=3, label="ANN")
    ax.set_xlabel('$t$ [ms]')
    ax.set_ylabel('$T$ [K]')
    ax.legend()
    fig.tight_layout()

    fig.savefig(folder +  "/Temperature.png")

    # ANN states and times [ms] until the end of the stability steps (ANN alone after equilibrium)
    time_ann = time_vect
    states_ann_all = states_ann
    if result["states_stability"] is not None:
        dt_ms = time_vect[1] - time_vect[0]
        time_stability = time_vect[-1] + dt_ms * np.arange(1, len(result["states_stability"]) + 1)
        time_ann = np.concatenate([time_vect, time_stability])
        states_ann_all = np.concatenate([states_ann, result["states_stability"]])

    # Temperature and mass fractions of drift_species until the end of the stability steps, CVODE continued
    if result["states_stability"] is not None:
        time_cvode = np.concatenate([time_vect, time_stability[:len(result["states_cvode_stability"])]])
        states_cvode_all = np.concatenate([states_cvode, result["states_cvode_stability"]])

        fig, ax = plt.subplots(1, 1)
        ax.plot(time_cvode, states_cvode_all[:,0], ls="--", color=COLOR_REF, label="CVODE")
        ax.plot(time_ann, states_ann_all[:,0], ls="-", color=COLOR_ANN, lw=1.5, label="ANN")
        ax.axhline(result["T_eq"], ls=":", color=COLOR_LIMIT, lw=1.5, label="Equilibrium (HP)")
        ax.axvline(time_vect[-1], ls=":", color="grey", lw=1)
        ax.set_xlabel('$t$ [ms]')
        ax.set_ylabel('$T$ [K]')
        ax.legend()
        fig.tight_layout()

        fig.savefig(folder +  "/Temperature_stability.png")

        for spec in drift_species:
            j = species_names.index(spec) + 1

            fig, ax = plt.subplots(1, 1)
            ax.plot(time_cvode, states_cvode_all[:,j], ls="--", color=COLOR_REF, label="CVODE")
            ax.plot(time_ann, states_ann_all[:,j], ls="-", color=COLOR_ANN, lw=1.5, label="ANN")
            ax.axvline(time_vect[-1], ls=":", color="grey", lw=1)
            ax.set_xlabel('$t$ [ms]')
            ax.set_ylabel("$Y_{" + species_math(spec) + "}$ [-]")
            ax.legend()
            fig.tight_layout()

            fig.savefig(folder + f"/Y{spec}_stability.png")

    # Changes per step of ln T and ln Y_k, in the subfolder log_changes
    log_changes_folder = folder + "/log_changes"
    os.makedirs(log_changes_folder)
    plot_0D_log_changes(time_vect, states_cvode[:,0], time_ann, states_ann_all[:,0], '$T$', log_changes_folder + "/dlnT.png")
    for spec in spec_to_plot:
        j = species_names.index(spec) + 1
        plot_0D_log_changes(time_vect, states_cvode[:,j], time_ann, states_ann_all[:,j], "$Y_{" + species_math(spec) + "}$", log_changes_folder + f"/dlnY{spec}.png")

    # Norm Omega of the scaled increments of each step, plotted at t+dt
    plot_log_Omega(time_vect[1:], result["Omega_norm_ref"], time_ann[1:], result["Omega_norm_ann"], eps,
                   '$t$ [ms]', folder + "/log10_Omega.png")

    # Mass fractions
    for spec in spec_to_plot:
        j = species_names.index(spec) + 1

        fig, ax = plt.subplots(1, 1)
        ax.plot(time_vect, states_cvode[:,j], ls="--", color=COLOR_REF, label="CVODE")
        ax.plot(time_vect, states_ann[:,j], ls="-", color=COLOR_ANN, lw=1.5, marker="o", ms=3, label="ANN")
        ax.set_xlabel('$t$ [ms]')
        ax.set_ylabel("$Y_{" + species_math(spec) + "}$ [-]")
        if spec=="N2" and remove_N2: #because N2 is often constant
            ax.set_ylim([states_cvode[0,j]*0.95, states_cvode[0,j]*1.05])
        ax.legend()
        fig.tight_layout()

        fig.savefig(folder + f"/Y{spec}.png")

    # Mass conservation
    fig2, ax2 = plt.subplots(1, 1)
    ax2.plot(time_vect, sumYs, ls="-", color=COLOR_ANN)
    ax2.plot(time_vect, np.ones(len(time_vect)), ls="--", color=COLOR_REF)
    ax2.plot(time_vect, np.ones(len(time_vect))+0.01, ls=":", color="grey")
    ax2.plot(time_vect, np.ones(len(time_vect))-0.01, ls=":", color="grey")
    ax2.set_xlabel('$t$ [ms]')
    ax2.set_ylabel(r'$\sum_{k} Y_k$ [-]')
    ax2.set_ylim([0.95,1.05])
    fig2.tight_layout()

    fig2.savefig(folder + "/SumYs.png")

    # Atomic conservation
    fig3, axs3 = plt.subplots(2, 2, figsize=(8.0, 6.0))

    ratio_scale_down = 0.9
    ratio_scale_up = 1.1

    axs3[0,0].plot(time_vect, atomic_cons[:,0], color=COLOR_ANN)
    axs3[0,0].set_ylabel('$Y_C$ [-]')
    axs3[0,0].set_ylim([atomic_cons[0,0]*ratio_scale_down,atomic_cons[0,0]*ratio_scale_up])
    axs3[0,0].xaxis.set_major_formatter(plt.NullFormatter())

    axs3[0,1].plot(time_vect, atomic_cons[:,1], color=COLOR_ANN)
    axs3[0,1].set_ylabel('$Y_H$ [-]')
    axs3[0,1].set_ylim([atomic_cons[0,1]*ratio_scale_down,atomic_cons[0,1]*ratio_scale_up])
    axs3[0,1].xaxis.set_major_formatter(plt.NullFormatter())

    axs3[1,0].plot(time_vect, atomic_cons[:,2], color=COLOR_ANN)
    axs3[1,0].set_xlabel('$t$ [ms]')
    axs3[1,0].set_ylabel('$Y_O$ [-]')
    axs3[1,0].set_ylim([atomic_cons[0,2]*ratio_scale_down,atomic_cons[0,2]*ratio_scale_up])

    axs3[1,1].plot(time_vect, atomic_cons[:,3], color=COLOR_ANN)
    axs3[1,1].set_xlabel('$t$ [ms]')
    axs3[1,1].set_ylabel('$Y_N$ [-]')
    axs3[1,1].set_ylim([atomic_cons[0,3]*ratio_scale_down,atomic_cons[0,3]*ratio_scale_up])

    fig3.tight_layout()
    fig3.savefig(folder + "/AtomCons.png")


def plot_0D_failed_temperature(failed_0D, nb_clusters, message, folder):
    """Temperature [K] versus time [ms] of a failed 0D case (NNTesting.failed_0D: temperatures of each step, cluster
    of each ANN step and time step [ms]), CVODE and ANN until the failure, in folder/Temperature_failed.png, with the
    error message as title. The cluster of each ANN step (at its start time) is on a second axis, in transparent grey
    (as plot_clusters: -1 no chemistry, -2 CVODE).

    The y-axis is the CVODE range with a margin of 20 % of it (at least 50 K): the diverging ANN temperatures leave
    the frame.
    """

    set_paper_style()

    T_ref = np.array(failed_0D["T_cvode"], dtype=float)
    T_ann = np.array(failed_0D["T_ann"], dtype=float)

    # Times [ms]: steps of dt from 0 (ANN beyond the CVODE end in the stability steps)
    time_ref = failed_0D["dt"] * np.arange(len(T_ref))
    time_ann = failed_0D["dt"] * np.arange(len(T_ann))

    new_folder(folder)

    fig, ax = plt.subplots(1, 1)
    ax.plot(time_ref, T_ref, ls="--", color=COLOR_REF, label="CVODE")
    ax.plot(time_ann, T_ann, ls="-", color=COLOR_ANN, lw=1.5, marker="o", ms=3, label="ANN")
    ax.plot(time_ann[-1], T_ann[-1], marker="X", ms=10, color=COLOR_LIMIT, ls="none", label="Last ANN state")

    margin = max(0.2 * (T_ref.max() - T_ref.min()), 50.0)
    ax.set_ylim(T_ref.min() - margin, T_ref.max() + margin)

    ax.set_xlabel('$t$ [ms]')
    ax.set_ylabel('$T$ [K]')
    ax.set_title(message[:120], fontsize=8)
    ax.legend()

    # Cluster of each ANN step, at the start of the step
    clusters = failed_0D["clusters"]
    ax_c = ax.twinx()
    ax_c.plot(time_ann[:len(clusters)], clusters, ls="none", marker="o", ms=3, color="grey", alpha=0.4)
    ax_c.set_yticks(range(-2, nb_clusters))
    ax_c.set_yticklabels(["CVODE", "none"] + [str(i) for i in range(nb_clusters)])
    ax_c.set_ylim(-2.5, nb_clusters - 0.5)
    ax_c.set_ylabel("Cluster", color="grey")
    ax_c.tick_params(axis="y", colors="grey")
    ax_c.spines["right"].set_visible(True)

    fig.tight_layout()

    fig.savefig(folder + "/Temperature_failed.png")


def plot_1D_reaction_rates(grid, Omega_exact, Omega_ann, spec_to_plot, species_names, folder, x_window=None):
    """Reaction rates [1/s] of spec_to_plot along the 1D flame grid [m], exact (CVODE) and ANN, in folder.

    Omega_exact, Omega_ann: (n_species, n_points), rows in the order of species_names.
    x_window: optional [x_min, x_max] [m] of the plots, full grid if None.
    """

    set_paper_style()

    new_folder(folder)

    for spec in spec_to_plot:
        k = species_names.index(spec)

        fig, ax = plt.subplots(1, 1)
        ax.plot(grid, Omega_exact[k,:], ls="--", color=COLOR_REF, label="CVODE")
        ax.plot(grid, Omega_ann[k,:], ls="-", color=COLOR_ANN, lw=1.5, label="ANN")
        ax.set_xlabel('$x$ [m]')
        ax.set_ylabel(r"$\dot{\omega}_{" + species_math(spec) + "}$ [1/s]")
        if x_window is not None:
            ax.set_xlim(x_window)
        ax.legend()
        fig.tight_layout()

        fig.savefig(folder + f"/Y{spec}.png")


def plot_0D_log_changes(time_cvode, x_cvode, time_ann, x_ann, label, file_name):
    """Change per step ln x(t+dt) - ln x(t) [-] of a variable x (T [K] or Y_k [-]) versus time [ms], CVODE and ANN.

    Plotted at t+dt. x is floored at LOG_FLOOR before the logarithm (zero or negative mass fractions).
    Symmetric log scale: the changes span orders of magnitude between the ignition and the burnt gases,
    linear within +-LOG_CHANGE_LINTHRESH. A vertical line marks the end of the CVODE simulation (start
    of the stability steps if the ANN is longer).
    """

    set_paper_style()

    dlnx_cvode = np.diff(np.log(np.maximum(x_cvode, LOG_FLOOR)))
    dlnx_ann = np.diff(np.log(np.maximum(x_ann, LOG_FLOOR)))

    fig, ax = plt.subplots(1, 1)
    ax.plot(time_cvode[1:], dlnx_cvode, ls="--", color=COLOR_REF, label="CVODE")
    ax.plot(time_ann[1:], dlnx_ann, ls="-", color=COLOR_ANN, lw=1.5, label="ANN")
    ax.axhline(0.0, ls="-", color="grey", lw=0.5)
    ax.axvline(time_cvode[-1], ls=":", color="grey", lw=1)
    ax.set_yscale("symlog", linthresh=LOG_CHANGE_LINTHRESH)
    ax.set_xlabel('$t$ [ms]')
    ax.set_ylabel(r'$\Delta \ln$ ' + label + ' per step [-]')
    ax.legend()
    fig.tight_layout()

    fig.savefig(file_name)


def plot_log_Omega(x_ref, Omega_ref, x_ann, Omega_ann, eps, xlabel, file_name, x_window=None):
    """log10 of the norm Omega [-] of the scaled increments of the steps (see tools/loss_weighting.py) versus x
    (time [ms] of 0D reactors, position [m] of 1D flames), CVODE (x_ref, Omega_ref) and ANN (x_ann, Omega_ann).
    eps [-]: floor of the loss weights of the model, drawn as a horizontal line (None: not drawn). Omega = 0 is
    plotted at OMEGA_FLOOR. x_window: optional [x_min, x_max]."""

    set_paper_style()

    fig, ax = plt.subplots()
    ax.plot(x_ref, np.log10(np.maximum(Omega_ref, OMEGA_FLOOR)), ls="--", color=COLOR_REF, label="CVODE")
    ax.plot(x_ann, np.log10(np.maximum(Omega_ann, OMEGA_FLOOR)), ls="-", color=COLOR_ANN, lw=1.5, label="ANN")

    # Floor of the loss weights
    if eps is not None:
        ax.axhline(np.log10(eps), ls=":", color=COLOR_LIMIT, lw=1.5, label=r"$\varepsilon$")

    if x_window is not None:
        ax.set_xlim(x_window)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$\log_{10}\,\Omega$ [-]")
    ax.legend()
    fig.tight_layout()

    fig.savefig(file_name)
    plt.close(fig)


def plot_clusters(x, clusters, T, nb_clusters, xlabel, file_name, x_window=None):
    """Cluster of the network of each step or point versus x (time [ms] of 0D reactors, position [m] of 1D flames),
    with the temperature T [K] on a second axis. Cluster -1: no chemistry (1D points below T_threshold, inactive
    states), -2: chemistry by CVODE (cvode_initial_steps, hybrid fallback). x_window: optional [x_min, x_max]."""

    set_paper_style()

    fig, ax = plt.subplots()
    ax.plot(x, clusters, ls="none", marker="o", ms=3, color=COLOR_ANN)

    # One tick per value: CVODE, no chemistry, then the clusters
    ax.set_yticks(range(-2, nb_clusters))
    ax.set_yticklabels(["CVODE", "none"] + [str(i) for i in range(nb_clusters)])
    ax.set_ylim(-2.5, nb_clusters - 0.5)
    ax.set_ylabel("Cluster")
    ax.set_xlabel(xlabel)

    # Temperature, for context
    ax_T = ax.twinx()
    ax_T.plot(x, T, color="grey", lw=1)
    ax_T.set_ylabel("$T$ [K]", color="grey")
    ax_T.spines["right"].set_visible(True)

    if x_window is not None:
        ax.set_xlim(x_window)
    fig.tight_layout()

    fig.savefig(file_name)
    plt.close(fig)


def plot_validation_errors(diff, i_cluster, folder, max_points_scatter=50000):
    """Scatter plot of the validation errors diff (n_points, n_outputs) of cluster i_cluster, in folder.

    Points are randomly subsampled to max_points_scatter if larger.
    """

    set_paper_style()

    # Subsample if needed
    n_pts = diff.shape[0]
    if n_pts > max_points_scatter:
        idx = np.random.choice(n_pts, size=max_points_scatter, replace=False)
        diff_plot = diff[idx, :]
    else:
        diff_plot = diff

    fig, ax = plt.subplots(1, 1)
    # Flatten over species/output dimensions
    ax.scatter(np.arange(diff_plot.size), diff_plot.ravel(), s=1, alpha=0.5)
    ax.set_xlabel("Sample index (flattened)")
    ax.set_ylabel("Prediction error (physical units)")
    ax.set_title(f"Cluster {i_cluster} validation errors")
    fig.tight_layout()

    fig.savefig(os.path.join(folder, f"cluster_{i_cluster}_errors.png"))
    plt.close(fig)


def plot_validation_error_map(x, log_Y, error, statistic, xlabel, spec_label, error_label, file_name, gridsize=50,
                              mincnt=10):
    """Map of the errors of one network output on the validation points, in hexagonal bins of the plane
    (x, log_Y): x the progress variable c [-] or T [K], log_Y = log10 Y_k(t) of the species (spec_label, math text).

    statistic, over the errors of each bin:
    - "bias": mean (diverging colors centered on 0, limits at the 99th percentile of |bias| over the bins);
    - "scatter": standard deviation (log colors);
    - "bias_fraction": bias / RMS in [-1, 1], with RMS the root mean square (RMS^2 = bias^2 + scatter^2): +-1 for
      an error all bias, 0 for a random error (diverging colors, fixed limits [-1, 1]); its square is the share of
      the mean squared error of the bin due to the bias. A random error gives |bias / RMS| ~ 1/sqrt(mincnt).
    Bins of less than mincnt points are not shown. Saved to file_name. Returns the values of the bins shown."""

    set_paper_style()

    # Value of a bin, NaN (transparent) below mincnt points
    def bin_value(values):
        if len(values) < mincnt:
            return np.nan

        # Mean
        if statistic == "bias":
            return np.mean(values)

        # Standard deviation
        elif statistic == "scatter":
            return np.std(values)

        # Mean over root mean square (NaN for errors all zero)
        else:
            rms = np.sqrt(np.mean(np.square(values)))
            return np.mean(values) / rms if rms > 0.0 else np.nan

    fig, ax = plt.subplots()

    cmap = "viridis" if statistic == "scatter" else "RdBu_r"
    hb = ax.hexbin(x, log_Y, C=error, reduce_C_function=bin_value, gridsize=gridsize, cmap=cmap)
    values = np.asarray(hb.get_array())
    values = values[np.isfinite(values)]

    # Bias: symmetric limits
    if statistic == "bias":
        vmax = np.percentile(np.abs(values), 99) if len(values) > 0 else 1.0
        hb.set_clim(-max(vmax, LOG_FLOOR), max(vmax, LOG_FLOOR))

    # Scatter: log colors, limits from the bins shown (bins of zero scatter are not shown)
    elif statistic == "scatter":
        positive = values[values > 0.0]
        if len(positive) > 0:
            hb.set_norm(LogNorm(positive.min(), positive.max()))
        else:
            hb.set_norm(LogNorm(LOG_FLOOR, 1.0))

    # Bias fraction: fixed limits, comparable between species and models
    else:
        hb.set_clim(-1.0, 1.0)

    fig.colorbar(hb, ax=ax, label=error_label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(rf"$\log_{{10}} Y_{{{spec_label}}}(t)$ [-]")
    fig.tight_layout()
    fig.savefig(file_name)
    plt.close(fig)

    return values


def plot_hybrid_criterion(E, proxy, T, tol, proxy_label, file_name, folder, max_points_scatter=50000):
    """Scatter plot of a conservation error proxy of the hybrid ANN/CVODE model against the error E of the
    ANN step (as Fig. 12 of Mehl & Aubagnac-Karkar 2023), colored by the temperature T [K] at t.

    tol: threshold of the proxy (dashed line, with the fraction of states above it, which the hybrid model
    would compute with CVODE), None for no line. Points are randomly subsampled to max_points_scatter.
    """

    set_paper_style()

    # Subsample if needed
    idx = np.arange(len(E))
    if len(E) > max_points_scatter:
        idx = np.random.default_rng(0).choice(len(E), size=max_points_scatter, replace=False)

    fig, ax = plt.subplots()
    sc = ax.scatter(E[idx], proxy[idx], c=T[idx], s=2, cmap="plasma")
    fig.colorbar(sc, ax=ax, label="$T$ [K]")

    if tol is not None:
        ax.axhline(tol, color=COLOR_LIMIT, linestyle="--")
        ax.text(0.98, 0.98, f"tol = {tol:.1e}: {100.0 * np.mean(proxy > tol):.1f} % of states with CVODE",
                transform=ax.transAxes, ha="right", va="top", color=COLOR_LIMIT)

    ax.set_xlabel(r"Mean normalized error of the step $E$ [-]")
    ax.set_ylabel(proxy_label)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, file_name))
    plt.close(fig)


def plot_simulation_errors_by_dt(table, by_dt, case_type, folder):
    """Simulation error E_sim [-] of a series (0D or 1D) versus the time step dt [s], in
    folder/simulation_errors_<case_type>_by_dt.png.

    Left: E(dt), mean over the simulations of each dt, with its standard deviation as error bars.
    Right: box plot of the E_sim of the simulations of each dt.
    table: one row per simulation (columns dt and E_sim); by_dt: E_mean and E_std indexed by dt.
    """

    set_paper_style()

    dts = by_dt.index.to_numpy()

    fig, axs = plt.subplots(1, 2, figsize=(10, 4))

    # Mean and standard deviation per dt
    axs[0].errorbar(dts, by_dt["E_mean"], yerr=by_dt["E_std"], color=COLOR_ANN, marker="o", capsize=4)
    axs[0].set_xscale("log")
    axs[0].set_xlabel(r'$\Delta t$ [s]')
    axs[0].set_ylabel(r'$E(\Delta t)$ [-]')

    # Distribution of the simulation errors per dt
    errors_per_dt = [table.loc[table["dt"] == dt, "E_sim"].to_numpy() for dt in dts]
    axs[1].boxplot(errors_per_dt, tick_labels=[f"{dt:.1e}" for dt in dts])
    axs[1].set_xlabel(r'$\Delta t$ [s]')
    axs[1].set_ylabel(r'$E_i$ [-]')

    fig.suptitle(case_type)
    fig.tight_layout()

    fig.savefig(os.path.join(folder, f"simulation_errors_{case_type}_by_dt.png"))
    plt.close(fig)


def plot_errors_per_variable(by_dt, variables, case_type, folder):
    """Mean contribution E_<variable> [-] of each variable (T and network species) to the simulation
    error of a series, one bar per dt [s], in folder/simulation_errors_<case_type>_by_variable.png.

    by_dt: indexed by dt, with the columns of variables (E_T, E_<species>).
    """

    set_paper_style()

    dts = by_dt.index.to_numpy()
    positions = np.arange(len(variables))
    width = 0.8 / len(dts)

    fig, ax = plt.subplots(1, 1, figsize=(max(6, 0.5 * len(variables) * len(dts)), 4))

    for i, dt in enumerate(dts):
        ax.bar(positions + i * width, by_dt.loc[dt, variables], width, label=rf'$\Delta t$ = {dt:.1e} s')

    ax.set_xticks(positions + 0.5 * (len(dts) - 1) * width, [var.removeprefix("E_") for var in variables], rotation=90)
    ax.set_ylabel(r'$E_{variable}$ [-]')
    ax.set_title(case_type)
    ax.legend()
    fig.tight_layout()

    fig.savefig(os.path.join(folder, f"simulation_errors_{case_type}_by_variable.png"))
    plt.close(fig)


def plot_errors_T_phi(table, failed, case_type, folder):
    """Simulation error E_sim [-] of each case of a series in the (T0 [K], phi [-]) plane, one panel per dt [s],
    in folder/simulation_errors_<case_type>_T_phi.png. Color on a log scale; failed cases as black crosses.

    table: one row per case that ran (columns T0, phi, dt and E_sim); failed: failed cases, each with its "params".
    """

    set_paper_style()

    dts = np.unique(np.concatenate([table["dt"].to_numpy(), [case["params"]["dt"] for case in failed]]))
    norm = LogNorm(vmin=table["E_sim"].min(), vmax=table["E_sim"].max())

    fig, axs = plt.subplots(1, len(dts), figsize=(5 * len(dts) + 1, 4), squeeze=False, layout="constrained")

    for ax, dt in zip(axs[0], dts):

        # Cases that ran, colored by their error
        cases = table[table["dt"] == dt]
        points = ax.scatter(cases["T0"], cases["phi"], c=cases["E_sim"], norm=norm, cmap="viridis", s=40)

        # Failed cases
        failed_dt = [case["params"] for case in failed if case["params"]["dt"] == dt]
        if len(failed_dt) > 0:
            ax.scatter([case["T0"] for case in failed_dt], [case["phi"] for case in failed_dt],
                       marker="x", color="k", s=50, label="failed")
            ax.legend()

        ax.set_xlabel(r'$T_0$ [K]')
        ax.set_ylabel(r'$\phi$ [-]')
        ax.set_title(rf'$\Delta t$ = {dt:.1e} s')

    fig.colorbar(points, ax=axs[0].tolist(), label=r'$E_i$ [-]')
    fig.suptitle(case_type)

    fig.savefig(os.path.join(folder, f"simulation_errors_{case_type}_T_phi.png"))
    plt.close(fig)
