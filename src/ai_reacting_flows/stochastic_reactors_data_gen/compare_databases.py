"""Comparison of stochastic reactors databases (solutions.h5) with a reference, e.g. CVODE chemistry (reference) and
ANN chemistry with several models.

All the diagnostics use all_states (active particles) of each iteration; means are mass-weighted over the particles.

1. Particle-wise errors: at each iteration, RMS and maximum over the particles of the difference with the reference
   (particles matched by Particle_number). Only meaningful if the runs have the same mixing: run the other databases
   with read_mixing: true, with pairs_list.pkl (and CURL_rate_list.pkl) of the reference copied to the case folder.
2. Errors of the mean curves: for the temperature, L2 error relative to its rise, ||T - T_ref|| / ||T_ref - T_ref(0)||;
   for the species, RMS error relative to the maximum of the reference mean, rms(Y - Y_ref) / max(Y_ref).
3. Conditional means on the progress variable <var | c> over all the iterations.
4. Element conservation: relative difference of the mean element mass fractions (Y_C, Y_H, Y_O, Y_N) with the
   reference, at each iteration.

Plots (all the databases on each plot) and errors.yaml (numbers of 1, 2 and 4 for each database compared with the
reference) are written in save_folder.
"""
import os

import numpy as np
import h5py
import oyaml as yaml
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("darkgrid")

ELEMENTS = ["Y_C", "Y_H", "Y_O", "Y_N"]


def mean_evolution(stoch_dtb_folder, variables, nb_bins_progvar):
    """Mean curves and conditional means on the progress variable of a database.

    Returns:
    - time [s], array of size nb_iterations;
    - dict {variable: mean at each iteration} for variables and the element mass fractions (Temperature in K,
      mass fractions [-]);
    - dict {variable: <variable | c> in each of the nb_bins_progvar bins of c in [0, 1]} (NaN in empty bins).
    """

    bins = np.linspace(0.0, 1.0, nb_bins_progvar + 1)

    with h5py.File(stoch_dtb_folder + "/solutions.h5", "r") as f:

        nb_iterations = len(f.keys())
        cols = list(f["ITERATION_00000/all_states"].attrs["cols"])

        time = np.empty(nb_iterations)
        means = {var: np.empty(nb_iterations) for var in variables + ELEMENTS}
        cond_sums = {var: np.zeros(nb_bins_progvar) for var in variables}
        cond_mass = np.zeros(nb_bins_progvar)

        for i in range(nb_iterations):

            data = f[f"ITERATION_{i:05d}/all_states"][()]
            mass = data[:, cols.index("Mass")]

            # Mean curves
            time[i] = data[0, cols.index("Time")]
            for var in variables + ELEMENTS:
                means[var][i] = np.average(data[:, cols.index(var)], weights=mass)

            # Sums of the conditional means (c slightly outside [0, 1] put in the first or last bin)
            progvar = data[:, cols.index("Prog_var")]
            bin_of_particle = np.clip(np.digitize(progvar, bins) - 1, 0, nb_bins_progvar - 1)
            cond_mass += np.bincount(bin_of_particle, weights=mass, minlength=nb_bins_progvar)
            for var in variables:
                cond_sums[var] += np.bincount(bin_of_particle, weights=mass * data[:, cols.index(var)],
                                              minlength=nb_bins_progvar)

    with np.errstate(invalid="ignore"):
        cond_means = {var: cond_sums[var] / cond_mass for var in variables}

    return time, means, cond_means


def particle_errors(ref_folder, other_folder, variables):
    """Particle-wise errors of other_folder against ref_folder, at each common iteration: RMS and maximum over the
    particles of |var - var_ref| (Temperature in K, mass fractions [-]), particles matched by Particle_number.

    Returns time [s] and dicts {variable: array of size nb_iterations} of the RMS and of the maximum.
    """

    with h5py.File(ref_folder + "/solutions.h5", "r") as f_ref, h5py.File(other_folder + "/solutions.h5", "r") as f_other:

        nb_iterations = min(len(f_ref.keys()), len(f_other.keys()))
        cols = list(f_ref["ITERATION_00000/all_states"].attrs["cols"])
        i_part = cols.index("Particle_number")
        i_vars = [cols.index(var) for var in variables]

        time = np.empty(nb_iterations)
        rms = np.empty((nb_iterations, len(variables)))
        maxi = np.empty((nb_iterations, len(variables)))

        for i in range(nb_iterations):

            ref = f_ref[f"ITERATION_{i:05d}/all_states"][()]
            other = f_other[f"ITERATION_{i:05d}/all_states"][()]

            # Same particles in both databases
            _, rows_ref, rows_other = np.intersect1d(ref[:, i_part], other[:, i_part], return_indices=True)
            diff = other[rows_other][:, i_vars] - ref[rows_ref][:, i_vars]

            time[i] = ref[0, cols.index("Time")]
            rms[i] = np.sqrt(np.mean(diff**2, axis=0))
            maxi[i] = np.abs(diff).max(axis=0)

    rms = {var: rms[:, k] for k, var in enumerate(variables)}
    maxi = {var: maxi[:, k] for k, var in enumerate(variables)}

    return time, rms, maxi


def compare_stoch_databases(databases, variables, nb_bins_progvar, save_folder):
    """Diagnostics 1 to 4 (see the module docstring) of each database against the first one (reference): plots and
    errors.yaml in save_folder.

    databases: list of {"folder": database folder, "label": label in the plots and errors.yaml}, reference first.
    variables: Temperature and species (columns of all_states).
    """

    os.makedirs(save_folder, exist_ok=True)

    reference = databases[0]
    others = databases[1:]
    labels = [database["label"] for database in databases]

    # Mean curves and conditional means of each database (reference first)
    curves = [mean_evolution(database["folder"], variables, nb_bins_progvar) for database in databases]
    time_ref, means_ref, cond_ref = curves[0]

    # Number of iterations in common with the reference, with the same times
    nb_common = []
    for database, (time, _, _) in zip(others, curves[1:]):
        n = min(len(time_ref), len(time))
        if not np.allclose(time_ref[:n], time[:n]):
            raise ValueError(f"{database['folder']} does not have the time steps of the reference {reference['folder']}")
        nb_common.append(n)

    errors = {database["label"]: {"particle_errors": {}, "mean_curve_errors": {}, "element_drift_max": {}}
              for database in others}

    #--------------------------------------------------------
    # 1. PARTICLE-WISE ERRORS
    #--------------------------------------------------------

    particle_errs = [particle_errors(reference["folder"], database["folder"], variables) for database in others]

    for var in variables:

        fig, ax = plt.subplots()
        for k, (database, (time_err, rms, maxi)) in enumerate(zip(others, particle_errs)):

            i_max = np.argmax(maxi[var])
            errors[database["label"]]["particle_errors"][var] = {"rms_time_average": float(np.mean(rms[var])),
                                                                 "max": float(maxi[var][i_max]),
                                                                 "time_of_max": float(time_err[i_max])}

            color = f"C{k + 1}"   # Colors of the databases as in the other plots (C0: reference)
            ax.plot(1000.0 * time_err, rms[var], color=color, label=f"{database['label']}: RMS over particles")
            ax.plot(1000.0 * time_err, maxi[var], "--", color=color, label=f"{database['label']}: max over particles")

        ax.set_xlabel("$t$ [ms]")
        ax.set_ylabel(f"|{var} - {var}$_{{ref}}$| [K]" if var == "Temperature" else f"$|Y_{{{var}}} - Y_{{{var},ref}}|$ [-]")
        ax.set_title(f"Reference: {reference['label']}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"{save_folder}/particle_error_{var}.png", dpi=300)
        plt.close(fig)

    #--------------------------------------------------------
    # 2. ERRORS OF THE MEAN CURVES
    #--------------------------------------------------------

    for var in variables:

        for database, (_, means, _), n in zip(others, curves[1:], nb_common):

            diff = means[var][:n] - means_ref[var][:n]

            # Temperature: L2 error relative to the temperature rise
            if var == "Temperature":
                rise = means_ref[var][:n] - means_ref[var][0]
                errors[database["label"]]["mean_curve_errors"][var] = float(np.linalg.norm(diff) / np.linalg.norm(rise))

            # Species: RMS error relative to the maximum of the reference mean
            else:
                errors[database["label"]]["mean_curve_errors"][var] = float(np.sqrt(np.mean(diff**2)) / np.max(means_ref[var][:n]))

        fig, ax = plt.subplots()
        for label, (time, means, _) in zip(labels, curves):
            ax.plot(1000.0 * time, means[var], label=label)
        ax.set_xlabel("$t$ [ms]")
        ax.set_ylabel(f"Mean {var} [K]" if var == "Temperature" else f"Mean $Y_{{{var}}}$ [-]")
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"{save_folder}/mean_{var}.png", dpi=300)
        plt.close(fig)

    #--------------------------------------------------------
    # 3. CONDITIONAL MEANS ON THE PROGRESS VARIABLE
    #--------------------------------------------------------

    c_edges = np.linspace(0.0, 1.0, nb_bins_progvar + 1)
    c_centers = 0.5 * (c_edges[1:] + c_edges[:-1])

    for var in variables:

        fig, ax = plt.subplots()
        for label, (_, _, cond) in zip(labels, curves):
            ax.plot(c_centers, cond[var], "o-", markersize=3, label=label)
        ax.set_xlabel("$c$ [-]")
        ax.set_ylabel(f"<{var} | c> [K]" if var == "Temperature" else f"$<Y_{{{var}}} | c>$ [-]")
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"{save_folder}/conditional_{var}.png", dpi=300)
        plt.close(fig)

    #--------------------------------------------------------
    # 4. ELEMENT CONSERVATION
    #--------------------------------------------------------

    for element in ELEMENTS:

        # Elements absent of the mixture (e.g. C in H2/air) skipped
        if np.max(means_ref[element]) == 0.0:
            continue

        fig, ax = plt.subplots()
        for k, (database, (_, means, _), n) in enumerate(zip(others, curves[1:], nb_common)):

            drift = (means[element][:n] - means_ref[element][:n]) / means_ref[element][:n]
            errors[database["label"]]["element_drift_max"][element] = float(np.max(np.abs(drift)))
            ax.plot(1000.0 * time_ref[:n], drift, color=f"C{k + 1}", label=database["label"])

        ax.set_xlabel("$t$ [ms]")
        ax.set_ylabel(f"(mean {element} - mean {element}$_{{ref}}$) / mean {element}$_{{ref}}$ [-]")
        ax.set_title(f"Reference: {reference['label']}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"{save_folder}/element_drift_{element}.png", dpi=300)
        plt.close(fig)

    # Numbers of the diagnostics
    with open(f"{save_folder}/errors.yaml", "w") as file:
        yaml.dump(errors, file, default_flow_style=False, sort_keys=False)

    return errors
