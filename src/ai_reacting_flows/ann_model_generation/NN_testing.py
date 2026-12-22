import os
import itertools
import h5py
import oyaml as yaml

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import cantera as ct

import torch
from datetime import datetime
from time import perf_counter
from ai_reacting_flows.ann_model_generation.NN_inference import NNInference, use_cvode
import ai_reacting_flows.ann_model_generation.NN_testing_metrics as metrics
import ai_reacting_flows.ann_model_generation.NN_testing_plots as plots

import ai_reacting_flows.tools.utilities as utils
import ai_reacting_flows.tools.transforms as transforms
from ai_reacting_flows.tools.skip_inactive import active_states


# Types of test cases, sections of nn_testing.yaml
CASE_TYPES = ["0D_ignition", "0D_pyrolysis", "1D_premixed", "1D_diffusion"]

# Keys of a series section of nn_testing.yaml that are not parameters of the cases
SERIES_OPTIONS = ["run", "plots", "x_window", "conditions_file"]

# Columns of the conditions files of a flamelets database (sim_test_*.csv, database_flmts.py) and
# corresponding parameters of the cases (the air temperature T0 of the diffusion flames is T_ox)
CONDITIONS_COLUMNS = {
    "0D_ignition": {"Phi": "phi", "T0": "T0"},
    "0D_pyrolysis": {"T0": "T0"},
    "1D_premixed": {"Phi": "phi", "T0": "T0"},
    "1D_diffusion": {"Strain": "strain", "T0": "T_ox"},
}


def series_cases(series, conditions=None):
    """Cases (list of dicts of parameters) of a series section of nn_testing.yaml: parameters given
    as lists are swept and all combinations are returned, other parameters are the same for all cases.

    conditions: optional list of dicts of parameters, one per simulation (see read_conditions_file).
    Their parameters replace those of the series, and each one is run with all the combinations of the
    other parameters (e.g. each dt).
    """

    params = {key: value for key, value in series.items() if key not in SERIES_OPTIONS}

    if conditions is None:
        conditions = [{}]

    # Parameters given by the conditions are not swept (their value is replaced)
    values = [value if isinstance(value, list) and key not in conditions[0] else [value] for key, value in params.items()]

    cases = []
    for condition in conditions:
        for combination in itertools.product(*values):
            case = dict(zip(params.keys(), combination))
            case.update(condition)
            cases.append(case)

    return cases


def read_conditions_file(path, case_type):
    """Conditions of the test simulations of a flamelets database (sim_test_0D.csv, sim_test_0D_pyro.csv,
    sim_test_1D_prem.csv or sim_test_1D_diff.csv written by database_flmts.py) as parameters of case_type, one dict per
    simulation (see CONDITIONS_COLUMNS)."""

    table = pd.read_csv(path)

    return [{param: float(row[col]) for col, param in CONDITIONS_COLUMNS[case_type].items()} for _, row in table.iterrows()]


def one_line_message(error):
    """Type and message of an exception on one line, without the frames of asterisks of Cantera errors."""
    lines = [line.strip() for line in str(error).splitlines() if line.strip().strip("*")]
    return f"{type(error).__name__}: {' '.join(lines)}"


def print_errors(errors):
    """Print the errors of one case."""

    for key, value in errors.items():
        print(f"   >>> {key}: {value}")


class NNTesting():

    def __init__(self, testing_parameters, comm=None):
        """testing_parameters: content of nn_testing.yaml (see README). Only models_folder, spec_to_plot,
        yk_renormalization, hybrid_ann_cvode and hybrid_ann_cvode_tol are needed to run single cases
        (device optional: cuda if available, else cpu; torch_threads optional: torch default, 1 with several
        MPI ranks).
        comm: MPI communicator sharing the cases of each series between the ranks (run_series), None for a single
        process."""

        self.testing_parameters = testing_parameters

        self.run_folder = os.getcwd()

        # Trajectory of the current 0D case, for the plot of a failed case (see _run_0D_case, run_series)
        self.failed_0D = None

        # MPI ranks (one process without communicator)
        self.comm = comm
        self.rank = 0
        self.nb_ranks = 1
        if comm is not None:
            self.rank = comm.Get_rank()
            self.nb_ranks = comm.Get_size()

        # Outputs (plots, summaries, log) in TESTING_<models_folder>/ of the run folder, with a copy of the parameters
        self.output_folder = os.path.join(self.run_folder, f"TESTING_{testing_parameters['models_folder']}")
        os.makedirs(self.output_folder, exist_ok=True)

        if self.rank == 0:
            with open(os.path.join(self.output_folder, "nn_testing.yaml"), "w") as file:
                yaml.dump(testing_parameters, file, default_flow_style=False, sort_keys=False)

        # Log file of the run (time stamp of rank 0), one file per rank so that the cases of a rank stay together
        ts_run = datetime.now().strftime("%Y%m%d_%H%M%S")
        if comm is not None:
            ts_run = comm.bcast(ts_run, root=0)
        self.log_path = os.path.join(self.output_folder, f"nn_testing_{ts_run}.log")
        if self.rank > 0:
            self.log_path = os.path.join(self.output_folder, f"nn_testing_{ts_run}_rank{self.rank}.log")

        # Folder of the networks
        self.models_folder = f"{self.run_folder}/MODELS/{testing_parameters['models_folder']}"

        # ANN chemistry: networks, scalers, clustering and processing parameters (shared with the stochastic reactors)
        self.inference = NNInference(self.models_folder, self.run_folder, testing_parameters.get("device"))

        # Number of CPU threads of torch (1 as one MPI rank per core in a CFD code), torch default if not given
        if testing_parameters.get("torch_threads") is not None:
            torch.set_num_threads(testing_parameters["torch_threads"])

        # Not given, with several MPI ranks: 1, so that the threads of the ranks do not compete for the cores
        else:
            if self.nb_ranks > 1:
                torch.set_num_threads(1)

        # Fuel and gas of the model, used by the reference (CVODE) computations; other chemistry data in self.inference
        self.fuel = self.inference.fuel
        self.gas = self.inference.gas

        # Species plotted
        self.spec_to_plot = testing_parameters["spec_to_plot"]

        # Species whose drift after equilibrium is given in the 0D cases (optional, see _run_0D_case)
        self.drift_species = testing_parameters.get("drift_species", [])
        unknown = [spec for spec in self.drift_species if spec not in self.inference.spec_list_ref]
        if len(unknown) > 0:
            raise ValueError(f"drift_species {unknown} not in the mechanism (unquoted NO is read as false by YAML)")

        # Floor eps [-] of the loss weights of the model (None if trained without weights), drawn on the plots of Omega
        with open(os.path.join(self.models_folder, "networks_params.yaml"), "r") as file:
            learning = yaml.safe_load(file)["learning"]
        self.loss_weighting_eps = None
        if learning.get("loss_weighting_p", 0.0) > 0.0 or learning.get("loss_weighting_q", 0.0) > 0.0:
            self.loss_weighting_eps = learning["loss_weighting_eps"]

        # Hybrid computation
        self.hybrid_ann_cvode = testing_parameters["hybrid_ann_cvode"]
        self.hybrid_ann_cvode_tol = testing_parameters["hybrid_ann_cvode_tol"]

        # Renormalization of Yk to satisfy elements conservation
        self.yk_renormalization = testing_parameters["yk_renormalization"]

        # Inactive states kept unchanged by the ANN, as in a CFD code (see tools/skip_inactive.py); CVODE not skipped
        self.skip_inactive = testing_parameters.get("skip_inactive", False)

        # Standard deviations of T [K] and transformed Y_k of the network species on the training dataset
        # (all clusters), normalization of the simulation error E_sim (see case_errors)
        self.std_train = self._training_std()

        # Cached validation data (optional, used by evaluate_on_validation_set)
        self._val_data_loaded = False
        self._X_val = []
        self._Y_val = []

        # Parameters of the model, to check consistency with dtb_processing / NN_manager
        self._log(
            "INIT: "
            f"models_folder={self.models_folder}, "
            f"dataset_path={self.inference.dataset_path}, "
            f"dt_var={self.inference.dt_var}, "
            f"fuel={self.fuel}, "
            f"output_omegas={self.inference.output_omegas}, "
            f"remove_N2={self.inference.remove_N2}, "
            f"clusterize_on={self.inference.clusterize_on}, "
            f"clustering_method={self.inference.clustering_method}, "
            f"nb_clusters={self.inference.nb_clusters}, "
            f"nb_species_ref={self.inference.nb_species_ref}, "
            f"nb_species_ANN={self.inference.nb_species_ANN}"
        )


    def _log(self, msg):
        """Append the line msg, with its time stamp, to the log file of this rank (log_path)."""

        ts = datetime.now().isoformat(timespec="seconds")
        with open(self.log_path, "a") as file:
            file.write(f"[{ts}] {msg}\n")

#-----------------------------------------------------------------------
#   0D TEST CASES
#-----------------------------------------------------------------------

    def _run_0D_case(self, T0, pressure, dt, max_simulation_time, T_eq_tolerance, stability_factor, gas_init_compo, reactor_type="ignition", cvode_initial_steps=0, dT_tolerance=None):
        """Internal helper to run one 0D constant-pressure reactor case.

        Parameters
        ----------
        T0 : float
            Initial temperature [K].
        pressure : float
            Initial pressure [Pa].
        dt : float
            Time step used by both CVODE and ANN loops [s]. As in a CFD code, CVODE is restarted from
            a new reactor at each step.
        max_simulation_time : float
            Maximum end time [s], used only if CVODE does not reach equilibrium before.
        T_eq_tolerance : float
            CVODE stops when its temperature is within T_eq_tolerance [K] of the HP equilibrium, and changes by less
            than T_eq_tolerance over the step (a rich mixture crosses T_eq on the ignition front, before its overshoot)
            temperature of the initial mixture. The ANN is run for the same number of steps.
        stability_factor : float
            After these steps, the ANN alone (no CVODE fallback) is continued for stability_factor times
            as many steps, to check that it stays at equilibrium (drift of T). 0 to skip. CVODE is continued too
            (states_cvode_stability, reference of the stability plots), and the drift of each species of drift_species
            is the largest difference ANN - CVODE over the stability steps, in % of its CVODE mass fraction at the end
            of the simulation (Y_drift).
        gas_init_compo : str
            Cantera composition string used for the initial state (e.g. fuel+air
            for ignition, or pure fuel for pyrolysis).
        reactor_type : str
            Label used in the returned dictionary keys for ignition-delay
            quantities (e.g. "ignition" or "pyrolysis").
        cvode_initial_steps : int
            Number of first steps done by CVODE instead of the ANN (cluster -2, not timed): 1 for a database without
            the initial mixtures (skip_initial_state of the 0D reactors), whose first step is not learned.
        dT_tolerance : float or None
            Tolerance [K] on the change of the CVODE temperature over a step, in the equilibrium criterion. None:
            T_eq_tolerance. With T_eq_tolerance of a few K, a stoichiometric or rich mixture is stopped while it
            cools down through T_eq; about 1e-3 K stops it once at rest, as dT_tolerance of the 0D reactors database.

        Returns
        -------
        dict
            Structured results containing CVODE and ANN states, ignition-like
            delays, equilibrium temperatures, error metrics, and conservation
            diagnostics.
        """

        # Temperatures [K] of each step, CVODE and ANN (stability steps included), cluster of each ANN step, cluster
        # of the network of the last ANN step (None before the first one) and time step [ms], kept for the plot and
        # the summary of a failed case (see run_series)
        self.failed_0D = {"dt": dt * 1.0e3, "T_cvode": [T0], "T_ann": [T0], "clusters": [], "cluster_last": None}

        # Initial mixture, and its equilibrium temperature (constant enthalpy and pressure) [K]
        self.gas.TPX = T0, pressure, gas_init_compo
        state_ini = np.append(self.gas.T, self.gas.Y)
        self.gas.equilibrate('HP')
        T_eq = self.gas.T

        # Progress variable species mass fraction in the initial (unburnt) mixture
        Yc_u = state_ini[1:][self.inference.pv_ind].sum()

        # Default tolerance on the change of temperature over a step: the one on the distance to equilibrium
        if dT_tolerance is None:
            dT_tolerance = T_eq_tolerance

        ignition = reactor_type == "ignition"

        # CVODE until equilibrium, ANN for the same number of steps, then both continued after equilibrium
        cvode = self._cvode_0D(state_ini, pressure, dt, max_simulation_time, T_eq, T_eq_tolerance, dT_tolerance, ignition)
        nb_ite = len(cvode["states"]) - 1
        ann = self._ann_0D(state_ini, pressure, dt, nb_ite, Yc_u, cvode_initial_steps, ignition)
        stability = self._stability_0D(ann["states"][-1], ann["progvar"][-1], cvode["states"][-1], pressure, dt,
                                       int(round(stability_factor * nb_ite)), Yc_u)

        # Numbers of steps done by the ANN, by CVODE (initial steps, hybrid fallback), and of inactive states (kept)
        clusters = ann["clusters"]
        ann_calls = int(np.sum(clusters >= 0))
        cvode_calls = int(np.sum(clusters == -2))
        skipped_calls = int(np.sum(clusters == -1))

        # Norm Omega of the scaled increments of each step (see tools/loss_weighting.py): CVODE, and ANN until the end
        # of the stability steps
        state_ref = cvode["states"]
        states_ann_all = ann["states"]
        if stability["states"] is not None:
            states_ann_all = np.vstack([ann["states"], stability["states"]])
        Omega_norm_ref = self._Omega_steps(state_ref[:-1], state_ref[1:], dt, pressure, Yc_u)
        Omega_norm_ann = self._Omega_steps(states_ann_all[:-1], states_ann_all[1:], dt, pressure, Yc_u)

        return {
            "time_vect": cvode["times"],
            "states_ref": state_ref,
            "states_ann": ann["states"],
            "tau_ign_cvode": cvode["tau_ign"],
            "tau_ign_ann": ann["tau_ign"],
            "Teq_ref": state_ref[-1, 0],
            "T_eq": T_eq,
            "equilibrium_reached": cvode["equilibrium_reached"],
            "Teq_ann": ann["states"][-1, 0],
            "atomic_cons": ann["atomic_cons"],
            "sumYs": ann["sumYs"],
            "progvar": ann["progvar"],
            "ann_calls": ann_calls,
            "cvode_calls": cvode_calls,
            "skipped_calls": skipped_calls,
            "time_cvode": cvode["time_cvode"],
            "time_ann": ann["time_ann"],
            "clusters": clusters,
            "T_drift": stability["T_drift"],
            "Y_drift": stability["Y_drift"],
            "stability_error": stability["error"],
            "states_stability": stability["states"],
            "states_cvode_stability": stability["states_cvode"],
            "Omega_norm_ref": Omega_norm_ref,
            "Omega_norm_ann": Omega_norm_ann,
        }


    def _cvode_0D(self, state_ini, pressure, dt, max_simulation_time, T_eq, T_eq_tolerance, dT_tolerance, ignition):
        """CVODE reference of a 0D case (see _run_0D_case): steps of dt [s] from state_ini [T [K], Y_k [-]] at
        pressure [Pa], until equilibrium (T within T_eq_tolerance [K] of the equilibrium temperature T_eq [K], and
        changing by less than dT_tolerance [K] over the step) or max_simulation_time [s]. As in a CFD code, CVODE is
        restarted from a new reactor at each step.

        Returns a dict: states (n + 1, 1 + n_species), times [ms] (n + 1), ignition delay tau_ign [s] (time at which T
        exceeds T0 + 200 K, 0 if not reached or ignition is False), equilibrium_reached, and the CPU time of the
        integration time_cvode [s] (reactor creation and advance).
        """

        T0 = state_ini[0]
        states = [state_ini]
        times = [0.0]
        tau_ign = 0.0
        time_cvode = 0.0

        simtime = 0.0
        equilibrium_reached = False
        while not equilibrium_reached and simtime < max_simulation_time - 0.5 * dt:
            simtime += dt
            T_previous = states[-1][0]

            # New reactor at each step, as in a CFD code (CVODE restarted from the current state)
            start = perf_counter()
            T_new, Y_new = self.advance_state_CVODE(states[-1][0], states[-1][1:], pressure, dt)
            time_cvode += perf_counter() - start

            states.append(np.append(T_new, Y_new))
            times.append(simtime * 1.0e3)
            self.failed_0D["T_cvode"].append(T_new)

            if ignition and T_new > T0 + 200.0 and tau_ign == 0.0:
                tau_ign = simtime

            # Equilibrium: T within T_eq_tolerance of T_eq, and no longer changing by more than dT_tolerance per step
            # (a rich mixture crosses T_eq on the ignition front, before its overshoot, and again when it cools down)
            equilibrium_reached = abs(T_new - T_eq) <= T_eq_tolerance and abs(T_new - T_previous) <= dT_tolerance

        return {"states": np.array(states), "times": np.array(times), "tau_ign": tau_ign,
                "equilibrium_reached": equilibrium_reached, "time_cvode": time_cvode}


    def _ann_0D(self, state_ini, pressure, dt, nb_ite, Yc_u, cvode_initial_steps, ignition):
        """ANN of a 0D case (see _run_0D_case): nb_ite steps of dt [s] from state_ini [T [K], Y_k [-]] at pressure
        [Pa], each by _chemistry_step (timed), except the cvode_initial_steps first ones done by CVODE (cluster -2,
        not timed). Yc_u [-]: progress variable species mass fraction of the initial mixture.

        Returns a dict: states (nb_ite + 1, 1 + n_species), progress variable of each state progvar (nb_ite + 1),
        cluster of each step (nb_ite: -1 inactive state, -2 CVODE), sum of the mass fractions sumYs and element mass
        fractions atomic_cons (C, H, O, N) of each state, ignition delay tau_ign [s] (as _cvode_0D) and CPU time of the
        chemistry steps time_ann [s] (clustering, network, CVODE fallback of the hybrid model).
        """

        T0 = state_ini[0]
        state = state_ini
        progvar = self.compute_progvar(state, pressure, Yc_u)

        states = [state]
        progvars = [progvar]
        clusters = []
        tau_ign = 0.0
        time_ann = 0.0

        # ANN warm-up, not timed: the first calls initialize the networks (CUDA) and the k-means.
        # Without element correction (0): with cvode_initial_steps the initial mixture is outside the database, and
        # the correction can fail on the prediction (singular system), which is not used
        cluster = self.attribute_cluster(state, dt, progvar)
        self.inference.advance(np.array([state[0]]), np.reshape(state[1:], (1, -1)), pressure, dt, np.array([cluster]), 0)

        time = 0.0
        for i in range(nb_ite):
            T_old, Y_old = state[0], state[1:]

            # First steps done by CVODE (not timed): the ANN starts from the state after them
            if i < cvode_initial_steps:
                T_new, Y_new = self.advance_state_CVODE(T_old, Y_old, pressure, dt)
                cluster = -2

            # Chemistry step as in a CFD code (timed): inactive state kept, ANN, CVODE if the hybrid model rejects the ANN
            else:
                start = perf_counter()
                T_new, Y_new, cluster = self._chemistry_step(T_old, Y_old, pressure, dt, progvar)
                time_ann += perf_counter() - start

            state = np.append(T_new, Y_new)
            self.failed_0D["T_ann"].append(state[0])
            self.failed_0D["clusters"].append(cluster)

            # Progress variable of the new state (clustering of the next step)
            progvar = self.compute_progvar(state, pressure, Yc_u)

            states.append(state)
            progvars.append(progvar)
            clusters.append(cluster)

            time += dt
            if ignition and T_new > T0 + 200.0 and tau_ign == 0.0:
                tau_ign = time

        # Mass and element conservation: sum of the Y_k [-] and element mass fractions [-] (C, H, O, N) of each state
        states = np.array(states)
        sumYs = states[:, 1:].sum(axis=1)
        atomic_array = utils.get_atomic_array(self.gas)
        atomic_cons = self.inference.W_atoms * ((states[:, 1:] / self.gas.molecular_weights) @ atomic_array.T)

        return {"states": states, "progvar": np.array(progvars), "clusters": np.array(clusters, dtype=int),
                "sumYs": sumYs, "atomic_cons": atomic_cons, "tau_ign": tau_ign, "time_ann": time_ann}


    def _stability_0D(self, state, progvar, state_cvode, pressure, dt, nb_steps, Yc_u):
        """Stability after equilibrium of a 0D case (see _run_0D_case): nb_steps steps of dt [s] of the ANN alone (no
        CVODE fallback, inactive states kept) from its last state [T [K], Y_k [-]] with progress variable progvar [-],
        and of CVODE from its last state state_cvode, at pressure [Pa]. Yc_u [-]: progress variable species mass
        fraction of the initial mixture.

        Returns a dict: T_drift [K], largest deviation of the ANN temperature from its temperature at the start; Y_drift, for each
        species of drift_species, largest |Y_ANN - Y_CVODE| over the steps in % of the CVODE mass fraction at the start
        (slow species such as NO still change once T is at equilibrium); states and states_cvode (nb_steps, 1 +
        n_species), the states of the steps. A failure of a step (e.g. diverging ANN) stops them: the case is unstable
        (error: message), its drifts are None and the states are those until the failure (None if none).
        All None (Y_drift: None per species) if nb_steps is 0.
        """

        result = {"T_drift": None, "Y_drift": {spec: None for spec in self.drift_species}, "error": None,
                  "states": None, "states_cvode": None}
        if nb_steps == 0:
            return result

        T_start = state[0]
        Y_cvode_start = state_cvode[1:]
        T_drift = 0.0
        Y_drift = {spec: 0.0 for spec in self.drift_species}
        states, states_cvode = [], []
        try:
            for _ in range(nb_steps):

                # ANN alone (no CVODE fallback), inactive states kept
                T_new, Y_new, cluster = self._chemistry_step(state[0], state[1:], pressure, dt, progvar, hybrid=False)
                self.failed_0D["clusters"].append(cluster)

                state = np.append(T_new, Y_new)
                self.failed_0D["T_ann"].append(state[0])
                progvar = self.compute_progvar(state, pressure, Yc_u)

                states.append(state)
                T_drift = max(T_drift, float(abs(T_new - T_start)))

                # CVODE continued: reference of the stability plots and of the drift of the species of drift_species
                T_cvode, Y_cvode = self.advance_state_CVODE(state_cvode[0], state_cvode[1:], pressure, dt)
                state_cvode = np.append(T_cvode, Y_cvode)
                states_cvode.append(state_cvode)

                for spec in self.drift_species:
                    k = self.inference.spec_list_ref.index(spec)
                    drift = 100.0 * abs(Y_new[k] - Y_cvode[k]) / Y_cvode_start[k]
                    Y_drift[spec] = max(Y_drift[spec], float(drift))

            result["T_drift"] = T_drift
            result["Y_drift"] = Y_drift

        except Exception as error:
            result["error"] = one_line_message(error)

        # States until the end, or the failure
        if len(states) > 0:
            result["states"] = np.array(states)
            result["states_cvode"] = np.array(states_cvode)

        return result

    def run_0D_ignition_case(self, phi, T0, pressure, dt, max_simulation_time, T_eq_tolerance=1.0, stability_factor=0.0, cvode_initial_steps=0, dT_tolerance=None):
        """Run one 0D ignition case (fuel+air, parametrized by phi).

        This is the core simulation routine for premixed ignition, without
        plotting or printing, so it can be reused programmatically for
        parameter sweeps and error aggregation.

        Parameters
        ----------
        phi : float
            Equivalence ratio.
        T0 : float
            Initial temperature [K].
        pressure : float
            Initial pressure [Pa].
        dt : float
            Time step used by both CVODE and ANN loops.
        max_simulation_time : float
            Maximum end time [s] if equilibrium is not reached before.
        T_eq_tolerance : float
            Equilibrium criterion [K] ending the simulation (see _run_0D_case).
        stability_factor : float
            ANN continued for stability_factor times the number of steps after equilibrium (see _run_0D_case).
        cvode_initial_steps : int
            Number of first steps done by CVODE instead of the ANN (see _run_0D_case).
        dT_tolerance : float or None
            Tolerance [K] on the change of temperature over a step in the equilibrium criterion (see _run_0D_case).

        Returns
        -------
        dict
            Structured results in a dictionary.
        """

        # Mixture composition: premixed fuel + air parameterized by phi
        compo = utils.fuel_air_composition(self.fuel, phi, self.gas)

        return self._run_0D_case(T0, pressure, dt, max_simulation_time, T_eq_tolerance, stability_factor, compo, reactor_type="ignition",
                                 cvode_initial_steps=cvode_initial_steps, dT_tolerance=dT_tolerance)


    def run_0D_pyrolysis_case(self, T0, pressure, dt, max_simulation_time, T_eq_tolerance=1.0, stability_factor=0.0, diluent=None, X_diluent=0.0, cvode_initial_steps=0, dT_tolerance=None):
        """Run one 0D pyrolysis case (pure fuel or fuel+diluent).

        This uses the same CVODE/ANN integration as the ignition case but
        initializes the gas with a composition that does not rely on an
        equivalence ratio.

        Parameters
        ----------
        T0 : float
            Initial temperature [K].
        pressure : float
            Initial pressure [Pa].
        dt : float
            Time step used by both CVODE and ANN loops.
        max_simulation_time : float
            Maximum end time [s] if equilibrium is not reached before.
        T_eq_tolerance : float
            Equilibrium criterion [K] ending the simulation (see _run_0D_case).
        stability_factor : float
            ANN continued for stability_factor times the number of steps after equilibrium (see _run_0D_case).
        cvode_initial_steps : int
            Number of first steps done by CVODE instead of the ANN (see _run_0D_case).
        dT_tolerance : float or None
            Tolerance [K] on the change of temperature over a step in the equilibrium criterion (see _run_0D_case).
        diluent : str or None, optional
            Optional inert species name (e.g. "N2", "Ar"). If None, a pure
            fuel case is used.
        X_diluent : float, optional
            Mole fraction of diluent if present; fuel fraction is 1 - X_diluent.

        Returns
        -------
        dict
            Structured results in the same format as ignition cases.
        """

        if diluent is None:
            # Pure fuel case
            compo = f"{self.fuel}:1.0"
        else:
            # Fuel + inert diluent, simple two-component mixture
            X_fuel = max(0.0, 1.0 - X_diluent)
            compo = f"{self.fuel}:{X_fuel:3.2f}, {diluent}:{X_diluent:3.2f}"

        return self._run_0D_case(T0, pressure, dt, max_simulation_time, T_eq_tolerance, stability_factor, compo, reactor_type="pyrolysis",
                                 cvode_initial_steps=cvode_initial_steps, dT_tolerance=dT_tolerance)

    # OD IGNITION (wrapper with plotting)
    def test_0D_ignition(self, phi, T0, pressure, dt, max_simulation_time, T_eq_tolerance=1.0, stability_factor=0.0):
        """One 0D ignition case with printed errors and plots (see run_case)."""

        return self.test_case("0D_ignition", {"phi": phi, "T0": T0, "pressure": pressure, "dt": dt,
                                              "max_simulation_time": max_simulation_time, "T_eq_tolerance": T_eq_tolerance,
                                              "stability_factor": stability_factor})


    def test_0D_pyrolysis(self, T0, pressure, dt, max_simulation_time, T_eq_tolerance=1.0, stability_factor=0.0, diluent=None, X_diluent=0.0):
        """One 0D pyrolysis case with printed errors and plots (see run_case)."""

        return self.test_case("0D_pyrolysis", {"T0": T0, "pressure": pressure, "dt": dt, "max_simulation_time": max_simulation_time,
                                               "T_eq_tolerance": T_eq_tolerance, "stability_factor": stability_factor,
                                               "diluent": diluent, "X_diluent": X_diluent})

#-----------------------------------------------------------------------
#   1D TEST CASES
#-----------------------------------------------------------------------

    def run_1D_premixed_case(self, phi, T0, pressure, dt, T_threshold=0.0):
        """Run one 1D premixed flame case and return structured results.

        Freely propagating flame of fuel/air at equivalence ratio phi, fresh gases at T0 [K] and
        pressure [Pa], unity Lewis numbers. ANN and CVODE reaction rates compared a priori on the
        converged flame (see _a_priori_reaction_rates).
        """

        #-------------------- 1D FLAME COMPUTATION ---------------------------
        # Cantera computation settings
        initial_grid = np.linspace(0.0, 0.03, 10)  # m
        tol_ss = [1.0e-4, 1.0e-9]  # [rtol atol] for steady-state problem
        tol_ts = [1.0e-5, 1.0e-5]  # [rtol atol] for time stepping
        loglevel = 0  # amount of diagnostic output (0 to 8)

        # Determining initial composition using phi
        compo = utils.fuel_air_composition(self.fuel, phi, self.gas)

        self.gas.TPX = T0, pressure, compo

        # Progress variable species mass fraction in the fresh gases
        Yc_u = self.gas.Y[self.inference.pv_ind].sum()

        f = ct.FreeFlame(self.gas, initial_grid)

        f.flame.set_steady_tolerances(default=tol_ss)
        f.flame.set_transient_tolerances(default=tol_ts)

        # Mixing model and Jacobian
        f.energy_enabled = True
        f.transport_model = 'UnityLewis'
        f.set_max_jac_age(10, 10)
        f.set_time_step(1e-5, [2, 5, 10, 20])

        f.set_refine_criteria(ratio=3, slope=0.1, curve=0.5)
        f.solve(loglevel=loglevel, refine_grid=True)

        f.set_refine_criteria(ratio=3, slope=0.05, curve=0.2)
        f.solve(loglevel=loglevel, refine_grid=True)

        f.set_refine_criteria(ratio=3, slope=0.05, curve=0.1, prune=0.03)
        f.solve(loglevel=loglevel, refine_grid=True)

        return self._a_priori_reaction_rates(f, pressure, dt, T_threshold, np.full(len(f.grid), Yc_u))


    def run_1D_diffusion_case(self, strain, T_ox, T_fuel, pressure, dt, width=0.02, T_threshold=0.0):
        """Run one 1D counterflow diffusion flame case and return structured results.

        Pure fuel at T_fuel [K] against air at T_ox [K], at pressure [Pa], strain rate strain [1/s],
        distance between the inlets width [m], mixture-averaged transport: same setup as the
        flamelets database (database_flmts.compute_1d_diffusion). ANN and CVODE reaction rates
        compared a priori on the converged flame (see _a_priori_reaction_rates).
        """

        loglevel = 0  # amount of diagnostic output (0 to 8)

        # Stream compositions
        compo_ox = 'O2:0.21, N2:0.79'
        compo_fuel = f'{self.fuel}:1'

        self.gas.TPX = T_ox, pressure, compo_ox
        density_ox = self.gas.density
        Yc_ox = self.gas.Y[self.inference.pv_ind].sum()

        self.gas.TPX = T_fuel, pressure, compo_fuel
        density_fuel = self.gas.density
        Yc_fuel = self.gas.Y[self.inference.pv_ind].sum()

        # Stream mass flow rates [kg/m2/s]
        vel = strain * width / 2.0
        mdot_ox = density_ox * vel
        mdot_fuel = density_fuel * vel

        f = ct.CounterflowDiffusionFlame(self.gas, width=width)

        f.transport_model = 'mixture-averaged'
        f.soret_enabled = False
        f.radiation_enabled = False

        f.set_max_jac_age(10, 10)
        f.set_time_step(1e-5, [2, 5, 10, 20])

        # Set the state of the two inlets
        f.fuel_inlet.mdot = mdot_fuel
        f.fuel_inlet.X = compo_fuel
        f.fuel_inlet.T = T_fuel

        f.oxidizer_inlet.mdot = mdot_ox
        f.oxidizer_inlet.X = compo_ox
        f.oxidizer_inlet.T = T_ox

        f.set_refine_criteria(ratio=2, slope=0.06, curve=0.12, prune=0.04)
        f.solve(loglevel=loglevel, auto=True)

        # Unburnt progress variable species mass fraction: mixing of the two streams at the local mixture fraction
        Z = f.mixture_fraction("Bilger")
        Yc_u = Z * Yc_fuel + (1.0 - Z) * Yc_ox

        return self._a_priori_reaction_rates(f, pressure, dt, T_threshold, Yc_u)


    def _a_priori_reaction_rates(self, f, pressure, dt, T_threshold, Yc_u):
        """Reaction rates [1/s] of the converged 1D flame f, (Y_k(t+dt) - Y_k) / dt, with each point
        advanced by dt [s] with CVODE and with the ANN (points below T_threshold [K] are frozen for the ANN).

        Yc_u: unburnt progress variable species mass fraction at each point [-] (progress variable for clustering).
        """

        # Mass fractions and temperature at steady state
        Yt = f.Y
        Tt = f.T

        # Computing progress variable
        c = np.empty(len(f.grid))
        nb_pnts_total = len(f.grid)
        for i in range(nb_pnts_total):
            state = np.append(Tt[i], Yt[:,i])
            c[i] = self.compute_progvar(state, pressure, Yc_u[i])

        X_grid = f.grid

        # Initializing T and Y at t+dt
        Yt_dt_exact = np.zeros(Yt.shape)
        Yt_dt_ann = np.zeros((self.gas.n_species, Yt.shape[1]))
        T_dt_exact = np.zeros(len(Tt))
        T_dt_ann = np.zeros(len(Tt))

        #-------------------- EXACT REACTION RATES --------------------------- 
        nb_0_reactors = len(X_grid) # number of 1D reactors
        time_cvode = 0.0   # CPU time of the chemistry integration (reactor creation and advance) [s]
        for i_reac in range(nb_0_reactors):
            start = perf_counter()
            self.gas.TPY = Tt[i_reac], pressure, Yt[:,i_reac]
            r = ct.IdealGasConstPressureReactor(self.gas)

            # Initializing reactor
            sim = ct.ReactorNet([r])
            time = 0.0
            states = ct.SolutionArray(self.gas, extra=['t'])

            # We advance solution by dt
            time = dt
            sim.advance(time)
            time_cvode += perf_counter() - start
            states.append(r.thermo.state, t=time * 1e3)

            Yt_dt_exact[:,i_reac] = states.Y
            T_dt_exact[i_reac] = states.T[0]

        # Reaction rates
        Omega_exact = (Yt_dt_exact-Yt)/dt

        #-------------------- ANN REACTION RATES ---------------------------
        # Initial solution
        Yt_ann = Yt

        time_ann = 0.0   # CPU time of the chemistry steps (clustering, network, CVODE if hybrid) [s]
        clusters = np.full(nb_0_reactors, -1)   # Cluster of the network of each point: -1 no chemistry (below T_threshold or inactive), -2 CVODE

        # ANN warm-up, not timed: the first calls initialize the networks (CUDA) and the k-means
        cluster = self.attribute_cluster(np.append(Tt[0], Yt_ann[:, 0]), dt, c[0])
        self.advance_state_NN(Tt[0], Yt_ann[:, 0], pressure, dt, cluster)

        for i_reac in range(nb_0_reactors):
            T_old, Y_old = Tt[i_reac], Yt_ann[:, i_reac]

            # Points below T_threshold: frozen, no chemistry (cluster -1)
            if T_old < T_threshold:
                T_new, Y_new = T_old, Y_old

            # Chemistry step as in a CFD code (timed): inactive point kept, ANN, CVODE if the hybrid model rejects the ANN
            else:
                start = perf_counter()
                T_new, Y_new, clusters[i_reac] = self._chemistry_step(T_old, Y_old, pressure, dt, c[i_reac])
                time_ann += perf_counter() - start

            Yt_dt_ann[:,i_reac] = np.reshape(Y_new,-1)
            T_dt_ann[i_reac] = T_new

        # Numbers of points advanced by the ANN, by CVODE (hybrid fallback), and of inactive points above T_threshold (kept)
        ann_calls = int(np.sum(clusters >= 0))
        cvode_calls = int(np.sum(clusters == -2))
        skipped_calls = int(np.sum((clusters == -1) & (Tt >= T_threshold)))

        # Reaction rates
        Omega_ann = (Yt_dt_ann-Yt_ann)/dt

        # Norm Omega of the scaled increments of the step of each point (see tools/loss_weighting.py)
        states_t = np.column_stack([Tt, Yt.T])
        Omega_norm_ref = self._Omega_steps(states_t, np.column_stack([T_dt_exact, Yt_dt_exact.T]), dt, pressure, Yc_u)
        Omega_norm_ann = self._Omega_steps(states_t, np.column_stack([T_dt_ann, Yt_dt_ann.T]), dt, pressure, Yc_u)

        return {
            "flame": f,
            "c": c,
            "Yt_dt_exact": Yt_dt_exact,
            "Yt_dt_ann": Yt_dt_ann,
            "T_dt_exact": T_dt_exact,
            "T_dt_ann": T_dt_ann,
            "Omega_exact": Omega_exact,
            "Omega_ann": Omega_ann,
            "Omega_norm_ref": Omega_norm_ref,
            "Omega_norm_ann": Omega_norm_ann,
            "ann_calls": ann_calls,
            "cvode_calls": cvode_calls,
            "skipped_calls": skipped_calls,
            "time_cvode": time_cvode,
            "time_ann": time_ann,
            "clusters": clusters,
        }


    # 1D PREMIXED (wrapper with plotting)
    def test_1D_premixed(self, phi, T0, pressure, dt, T_threshold=0.0, x_window=None):
        """One 1D premixed flame case with printed errors and plots (see run_case)."""

        return self.test_case("1D_premixed", {"phi": phi, "T0": T0, "pressure": pressure, "dt": dt,
                                              "T_threshold": T_threshold}, x_window)


    # 1D DIFFUSION (wrapper with plotting)
    def test_1D_diffusion(self, strain, T_ox, T_fuel, pressure, dt, width=0.02, T_threshold=0.0, x_window=None):
        """One 1D counterflow diffusion flame case with printed errors and plots (see run_case)."""

        return self.test_case("1D_diffusion", {"strain": strain, "T_ox": T_ox, "T_fuel": T_fuel, "pressure": pressure,
                                               "dt": dt, "width": width, "T_threshold": T_threshold}, x_window)

#-----------------------------------------------------------------------
#   SERIES OF TEST CASES (nn_testing.yaml)
#-----------------------------------------------------------------------

    def run_testing(self):
        """Run the series of test cases of the testing parameters (nn_testing.yaml) with run: true,
        then the evaluation on the validation set if selected. Returns the summaries of the series.
        With MPI, the cases of each series are shared between the ranks (run_series), and the validation set and the
        speed-up benchmark are done by rank 0 only."""

        summaries = {}
        for case_type in CASE_TYPES:
            series = self.testing_parameters[case_type]
            if series["run"]:
                summaries[case_type] = self.run_series(case_type, series)

        # Validation set and benchmark: rank 0 only
        if self.rank == 0:
            validation = self.testing_parameters["validation_set"]
            if validation["run"]:
                self.evaluate_on_validation_set(max_points_scatter=validation["max_points_scatter"])
                self.hybrid_criteria_on_validation_set(os.path.join(self.output_folder, "plots_validation"),
                                                    validation["max_points_scatter"])
                self.validation_error_maps(os.path.join(self.output_folder, "validation_error_maps"))

            benchmark = self.testing_parameters["speedup_benchmark"]
            if benchmark["run"]:
                self.benchmark_speedup(benchmark["batch_sizes"], benchmark["dt"], benchmark["pressure"], benchmark["nb_states_cvode"])

        return summaries


    def benchmark_speedup(self, batch_sizes, dt, pressure, nb_states_cvode):
        """Speed-up of the ANN on batches of states, as called in a CFD code, written in
        TESTING_<model>/speedup_benchmark.csv. Returns the table.

        States are drawn from the validation sets of training_data.h5 (with their clusters, so the
        clustering time is not included). For each batch size, the ANN time is the minimum over 3 calls
        of NNInference.advance on the whole batch. CVODE advances each state with a new reactor, as at
        each time step of a CFD code: its time per state [s] is measured on nb_states_cvode states.
        dt: time step [s] (the training time step for constant time step models), pressure [Pa].
        """

        inf = self.inference

        # Validation states of all clusters: T [K], Y [-] of all species, cluster
        T_val, Y_val, _, _, clusters_val = self._validation_states()

        # CVODE time per state [s]
        rng = np.random.default_rng(0)
        idx = rng.choice(len(T_val), size=nb_states_cvode)
        start = perf_counter()
        for i in idx:
            self.advance_state_CVODE(T_val[i], Y_val[i], pressure, dt)
        time_cvode_per_state = (perf_counter() - start) / nb_states_cvode

        # ANN time of each batch [s] (first call excluded: initialization of the networks)
        inf.advance(T_val[:1], Y_val[:1], pressure, dt, clusters_val[:1], self.yk_renormalization)
        rows = []
        for batch_size in batch_sizes:
            idx = rng.choice(len(T_val), size=batch_size)

            times = []
            for _ in range(3):
                start = perf_counter()
                inf.advance(T_val[idx], Y_val[idx], pressure, dt, clusters_val[idx], self.yk_renormalization)
                times.append(perf_counter() - start)

            time_ann = min(times)
            rows.append({"batch_size": batch_size, "time_ann": time_ann, "time_ann_per_state": time_ann / batch_size,
                         "time_cvode_per_state": time_cvode_per_state,
                         "speedup": time_cvode_per_state * batch_size / time_ann})

        table = pd.DataFrame(rows)
        table.to_csv(os.path.join(self.output_folder, "speedup_benchmark.csv"), index=False)
        print(f"\n>> Speed-up benchmark ({inf.device}, {torch.get_num_threads()} torch threads):\n{table.to_string(index=False)}")

        return table


    def run_series(self, case_type, series):
        """Run all the cases of a series and write their errors in TESTING_<model>/summary_<case_type>.yaml.

        series: section of nn_testing.yaml: parameters of run_case (a list of values is swept, all
        combinations are run), plots (plots of each case), x_window ([x_min, x_max] [m] of the
        1D errors and plots, full domain if null), conditions_file (sim_test_*.csv of a flamelets database
        whose conditions replace those of the series, see read_conditions_file, not used if null).
        Returns the summary: errors of each case, mean and standard deviation over the cases, and the
        simulation error aggregated per dt (E(dt)). A case that fails (e.g. the ANN diverges and Cantera cannot set
        its state) is skipped: the series continues, and the number of failed cases (n_failed, for 0D also per cluster of the
        network of their last ANN step: n_failed_per_cluster) and their parameters, errors (and cluster for 0D)
        (failed_cases) are printed, logged (CASE_FAILED, SERIES_FAILURES) and written in the summary. A 0D case that fails
        only during its stability steps after equilibrium is not failed: its errors until equilibrium are kept, and it
        is counted in n_unstable, with its parameters and error message in unstable_cases (logged CASE_UNSTABLE). The errors of each case are also written in
        simulation_errors_<case_type>.csv, and E(dt) in simulation_errors_<case_type>_by_dt.csv (plotted in
        simulation_errors_<case_type>_by_dt.png), with the mean contribution of each variable (plotted in
        simulation_errors_<case_type>_by_variable.png) and the mean speed-up. The errors per cluster and
        dt (mean over the steps or grid points advanced by the network of each cluster) are written in
        simulation_errors_<case_type>_by_cluster.csv.

        With MPI (comm of NNTesting), rank r runs the cases r, r + nb_ranks, r + 2 nb_ranks, ... of the series (with
        their plots); rank 0 gathers the results, in the order of the series, and writes the summary, returned on all
        ranks.
        """

        x_window = series.get("x_window")

        # Conditions of the test simulations of a flamelets database
        conditions = None
        if series.get("conditions_file") is not None:
            conditions = read_conditions_file(series["conditions_file"], case_type)

        cases = series_cases(series, conditions)

        if self.rank == 0:
            print(f"\n>> Series {case_type}: {len(cases)} cases on {self.nb_ranks} MPI ranks")

        # Results of the cases of this rank, each with the index of its case in the series
        entries = []
        failed = []         # Cases that failed: parameters and error message
        unstable = []       # 0D cases that failed during the stability steps after equilibrium: parameters and error message
        point_errors = []   # Errors of each step (0D) or grid point (1D), for the errors per cluster
        for i_case in range(self.rank, len(cases), self.nb_ranks):
            case = cases[i_case]

            print(f"\n>> {case_type}: {case}")
            self._log(f"CASE {case_type} {case}")

            # Trajectory of the 0D case, set by _run_0D_case (None: no data of a previous case for a failure before it)
            self.failed_0D = None

            # A failing case (e.g. diverging ANN) is recorded and skipped
            try:
                result = self.run_case(case_type, case)
                errors = self.case_errors(case_type, result, x_window)
            except Exception as error:
                message = one_line_message(error)
                print(f">> CASE FAILED: {message}")
                self._log(f"CASE_FAILED {case_type} {case}: {message}")
                failure = {"params": case, "error": message}

                # 0D: cluster of the network of the last ANN step (None: failure before the first ANN step)
                if case_type.startswith("0D"):
                    failure["cluster"] = None if self.failed_0D is None else self.failed_0D["cluster_last"]

                failed.append((i_case, failure))

                # 0D: temperature until the failure, in the folder of the case followed by _FAILED
                if series["plots"] and case_type.startswith("0D") and self.failed_0D is not None:
                    plots.plot_0D_failed_temperature(self.failed_0D, self.inference.nb_clusters, message,
                                                     self._case_folder(case_type, case) + "_FAILED")

                plt.close("all")
                continue

            print_errors(errors)

            # 0D: failure during the stability steps, errors until equilibrium kept
            if result.get("stability_error") is not None:
                print(f">> CASE UNSTABLE: {result['stability_error']}")
                self._log(f"CASE_UNSTABLE {case_type} {case}: {result['stability_error']}")
                unstable.append((i_case, {"params": case, "error": result["stability_error"]}))

            if series["plots"]:
                self.plot_case(case_type, case, result, x_window)
                plt.close("all")

            entries.append((i_case, {"params": case, "errors": errors}))

            # Errors of each point, with the cluster of its network and the time step
            x_ann, x_ref, clusters = self._error_points(case_type, result, x_window)
            points = pd.DataFrame(metrics.normalized_errors(x_ann, x_ref, self.std_train), columns=self._error_names())
            points.insert(0, "cluster", clusters)
            points.insert(0, "dt", case["dt"])
            point_errors.append((i_case, points))

        # Results of all ranks on rank 0 (MPI)
        if self.comm is not None:
            gathered = self.comm.gather((entries, failed, point_errors, unstable), root=0)
            if self.rank == 0:
                entries = [item for results in gathered for item in results[0]]
                failed = [item for results in gathered for item in results[1]]
                point_errors = [item for results in gathered for item in results[2]]
                unstable = [item for results in gathered for item in results[3]]

        # Summary written by rank 0, returned on all ranks
        summary = None
        if self.rank == 0:
            in_order = lambda items: [item for _, item in sorted(items, key=lambda indexed: indexed[0])]
            summary = self._series_summary(case_type, cases, in_order(entries), in_order(failed), in_order(point_errors),
                                           in_order(unstable))
        if self.comm is not None:
            summary = self.comm.bcast(summary, root=0)

        return summary


    def _series_summary(self, case_type, cases, entries, failed, point_errors, unstable):
        """Summary of a series (see run_series) from the results of its cases, in the order of the series: entries
        (parameters and errors of the cases that ran), failed (parameters and error message of the failed cases),
        point_errors (errors of each step or grid point, one table per case). 0D: failed cases also counted per cluster
        of the network of their last ANN step (n_failed_per_cluster, none: failure before the first ANN step).
        unstable: parameters and error message of the 0D cases that failed during the stability steps (n_unstable). Writes the summary and the tables of
        errors in TESTING_<model>/ and returns the summary."""

        # Number of failed cases
        msg = f"SERIES_FAILURES {case_type}: {len(failed)} failed cases of {len(cases)}"
        if case_type.startswith("0D"):
            msg += f", {len(unstable)} unstable after equilibrium"
        print(f"\n>> {msg}")
        self._log(msg)

        # Number of failed cases, and for 0D their number per cluster of the last ANN step (none: failure before it)
        failures = {"n_failed": len(failed)}
        if case_type.startswith("0D") and len(failed) > 0:
            clusters = [failure["cluster"] for failure in failed]
            per_cluster = {cluster: clusters.count(cluster) for cluster in sorted(set(clusters) - {None})}
            if None in clusters:
                per_cluster["none"] = clusters.count(None)
            failures["n_failed_per_cluster"] = per_cluster

        # 0D: cases failed during the stability steps only
        if case_type.startswith("0D"):
            failures["n_unstable"] = len(unstable)
            failures["unstable_cases"] = unstable

        # All cases failed: summary of the failures only
        if len(entries) == 0:
            summary = {"n_cases": 0, **failures, "failed_cases": failed}
            with open(os.path.join(self.output_folder, f"summary_{case_type}.yaml"), "w") as file:
                yaml.dump(summary, file, default_flow_style=False, sort_keys=False)
            return summary

        # Mean and standard deviation over the cases (cases without value, e.g. no ignition, are skipped)
        mean, std = {}, {}
        for key in entries[0]["errors"]:
            values = [entry["errors"][key] for entry in entries if entry["errors"][key] is not None]
            mean[key], std[key] = metrics.mean_std(values)

        summary = {"n_cases": len(entries), **failures, "mean": mean, "std": std, "cases": entries,
                   "failed_cases": failed}

        # Table of the errors of each simulation (one row per case: parameters and errors)
        table = pd.DataFrame([{**entry["params"], **entry["errors"]} for entry in entries])
        table.to_csv(os.path.join(self.output_folder, f"simulation_errors_{case_type}.csv"), index=False)

        # Simulation error aggregated over the simulations of each dt, E(dt)
        if "E_sim" in table:
            grouped = table.groupby("dt")
            by_dt = grouped["E_sim"].agg(E_mean="mean", E_std=lambda e: e.std(ddof=0), nb_simulations="count")

            # Mean contribution of each variable (E_T, E_<species>) and mean speed-up
            variables = self._error_names()
            by_dt = by_dt.join(grouped[variables].mean()).join(grouped["speedup"].mean().rename("speedup_mean"))

            by_dt.to_csv(os.path.join(self.output_folder, f"simulation_errors_{case_type}_by_dt.csv"))
            plots.plot_simulation_errors_by_dt(table, by_dt, case_type, self.output_folder)
            plots.plot_errors_per_variable(by_dt, variables, case_type, self.output_folder)
            summary["E_sim_by_dt"] = {float(dt): {key: float(value) for key, value in row.items()} for dt, row in by_dt.iterrows()}

            # Error of each case in the (T0, phi) plane, with the failed cases (series with phi: 0D ignition, 1D premixed)
            if "phi" in table and "T0" in table:
                plots.plot_errors_T_phi(table, failed, case_type, self.output_folder)

        # Errors per cluster and dt: mean over the steps (0D) or grid points (1D) advanced by the network of the cluster
        # (cluster -1: no chemistry, 1D points below T_threshold or inactive states; -2: steps done by CVODE)
        points = pd.concat(point_errors)
        variables = self._error_names()
        points["E_sim"] = points[variables].mean(axis=1)
        by_cluster = points.groupby(["dt", "cluster"]).agg(nb_points=("E_sim", "size"), E_mean=("E_sim", "mean"),
                                                           E_std=("E_sim", lambda e: e.std(ddof=0)),
                                                           **{var: (var, "mean") for var in variables})
        by_cluster.to_csv(os.path.join(self.output_folder, f"simulation_errors_{case_type}_by_cluster.csv"))

        with open(os.path.join(self.output_folder, f"summary_{case_type}.yaml"), "w") as file:
            yaml.dump(summary, file, default_flow_style=False, sort_keys=False)

        return summary


    def test_case(self, case_type, case, x_window=None):
        """Run one case, print its errors and write its plots. Returns the errors."""

        result = self.run_case(case_type, case)
        errors = self.case_errors(case_type, result, x_window)
        print_errors(errors)
        self.plot_case(case_type, case, result, x_window)

        return errors


    def run_case(self, case_type, case):
        """Result of one case of type case_type ("0D_ignition", "0D_pyrolysis", "1D_premixed" or
        "1D_diffusion"), case: dict of the parameters of the corresponding run_*_case method."""

        if case_type == "0D_ignition":
            return self.run_0D_ignition_case(**case)

        elif case_type == "0D_pyrolysis":
            return self.run_0D_pyrolysis_case(**case)

        elif case_type == "1D_premixed":
            return self.run_1D_premixed_case(**case)

        elif case_type == "1D_diffusion":
            return self.run_1D_diffusion_case(**case)

        raise ValueError(f"Unknown case type {case_type}, expected one of {CASE_TYPES}")


    def case_errors(self, case_type, result, x_window=None):
        """Errors of the ANN compared to CVODE for the result of one case (dict of floats, None if not defined).

        0D: simulation error E_sim [-] and its contributions E_<variable> (see _simulation_errors) over all the
        time steps, i.e. until CVODE equilibrium (equilibrium_steps, equilibrium_reached), error on the final temperature [%], ignition delays [s]
        (time at which T exceeds T0 + 200 K) and their error [%] (ignition only), drifts after equilibrium (T_drift [K],
        Y_drift_<species>_percent [%] of the species of drift_species, see _run_0D_case, None if not run).
        1D: a priori error E_sim [-], normalized as for 0D, on the states after one step dt from each grid
        point in x_window (mean over the points instead of the time steps), L2 error of the reaction
        rates of spec_to_plot over x_window (see NN_testing_metrics.l2_error), numbers of ANN and CVODE calls.
        Both: CPU times of the chemistry of CVODE and ANN (time_cvode, time_ann [s]) and speedup = time_cvode / time_ann.
        """

        errors = {}

        # Simulation error, normalized with the training standard deviations
        x_ann, x_ref, _ = self._error_points(case_type, result, x_window)
        errors.update(self._simulation_errors(x_ann, x_ref))

        # 0D reactors
        if case_type.startswith("0D"):

            errors["equilibrium_steps"] = len(result["states_ref"]) - 1
            errors["equilibrium_reached"] = bool(result["equilibrium_reached"])

            errors["T_final_error_percent"] = float(metrics.relative_error_percent(result["Teq_ref"], result["Teq_ann"]))

            # Ignition delays (no delay if CVODE does not ignite)
            if case_type == "0D_ignition":
                errors["tau_ign_cvode"] = float(result["tau_ign_cvode"])
                errors["tau_ign_ann"] = float(result["tau_ign_ann"])
                errors["tau_ign_error_percent"] = None
                if result["tau_ign_cvode"] > 0.0:
                    errors["tau_ign_error_percent"] = float(metrics.relative_error_percent(result["tau_ign_cvode"], result["tau_ign_ann"]))

            # Stability after equilibrium (None if not run)
            errors["T_drift"] = result["T_drift"]
            for spec, drift in result["Y_drift"].items():
                errors[f"Y_drift_{spec}_percent"] = drift

        # 1D flames
        else:
            grid = result["flame"].grid
            for spec in self.spec_to_plot:
                k = self.inference.spec_list_ref.index(spec)
                errors[f"L2_error_omega_{spec}"] = metrics.l2_error(grid, result["Omega_ann"][k], result["Omega_exact"][k], x_window)

        errors["ann_calls"] = result["ann_calls"]
        errors["cvode_calls"] = result["cvode_calls"]

        # CPU times of the chemistry [s] and speed-up of the ANN
        errors["time_cvode"] = result["time_cvode"]
        errors["time_ann"] = result["time_ann"]
        errors["speedup"] = result["time_cvode"] / result["time_ann"]

        return errors


    def _error_points(self, case_type, result, x_window=None):
        """Variables of the simulation error (see _error_variables) of the ANN and the reference, (n, 1 + N_S),
        and cluster of the network of each point (n): -1 no chemistry, -2 CVODE.

        0D: states after each time step (initial state excluded). 1D: states after one step dt from each
        grid point in x_window [m] (all points if None).
        """

        # 0D reactors: time steps
        if case_type.startswith("0D"):
            x_ann = self._error_variables(result["states_ann"][1:])
            x_ref = self._error_variables(result["states_ref"][1:])
            return x_ann, x_ref, result["clusters"]

        # 1D flames: grid points of x_window
        grid = result["flame"].grid
        in_window = np.ones(len(grid), dtype=bool)
        if x_window is not None:
            in_window = (grid >= x_window[0]) & (grid <= x_window[1])

        x_ann = self._error_variables(np.column_stack([result["T_dt_ann"], result["Yt_dt_ann"].T])[in_window])
        x_ref = self._error_variables(np.column_stack([result["T_dt_exact"], result["Yt_dt_exact"].T])[in_window])

        return x_ann, x_ref, result["clusters"][in_window]


    def _simulation_errors(self, x_ann, x_ref):
        """Simulation error E_sim [-] and its contributions E_T, E_<species> [-] of each variable
        (see NN_testing_metrics.normalized_errors_per_variable): E_sim is their mean."""

        per_variable = metrics.normalized_errors_per_variable(x_ann, x_ref, self.std_train)

        errors = {"E_sim": float(per_variable.mean())}
        for name, value in zip(self._error_names(), per_variable):
            errors[name] = float(value)

        return errors


    def _error_names(self):
        """Names of the contributions of the variables to the simulation error: E_T, E_<species>."""

        return ["E_T"] + [f"E_{spec}" for spec in self.inference.spec_list_ANN]


    def _case_folder(self, case_type, case):
        """Folder of the plots of one case: TESTING_<model>/<case_type>_<parameters>/."""

        # Folder named after the parameters of the case, floats with 4 significant digits (except the pressure).
        # Numerical parameters are not in the name: they are in nn_testing.yaml and summary_<case_type>.yaml
        numerical_parameters = ["max_simulation_time", "T_eq_tolerance", "dT_tolerance", "stability_factor", "cvode_initial_steps"]
        names = []
        for key, value in case.items():
            if key in numerical_parameters:
                continue

            if isinstance(value, float) and key != "pressure":
                names.append(f"{key}#{value:.4g}")
            else:
                names.append(f"{key}#{value}")

        return os.path.join(self.output_folder, case_type + "_" + "_".join(names))

    def plot_case(self, case_type, case, result, x_window=None):
        """Plots of one case in TESTING_<model>/<case_type>_<parameters>/."""

        folder = self._case_folder(case_type, case)

        # 0D reactors: time evolutions
        if case_type.startswith("0D"):
            plots.plot_0D_case(result, folder, self.spec_to_plot, self.inference.spec_list_ref, self.inference.remove_N2, self.loss_weighting_eps, self.drift_species)

            # Cluster of each step, with the ANN temperature before the step (steps until equilibrium)
            clusters = result["clusters"]
            plots.plot_clusters(result["time_vect"][:len(clusters)], clusters, result["states_ann"][:len(clusters), 0],
                                self.inference.nb_clusters, '$t$ [ms]', folder + "/clusters.png")

        # 1D flames: reaction rates along the flame
        else:
            grid = result["flame"].grid
            plots.plot_1D_reaction_rates(grid, result["Omega_exact"], result["Omega_ann"],
                                         self.spec_to_plot, self.inference.spec_list_ref, folder, x_window)
            plots.plot_log_Omega(grid, result["Omega_norm_ref"], grid, result["Omega_norm_ann"], self.loss_weighting_eps,
                                 '$x$ [m]', folder + "/log10_Omega.png", x_window)

            # Cluster of each grid point, with the temperature of the flame
            plots.plot_clusters(grid, result["clusters"], result["flame"].T, self.inference.nb_clusters, '$x$ [m]',
                                folder + "/clusters.png", x_window)

#-----------------------------------------------------------------------
#   ANN AND CVODE ADVANCEMENT OF ONE STATE
#-----------------------------------------------------------------------

    def _Omega_steps(self, states_old, states_new, dt, pressure, Yc_u):
        """Norm Omega [-] (n) of the scaled increments of n steps from states_old to states_new ([T [K], Y_k [-]] of
        all species, (n, 1 + n_species)): Omega^2 = sum_k (omega_k / sigma_k)^2, with omega_k the increment of the
        transformed mass fraction of the network species (transform of the outputs) and sigma_k the standard deviation
        of the outputs of the cluster of the state before the step (see tools/loss_weighting.py). dt [s], pressure
        [Pa], Yc_u [-] (scalar or n): unburnt progress variable species mass fraction, for progvar clustering."""

        inf = self.inference
        cols = [inf.spec_list_ref.index(spec) for spec in inf.spec_list_ANN]

        Y_t_old = transforms.transform_species(states_old[:, 1:][:, cols], inf.spec_list_ANN, inf.log_transform_Y,
                                               inf.threshold, inf.lambda_bct, inf.log_excluded_species)
        Y_t_new = transforms.transform_species(states_new[:, 1:][:, cols], inf.spec_list_ANN, inf.log_transform_Y,
                                               inf.threshold_Y, inf.lambda_bct, inf.log_excluded_species)

        clusters = self._clusters_of_states(states_old, dt, pressure, Yc_u)
        std = np.array([inf.Yscaler_list[i_cluster][:, 1] for i_cluster in clusters])

        return np.sqrt(np.sum(((Y_t_new - Y_t_old) / std)**2, axis=1))


    def _clusters_of_states(self, states, dt, pressure, Yc_u):
        """Clusters (n) of the states [T [K], Y_k [-]] (n, 1 + n_species) advanced by dt [s] (see attribute_cluster)."""

        n = len(states)

        # One network: no clustering
        if self.inference.nb_clusters == 1:
            return np.zeros(n, dtype=int)

        # Progress variable, only used by progvar clustering (equilibrium of each state)
        progvar = np.zeros(n)
        if self.inference.clustering_method == "progvar":
            Yc_u = np.broadcast_to(Yc_u, n)
            progvar = np.array([self.compute_progvar(states[i], pressure, Yc_u[i]) for i in range(n)])

        return np.asarray(self.inference.attribute_clusters(states[:, 0], states[:, 1:], dt, progvar), dtype=int)


    def _chemistry_step(self, T, Y, pressure, dt, progvar, hybrid=True):
        """One chemistry step by dt [s] of the state T [K], Y [-] (all species) at pressure [Pa], as in a CFD code,
        with progress variable progvar [-] (progvar clustering). Shared by the 0D cases and the 1D flames.

        Inactive state (skip_inactive): kept unchanged. Otherwise ANN of the cluster of the state, replaced by CVODE if
        the hybrid model (hybrid_ann_cvode) rejects it; hybrid=False: ANN alone (stability steps after equilibrium).

        Returns T_new [K], Y_new [-] and the cluster of the step: -1 no chemistry (inactive state), -2 CVODE, else the
        cluster of the network. The cluster of the network is also kept in failed_0D (cluster_last) for a 0D case.
        """

        # Inactive state: kept unchanged
        if self.skip_inactive and self.is_inactive(T, Y, pressure, dt):
            return T, Y, -1

        # ANN of the cluster of the state
        cluster = self.attribute_cluster(np.append(T, Y), dt, progvar)
        if self.failed_0D is not None:
            self.failed_0D["cluster_last"] = cluster

        T_new, Y_new, cvode_needed = self.advance_state_NN(T, Y, pressure, dt, cluster)

        # Hybrid model: CVODE if the conservation errors of the ANN are too large
        if hybrid and cvode_needed:
            T_new, Y_new = self.advance_state_CVODE(T, Y, pressure, dt)
            return T_new, Y_new, -2

        return T_new, Y_new, cluster


    def attribute_cluster(self, state, dt, progvar):
        """Cluster of the state [T [K], Y_k [-]] (all species) advanced by dt [s], with progress variable
        progvar [-] (see NNInference.attribute_clusters)."""

        return int(self.inference.attribute_clusters(np.array([state[0]]), np.reshape(state[1:], (1, -1)),
                                                     dt, np.array([progvar]))[0])


    # CVODE solver   
    def is_inactive(self, T, Y, pressure, dt):
        """True if the chemistry of the state T [K], Y [-] (all species) at pressure [Pa] is negligible over dt [s]
        (see tools/skip_inactive.py)."""

        return not active_states(self.gas, np.array([T]), np.reshape(Y, (1, -1)), pressure, dt)[0]

    def advance_state_CVODE(self, T_old, Y_old, pressure, dt):
        # Gas object modification
        self.gas.TPY= T_old, pressure, Y_old
            
        r = ct.IdealGasConstPressureReactor(self.gas)
        
        # Initializing reactor
        sim = ct.ReactorNet([r])
        states = ct.SolutionArray(self.gas, extra=['t'])
        
        # Advancing solution
        sim.advance(dt)
        states.append(r.thermo.state, t=dt)
        
        # New state
        T_new = states.T[0]
        Y_new = states.Y[0,:]

        return T_new, Y_new

    # NN model
    def advance_state_NN(self, T_old, Y_old, pressure, dt, cluster):
        """ANN advancement by dt [s] of the state T_old [K], Y_old [-] (all species) at pressure [Pa],
        with the network of cluster (see NNInference.advance).

        Returns T_new [K], Y_new [-] and cvode_needed: True if the hybrid model (hybrid_ann_cvode) rejects the ANN step,
        its conservation errors being too large (see use_cvode; always False without hybrid model)."""

        T_new, Y_new, e_sum, e_e = self.inference.advance(np.array([T_old]), np.reshape(Y_old, (1, -1)), pressure, dt,
                                                          np.array([cluster]), self.yk_renormalization)

        cvode_needed = bool(use_cvode(e_sum, e_e, self.hybrid_ann_cvode, self.hybrid_ann_cvode_tol)[0])

        return T_new[0], Y_new[0], cvode_needed

#-----------------------------------------------------------------------
#   ANALYZING ERRORS
#-----------------------------------------------------------------------

    def _training_std(self):
        """Standard deviations of [T, transformed Y_k of the network species] on the training inputs of all
        clusters, pooled from the scaler statistics of each cluster in training_data.h5."""

        cols = ["Temperature_X"] + [f"{spec}_X" for spec in self.inference.spec_list_ANN]

        means, variances, counts = [], [], []
        with h5py.File(f"{self.inference.dataset_path:s}/training_data.h5", 'r') as h5file_r:
            for i_cluster in range(self.inference.nb_clusters):
                grp = h5file_r[f"CLUSTER_{i_cluster}"]

                # Columns of the training inputs (T, species, possibly dt)
                cols_X = [c.decode() if isinstance(c, bytes) else str(c) for c in grp["X_train"].attrs["cols"]]
                idx = [cols_X.index(col) for col in cols]

                means.append(grp["Xscaler"][idx, 0])
                variances.append(grp["Xscaler"][idx, 1])
                counts.append(grp["X_train"].shape[0])

        _, var = metrics.pooled_mean_var(np.array(means), np.array(variances), counts)

        return transforms.scaler_std(var)


    def _error_variables(self, states):
        """[T [K], transformed Y_k of the network species] (n, 1 + N_S) of states [T, Y_k of all species]
        (n, 1 + n_species), transformed as the network inputs."""

        cols_ANN = [1 + self.inference.spec_list_ref.index(spec) for spec in self.inference.spec_list_ANN]
        Y_t = transforms.transform_species(states[:, cols_ANN], self.inference.spec_list_ANN, self.inference.log_transform_X,
                                           self.inference.threshold, self.inference.lambda_bct, self.inference.log_excluded_species)

        return np.column_stack([states[:, 0], Y_t])


    def _load_validation_data(self):
        """Load X_val/Y_val for each cluster from training_data.h5.

        This mirrors NN_manager.read_training_data/get_scalers_stats and is
        used by evaluate_on_validation_set.
        """

        if self._val_data_loaded:
            return

        self._X_val = []
        self._Y_val = []

        with h5py.File(f"{self.inference.dataset_path:s}/training_data.h5", 'r') as h5file_r:
            # In the order of the clusters (a sort of the names would put CLUSTER_10 before CLUSTER_2)
            for i_cluster in range(self.inference.nb_clusters):
                grp = h5file_r[f"CLUSTER_{i_cluster}"]
                X_val = grp['X_val'][:]
                Y_val = grp['Y_val'][:]
                self._X_val.append(X_val)
                self._Y_val.append(Y_val)

        self._val_data_loaded = True


    def _validation_states(self):
        """Validation states of training_data.h5 (all clusters), in physical space: T [K] (n) and Y [-]
        (n, n_species, all species) at t, Y_ref [-] (n, n_species) at t+dt (target of the network), dt [s] (n,
        None for a constant time step database) and cluster (n). N2, not predicted without N chemistry, closes
        the sum of the Y_k at t and is unchanged at t+dt."""

        inf = self.inference
        self._load_validation_data()
        ns = inf.nb_species_ANN

        T, Y_ANN, Y_ANN_ref, dt, clusters = [], [], [], [], []
        for i_cluster, (X_val, Y_val) in enumerate(zip(self._X_val, self._Y_val)):

            # Network inputs: T, transformed Y_k, (log(dt)); outputs: transformed Y_k at t+dt or differences
            X = transforms.unscale(X_val, inf.Xscaler_list[i_cluster][:, 0], inf.Xscaler_list[i_cluster][:, 1])
            y_t = transforms.unscale(Y_val, inf.Yscaler_list[i_cluster][:, 0], inf.Yscaler_list[i_cluster][:, 1])

            T.append(X[:, 0])
            Y_ANN.append(transforms.inverse_species(X[:, 1:1 + ns], inf.spec_list_ANN, inf.log_transform_X,
                                                    inf.lambda_bct, inf.log_excluded_species))
            Y_ANN_ref.append(transforms.output_to_Yk(X[:, 1:1 + ns], y_t, inf.spec_list_ANN, inf.output_omegas,
                                                     inf.log_transform_X, inf.log_transform_Y, inf.lambda_bct,
                                                     inf.log_excluded_species))
            if inf.dt_var:
                dt.append(np.exp(X[:, -1]))
            clusters.append(np.full(len(X), i_cluster))

        T, Y_ANN, Y_ANN_ref, clusters = np.concatenate(T), np.concatenate(Y_ANN), np.concatenate(Y_ANN_ref), np.concatenate(clusters)
        dt = np.concatenate(dt) if inf.dt_var else None

        # All species of the mechanism
        cols_ANN = [inf.spec_list_ref.index(spec) for spec in inf.spec_list_ANN]
        Y = np.zeros((len(T), inf.nb_species_ref))
        Y[:, cols_ANN] = Y_ANN
        if inf.remove_N2:
            Y[:, inf.spec_list_ref.index("N2")] = np.maximum(1.0 - Y_ANN.sum(axis=1), 0.0)
        Y_ref = Y.copy()
        Y_ref[:, cols_ANN] = Y_ANN_ref

        return T, Y, Y_ref, dt, clusters


    def _validation_output_errors(self):
        """Errors of the network outputs on the validation points of each cluster, in scaled space (what the loss
        sees): list over the clusters of (n_val, n_species_ANN) arrays, network output minus target, raw network
        output (before the element projection)."""

        self._load_validation_data()

        errors = []
        for i_cluster, (X_val, Y_val) in enumerate(zip(self._X_val, self._Y_val)):
            X_val_t = torch.tensor(X_val, dtype=torch.float64).to(self.inference.device)

            with torch.no_grad():
                Y_pred = self.inference.models_list[i_cluster](X_val_t).cpu().numpy()

            errors.append(Y_pred - Y_val)

        return errors


    def validation_error_maps(self, folder, gridsize=50, mincnt=10, mincnt_fraction=50):
        """Maps of the errors of the network outputs on the validation points, per species of spec_to_plot
        predicted by the network: hexagonal bins in the plane (c, log10 Y_k(t)), with c the progress variable [-]
        of the points (Prog_var_val of training_data.h5), or T [K] at t for databases processed before it was
        stored.

        Error of point i for species k, in transformed units (the unit of the network output before scaling,
        comparable between clusters): e_k,i = (y_pred - y_target)_k,i * sigma_k, with sigma_k the standard deviation
        of the output scaler of the cluster of the point. The output is the increment over dt of the transformed
        Y_k (e.g. log Y_k) with output_omegas, the transformed Y_k(t+dt) otherwise. e > 0: Y_k(t+dt) predicted too
        high (the transforms increase with Y_k).

        In each bin b of N_b >= mincnt points (gridsize bins along x): bias = mean of e_k over the bin, scatter =
        standard deviation of e_k over the bin, with bias^2 + scatter^2 = mean of e_k^2 (MSE of the bin). Bias
        fraction = bias / RMS in [-1, 1] (RMS^2 = bias^2 + scatter^2): +-1 for a systematic error, 0 for a random
        one, in bins of N_b >= mincnt_fraction points (a random error gives |bias / RMS| ~ 1/sqrt(N_b)).

        Writes bias_<species>.png, scatter_<species>.png and bias_fraction_<species>.png in folder (recreated).
        Returns {species: (bias, scatter, bias_fraction)}, values of the bins shown."""

        inf = self.inference
        plots.new_folder(folder)

        # Errors in transformed units, all clusters (same order of the points as _validation_states)
        errors = [diff * inf.Yscaler_list[i_cluster][:, 1] for i_cluster, diff in enumerate(self._validation_output_errors())]
        errors = np.concatenate(errors)

        # States at t: Y_k for the y axis, T for databases without progress variable
        T, Y, _, _, _ = self._validation_states()

        # Progress variable of the validation points, None if a cluster does not have it
        with h5py.File(f"{inf.dataset_path:s}/training_data.h5", 'r') as h5file_r:
            groups = [h5file_r[f"CLUSTER_{i_cluster}"] for i_cluster in range(inf.nb_clusters)]
            if all("Prog_var_val" in grp for grp in groups):
                x, xlabel = np.concatenate([grp["Prog_var_val"][:] for grp in groups]), "$c$ [-]"
            else:
                x, xlabel = T, "$T$ [K]"

        # Name of the network output in the labels of the color bars
        output_name = r"\tilde{{Y}}_{{{spec}}}(t+dt)"
        if inf.output_omegas:
            output_name = r"\Delta\tilde{{Y}}_{{{spec}}}"

        maps = {}
        for spec in self.spec_to_plot:

            # Species not predicted by the network (N2 without N chemistry)
            if spec not in inf.spec_list_ANN:
                continue

            k = inf.spec_list_ANN.index(spec)
            log_Y = np.log10(np.maximum(Y[:, inf.spec_list_ref.index(spec)], max(inf.threshold, plots.LOG_FLOOR)))
            name = output_name.format(spec=plots.species_math(spec))

            bias = plots.plot_validation_error_map(x, log_Y, errors[:, k], "bias", xlabel, plots.species_math(spec),
                                                   f"Bias of ${name}$ [-]", os.path.join(folder, f"bias_{spec}.png"),
                                                   gridsize, mincnt)
            scatter = plots.plot_validation_error_map(x, log_Y, errors[:, k], "scatter", xlabel, plots.species_math(spec),
                                                      f"Scatter of ${name}$ [-]", os.path.join(folder, f"scatter_{spec}.png"),
                                                      gridsize, mincnt)
            fraction = plots.plot_validation_error_map(x, log_Y, errors[:, k], "bias_fraction", xlabel,
                                                       plots.species_math(spec), f"Bias / RMS of ${name}$ [-]",
                                                       os.path.join(folder, f"bias_fraction_{spec}.png"), gridsize,
                                                       mincnt_fraction)
            maps[spec] = (bias, scatter, fraction)

        return maps


    def hybrid_criteria_on_validation_set(self, folder, max_points_scatter=50000):
        """A priori check of the conservation errors of the hybrid ANN/CVODE model (see NN_inference.use_cvode) on
        the validation states, as Fig. 12 of Mehl & Aubagnac-Karkar, Phys. Fluids 35, 067115 (2023),
        https://doi.org/10.1063/5.0151026.

        For each validation state, one ANN step (with the element correction yk_renormalization) is compared to
        the target of the database: E [-] is the mean over [T, transformed Y_k of the network species] of
        |x_ANN - x_ref| / sigma, as the simulation error E_sim (sigma: standard deviations of the training inputs).
        The temperatures at t+dt follow from the enthalpy conservation (NNInference.temperature_after) for both.
        e_sum = |sum_k Y_k - 1| and e_e (largest relative error on the element mass fractions) are those of the
        ANN prediction before element correction.

        Writes hybrid_e_sum.png and hybrid_e_elements.png in folder (scatter plots of e_sum and e_e against E),
        with hybrid_ann_cvode_tol on the plot of the criterion selected by hybrid_ann_cvode. Returns E, e_sum, e_e (n).
        """

        inf = self.inference
        T, Y, Y_ref, dt, clusters = self._validation_states()

        # ANN step (dt is not a network input for a constant time step database; P is not used)
        dt_network = dt if dt is not None else np.nan
        T_ann, Y_ann, e_sum, e_e = inf.advance(T, Y, np.nan, dt_network, clusters, self.yk_renormalization)
        T_ref = inf.temperature_after(T, Y, Y_ref)

        # Error of the step, mean over the variables of the normalized differences
        x_ann = self._error_variables(np.column_stack([T_ann, Y_ann]))
        x_ref = self._error_variables(np.column_stack([T_ref, Y_ref]))
        E = metrics.normalized_errors(x_ann, x_ref, self.std_train).mean(axis=1)

        # Plots, with the threshold of the selected criterion
        tol_sum = self.hybrid_ann_cvode_tol if self.hybrid_ann_cvode == 1 else None
        tol_e = self.hybrid_ann_cvode_tol if self.hybrid_ann_cvode == 2 else None
        plots.plot_hybrid_criterion(E, e_sum, T, tol_sum, r"$e_\Sigma$ [-]", "hybrid_e_sum.png", folder, max_points_scatter)
        plots.plot_hybrid_criterion(E, e_e, T, tol_e, r"$e_e$ [-]", "hybrid_e_elements.png", folder, max_points_scatter)

        return E, e_sum, e_e


    def evaluate_on_validation_set(self, scatter_folder=None, max_points_scatter=50000):
        """Evaluate ANN predictions against Y_val stored in training_data.h5.

        For each cluster:
          * Read X_val / Y_val from training_data.h5
          * Run the corresponding ANN model
          * Compare predicted vs target values in scaled space and (approx.)
            physical space using the existing inverse-scaling helpers
          * Compute basic statistics (MSE, MAE, RMSE) per output dimension
          * Generate scatter plots of errors

        Parameters
        ----------
        scatter_folder : str or None
            Directory where scatter plots are written (default
            TESTING_<model>/plots_validation). Existing folder is removed.
        max_points_scatter : int
            Maximum number of validation points plotted per cluster for
            scatter plots (random subsampling if larger).
        """

        # Load validation data from training_data.h5
        self._load_validation_data()

        # Prepare output folder (default: TESTING_<model>/plots_validation)
        if scatter_folder is None:
            scatter_folder = os.path.join(self.output_folder, "plots_validation")
        plots.new_folder(scatter_folder)

        all_stats = []

        for i_cluster, diff_scaled in enumerate(self._validation_output_errors()):

            std_Y = self.inference.Yscaler_list[i_cluster][:, 1]

            # Statistics for this cluster, in scaled and unscaled spaces
            all_stats.append({"cluster": i_cluster, **metrics.validation_errors(diff_scaled, std_Y)})

            # Scatter plot of unscaled errors (the mean of the scaler cancels in the difference)
            plots.plot_validation_errors(diff_scaled * std_Y, i_cluster, scatter_folder, max_points_scatter)

        # Simple console summary
        for stats in all_stats:
            i_cluster = stats["cluster"]
            mse_phys_mean = float(np.mean(stats["mse_phys"]))
            rmse_phys_mean = float(np.mean(stats["rmse_phys"]))
            print(f"[Validation] Cluster {i_cluster}: mean MSE={mse_phys_mean:.3e}, mean RMSE={rmse_phys_mean:.3e}")

        return all_stats



#-----------------------------------------------------------------------
#   THERMO-CHEMICAL FUNCTIONS 
#-----------------------------------------------------------------------
    # Progress variable
    def compute_progvar(self, state, pressure, Yc_u):
        """Progress variable c = (Yc - Yc_u) / (Yc_eq - Yc_u) [-], clipped to [0, 1].

        Same definition as in the databases (stochastic particles and flamelets).
        state: [T [K], Y_k [-]], pressure [Pa], Yc_u: progress variable species mass fraction
        in the unburnt mixture [-]. Yc_eq is computed at equilibrium (HP) from the current state.
        """
        # Equilibrium state in present conditions
        self.gas.TPY = state[0], pressure, state[1:]
        self.gas.equilibrate('HP')

        Yc_eq = self.gas.Y[self.inference.pv_ind].sum()
        Yc = state[1:][self.inference.pv_ind].sum()

        denom = Yc_eq - Yc_u
        progvar = (Yc - Yc_u) / denom if denom > 1e-10 else 0.0

        # Clipping
        progvar = min(max(progvar, 0.0), 1.0)

        return progvar
