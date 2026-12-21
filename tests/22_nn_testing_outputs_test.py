"""
Test 22: NNTesting error metrics and plots.

Builds a small H2 learning database (N2 removed) and trains a model for one epoch.
Check:
- error metrics (NN_testing_metrics.py): relative error, L2 error over a window, validation errors
  in unscaled space equal to the difference of the unscaled outputs, pooled statistics of groups,
  normalized simulation error (eq. 6 of Mehl & Aubagnac), for 0D cases and 1D flames (a priori).
- test_0D_ignition and test_0D_pyrolysis write their plots in TESTING_<model>/, including N2 when
  it is removed from the network species (the pyrolysis plots used to fail in this case).
- series_cases gives all combinations of the parameters given as lists, and with a conditions file
  (sim_test_*.csv of a flamelets database) one case per row of the file and per value of the other lists.
- the a priori check of the hybrid criteria on the validation states (e_sum and e_e against the mean error of
  the step) gives one value per state and writes its two plots.
- the validation error maps give the bias and scatter of each species of spec_to_plot predicted by the network,
  against T or, with Prog_var_val in the database, c; in each bin, bias^2 + scatter^2 is the mean squared error,
  and the bias fraction bias / RMS is in [-1, 1].
- run_testing (sections of nn_testing.yaml, networks on CPU with 1 thread) runs the selected series, including 1D premixed and
  diffusion flames, and writes their summaries (errors of each case, mean); evaluate_on_validation_set
  statistics and plots; the 0D simulation errors E_sim per case and per dt in CSV tables, with the
  training standard deviations as normalization, the contribution of each variable and the speed-up,
  the drifts after equilibrium, the errors per cluster, and the speed-up benchmark on batches.
- a failing case (e.g. diverging ANN) is skipped: the series continues, and the failed cases are counted,
  logged and written in the summary, also when all cases fail.
- a 0D case failing during its stability steps after equilibrium only is not failed: its errors until equilibrium
  are kept, its drift is None, and it is counted in n_unstable, logged and written in unstable_cases.

Independent of the other tests.
"""
import os
import glob
import h5py
import numpy as np
import pandas as pd
import oyaml as yaml
import torch
from ai_reacting_flows.ann_model_generation.NN_manager import NN_manager
from ai_reacting_flows.ann_model_generation.NN_testing import NNTesting, series_cases, read_conditions_file
import ai_reacting_flows.ann_model_generation.NN_testing_metrics as metrics
import ai_reacting_flows.ann_model_generation.NN_testing_plots as plots
import ai_reacting_flows.tools.transforms as transforms
from h2_learning_database import write_h2_learning_database, dt, pressure

testing_parameters = {"models_folder": "MODEL_TEST", "spec_to_plot": ["H2", "N2"], "yk_renormalization": 0,
                      "hybrid_ann_cvode": 0, "hybrid_ann_cvode_tol": 5.0e-05}

# Series as in nn_testing.yaml: 2 ignition cases, 1 premixed flame, 1 diffusion flame, validation set
series_parameters = {
    "0D_ignition": {"run": True, "plots": False, "phi": [0.5, 0.7], "T0": [1200.0], "pressure": [pressure],
                    "dt": [dt], "max_simulation_time": 3 * dt, "T_eq_tolerance": 1.0, "stability_factor": 1.0},
    "0D_pyrolysis": {"run": False},
    "1D_premixed": {"run": True, "plots": False, "phi": [0.6], "T0": [300.0], "pressure": [pressure], "dt": [dt],
                    "T_threshold": 600.0, "x_window": None},
    "1D_diffusion": {"run": True, "plots": True, "strain": [1000.0], "T_ox": [1000.0], "T_fuel": [300.0],
                     "pressure": [pressure], "dt": [dt], "width": 0.02, "T_threshold": 600.0, "x_window": None},
    "validation_set": {"run": True, "max_points_scatter": 50000},
    "speedup_benchmark": {"run": True, "batch_sizes": [1, 50], "dt": dt, "pressure": pressure, "nb_states_cvode": 5},
}


def test_metrics():
    assert np.isclose(metrics.relative_error_percent(2000.0, 1980.0), 1.0)

    # Constant difference 2 over [0.2, 0.6] m: 41 points of weight dx = 0.01 m
    x = np.linspace(0.0, 1.0, 101)
    assert np.isclose(metrics.l2_error(x, np.full(101, 3.0), np.full(101, 1.0), (0.2, 0.6)), np.sqrt(4.0 * 0.41))

    assert metrics.mean_std([]) == (0.0, 0.0)
    assert np.allclose(metrics.mean_std([1.0, 3.0]), (2.0, 1.0))

    # Unscaled errors: difference of the unscaled outputs
    rng = np.random.default_rng(0)
    Y_pred, Y_val = rng.normal(size=(50, 3)), rng.normal(size=(50, 3))
    mean_Y, std_Y = np.array([1.0, -2.0, 0.5]), np.array([0.1, 3.0, 1.0])
    diff = transforms.unscale(Y_pred, mean_Y, std_Y) - transforms.unscale(Y_val, mean_Y, std_Y)

    # Pooled statistics equal to the statistics of the union
    groups = [rng.normal(loc=i, scale=i + 1.0, size=(n, 2)) for i, n in enumerate([30, 50, 20])]
    mean, var = metrics.pooled_mean_var(np.array([g.mean(axis=0) for g in groups]),
                                        np.array([g.var(axis=0) for g in groups]), [len(g) for g in groups])
    assert np.allclose(mean, np.concatenate(groups).mean(axis=0))
    assert np.allclose(var, np.concatenate(groups).var(axis=0))

    # Simulation error of each variable: mean over steps of the normalized absolute differences
    x_ref = np.zeros((2, 3))
    x_ann = np.array([[2.0, 0.0, 1.0], [0.0, 4.0, 2.0]])
    assert np.allclose(metrics.normalized_errors_per_variable(x_ann, x_ref, np.array([2.0, 4.0, 1.0])), [0.5, 0.5, 1.5])

    errors = metrics.validation_errors(Y_pred - Y_val, std_Y)
    assert np.allclose(errors["mse_phys"], np.mean(diff**2, axis=0))
    assert np.allclose(errors["mae_phys"], np.mean(np.abs(diff), axis=0))
    assert np.allclose(errors["rmse_scaled"], np.sqrt(np.mean((Y_pred - Y_val)**2, axis=0)))


def test_series_cases():
    cases = series_cases({"run": True, "plots": False, "x_window": None, "phi": [0.5, 0.7], "T0": [1000.0, 1200.0],
                          "max_simulation_time": 1.0e-3, "diluent": None})

    assert len(cases) == 4
    assert {"phi": 0.7, "T0": 1000.0, "max_simulation_time": 1.0e-3, "diluent": None} in cases


def test_conditions_file(tmp_path):
    # Test simulations of a flamelets database (as written by database_flmts.py): one case per row and dt
    path = tmp_path / "sim_test_1D_diff.csv"
    pd.DataFrame({"Strain": [100.0, 500.0], "T0": [300.0, 400.0], "sim_number": [3, 7]}).to_csv(path, index=False)
    conditions = read_conditions_file(path, "1D_diffusion")

    assert conditions == [{"strain": 100.0, "T_ox": 300.0}, {"strain": 500.0, "T_ox": 400.0}]

    cases = series_cases({"run": True, "conditions_file": str(path), "strain": [1.0, 2.0, 3.0], "T_ox": [300.0],
                          "T_fuel": [300.0], "dt": [1.0e-6, 1.0e-5]}, conditions)

    assert len(cases) == 4
    assert cases[3] == {"strain": 500.0, "T_ox": 400.0, "T_fuel": 300.0, "dt": 1.0e-5}


def test_nn_testing_outputs(tmp_path):
    os.chdir(tmp_path)
    write_h2_learning_database(tmp_path)
    NN_manager().train_all_clusters()
    test = NNTesting(testing_parameters)

    # 0D plots, N2 plotted while removed from the network species
    test.test_0D_ignition(phi=0.6, T0=1200.0, pressure=pressure, dt=dt, max_simulation_time=3 * dt)
    test.test_0D_pyrolysis(T0=1200.0, pressure=pressure, dt=dt, max_simulation_time=3 * dt, diluent="N2", X_diluent=0.5)

    output = "TESTING_MODEL_TEST"
    for folder in [f"0D_ignition_phi#0.6_T0#1200_pressure#{pressure}_dt#{dt:.4g}",
                   f"0D_pyrolysis_T0#1200_pressure#{pressure}_dt#{dt:.4g}_diluent#N2_X_diluent#0.5"]:
        for name in ["Temperature", "YH2", "YN2", "SumYs", "AtomCons", "log_changes/dlnT", "log_changes/dlnYH2", "log10_Omega"]:
            assert os.path.isfile(os.path.join(output, folder, f"{name}.png"))
        assert not os.path.isfile(os.path.join(output, folder, "Temperature_stability.png"))

    # Temperature, mass fractions of drift_species and changes per step until the end of the stability steps
    test.drift_species = ["OH"]
    test.test_0D_ignition(phi=0.6, T0=1200.0, pressure=pressure, dt=dt, max_simulation_time=3 * dt, stability_factor=2.0)
    folder = f"0D_ignition_phi#0.6_T0#1200_pressure#{pressure}_dt#{dt:.4g}"
    for name in ["Temperature_stability", "YOH_stability", "log_changes/dlnT", "log_changes/dlnYH2"]:
        assert os.path.isfile(os.path.join(output, folder, f"{name}.png"))
    test.drift_species = []

    # Series of nn_testing.yaml
    torch_threads = torch.get_num_threads()
    test = NNTesting({**testing_parameters, **series_parameters, "device": "cpu", "torch_threads": 1})
    assert test.inference.device.type == "cpu" and torch.get_num_threads() == 1
    torch.set_num_threads(torch_threads)   # Back to the default for the other tests
    summaries = test.run_testing()

    assert set(summaries) == {"0D_ignition", "1D_premixed", "1D_diffusion"}

    with open(os.path.join(output, "summary_0D_ignition.yaml"), "r") as file:
        summary = yaml.safe_load(file)
    errors = [case["errors"]["T_final_error_percent"] for case in summary["cases"]]

    assert summary["n_cases"] == 2
    assert [case["params"]["phi"] for case in summary["cases"]] == [0.5, 0.7]
    assert np.isclose(summary["mean"]["T_final_error_percent"], np.mean(errors))

    # Simulation errors: one row per case, and E(dt) aggregated over the 2 cases of the single dt
    table = pd.read_csv(os.path.join(output, "simulation_errors_0D_ignition.csv"))
    by_dt = pd.read_csv(os.path.join(output, "simulation_errors_0D_ignition_by_dt.csv"))

    assert list(table["phi"]) == [0.5, 0.7]
    assert np.all(table["E_sim"] >= 0.0) and np.all(table["equilibrium_steps"] == 3)
    assert not table["equilibrium_reached"].any()   # stopped by max_simulation_time
    assert by_dt["nb_simulations"][0] == 2
    assert np.isclose(by_dt["E_mean"][0], table["E_sim"].mean())
    assert os.path.isfile(os.path.join(output, "simulation_errors_0D_ignition_by_dt.png"))
    assert os.path.isfile(os.path.join(output, "simulation_errors_0D_ignition_T_phi.png"))

    # Contributions of the variables (E_sim is their mean) and speed-up
    variables = ["E_T"] + [f"E_{spec}" for spec in test.inference.spec_list_ANN]
    assert np.allclose(table[variables].mean(axis=1), table["E_sim"])
    assert np.allclose(table["speedup"], table["time_cvode"] / table["time_ann"]) and np.all(table["speedup"] > 0.0)
    assert np.isclose(by_dt["E_T"][0], table["E_T"].mean()) and np.isclose(by_dt["speedup_mean"][0], table["speedup"].mean())
    assert os.path.isfile(os.path.join(output, "simulation_errors_0D_ignition_by_variable.png"))

    # Drifts after equilibrium (ANN continued for as many steps)
    assert np.all(table["T_drift"] >= 0.0)

    # Errors per cluster: all the steps of the series, and their mean is the mean of E_sim (same number of steps per case)
    by_cluster = pd.read_csv(os.path.join(output, "simulation_errors_0D_ignition_by_cluster.csv"))
    assert by_cluster["nb_points"].sum() == table["equilibrium_steps"].sum()
    assert np.isclose(np.average(by_cluster["E_mean"], weights=by_cluster["nb_points"]), table["E_sim"].mean())

    # Speed-up of the ANN on batches of validation states
    benchmark = pd.read_csv(os.path.join(output, "speedup_benchmark.csv"))
    assert list(benchmark["batch_size"]) == [1, 50] and np.all(benchmark["speedup"] > 0.0)

    # Normalization: standard deviations of the training inputs (one cluster)
    with h5py.File("STOCH_DTB_TEST/dtb/training_data.h5", "r") as f:
        cols = [c.decode() if isinstance(c, bytes) else str(c) for c in f["CLUSTER_0/X_train"].attrs["cols"]]
        idx = [cols.index("Temperature_X")] + [cols.index(f"{spec}_X") for spec in test.inference.spec_list_ANN]
        assert np.allclose(test.std_train, np.sqrt(f["CLUSTER_0/Xscaler"][idx, 1]))

    # 1D flames: errors on the reaction rates, and plots
    assert summaries["1D_premixed"]["cases"][0]["errors"]["L2_error_omega_H2"] >= 0.0

    errors = summaries["1D_diffusion"]["cases"][0]["errors"]
    assert errors["L2_error_omega_H2"] >= 0.0
    assert errors["ann_calls"] > 0
    folder = f"1D_diffusion_strain#1000_T_ox#1000_T_fuel#300_pressure#{pressure}_dt#{dt:.4g}_width#0.02_T_threshold#600"
    assert os.path.isfile(os.path.join(output, folder, "YH2.png"))
    assert os.path.isfile(os.path.join(output, folder, "log10_Omega.png"))

    # 1D a priori error E_sim and its aggregation per dt (one flame)
    assert errors["E_sim"] >= 0.0
    by_dt = pd.read_csv(os.path.join(output, "simulation_errors_1D_diffusion_by_dt.csv"))
    assert by_dt["nb_simulations"][0] == 1 and np.isclose(by_dt["E_mean"][0], errors["E_sim"])
    assert os.path.isfile(os.path.join(output, "simulation_errors_1D_diffusion_by_dt.png"))
    assert not os.path.isfile(os.path.join(output, "simulation_errors_1D_diffusion_T_phi.png"))
    assert errors["speedup"] > 0.0 and "E_H2" in errors

    # Errors per cluster: points of the fuel side below T_threshold are not advanced by a network (cluster -1)
    by_cluster = pd.read_csv(os.path.join(output, "simulation_errors_1D_diffusion_by_cluster.csv"))
    assert -1 in list(by_cluster["cluster"]) and 0 in list(by_cluster["cluster"])

    # Validation set: statistics per output and scatter plot per cluster
    stats = test.evaluate_on_validation_set()

    assert len(stats) == test.inference.nb_clusters
    assert stats[0]["mse_phys"].shape == (test.inference.nb_species_ANN,)
    assert os.path.isfile(os.path.join(output, "plots_validation", "cluster_0_errors.png"))

    # A priori check of the hybrid criteria on the validation states: one value per state, and the states at
    # t rebuilt from the network inputs conserve the mass (N2 closes the sum)
    T, Y, Y_ref, dt_val, clusters = test._validation_states()
    assert np.allclose(Y.sum(axis=1), 1.0) and dt_val is None
    E, e_sum, e_e = test.hybrid_criteria_on_validation_set(os.path.join(output, "plots_validation"))
    assert E.shape == e_sum.shape == e_e.shape == T.shape
    assert np.all(E >= 0.0) and np.all(e_sum >= 0.0) and np.all(e_e >= 0.0)
    for name in ["hybrid_e_sum.png", "hybrid_e_elements.png"]:
        assert os.path.isfile(os.path.join(output, "plots_validation", name))

    # Error maps of the validation set: bias and scatter for the species of spec_to_plot predicted by the network
    # (H2, not N2), x axis T as this database has no progress variable, then c once Prog_var_val is added (coarse
    # bins: 64 validation points)
    folder = os.path.join(output, "validation_error_maps")
    for with_progvar in [False, True]:
        if with_progvar:
            with h5py.File(os.path.join(test.inference.dataset_path, "training_data.h5"), "a") as f:
                n_val = len(f["CLUSTER_0/X_val"])
                f["CLUSTER_0"].create_dataset("Prog_var_val", data=np.linspace(0.0, 1.0, n_val))

        maps = test.validation_error_maps(folder, gridsize=5, mincnt_fraction=10)
        assert list(maps) == ["H2"]
        bias, scatter, fraction = maps["H2"]
        assert len(bias) > 0 and len(bias) == len(scatter) == len(fraction) and np.all(scatter >= 0.0)
        assert np.all(np.abs(fraction) <= 1.0)
        for name in ["bias_H2.png", "scatter_H2.png", "bias_fraction_H2.png"]:
            assert os.path.isfile(os.path.join(folder, name))
        assert not os.path.isfile(os.path.join(folder, "bias_N2.png"))


def test_validation_error_map(tmp_path):
    # Two points at each place, with errors 2 and 0: in every bin, bias 1 and scatter 1, so that
    # bias^2 + scatter^2 = 2 = mean of the squared errors (MSE of the bin), and bias / RMS = 1 / sqrt(2)
    rng = np.random.default_rng(0)
    n = 2000
    x = np.tile(rng.uniform(0.0, 1.0, n), 2)
    log_Y = np.tile(rng.uniform(-6.0, -1.0, n), 2)
    error = np.concatenate([np.full(n, 2.0), np.zeros(n)])

    labels = ("$c$ [-]", "H_{2}", "error [-]")
    bias = plots.plot_validation_error_map(x, log_Y, error, "bias", *labels, str(tmp_path / "bias.png"), gridsize=5)
    scatter = plots.plot_validation_error_map(x, log_Y, error, "scatter", *labels, str(tmp_path / "scatter.png"), gridsize=5)

    assert len(bias) > 0 and len(bias) == len(scatter)
    assert np.allclose(bias, 1.0) and np.allclose(scatter, 1.0)
    assert np.allclose(bias**2 + scatter**2, np.mean(error**2))

    fraction = plots.plot_validation_error_map(x, log_Y, error, "bias_fraction", *labels, str(tmp_path / "fraction.png"),
                                               gridsize=5)
    assert len(fraction) == len(bias) and np.allclose(fraction, 1.0 / np.sqrt(2.0))
    assert (tmp_path / "bias.png").is_file() and (tmp_path / "scatter.png").is_file()


def test_nn_testing_failed_cases(tmp_path):
    os.chdir(tmp_path)
    write_h2_learning_database(tmp_path)
    NN_manager().train_all_clusters()

    series = {**series_parameters, "1D_premixed": {**series_parameters["1D_premixed"], "run": False},
              "1D_diffusion": {**series_parameters["1D_diffusion"], "run": False},
              "validation_set": {**series_parameters["validation_set"], "run": False},
              "speedup_benchmark": {**series_parameters["speedup_benchmark"], "run": False}}
    series["0D_ignition"] = {**series["0D_ignition"], "phi": [0.5, 0.6, 0.7]}
    test = NNTesting({**testing_parameters, **series, "device": "cpu"})

    # The case phi = 0.6 fails, as a diverging ANN would
    run_0D_ignition_case = test.run_0D_ignition_case
    def failing_case(**case):
        if case["phi"] == 0.6:
            raise RuntimeError("diverged")
        return run_0D_ignition_case(**case)
    test.run_0D_ignition_case = failing_case

    summary = test.run_testing()["0D_ignition"]
    assert summary["n_cases"] == 2 and summary["n_failed"] == 1
    assert [case["params"]["phi"] for case in summary["cases"]] == [0.5, 0.7]
    assert summary["failed_cases"] == [{"params": {**summary["failed_cases"][0]["params"], "phi": 0.6}, "error": "RuntimeError: diverged",
                                        "cluster": None}]
    assert summary["n_failed_per_cluster"] == {"none": 1}   # Failure before the first ANN step

    log = "".join(open(name).read() for name in glob.glob("TESTING_MODEL_TEST/nn_testing_*.log"))
    assert "CASE_FAILED 0D_ignition" in log and "SERIES_FAILURES 0D_ignition: 1 failed cases of 3" in log

    # All cases fail: summary of the failures only
    def always_failing(**case):
        raise RuntimeError("diverged")
    test.run_0D_ignition_case = always_failing
    summary = test.run_testing()["0D_ignition"]
    assert summary == {"n_cases": 0, "n_failed": 3, "n_failed_per_cluster": {"none": 3}, "n_unstable": 0,
                       "unstable_cases": [], "failed_cases": summary["failed_cases"]}
    assert len(summary["failed_cases"]) == 3


def test_nn_testing_unstable_cases(tmp_path):
    os.chdir(tmp_path)
    write_h2_learning_database(tmp_path)
    NN_manager().train_all_clusters()

    series = {**series_parameters, "1D_premixed": {**series_parameters["1D_premixed"], "run": False},
              "1D_diffusion": {**series_parameters["1D_diffusion"], "run": False},
              "validation_set": {**series_parameters["validation_set"], "run": False},
              "speedup_benchmark": {**series_parameters["speedup_benchmark"], "run": False}}
    series["0D_ignition"] = {**series["0D_ignition"], "phi": [0.5, 0.6, 0.7], "stability_factor": 1.0}
    test = NNTesting({**testing_parameters, **series, "device": "cpu"})
    case = {"phi": 0.6, "T0": 1200.0, "pressure": pressure, "dt": dt, "max_simulation_time": 3 * dt, "T_eq_tolerance": 1.0}

    # Calls of the network until equilibrium (case without stability steps)
    advance_state_NN = test.advance_state_NN
    calls = []
    def counted(*args):
        calls.append(1)
        return advance_state_NN(*args)
    test.advance_state_NN = counted
    test.run_0D_ignition_case(**case, stability_factor=0.0)
    nb_calls_simulation = len(calls)

    # The case phi = 0.6 diverges at the second stability step
    def diverging(*args):
        calls.append(1)
        if failing[0] and len(calls) == nb_calls_simulation + 2:
            raise RuntimeError("diverged")
        return advance_state_NN(*args)
    test.advance_state_NN = diverging
    failing = [False]
    run_0D_ignition_case = test.run_0D_ignition_case
    def case_with_counter(**params):
        calls.clear()
        failing[0] = params["phi"] == 0.6
        return run_0D_ignition_case(**params)
    test.run_0D_ignition_case = case_with_counter

    summary = test.run_testing()["0D_ignition"]

    # Not failed: errors until equilibrium kept, drifts None
    assert summary["n_cases"] == 3 and summary["n_failed"] == 0
    assert summary["n_unstable"] == 1
    assert summary["unstable_cases"][0]["params"]["phi"] == 0.6
    assert summary["unstable_cases"][0]["error"] == "RuntimeError: diverged"
    errors = {c["params"]["phi"]: c["errors"] for c in summary["cases"]}
    assert errors[0.6]["T_drift"] is None and errors[0.6]["E_sim"] is not None
    assert errors[0.5]["T_drift"] is not None and errors[0.7]["T_drift"] is not None

    log = "".join(open(name).read() for name in glob.glob("TESTING_MODEL_TEST/nn_testing_*.log"))
    assert "CASE_UNSTABLE 0D_ignition" in log and "0 failed cases of 3, 1 unstable after equilibrium" in log
