"""
Test 54: floor margin of the increment targets (data_processing.floor_margin, log outputs, see docs/theory.md).

Small synthetic database with four species of different behaviours with respect to the threshold (1e-10):
- "stays below": below the threshold at t and t+dt (trace species in the burnt gases);
- "rises": below the threshold at t, above at t+dt;
- "falls": above the threshold at t, below at t+dt;
- "above": above the threshold at t and t+dt.
Processed with LearningDatabase with floor_margin 0 and m = 0.1.
Check, on the unscaled targets ln max(Y(t+dt), threshold e^-m) - ln max(Y(t), threshold) of training_data.h5:
- "stays below": target 0 without margin, -m with the margin;
- "rises" and "above": same targets with and without margin;
- "falls" (to below threshold e^-m): target lowered by m with the margin;
- the inputs are unchanged and floor_margin is stored with the processing parameters;
- the increments without margin (increments_without_margin, used for Omega in training) are the targets without
  margin, and the Omega of processing (_Omega) is unchanged by the margin;
- floor_margin without increments of log mass fractions stops the processing.

Independent of the other tests.
"""
import os
import h5py
import numpy as np
import oyaml as yaml
import pytest
from ai_reacting_flows.databases_processing.database_processing import LearningDatabase
from ai_reacting_flows.databases_processing.processing_parameters import read_processing_parameters
import ai_reacting_flows.tools.transforms as transforms

# Mechanism file (only copied by LearningDatabase)
mech_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/chemical_mechanisms/mech_H2.yaml")

THRESHOLD = 1.0e-10
MARGIN = 0.1

# Species of the network and their role: H2 stays below, O rises, OH falls, O2 above (H2O, N2: majors)
species = ["H2", "O", "OH", "O2", "H2O", "N2"]


def write_synthetic_database(dtb_folder):
    """Small constant-dt database with the same columns as a stochastic reactors database."""

    rng = np.random.default_rng(0)
    n = 100
    cols = ["Temperature", "Pressure"] + species + ["Prog_var", "HRR"]

    X = np.empty((n, len(cols)))
    X[:, 0] = rng.uniform(1000.0, 2000.0, n)            # T [K]
    X[:, 1] = 101325.0                                   # P [Pa]
    X[:, 2] = 10.0**rng.uniform(-20.0, -12.0, n)         # H2: below the threshold
    X[:, 3] = 10.0**rng.uniform(-20.0, -12.0, n)         # O: below the threshold
    X[:, 4] = 10.0**rng.uniform(-9.0, -8.0, n)           # OH: above the threshold
    X[:, 5] = 10.0**rng.uniform(-3.0, -1.0, n)           # O2
    X[:, 6] = 0.1                                        # H2O
    X[:, 7] = 1.0 - X[:, 2:7].sum(axis=1)                # N2
    X[:, 8] = rng.uniform(0.0, 1.0, n)                   # Prog_var [-]
    X[:, 9] = rng.uniform(0.0, 1.0e9, n)                 # HRR [W/m3]

    Y = X.copy()
    Y[:, 2] = 0.5 * X[:, 2]                              # H2 stays below
    Y[:, 3] = 10.0**rng.uniform(-9.0, -8.0, n)           # O rises above the threshold
    Y[:, 4] = 10.0**rng.uniform(-14.0, -11.0, n)         # OH falls below the threshold
    Y[:, 5] = 1.2 * X[:, 5]                              # O2 stays above

    os.makedirs(dtb_folder)

    # Generation parameters (only the progress variable species are read)
    with open(os.path.join(dtb_folder, "dtb_params.yaml"), "w") as file:
        yaml.dump({"pv_species": ["H2O"]}, file, default_flow_style=False)
    with h5py.File(os.path.join(dtb_folder, "solutions.h5"), "w") as f:
        grp = f.create_group("ITERATION_00000")
        grp.create_dataset("X", data=X).attrs["cols"] = cols
        grp.create_dataset("Y", data=Y).attrs["cols"] = cols


def processing_parameters(floor_margin, log_transform=1, output_omegas=True):
    return {
        "database_params": {"database_type": "stoch", "dtb_folder_suffix": "TEST", "database_name": "dtb",
                            "dtb_file": "solutions.h5", "dt_var": False, "fuel": "H2", "mech_file": mech_file},
        "data_processing": {"log_transform_X": log_transform, "log_transform_Y": log_transform, "threshold": THRESHOLD,
                            "T_threshold": 200.0, "output_omegas": output_omegas, "with_N_chemistry": False,
                            "floor_margin": floor_margin},
        "data_clustering": {"clustering_method": "kmeans", "nb_clusters": 1, "clusterize_on": "phys"},
        "train_set_size": 0.75,
    }


def processed(folder, floor_margin):
    """Unscaled inputs and targets (all points, sorted by temperature) and parameters of the database processed in folder."""

    os.makedirs(folder)
    os.chdir(folder)
    with open("dtb_processing.yaml", "w") as file:
        yaml.dump(processing_parameters(floor_margin), file, default_flow_style=False)
    write_synthetic_database(folder / "STOCH_DTB_TEST")
    LearningDatabase().process_database()

    dataset_path = folder / "STOCH_DTB_TEST" / "dtb"
    with h5py.File(dataset_path / "training_data.h5", "r") as f:
        grp = f["CLUSTER_0"]
        X_scaled = np.vstack([grp["X_train"][()], grp["X_val"][()]])
        Y_scaled = np.vstack([grp["Y_train"][()], grp["Y_val"][()]])
        X_mean, X_var = grp["Xscaler"][:, 0], grp["Xscaler"][:, 1]
        Y_mean, Y_var = grp["Yscaler"][:, 0], grp["Yscaler"][:, 1]
        species_ann = [str(col)[:-2] for col in grp["X_train"].attrs["cols"][1:]]

    x = transforms.unscale(X_scaled, X_mean, transforms.scaler_std(X_var))
    y = transforms.unscale(Y_scaled, Y_mean, transforms.scaler_std(Y_var))
    order = np.argsort(x[:, 0])

    return x[order], y[order], species_ann, read_processing_parameters(dataset_path, folder)


def test_floor_margin_targets(tmp_path):

    x0, y0, species_ann, params0 = processed(tmp_path / "no_margin", 0.0)
    x1, y1, _, params1 = processed(tmp_path / "margin", MARGIN)

    assert species_ann == ["H2", "O", "OH", "O2", "H2O"]   # N2 removed
    assert params0["floor_margin"] == 0.0 and params1["floor_margin"] == MARGIN
    i = {s: species_ann.index(s) for s in species_ann}

    # Inputs unchanged (clipped to the threshold)
    np.testing.assert_allclose(x1, x0, rtol=1e-10, atol=1e-10)

    # Stays below: 0 without margin, -m with it
    np.testing.assert_allclose(y0[:, i["H2"]], 0.0, atol=1e-8)
    np.testing.assert_allclose(y1[:, i["H2"]], -MARGIN, rtol=1e-8)

    # Rises and above: unchanged
    for s in ["O", "O2", "H2O"]:
        np.testing.assert_allclose(y1[:, i[s]], y0[:, i[s]], rtol=1e-8, atol=1e-8)

    # Falls: the margin lowers the target by m (Y(t+dt) below threshold e^-m in all points)
    np.testing.assert_allclose(y1[:, i["OH"]], y0[:, i["OH"]] - MARGIN, rtol=1e-8)

    # Increments without margin (Omega of the loss weights and training diagnostics): the targets without margin
    omega_0 = transforms.increments_without_margin(y1, x1[:, 1:], species_ann, THRESHOLD, [])
    np.testing.assert_allclose(omega_0, y0, rtol=1e-8, atol=1e-8)


def test_floor_margin_Omega_processing(tmp_path):
    """Omega of processing (undersampling, plots) from the increments without margin: same with and without it."""

    Omega = {}
    for floor_margin in [0.0, MARGIN]:
        folder = tmp_path / f"margin_{floor_margin}"
        os.makedirs(folder)
        os.chdir(folder)
        with open("dtb_processing.yaml", "w") as file:
            yaml.dump(processing_parameters(floor_margin), file, default_flow_style=False)
        write_synthetic_database(folder / "STOCH_DTB_TEST")

        dtb = LearningDatabase()
        dtb.get_database_from_h5()
        Omega[floor_margin] = dtb._Omega()

    np.testing.assert_allclose(Omega[MARGIN], Omega[0.0], rtol=1e-12)


@pytest.mark.parametrize("log_transform, output_omegas", [(2, True), (1, False)])
def test_floor_margin_needs_log_increments(tmp_path, log_transform, output_omegas):
    os.chdir(tmp_path)
    with open("dtb_processing.yaml", "w") as file:
        yaml.dump(processing_parameters(MARGIN, log_transform, output_omegas), file, default_flow_style=False)
    write_synthetic_database(tmp_path / "STOCH_DTB_TEST")

    with pytest.raises(SystemExit, match="floor_margin"):
        LearningDatabase()
