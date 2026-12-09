"""
Test 49: train / validation split by state (databases_processing/train_val_split.py).

Check:
- with one row per state (constant dt), split_by_state gives the same rows, in the same order, as
  train_test_split on the rows (constant-dt databases are split as before);
- with several rows per state (one per dt), all rows of a state are in the same set;
- LearningDatabase.process_database on a small multi-dt database (3 dt per state): no state (network
  inputs without dt) is both in the training and in the validation data.

Independent of the other tests.
"""
import os
import h5py
import numpy as np
import oyaml as yaml
import pytest
from sklearn.model_selection import train_test_split
from ai_reacting_flows.databases_processing.database_processing import LearningDatabase
from ai_reacting_flows.databases_processing.train_val_split import split_by_state

# Mechanism file (only copied by LearningDatabase)
mech_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/chemical_mechanisms/mech_H2.yaml")


def test_one_row_per_state():
    rows_train, rows_val = split_by_state(np.arange(50), 0.75, 42)
    rows_train_ref, rows_val_ref = train_test_split(np.arange(50), train_size=0.75, random_state=42)

    assert np.array_equal(rows_train, rows_train_ref)
    assert np.array_equal(rows_val, rows_val_ref)


def test_several_rows_per_state():
    # 40 states, 3 rows per state (one per dt, row i_state * 3 + i_dt), as in a cluster: some rows missing
    state_of_row = np.delete(np.arange(120) // 3, [5, 6, 50])

    rows_train, rows_val = split_by_state(state_of_row, 0.75, 42)

    # Every row in one set only, and every state in one set only
    assert np.array_equal(np.sort(np.concatenate([rows_train, rows_val])), np.arange(len(state_of_row)))
    assert not set(state_of_row[rows_train]) & set(state_of_row[rows_val])
    assert len(set(state_of_row[rows_train])) == 30   # 75 % of the 40 states


def write_multi_dt_database(dtb_folder):
    """Small multi-dt database (layout of generate_var_dt_dtb.py): 40 states, 3 dt per state."""

    rng = np.random.default_rng(2)
    species = ["H2", "O2", "H2O", "N2"]
    cols = ["Temperature", "Pressure"] + species + ["Prog_var", "HRR"]
    n, n_dt = 40, 3

    X = np.empty((n, len(cols)))
    X[:, 0] = rng.uniform(300.0, 2000.0, n)            # T [K]
    X[:, 1] = 101325.0                                  # P [Pa]
    X[:, 2:6] = 10.0**rng.uniform(-8.0, -0.5, (n, 4))   # Yk [-]
    X[:, 6] = rng.uniform(0.0, 1.0, n)                  # Prog_var [-]
    X[:, 7] = rng.uniform(0.0, 1.0e9, n)                # HRR [W/m3]

    DT = np.tile([1.0e-7, 1.0e-6, 1.0e-5], (len(X), 1))   # [s]
    Y = np.repeat(X[:, :, None], n_dt, axis=2)
    Y[:, 2:6, :] *= 1.0 + 0.1 * np.arange(1, n_dt + 1)

    os.makedirs(dtb_folder)
    with open(os.path.join(dtb_folder, "dtb_params.yaml"), "w") as file:
        yaml.dump({"pv_species": ["H2O"]}, file, default_flow_style=False)
    with h5py.File(os.path.join(dtb_folder, "solutions_multi_dt.h5"), "w") as f:
        grp = f.create_group("ITERATION_00000")
        grp.create_dataset("X", data=X).attrs["cols"] = cols
        grp.create_dataset("Y", data=Y).attrs["cols"] = cols
        grp.create_dataset("DT", data=DT)


def test_multi_dt_processing(tmp_path):
    os.chdir(tmp_path)

    params = {
        "database_params": {"database_type": "stoch", "dtb_folder_suffix": "TEST", "database_name": "dtb",
                            "dtb_file": "solutions_multi_dt.h5", "dt_var": True, "fuel": "H2", "mech_file": mech_file},
        "data_processing": {"log_transform_X": 1, "log_transform_Y": 1, "threshold": 1.0e-10, "T_threshold": 200.0,
                            "output_omegas": True, "with_N_chemistry": False},
        "data_clustering": {"clustering_method": "kmeans", "nb_clusters": 1, "clusterize_on": "phys"},
        "train_set_size": 0.75,
    }
    with open("dtb_processing.yaml", "w") as file:
        yaml.dump(params, file, default_flow_style=False)

    write_multi_dt_database(tmp_path / "STOCH_DTB_TEST")
    LearningDatabase().process_database()

    with h5py.File(tmp_path / "STOCH_DTB_TEST" / "dtb" / "training_data.h5", "r") as f:
        X_train, X_val = f["CLUSTER_0"]["X_train"][()], f["CLUSTER_0"]["X_val"][()]

    # States: network inputs without dt (last column), scaled the same way in both sets
    states_train = {tuple(row) for row in X_train[:, :-1]}
    states_val = {tuple(row) for row in X_val[:, :-1]}

    assert len(X_train) + len(X_val) == 40 * 3
    assert len(states_train) + len(states_val) == 40
    assert not states_train & states_val
