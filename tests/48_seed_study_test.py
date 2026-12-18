"""
Test 48: seed of the training (learning.seed) and summary of a seed study (seed_study.summarize_seed_study).

Check:
- two trainings with the same seed give the same networks, another seed gives other networks; the seed is logged;
- summary of the runs seed_<s>/TESTING_*/summary_<case type>.yaml: numbers of cases and failed cases, median and
  mean and maximum of the errors over the cases of each run, median, mean, std, minimum and maximum over the runs; cases without value
  are skipped; runs sorted by seed; runs without summary of a series listed in missing_runs.

Independent of the other tests.
"""
import os
import glob

import numpy as np
import oyaml as yaml
import torch

from ai_reacting_flows.ann_model_generation.NN_manager import NN_manager
from ai_reacting_flows.ann_model_generation.seed_study import summarize_seed_study
from h2_learning_database import write_h2_learning_database


def train(run_folder, seed, suffix):
    """Short training of the H2 learning database with this seed, in MODELS/MODEL_<suffix>/. Returns the network."""
    with open(os.path.join(run_folder, "networks_params.yaml")) as file:
        params = yaml.safe_load(file)
    params["model_name_suffix"] = suffix
    params["learning"].update({"seed": seed, "epochs_list": [3], "val_every": 1})
    with open(os.path.join(run_folder, "networks_params.yaml"), "w") as file:
        yaml.dump(params, file, default_flow_style=False)

    NN_manager().train_all_clusters()

    return torch.load(os.path.join(run_folder, "MODELS", f"MODEL_{suffix}", "cluster0_model.pth"), weights_only=False)


def test_seed_training(tmp_path):
    os.chdir(tmp_path)
    write_h2_learning_database(tmp_path)

    model_a = train(tmp_path, 3, "A")
    model_b = train(tmp_path, 3, "B")
    model_c = train(tmp_path, 4, "C")

    # Same seed: same initial weights and batches, same network
    for p_a, p_b in zip(model_a.state_dict().values(), model_b.state_dict().values()):
        assert torch.equal(p_a, p_b)

    # Other seed: other network
    assert any(not torch.equal(p_a, p_c) for p_a, p_c in zip(model_a.state_dict().values(), model_c.state_dict().values()))

    logs = "".join(open(f).read() for f in glob.glob(str(tmp_path / "nn_training_*.log")))
    assert "SEED cluster=0 seed=3" in logs and "SEED cluster=0 seed=4" in logs


def write_summary(run_folder, n_failed, cases, n_unstable=None):
    """summary_0D_ignition.yaml of one run, with the errors of each case (n_unstable: None for a summary without it)."""
    folder = os.path.join(run_folder, "TESTING_MODEL_X")
    os.makedirs(folder)
    summary = {"n_cases": len(cases), "n_failed": n_failed, "cases": [{"params": {}, "errors": e} for e in cases]}
    if n_unstable is not None:
        summary["n_unstable"] = n_unstable
    with open(os.path.join(folder, "summary_0D_ignition.yaml"), "w") as file:
        yaml.dump(summary, file)


def test_seed_study_summary(tmp_path):

    # Runs of seeds 2 and 10 (sorted by seed, not by name), the second with a case without ignition delay
    write_summary(tmp_path / "seed_2", 0, [{"E_sim": 0.1, "tau_ign_error_percent": 1.0, "T_drift": 1.0},
                                          {"E_sim": 0.3, "tau_ign_error_percent": 3.0, "T_drift": 5.0},
                                          {"E_sim": 0.2, "tau_ign_error_percent": 2.0, "T_drift": 3.0}])
    write_summary(tmp_path / "seed_10", 2, [{"E_sim": 1.0, "tau_ign_error_percent": 4.0, "T_drift": 10.0},
                                           {"E_sim": 3.0, "tau_ign_error_percent": None, "T_drift": 20.0}])

    # Run of seed 5 without results (tests killed)
    os.makedirs(tmp_path / "seed_5")

    study = summarize_seed_study(str(tmp_path))
    series = study["0D_ignition"]

    assert series["n_runs"] == 2 and list(series["runs"]) == ["seed_2", "seed_10"]
    assert series["missing_runs"] == ["seed_5"]

    run = series["runs"]["seed_2"]
    assert run["n_cases"] == 3 and run["n_failed"] == 0
    assert np.isclose(run["E_sim_median"], 0.2) and np.isclose(run["E_sim_max"], 0.3)
    assert np.isclose(run["E_sim_mean"], 0.2)
    assert np.isclose(run["T_drift_median"], 3.0) and np.isclose(run["T_drift_max"], 5.0)

    run = series["runs"]["seed_10"]
    assert np.isclose(run["E_sim_median"], 2.0) and np.isclose(run["tau_ign_error_percent_median"], 4.0)
    assert "T_final_error_percent_median" not in run
    assert "n_unstable" not in run   # Summary written before the unstable cases

    # Unstable cases (failed during the stability steps) given per run and over the runs
    write_summary(tmp_path / "unstable" / "seed_1", 0, [{"E_sim": 0.1, "Y_drift_NO_percent": 2.0}], n_unstable=1)
    write_summary(tmp_path / "unstable" / "seed_2", 0, [{"E_sim": 0.1, "Y_drift_NO_percent": 6.0}], n_unstable=3)
    unstable = summarize_seed_study(str(tmp_path / "unstable"))["0D_ignition"]
    assert unstable["runs"]["seed_1"]["n_unstable"] == 1 and unstable["over_runs"]["n_unstable"]["max"] == 3

    # Drifts of the species of drift_species given as the other errors
    assert np.isclose(unstable["runs"]["seed_2"]["Y_drift_NO_percent_max"], 6.0)
    assert np.isclose(unstable["over_runs"]["Y_drift_NO_percent_median"]["mean"], 4.0)

    over_runs = series["over_runs"]
    assert np.isclose(over_runs["E_sim_median"]["median"], 1.1)
    assert np.isclose(over_runs["E_sim_median"]["min"], 0.2) and np.isclose(over_runs["E_sim_median"]["max"], 2.0)
    assert over_runs["n_failed"]["max"] == 2
    assert np.isclose(over_runs["T_drift_max"]["max"], 20.0)

    # Mean over the cases of each run (0.2 and 2.0), then mean and population std over the runs
    assert np.isclose(over_runs["E_sim_mean"]["mean"], 1.1) and np.isclose(over_runs["E_sim_mean"]["std"], 0.9)

    with open(tmp_path / "seed_study_summary.yaml") as file:
        assert yaml.safe_load(file) == study

    # Summary written again, with the summary of the first one in the folder
    assert summarize_seed_study(str(tmp_path)) == study
