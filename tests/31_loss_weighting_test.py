"""
Test 31: increment weights of the training loss (learning.loss_weighting_p, loss_weighting_eps, loss_weighting_q,
loss_weighting_min_count, loss_weighting_per_species, loss_weighting_normalization).

Check:
- increment_norm and increment_weights: p = q = 0 gives weights 1; weights (Omega + eps)^(-p), one per point,
  normalized to a mean of 1, with Omega^2 = sum_k (omega_k / sigma_k)^2; reference given for validation points;
- density factor: with q = 1, all bins of log10(Omega) have the same total weight; min_count bounds the weights of
  rare bins;
- NN_manager._loss_weights on a small H2 learning database: Omega computed from the Cantera mass fractions;
- the weighted loss is the mean of w (y_pred - y)^2, and the usual loss with weights 1; training runs and logs the
  weights and the unweighted validation loss;
- error_per_decade, and its log and plots after training, for outputs that are increments only;
- per species: the weights of species k are those of |omega_k| / sigma_k, mean 1 per species; on the H2 learning
  database, (n, n_species) weights from the Cantera mass fractions, weighted MSE, and training logs;
- per species with global normalization: weights proportional to (|omega_k| / sigma_k + eps)^(-p) with the same
  factor for all species, mean 1 over all species; reference given for validation points; on the H2 learning
  database, passed by NN_manager;
- errors for outputs that are not increments of ln Y, for another loss than MSE, and for per-species weights without
  loss_weighting_p or loss_weighting_q, and for a global normalization without per-species weights or unknown.

Independent of the other tests.
"""
import os
import glob

import numpy as np
import oyaml as yaml
import pytest
import torch
import torch.nn as nn
import cantera as ct

from ai_reacting_flows.tools.loss_weighting import increment_norm, increment_weights, species_increment_weights, error_per_decade, effective_fraction
from ai_reacting_flows.ann_model_generation.NN_manager import NN_manager
from ai_reacting_flows.tools import transforms
from h2_learning_database import write_h2_learning_database, mech_file, threshold

p = 1.0
eps = 1.0e-2


def set_learning(run_folder, **learning):
    """Add learning parameters to networks_params.yaml."""

    with open(os.path.join(run_folder, "networks_params.yaml"), "r") as file:
        params = yaml.safe_load(file)
    params["learning"].update(learning)
    with open(os.path.join(run_folder, "networks_params.yaml"), "w") as file:
        yaml.dump(params, file, default_flow_style=False)


def test_increment_weights():
    omega = np.array([[1.0e-1, -2.0e-1], [1.0e-3, 0.0], [1.0e-5, 1.0e-5]])
    sigma = np.array([0.1, 0.2])

    Omega = increment_norm(omega, sigma)
    assert np.allclose(Omega, np.sqrt(np.sum((omega / sigma)**2, axis=1)))
    assert np.isclose(Omega[0], np.sqrt(2.0))

    # p = 0: usual loss
    w, _ = increment_weights(Omega, 0.0, eps)
    assert np.allclose(w, 1.0)

    w, ref = increment_weights(Omega, p, eps)
    w_ref = (Omega + eps) ** (-p)
    assert np.allclose(w, w_ref / w_ref.mean()) and np.isclose(w.mean(), 1.0)

    # Bounded ratio, and smaller weights for larger increments
    assert w[0] < w[1] < w[2] and w[2] / w[0] <= ((Omega[0] + eps) / eps) ** p * (1 + 1e-12)

    # Validation points with the normalization of training
    w_val, _ = increment_weights(Omega[:1], p, eps, ref=ref)
    assert np.isclose(w_val[0], w[0])

    assert effective_fraction(np.ones(10)) == 1.0 and effective_fraction(w) < 1.0


def test_density_weights():
    rng = np.random.default_rng(0)

    # Many points with large increments, few with small ones
    Omega = np.concatenate([10.0**rng.uniform(-0.5, 0.5, 9000), 10.0**rng.uniform(-3.0, -2.0, 300)])

    w, ref = increment_weights(Omega, 0.0, 1.0e-4, q=1.0, min_count=1)
    i_bin = np.clip(np.digitize(np.log10(Omega), ref["edges"][1:-1]), 0, len(ref["counts"]) - 1)

    # Same total weight in all occupied bins
    weight_per_bin = np.array([w[i_bin == b].sum() for b in range(len(ref["counts"])) if ref["counts"][b] > 0])
    assert np.allclose(weight_per_bin, weight_per_bin[0])
    assert np.isclose(w.mean(), 1.0)

    # Floor of the numbers of points: bins with fewer than min_count points have the weights of min_count points
    w_floor, _ = increment_weights(Omega, 0.0, 1.0e-4, q=1.0, min_count=1000)
    counts = ref["counts"][i_bin]
    assert np.allclose(w_floor[counts < 1000], w_floor[counts < 1000][0])
    assert w_floor.max() / w_floor.min() <= w.max() / w.min()

    # Validation point in a bin of training: weight of the training points of this bin
    w_val, _ = increment_weights(Omega[:1], 0.0, 1.0e-4, q=1.0, min_count=1, ref=ref)
    assert np.isclose(w_val[0], w[0])


def test_loss_weighting_training(tmp_path):
    os.chdir(tmp_path)
    T_in, Y_in, Y_out = write_h2_learning_database(tmp_path)
    set_learning(tmp_path, loss_weighting_p=p, loss_weighting_eps=eps, loss_weighting_q=0.5, loss_weighting_min_count=5)

    manager = NN_manager()
    X_train, _, Y_train, _ = manager.read_training_data(0)
    Xm, Xv, Ym, Yv = manager.get_scalers_stats(0)
    W, _, Omega = manager._loss_weights(X_train, Y_train, Xm, np.sqrt(Xv), Ym, np.sqrt(Yv))
    assert W.shape == (len(Y_train), 1)

    # Increments of ln Y from the Cantera mass fractions (N2 removed), scaled by their standard deviations
    i_N2 = ct.Solution(mech_file).species_index("N2")
    ln_in = np.log(np.maximum(np.delete(Y_in, i_N2, axis=1), threshold))
    ln_out = np.log(np.maximum(np.delete(Y_out, i_N2, axis=1), threshold))
    omega = ln_out - ln_in
    Omega_ref = np.sqrt(np.sum((omega / omega.std(axis=0))**2, axis=1))
    assert np.allclose(Omega, Omega_ref, rtol=1.0e-6)
    W_ref, _ = increment_weights(Omega_ref, p, eps, q=0.5, min_count=5)
    assert np.allclose(W[:, 0], W_ref, rtol=1.0e-6)

    # Weighted MSE, and usual loss with weights 1
    y_pred, y = torch.randn(5, 3), torch.randn(5, 3)
    w = torch.rand(5, 1)
    loss_fn = nn.MSELoss()
    assert torch.isclose(manager._loss(loss_fn, y_pred, y, w), torch.mean(w * (y_pred - y)**2))
    assert torch.isclose(manager._loss(loss_fn, y_pred, y, torch.ones(5, 1)), loss_fn(y_pred, y))

    # Training with the weights
    manager.train_all_clusters()
    log = open(glob.glob(str(tmp_path / "nn_training_*.log"))[0]).read()
    assert "LOSS_WEIGHTS cluster=0" in log and "val_loss_unweighted=" in log


def test_species_increment_weights():
    rng = np.random.default_rng(0)
    omega = rng.normal(size=(500, 3)) * 10.0**rng.uniform(-4.0, 0.0, size=(500, 3))
    sigma = omega.std(axis=0)

    w, refs = species_increment_weights(omega, sigma, p, eps, q=0.5, min_count=5)
    assert w.shape == omega.shape and len(refs) == 3

    # Each species: weights of |omega_k| / sigma_k, mean 1
    for k in range(3):
        w_k, _ = increment_weights(np.abs(omega[:, k]) / sigma[k], p, eps, q=0.5, min_count=5)
        assert np.allclose(w[:, k], w_k)
    assert np.allclose(w.mean(axis=0), 1.0)

    # Validation points with the references of training
    w_val, _ = species_increment_weights(omega[:7], sigma, p, eps, q=0.5, min_count=5, refs=refs)
    assert np.allclose(w_val, w[:7])


def test_species_loss_weighting_training(tmp_path):
    os.chdir(tmp_path)
    T_in, Y_in, Y_out = write_h2_learning_database(tmp_path)
    set_learning(tmp_path, loss_weighting_p=p, loss_weighting_eps=eps, loss_weighting_per_species=True)

    manager = NN_manager()
    X_train, _, Y_train, _ = manager.read_training_data(0)
    Xm, Xv, Ym, Yv = manager.get_scalers_stats(0)
    W, refs, _ = manager._loss_weights(X_train, Y_train, Xm, np.sqrt(Xv), Ym, np.sqrt(Yv))

    # Weights from the increments of ln Y of the Cantera mass fractions (N2 removed)
    i_N2 = ct.Solution(mech_file).species_index("N2")
    ln_in = np.log(np.maximum(np.delete(Y_in, i_N2, axis=1), threshold))
    ln_out = np.log(np.maximum(np.delete(Y_out, i_N2, axis=1), threshold))
    omega = ln_out - ln_in
    W_ref, _ = species_increment_weights(omega, omega.std(axis=0), p, eps)
    assert W.shape == omega.shape and len(refs) == omega.shape[1]
    assert np.allclose(W, W_ref, rtol=1.0e-6)

    # Weighted MSE with one weight per point and per species
    y_pred, y = torch.randn(5, 3), torch.randn(5, 3)
    w = torch.rand(5, 3)
    assert torch.isclose(manager._loss(nn.MSELoss(), y_pred, y, w), torch.mean(w * (y_pred - y)**2))

    # Training with the weights, and logs (shares of the loss per decade of Omega)
    manager.train_all_clusters()
    log = open(glob.glob(str(tmp_path / "nn_training_*.log"))[0]).read()
    assert "LOSS_WEIGHTS cluster=0" in log and "median(|omega_k|)/sigma_k" in log and "val_loss_unweighted=" in log
    shares = [float(line.split("loss_share=")[1]) for line in log.splitlines() if "ERROR_VS_OMEGA" in line and "best_epoch" in line and "loss_share=" in line]
    assert np.isclose(sum(shares), 1.0, atol=1.0e-2)


def test_species_increment_weights_global():
    rng = np.random.default_rng(0)
    omega = rng.normal(size=(500, 3)) * 10.0**rng.uniform(-4.0, 0.0, size=(500, 3))
    sigma = omega.std(axis=0)

    w, refs = species_increment_weights(omega, sigma, p, eps, normalization="global")

    # Same factor for all species (q = 0): the mixed tolerance, mean 1 over all species
    w_raw = (np.abs(omega) / sigma + eps) ** (-p)
    assert np.allclose(w, w_raw / w_raw.mean())
    assert np.isclose(w.mean(), 1.0) and not np.allclose(w.mean(axis=0), 1.0)

    # Validation points with the references of training
    w_val, _ = species_increment_weights(omega[:7], sigma, p, eps, refs=refs, normalization="global")
    assert np.allclose(w_val, w[:7])


def test_species_loss_weighting_global_training(tmp_path):
    os.chdir(tmp_path)
    write_h2_learning_database(tmp_path)
    set_learning(tmp_path, loss_weighting_p=p, loss_weighting_eps=eps, loss_weighting_per_species=True,
                 loss_weighting_normalization="global")

    manager = NN_manager()
    X_train, _, Y_train, _ = manager.read_training_data(0)
    Xm, Xv, Ym, Yv = manager.get_scalers_stats(0)
    W, _, _ = manager._loss_weights(X_train, Y_train, Xm, np.sqrt(Xv), Ym, np.sqrt(Yv))

    omega = transforms.unscale(Y_train, Ym, np.sqrt(Yv))
    W_ref, _ = species_increment_weights(omega, np.sqrt(Yv), p, eps, normalization="global")
    assert np.allclose(W, W_ref)


def test_error_per_decade():
    Omega = np.array([2.0e-3, 5.0e-3, 2.0e-1, 0.0])
    err = np.array([1.0e-2, 3.0e-2, 4.0e-2, 1.0e-2])

    rows = error_per_decade(Omega, err)

    # Decades -12 (Omega = 0, floored), -3 and -1
    assert [row[0] for row in rows] == [-12, -3, -1] and [row[1] for row in rows] == [1, 2, 1]
    assert np.isclose(rows[1][2], 2.0e-2) and np.isclose(rows[1][3], np.median(err[:2] / Omega[:2]))
    assert np.isclose(rows[2][3], 0.2)
    assert np.isclose(rows[1][5], np.sqrt(np.sum(err[:2]**2) / np.sum(Omega[:2]**2)))

    # Shares of the loss (loss of each point, here w err^2)
    w = np.array([1.0, 2.0, 4.0, 8.0])
    rows = error_per_decade(Omega, err, w * err**2)
    assert np.isclose(sum(row[4] for row in rows), 1.0)
    assert np.isclose(rows[2][4], 4.0 * err[2]**2 / np.sum(w * err**2))


def test_error_vs_Omega_log(tmp_path):
    os.chdir(tmp_path)
    write_h2_learning_database(tmp_path)

    # Without weights: the error is also logged, at the selected epochs and for the best model
    set_learning(tmp_path, epochs_list=[3], val_every=1, omega_diagnostics_epochs=[1])
    NN_manager().train_all_clusters()
    log = open(glob.glob(str(tmp_path / "nn_training_*.log"))[0]).read()
    assert "loss_share=" in log
    folder = tmp_path / "MODELS" / "MODEL_TEST" / "training" / "cluster_0"
    best = [f for f in os.listdir(folder) if f.startswith("Omega_points_best_epoch")]
    assert len(best) == 1 and "ERROR_VS_OMEGA cluster=0, epoch00001, median_error=" in log
    tags = ["epoch00001", best[0][len("Omega_points_"):-4]]
    assert sorted(f for f in os.listdir(folder) if f.startswith("Omega")) == sorted(
        [f"{name}_{tag}.png" for name in ["Omega_points", "Omega_absolute_error", "Omega_relative_error"] for tag in tags])
    assert sorted(f for f in os.listdir(folder / "shares") if f.startswith("Omega")) == sorted(
        [f"Omega_loss_share_{tag}.png" for tag in tags])
    for name in glob.glob(str(tmp_path / "nn_training_*.log")):
        os.remove(name)

    # Outputs that are states: no increments, nothing logged
    dtb_yaml = tmp_path / "STOCH_DTB_TEST" / "dtb" / "dtb_processing.yaml"
    params = yaml.safe_load(open(dtb_yaml))
    params["data_processing"]["output_omegas"] = False
    yaml.dump(params, open(dtb_yaml, "w"), default_flow_style=False)
    NN_manager().train_all_clusters()
    assert "ERROR_VS_OMEGA" not in open(glob.glob(str(tmp_path / "nn_training_*.log"))[0]).read()
    assert not any(f.startswith("Omega") for f in os.listdir(tmp_path / "MODELS" / "MODEL_TEST" / "training" / "cluster_0"))


def test_loss_weighting_errors(tmp_path):
    os.chdir(tmp_path)
    write_h2_learning_database(tmp_path)

    # Loss other than MSE
    set_learning(tmp_path, loss_weighting_p=p, loss_weighting_eps=eps, loss="L1")
    with pytest.raises(ValueError, match="MSE"):
        NN_manager()

    # Outputs that are not increments of ln Y
    set_learning(tmp_path, loss="MSE")
    dtb_yaml = tmp_path / "STOCH_DTB_TEST" / "dtb" / "dtb_processing.yaml"
    params = yaml.safe_load(open(dtb_yaml))
    params["data_processing"]["output_omegas"] = False
    yaml.dump(params, open(dtb_yaml, "w"), default_flow_style=False)
    with pytest.raises(ValueError, match="output_omegas"):
        NN_manager()

    # Per-species weights without weights
    params["data_processing"]["output_omegas"] = True
    yaml.dump(params, open(dtb_yaml, "w"), default_flow_style=False)
    set_learning(tmp_path, loss_weighting_p=0.0, loss_weighting_per_species=True)
    with pytest.raises(ValueError, match="loss_weighting_per_species"):
        NN_manager()

    # Global normalization without per-species weights, unknown normalization
    set_learning(tmp_path, loss_weighting_p=p, loss_weighting_eps=eps, loss_weighting_per_species=False,
                 loss_weighting_normalization="global")
    with pytest.raises(ValueError, match="loss_weighting_normalization: global"):
        NN_manager()

    set_learning(tmp_path, loss_weighting_per_species=True, loss_weighting_normalization="all")
    with pytest.raises(ValueError, match="species or global"):
        NN_manager()
