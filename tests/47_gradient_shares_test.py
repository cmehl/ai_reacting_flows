"""
Test 47: gradients of the loss per bin of points (tools/gradient_shares.py), training diagnostics (training_diagnostics.py).

Check:
- bin_gradients: the losses of the bins add up to the loss of all the points, their gradients to its gradient (MSE
  with and without loss weights, L1); cosines between bins in [-1, 1], 1 on the diagonal; the .grad of the parameters are
  not changed.
- NN_manager with omega_diagnostics_epochs: plots shares/gradient_share_Omega and shares/gradient_cosines_Omega at the selected
  epoch and for the best model, log lines GRADIENT_VS_OMEGA (the H2 learning database of the tests has no progress
  variable: no plot per progress variable).

Independent of the other tests.
"""
import os
import glob

import numpy as np
import oyaml as yaml
import torch
import torch.nn as nn

from ai_reacting_flows.tools.gradient_shares import bin_gradients
from ai_reacting_flows.ann_model_generation.NN_manager import NN_manager
from h2_learning_database import write_h2_learning_database


def test_bin_gradients():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 2)).double()
    X = torch.randn(50, 3, dtype=torch.float64)
    Y = torch.randn(50, 2, dtype=torch.float64)
    labels = np.repeat([0, 3, 7], [10, 15, 25])
    params = list(model.parameters())

    # MSE without and with weights, L1
    W = torch.rand(50, 2, dtype=torch.float64)
    cases = [lambda idx: torch.mean((model(X[idx]) - Y[idx])**2, dim=1),
             lambda idx: torch.mean(W[idx] * (model(X[idx]) - Y[idx])**2, dim=1),
             lambda idx: torch.mean(torch.abs(model(X[idx]) - Y[idx]), dim=1)]

    for point_losses in cases:
        bins, n_points, losses, norms, cos_total, cos_bins = bin_gradients(model, point_losses, labels)

        # Loss and gradient of all the points
        loss = torch.mean(point_losses(np.arange(50)))
        g = torch.cat([gi.reshape(-1) for gi in torch.autograd.grad(loss, params)])

        assert list(bins) == [0, 3, 7] and list(n_points) == [10, 15, 25]
        assert np.isclose(losses.sum(), float(loss))

        # Sum of the gradients of the bins: from their norms and cosines with the total gradient
        assert np.isclose(np.sum(norms * cos_total), float(torch.linalg.norm(g)))
        assert np.allclose(np.diag(cos_bins), 1.0) and np.all(np.abs(cos_bins) <= 1.0 + 1e-12)

    assert all(p.grad is None for p in params)


def test_gradient_plots(tmp_path):
    os.chdir(tmp_path)
    write_h2_learning_database(tmp_path)

    with open("networks_params.yaml", "r") as file:
        params = yaml.safe_load(file)
    params["learning"].update({"epochs_list": [3], "val_every": 1, "omega_diagnostics_epochs": [1]})
    with open("networks_params.yaml", "w") as file:
        yaml.dump(params, file, default_flow_style=False)

    NN_manager().train_all_clusters()

    folder = tmp_path / "MODELS" / "MODEL_TEST" / "training" / "cluster_0" / "shares"
    names = sorted(f for f in os.listdir(folder) if f.startswith("gradient_"))
    assert len(names) == 4
    assert "gradient_share_Omega_epoch00001.png" in names and "gradient_cosines_Omega_epoch00001.png" in names
    assert not any("progvar" in name for name in names)

    log = open(glob.glob(str(tmp_path / "nn_training_*.log"))[0]).read()
    assert "GRADIENT_VS_OMEGA cluster=0, epoch00001, bin=" in log
