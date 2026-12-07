"""
Gradients of the loss of groups of points (bins of Omega or of progress variable): which groups drive the training,
and whether they pull the parameters in the same direction (ann_model_generation/training_diagnostics.py).

The loss of the points is split into bins b, L = sum_b L_b, with

    L_b = 1 / (n N) sum_{i in b} sum_k w_ik r_ik^2

(n points, N outputs, r the error of the scaled outputs, w the loss weights, 1 for the usual loss), so that the
gradient with respect to the parameters theta of the network is g = sum_b g_b, g_b = dL_b / dtheta. For each bin:

    - norm ||g_b||: how strongly the bin pulls the parameters (it goes as w |r|, the loss as w r^2: the share of
      the loss overstates the bins of large errors);
    - cosine of g_b with g: > 0 if the bin pulls along the update, < 0 against it;
    - cosines between bins: < 0 if two bins compete for the same parameters (e.g. burnt gases and reaction zone).

Near the end of training g is close to 0: the bins pull against each other, which the shares of the loss do not show.
With Adam the update is the gradient rescaled per parameter: norms and cosines give directions and conflicts, not
the size of the steps. See docs/theory.md (Loss weighting, balance of the training).
"""

import numpy as np
import torch


def bin_gradients(model, X, Y, W, labels):
    """Gradients of the loss of each bin of points, from scaled inputs X (n, n_in) and outputs Y (n, N) (tensors on the
    device of the model), loss weights W (n, 1), (n, N) or (1, N) (None: weights 1) and the bin of each point labels (n,).

    Returns the bins present (sorted), and for each: number of points, loss L_b [-], norm of its gradient ||g_b||,
    cosine of g_b with the total gradient g, and the matrix of the cosines between bins (n_bins, n_bins).
    The gradients of the model parameters (.grad) are not changed.
    """

    params = [p for p in model.parameters() if p.requires_grad]
    n, N = Y.shape
    bins = np.unique(labels)

    was_training = model.training
    model.eval()

    n_points, losses, grads = [], [], []
    for b in bins:
        idx = torch.as_tensor(np.flatnonzero(labels == b), device=X.device)
        r = model(X[idx]) - Y[idx]

        # Weighted loss of the bin, normalized as the loss of all the points
        if W is None:
            loss = torch.sum(r**2) / (n * N)

        # Weights of the species only, same for all points (uncertainty weighting: W of shape (1, N))
        elif W.shape[0] == 1:
            loss = torch.sum(W * r**2) / (n * N)

        # Weights per point
        else:
            loss = torch.sum(W[idx] * r**2) / (n * N)

        g = torch.autograd.grad(loss, params)
        grads.append(torch.cat([gi.reshape(-1) for gi in g]).detach())
        losses.append(float(loss.detach()))
        n_points.append(len(idx))

    model.train(was_training)

    G = torch.stack(grads)                       # (n_bins, n_params)
    g_total = G.sum(dim=0)
    norms = torch.linalg.norm(G, dim=1)
    tiny = torch.finfo(G.dtype).tiny

    cos_total = (G @ g_total) / torch.clamp(norms * torch.linalg.norm(g_total), min=tiny)
    G_unit = G / torch.clamp(norms, min=tiny)[:, None]
    cos_bins = G_unit @ G_unit.T

    return (bins, np.array(n_points), np.array(losses), norms.cpu().numpy(), cos_total.cpu().numpy(),
            cos_bins.cpu().numpy())
