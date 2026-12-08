"""
Gradients of the loss of groups of points (bins of Omega or of progress variable): which groups drive the training,
and whether they pull the parameters in the same direction (ann_model_generation/training_diagnostics.py).

The loss of the n points is the mean of the losses l_i of the points (for the MSE, l_i = 1/N sum_k w_ik r_ik^2, with N
outputs, r the error of the scaled outputs, w the loss weights; also L1, Huber and the element projection, as in
training). It is split into bins b, L = sum_b L_b, with

    L_b = 1 / n sum_{i in b} l_i

so that the gradient with respect to the parameters theta of the network is g = sum_b g_b, g_b = dL_b / dtheta.
For each bin:

    - norm ||g_b||: how strongly the bin pulls the parameters (for the MSE it goes as w |r|, the loss as w r^2: the
      share of the loss overstates the bins of large errors);
    - cosine of g_b with g: > 0 if the bin pulls along the update, < 0 against it;
    - cosines between bins: < 0 if two bins compete for the same parameters (e.g. burnt gases and reaction zone).

Near the end of training g is close to 0: the bins pull against each other, which the shares of the loss do not show.
With Adam the update is the gradient rescaled per parameter: norms and cosines give directions and conflicts, not
the size of the steps. See docs/theory.md (Loss weighting, balance of the training).
"""

import numpy as np
import torch


def bin_gradients(model, point_losses, labels):
    """Gradients of the loss of each bin of points.

    model: network (its parameters with requires_grad are differentiated)
    point_losses: function of the indices idx of points returning their losses l_i (tensor (n_idx), with the graph of
    the parameters), the loss of all points being their mean
    labels: bin of each point (n)

    Returns the bins present (sorted), and for each: number of points, loss L_b [-], norm of its gradient ||g_b||,
    cosine of g_b with the total gradient g, and the matrix of the cosines between bins (n_bins, n_bins).
    The gradients of the model parameters (.grad) are not changed.
    """

    params = [p for p in model.parameters() if p.requires_grad]
    n = len(labels)
    bins = np.unique(labels)

    was_training = model.training
    model.eval()

    n_points, losses, grads = [], [], []
    for b in bins:
        idx = np.flatnonzero(labels == b)

        # Loss of the bin, normalized as the loss of all the points
        loss = torch.sum(point_losses(idx)) / n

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
