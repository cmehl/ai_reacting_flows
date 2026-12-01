import torch
import torch.nn as nn


class GELUTanh(nn.GELU):
    """GELU with the tanh approximation: 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) (Hendrycks & Gimpel 2016,
    https://arxiv.org/abs/1606.08415), PyTorch nn.GELU(approximate='tanh'). Own class so that the h5 export
    writes its name (GELUTanh), different from the exact GELU (GELU): NNICE computes it as cheaply as swish."""

    def __init__(self):
        super().__init__(approximate="tanh")


class SmeLU(nn.Module):
    """Smooth ReLU with beta = 1 (Shamir & Lin 2022, https://arxiv.org/abs/2202.06499):
    0 for x <= -1, (x + 1)^2 / 4 for |x| < 1, x for x >= 1. Continuous derivative, no exp: cost close to ReLU."""

    def forward(self, x):
        return torch.where(x <= -1.0, torch.zeros_like(x), torch.where(x >= 1.0, x, 0.25 * (x + 1.0)**2))


class Squareplus(nn.Module):
    """Squareplus with b = 4 (Barron 2021, https://arxiv.org/abs/2112.11687): (x + sqrt(x^2 + 4)) / 2.
    Smooth everywhere (softplus-like, squareplus(0) = 1), one sqrt instead of exp and log."""

    def forward(self, x):
        return 0.5 * (x + torch.sqrt(x * x + 4.0))


class ResidualBlock(nn.Module):
    def __init__(self, in_features, out_features, activation):
        super(ResidualBlock, self).__init__()

        self.hidden_unit_0 = nn.Linear(in_features, out_features, dtype=torch.float64)
        self.activation0 = activation()

        self.hidden_unit_1 = nn.Linear(out_features, out_features, dtype=torch.float64)
        self.activation1 = activation()

        # Si les dimensions d'entrée et de sortie diffèrent, ajuster avec une couche linéaire
        self.shortcut = nn.Linear(in_features, out_features, dtype=torch.float64) if in_features != out_features else nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.hidden_unit_0(x)
        out = self.activation0(out)
        out = self.hidden_unit_1(out)
        out += identity

        return self.activation1(out)