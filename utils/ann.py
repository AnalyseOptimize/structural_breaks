from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torch import nn
import torch.nn.functional as F


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, : -self.chomp_size]


class TCNBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.projection = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.projection(x)


class ANN(nn.Module):
    """TCN amortized estimator for GARCH(1,1) parameters."""

    def __init__(
        self,
        channels: Sequence[int] = (32, 32, 64),
        kernel_size: int = 5,
        dropout: float = 0.1,
        hidden_dim: int = 64,
        omega_bounds: Iterable[float] = (0.01, 0.2),
        alpha_bounds: Iterable[float] = (0.02, 0.25),
        beta_bounds: Iterable[float] = (0.4, 0.95),
        stationarity_margin: float = 0.98,
    ):
        super().__init__()
        if len(channels) == 0:
            raise ValueError("channels must contain at least one TCN layer")

        blocks = []
        in_channels = 1
        for layer_id, out_channels in enumerate(channels):
            blocks.append(
                TCNBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    dilation=2**layer_id,
                    dropout=dropout,
                )
            )
            in_channels = out_channels

        self.encoder = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(channels[-1] + 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )

        self.register_buffer("omega_bounds", torch.tensor(tuple(omega_bounds), dtype=torch.float32))
        self.register_buffer("alpha_bounds", torch.tensor(tuple(alpha_bounds), dtype=torch.float32))
        self.register_buffer("beta_bounds", torch.tensor(tuple(beta_bounds), dtype=torch.float32))
        self.stationarity_margin = float(stationarity_margin)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Estimate omega, alpha, beta from time series.

        Args:
            x: tensor with shape (batch, time) or (batch, 1, time)
        """
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if x.ndim != 3 or x.size(1) != 1:
            raise ValueError("x must have shape (batch, time) or (batch, 1, time)")

        features = self.calculate_features(x.squeeze(1))
        encoded = self.pool(self.encoder(x)).squeeze(-1)
        raw = self.head(torch.cat([encoded, features], dim=1))
        return self._constrain_parameters(raw)

    @staticmethod
    def calculate_features(x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1)
        centered = x - mean.unsqueeze(1)
        var = centered.pow(2).mean(dim=1).clamp_min(1e-8)
        std = torch.sqrt(var)
        skew = centered.pow(3).mean(dim=1) / std.pow(3).clamp_min(1e-8)
        kurt = centered.pow(4).mean(dim=1) / var.pow(2).clamp_min(1e-8)
        return torch.stack([mean, var, skew, kurt], dim=1)

    def _constrain_parameters(self, raw: torch.Tensor) -> torch.Tensor:
        unit = torch.sigmoid(raw)
        omega = self._scale_to_bounds(unit[:, 0], self.omega_bounds)
        alpha = self._scale_to_bounds(unit[:, 1], self.alpha_bounds)

        beta_low = self.beta_bounds[0]
        beta_high = torch.minimum(
            self.beta_bounds[1],
            torch.full_like(alpha, self.stationarity_margin) - alpha,
        )
        beta_span = (beta_high - beta_low).clamp_min(1e-6)
        beta = beta_low + unit[:, 2] * beta_span

        return torch.stack([omega, alpha, beta], dim=1)

    @staticmethod
    def _scale_to_bounds(unit: torch.Tensor, bounds: torch.Tensor) -> torch.Tensor:
        return bounds[0] + unit * (bounds[1] - bounds[0])
