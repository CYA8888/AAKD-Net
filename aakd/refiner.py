from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
from scipy.ndimage import distance_transform_edt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(channels: int) -> int:
    groups = max(1, min(8, int(channels)))
    while int(channels) % groups:
        groups -= 1
    return groups


def distance_to_observed(mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Return normalized distance-to-observed using the mask and nothing else.

    The input must be [B,1,T,I,J].  Its spatial mask is constant along T; the
    result is broadcast back to the same temporal length.
    """
    if mask.ndim != 5 or mask.shape[1] != 1:
        raise ValueError(f"mask must be [B,1,T,I,J], got {tuple(mask.shape)}")
    spatial = mask.detach()[:, 0, 0].to(device="cpu").numpy() > 0.5
    values = []
    for observed in spatial:
        if observed.any():
            distance = distance_transform_edt(~observed).astype(np.float32)
            maximum = float(distance.max())
            if maximum > eps:
                distance /= maximum + float(eps)
        else:
            distance = np.ones(observed.shape, dtype=np.float32)
        values.append(distance)
    array = np.stack(values, axis=0)[:, None, None]
    result = torch.from_numpy(array).to(device=mask.device, dtype=mask.dtype)
    return result.expand(-1, 1, mask.shape[2], -1, -1)


class ResidualBlock3D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(_groups(channels), channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(_groups(channels), channels)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        hidden = F.gelu(self.norm1(self.conv1(value)))
        hidden = self.norm2(self.conv2(hidden))
        return F.gelu(value + hidden)


class SpatialGapBranch(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.local = nn.Conv3d(
            channels, channels, 3, padding=(1, 1, 1), dilation=(1, 1, 1), groups=channels
        )
        self.medium = nn.Conv3d(
            channels, channels, 3, padding=(1, 2, 2), dilation=(1, 2, 2), groups=channels
        )
        self.large = nn.Conv3d(
            channels, channels, 3, padding=(1, 4, 4), dilation=(1, 4, 4), groups=channels
        )
        self.large_fusion = nn.Sequential(
            nn.Conv3d(channels * 2, channels, 1),
            nn.GELU(),
        )
        self.gate = nn.Conv3d(1, channels, 1)
        # Deterministic monotone initialization: low distance favors Z1, while
        # a normalized large gap initially favors the larger spatial fields.
        nn.init.constant_(self.gate.weight, 2.0)
        nn.init.constant_(self.gate.bias, -1.0)

    def forward(self, local: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
        z1 = self.local(local)
        z2 = self.medium(local)
        z4 = self.large(local)
        gate = torch.sigmoid(self.gate(distance))
        return (1.0 - gate) * z1 + gate * self.large_fusion(torch.cat((z2, z4), dim=1))


class TraceSpectralBranch(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv3d(channels, channels, 1),
            nn.GELU(),
            nn.Conv3d(channels, channels, 1),
        )

    def forward(self, local: torch.Tensor) -> torch.Tensor:
        length = int(local.shape[2])
        spectrum = torch.fft.rfft(local, dim=2)
        magnitude = torch.log1p(torch.abs(spectrum))
        amplitude_gate = torch.sigmoid(self.gate(magnitude))
        filtered = spectrum * amplitude_gate
        return torch.fft.irfft(filtered, n=length, dim=2)


@dataclass
class SGSRResult:
    prediction: torch.Tensor
    raw_prediction: torch.Tensor
    delta: torch.Tensor
    distance: torch.Tensor


class SpatialGapAwareSpectralRefiner(nn.Module):
    """Spatial-Gap-aware Spectral 3-D Refiner (SGSR)."""

    VALID_BRANCHES = ("local", "gap", "spectral")

    def __init__(
        self,
        width: int = 32,
        alpha: float = 0.25,
        branches: Iterable[str] = VALID_BRANCHES,
    ):
        super().__init__()
        active = tuple(dict.fromkeys(str(item) for item in branches))
        if not active or active[0] != "local" or any(item not in self.VALID_BRANCHES for item in active):
            raise ValueError(f"branches must start with local and use {self.VALID_BRANCHES}, got {active}")
        self.width = int(width)
        self.alpha = float(alpha)
        self.branches = active
        self.stem = nn.Sequential(
            nn.Conv3d(4, self.width, 3, padding=1),
            nn.GroupNorm(_groups(self.width), self.width),
            nn.GELU(),
        )
        self.local_blocks = nn.Sequential(*(ResidualBlock3D(self.width) for _ in range(3)))
        self.gap_branch = SpatialGapBranch(self.width) if "gap" in active else None
        self.spectral_branch = TraceSpectralBranch(self.width) if "spectral" in active else None
        self.fusion = nn.Sequential(
            nn.Conv3d(self.width * len(active), self.width, 1),
            nn.GELU(),
            nn.Conv3d(self.width, 1, 1),
        )
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(
        self,
        foundation: torch.Tensor,
        measurement: torch.Tensor,
        mask: torch.Tensor,
        distance: torch.Tensor | None = None,
    ) -> SGSRResult:
        if not (foundation.shape == measurement.shape == mask.shape):
            raise ValueError(
                f"foundation/measurement/mask shapes differ: {foundation.shape}, "
                f"{measurement.shape}, {mask.shape}"
            )
        if foundation.ndim != 5 or foundation.shape[1] != 1:
            raise ValueError(f"inputs must be [B,1,T,I,J], got {tuple(foundation.shape)}")
        if distance is None:
            distance = distance_to_observed(mask)
        if distance.shape != foundation.shape:
            raise ValueError(f"distance shape {distance.shape} != input shape {foundation.shape}")

        local = self.local_blocks(self.stem(torch.cat((foundation, measurement, mask, distance), dim=1)))
        features = [local]
        if self.gap_branch is not None:
            features.append(self.gap_branch(local, distance))
        if self.spectral_branch is not None:
            features.append(self.spectral_branch(local))
        delta = self.fusion(torch.cat(features, dim=1))
        raw = foundation + self.alpha * delta
        prediction = mask * measurement + (1.0 - mask) * raw
        return SGSRResult(prediction=prediction, raw_prediction=raw, delta=delta, distance=distance)

    @property
    def parameter_count(self) -> int:
        return int(sum(parameter.numel() for parameter in self.parameters()))
