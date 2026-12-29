"""MSJ-WaveNet reimplementation used for the random trace-loss comparisons.

Author snapshot: ProgrammerDAX/-MSJ-WaveNet @
193b2e32b7e3419736646e9c3f9e8406f4af516b.  The snapshot lacks DWT/IWT,
Attention_block and its data loader.  Its unused attention calls remain disabled.

Public interface is B,C,T,I,J, C=1. Inputs are fixed affine normalized
amplitudes using TRAIN-only calibration OUTSIDE this module; future values
may exceed [0, 1], with no clipping. Per-input statistics would invalidate the
blind-trace guarantee. No target-dependent normalization or HardDC belongs
inside this model. Output is a same-shape sigmoid prediction bounded to [0, 1].

The original five widths, three-convolution residual blocks, four wavelet
scales, decoder channel arithmetic, two tied branches and sigmoid are retained.
Missing wavelets use orthonormal separable 3-D Haar (eight subbands). Explicit
J-invariance corrections are causal constant padding, a coefficient delay after
each DWT, pointwise channel normalization in place of BatchNorm3d, and one final
feature delay before branch fusion.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


AUTHOR_COMMIT = "193b2e32b7e3419736646e9c3f9e8406f4af516b"
IMPLEMENTATION_ID = "msj_paper_reproduction_strict_blind_v1"
DEFAULT_CHANNELS = (16, 32, 64, 128, 256)


def _check_5d(x: Tensor) -> None:
    if x.ndim != 5 or not x.is_floating_point():
        raise ValueError("Expected a floating B,C,D,H,W tensor")


class HaarDWT3D(nn.Module):
    """Orthonormal eight-band Haar; B,C,D,H,W -> B,8C,D/2,H/2,W/2.

    Bands are concatenated in LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH
    order; the first letter is D and the last is W. No padding or truncation.
    """

    def forward(self, x: Tensor) -> Tensor:
        _check_5d(x)
        if any(size < 2 or size % 2 for size in x.shape[2:]):
            raise ValueError("HaarDWT3D requires positive even spatial sizes")
        parts = [x]
        factor = 1.0 / math.sqrt(2.0)
        for axis in (2, 3, 4):
            split = []
            for part in parts:
                even_index = [slice(None)] * 5
                odd_index = [slice(None)] * 5
                even_index[axis] = slice(0, None, 2)
                odd_index[axis] = slice(1, None, 2)
                even, odd = part[tuple(even_index)], part[tuple(odd_index)]
                split.extend(((even + odd) * factor, (even - odd) * factor))
            parts = split
        return torch.cat(parts, dim=1)


class HaarIWT3D(nn.Module):
    """Exact algebraic inverse of HaarDWT3D, up to floating-point error."""

    def forward(self, coefficients: Tensor) -> Tensor:
        _check_5d(coefficients)
        if coefficients.shape[1] == 0 or coefficients.shape[1] % 8:
            raise ValueError("HaarIWT3D requires a channel count divisible by 8")
        parts = list(coefficients.chunk(8, dim=1))
        factor = 1.0 / math.sqrt(2.0)
        for axis in (4, 3, 2):
            merged = []
            for low, high in zip(parts[0::2], parts[1::2]):
                even, odd = (low + high) * factor, (low - high) * factor
                interleaved = torch.stack((even, odd), dim=axis + 1)
                merged.append(interleaved.flatten(axis, axis + 1))
            parts = merged
        return parts[0]


def delay_inline(x: Tensor) -> Tensor:
    """One-cell delay along internal inline axis 3, with input-independent fill."""
    return F.pad(x[:, :, :, :-1, :], (0, 0, 1, 0, 0, 0), value=0.0)


class VoxelChannelNorm(nn.Module):
    """Normalize channels at each voxel; never mix samples or spatial positions.

    This deliberately replaces the author's BatchNorm3d, whose train-mode
    spatial/batch statistics can reintroduce the target trace.
    """

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        mean = x.mean(dim=1, keepdim=True)
        variance = (x - mean).square().mean(dim=1, keepdim=True)
        normalized = (x - mean) * torch.rsqrt(variance + self.eps)
        return normalized * self.weight[None, :, None, None, None] + self.bias[
            None, :, None, None, None
        ]


class CausalConv3D(nn.Module):
    """Same-size convolution with no source inline greater than output inline.

    Internal axes are B,C,J,I,T. Other axes have constant symmetric padding.
    At interior voxels this matches the author's one-cell shift followed by
    a symmetric 3-tap convolution; wraparound/boundary-copy leakage is removed.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        if kernel_size not in (1, 3):
            raise ValueError("Only the author's 1- and 3-tap kernels are supported")
        self.kernel_size = kernel_size
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        half = self.kernel_size // 2
        x = F.pad(x, (half, half, self.kernel_size - 1, 0, half, half))
        return self.conv(x)


class Conv3DBlock(nn.Module):
    """Author default residual='conv': three Conv/Norm/ReLU layers + projection."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = self._layer(in_channels, out_channels)
        self.conv2 = self._layer(out_channels, out_channels)
        self.conv3 = self._layer(out_channels, out_channels)
        self.residual_upsampler = nn.Conv3d(in_channels, out_channels, 1, bias=False)

    @staticmethod
    def _layer(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            CausalConv3D(in_channels, out_channels),
            VoxelChannelNorm(out_channels),
            nn.ReLU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        # Preserve the author's delayed 1x1 residual projection.
        residual = self.residual_upsampler(delay_inline(x))
        return self.conv3(self.conv2(self.conv1(x))) + residual


class MSJWaveNet(nn.Module):
    """True 3-D, two-direction, trace-blind reproduction with fixed input axes.

    With frozen parameters/calibration, prediction[:, :, :, i, j] does not
    depend on input[:, :, :, i, j], for all valid i,j and in train/eval modes.
    The guarantee is architectural, not a claim about trained quality.
    """

    def __init__(self, channels: Sequence[int] = DEFAULT_CHANNELS):
        super().__init__()
        widths = tuple(channels)
        if len(widths) != 5 or any(type(c) is not int or c < 2 for c in widths):
            raise ValueError("Five integer widths >=2 are required")
        if any(widths[k + 1] != 2 * widths[k] for k in range(4)):
            raise ValueError("Widths must double at every level, as in the author model")
        self.channels = widths
        self.DWT = HaarDWT3D()
        self.IWT = HaarIWT3D()
        self.conv_blk1 = Conv3DBlock(1, widths[0])
        self.conv_blk2 = Conv3DBlock(widths[0], widths[1])
        self.conv_blk3 = Conv3DBlock(widths[1], widths[2])
        self.conv_blk4 = Conv3DBlock(widths[2], widths[3])
        self.conv_blk5 = Conv3DBlock(widths[3], widths[4] * 4)
        self.conv_DWT1 = Conv3DBlock(widths[0] * 8, widths[0])
        self.conv_DWT2 = Conv3DBlock(widths[1] * 8, widths[1])
        self.conv_DWT3 = Conv3DBlock(widths[2] * 8, widths[2])
        self.conv_DWT4 = Conv3DBlock(widths[3] * 8, widths[3])
        # The author's factor 4 is correct: 4*C / 8 = C/2, the next skip width.
        self.dec_conv_blk4 = Conv3DBlock(2 * widths[3], 4 * widths[3])
        self.dec_conv_blk3 = Conv3DBlock(2 * widths[2], 4 * widths[2])
        self.dec_conv_blk2 = Conv3DBlock(2 * widths[1], 4 * widths[1])
        self.dec_conv_blk1 = Conv3DBlock(2 * widths[0], 2 * widths[0])
        self.outconv = nn.Sequential(
            nn.Conv3d(4 * widths[0], 4 * widths[0], 1),
            VoxelChannelNorm(4 * widths[0]),
            nn.ReLU(),
            nn.Conv3d(4 * widths[0], 1, 1),
            nn.Sigmoid(),
        )

    def _down(self, x: Tensor, block: Conv3DBlock) -> Tensor:
        return block(delay_inline(self.DWT(x)))

    def _directional_features(self, x: Tensor) -> Tensor:
        x1 = self.conv_blk1(x)
        x2 = self.conv_blk2(self._down(x1, self.conv_DWT1))
        x3 = self.conv_blk3(self._down(x2, self.conv_DWT2))
        x4 = self.conv_blk4(self._down(x3, self.conv_DWT3))
        base = self.IWT(self.conv_blk5(self._down(x4, self.conv_DWT4)))
        d4 = self.IWT(self.dec_conv_blk4(torch.cat((base, x4), dim=1)))
        d3 = self.IWT(self.dec_conv_blk3(torch.cat((d4, x3), dim=1)))
        d2 = self.IWT(self.dec_conv_blk2(torch.cat((d3, x2), dim=1)))
        d1 = self.dec_conv_blk1(torch.cat((d2, x1), dim=1))
        return delay_inline(d1)

    def forward(self, x: Tensor) -> Tensor:
        _check_5d(x)
        if x.shape[0] < 1 or x.shape[1] != 1:
            raise ValueError("Expected B,1,T,I,J with nonempty B")
        if any(size < 16 or size % 16 for size in x.shape[2:]):
            raise ValueError("T,I,J must be positive multiples of 16; no silent padding")
        # Author convention is (crossline, inline, time), not (time, inline, crossline).
        internal = x.permute(0, 1, 4, 3, 2)
        count = internal.shape[0]
        rotated = torch.cat((internal, torch.flip(internal, dims=(2, 3))), dim=0)
        features = self._directional_features(rotated)
        forward_features = features[:count]
        reverse_features = torch.flip(features[count:], dims=(2, 3))
        result = self.outconv(torch.cat((forward_features, reverse_features), dim=1))
        return result.permute(0, 1, 4, 3, 2).contiguous()


def build_model(
    seed: int,
    device: str | torch.device,
    channels: Sequence[int] = DEFAULT_CHANNELS,
) -> MSJWaveNet:
    """Construct with deterministic CPU initialization, then move to requested device.

    This function is opt-in; importing this file does not instantiate a model,
    load data, probe CUDA, or start training. Global CPU RNG is restored.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = MSJWaveNet(channels=channels)
    return model.to(device)
