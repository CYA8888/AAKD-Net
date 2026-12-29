from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .foundation import AblationStrong3D
from .generic import GenericSupervisedRefiner3D
from .refiner import SpatialGapAwareSpectralRefiner

VAL_TILE = (128, 96, 64)


def hard_dc(prediction: np.ndarray, raw: np.ndarray, observed: np.ndarray, valid: np.ndarray) -> np.ndarray:
    legal = (observed > 0.5) & (valid > 0.5)
    result = np.where(legal[None], raw, prediction).astype(np.float32)
    result[:, valid <= 0.5] = 0.0
    return result


def tile_starts(length: int, tile: int) -> list[int]:
    tile = min(length, tile)
    if tile >= length:
        return [0]
    starts = list(range(0, length - tile + 1, max(1, tile // 2)))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def blend_window(shape: tuple[int, int, int]) -> np.ndarray:
    axes = [np.ones(n, np.float32) if n <= 2 else np.hanning(n).astype(np.float32) + 1e-3 for n in shape]
    return axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]


@torch.no_grad()
def predict_foundation_norm(model: torch.nn.Module, raw: np.ndarray, observed: np.ndarray, valid: np.ndarray, scale: float, device: torch.device) -> np.ndarray:
    visible = (observed > 0.5) & (valid > 0.5)
    y = np.where(visible[None], raw / np.float32(scale), 0.0).astype(np.float32)
    mask3 = np.broadcast_to(visible[None], raw.shape).astype(np.float32)
    out = np.zeros(raw.shape, np.float64)
    weight = np.zeros(raw.shape, np.float64)
    ct, ci, cj = [min(VAL_TILE[k], raw.shape[k]) for k in range(3)]
    window = blend_window((ct, ci, cj)).astype(np.float64)
    model.eval()
    for t0 in tile_starts(raw.shape[0], ct):
        for i0 in tile_starts(raw.shape[1], ci):
            for j0 in tile_starts(raw.shape[2], cj):
                sl = (slice(t0, t0 + ct), slice(i0, i0 + ci), slice(j0, j0 + cj))
                condition = np.stack((y[sl], mask3[sl]), axis=0)[None]
                pred = model(torch.from_numpy(condition).to(device))[0, 0].cpu().numpy()
                out[sl] += pred.astype(np.float64) * window
                weight[sl] += window
    if np.any(weight <= 0):
        raise AssertionError("Foundation stitching left uncovered voxels")
    return (out / weight).astype(np.float32)


@torch.no_grad()
def predict_refiner_norm(model: torch.nn.Module, method: str, raw: np.ndarray, observed: np.ndarray, valid: np.ndarray, scale: float, foundation: np.ndarray, device: torch.device) -> np.ndarray:
    visible = (observed > 0.5) & (valid > 0.5)
    y = np.where(visible[None], raw / np.float32(scale), 0.0).astype(np.float32)
    mask3 = np.broadcast_to(visible[None], raw.shape).astype(np.float32)
    out = np.zeros(raw.shape, np.float64)
    weight = np.zeros(raw.shape, np.float64)
    ct, ci, cj = [min(VAL_TILE[k], raw.shape[k]) for k in range(3)]
    window = blend_window((ct, ci, cj)).astype(np.float64)
    model.eval()
    for t0 in tile_starts(raw.shape[0], ct):
        for i0 in tile_starts(raw.shape[1], ci):
            for j0 in tile_starts(raw.shape[2], cj):
                sl = (slice(t0, t0 + ct), slice(i0, i0 + ci), slice(j0, j0 + cj))
                yy = torch.from_numpy(y[sl][None, None]).to(device)
                mm = torch.from_numpy(mask3[sl][None, None]).to(device)
                ff = torch.from_numpy(foundation[sl][None, None]).to(device)
                if method == "Generic":
                    pred = ff + np.float32(0.25) * model(yy, mm, ff)
                else:
                    pred = model(ff, yy, mm).prediction
                out[sl] += pred[0, 0].cpu().numpy().astype(np.float64) * window
                weight[sl] += window
    if np.any(weight <= 0):
        raise AssertionError("Refiner stitching left uncovered voxels")
    return (out / weight).astype(np.float32)


def make_model(stage: str, device: torch.device) -> torch.nn.Module:
    if stage == "Foundation":
        model = AblationStrong3D(base=20, heads=5, use_large_kernel=False, use_axial=True)
    elif stage == "Generic":
        model = GenericSupervisedRefiner3D(width=32)
    elif stage in ("Local", "Student"):
        model = SpatialGapAwareSpectralRefiner(width=32, alpha=0.25, branches=("local",))
    else:
        raise ValueError(stage)
    return model.to(device=device, dtype=torch.float32)
