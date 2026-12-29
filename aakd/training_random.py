from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .losses import sgsr_loss


def weighted_masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    expanded = mask.expand_as(prediction)
    return (((prediction - target) ** 2) * expanded).sum() / expanded.sum().clamp_min(1.0)


def forward_stage(stage: str, model: torch.nn.Module, frozen_models: dict[str, torch.nn.Module],
                  condition: torch.Tensor, target: torch.Tensor, blind: torch.Tensor,
                  keep: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    yy, mm = condition[:, 0:1], condition[:, 1:2]
    if stage == "Foundation":
        prediction = model(condition)
        blind_value = weighted_masked_mse(prediction, target, blind)
        keep_value = weighted_masked_mse(prediction, target, keep)
        loss = blind_value + 0.05 * keep_value
        return loss, {"blind_loss": float(blind_value.detach()), "keep_loss": float(keep_value.detach())}

    with torch.no_grad():
        ff = frozen_models["Foundation"](condition)
    if stage == "Generic":
        delta = model(yy, mm, ff)
        prediction = ff + delta
        blind_value = weighted_masked_mse(prediction, target, blind)
        delta_value = ((delta ** 2) * blind).sum() / blind.sum().clamp_min(1.0)
        loss = blind_value + 0.01 * delta_value
        return loss, {"blind_loss": float(blind_value.detach()), "delta_loss": float(delta_value.detach())}

    if stage == "Local":
        output = model(ff, yy, mm)
        values = sgsr_loss(output.prediction, target, blind, keep, output.delta,
                           spectral_weight=0.05, gradient_weight=0.02, delta_weight=0.01)
        return values.total, {
            "blind_loss": float(values.blind.detach()), "spectral_loss": float(values.spectral.detach()),
            "gradient_loss": float(values.gradient.detach()), "delta_loss": float(values.delta.detach()),
        }

    if stage == "Student":
        with torch.no_grad():
            generic = ff + np.float32(0.25) * frozen_models["Generic"](yy, mm, ff)
            local = frozen_models["Local"](ff, yy, mm).prediction
            teacher = mm * yy + (1.0 - mm) * (np.float32(0.25) * generic + np.float32(0.75) * local)
        output = model(ff, yy, mm)
        values = sgsr_loss(output.prediction, target, blind, keep, output.delta,
                           spectral_weight=0.05, gradient_weight=0.02, delta_weight=0.01)
        simulated_missing = torch.clamp(1.0 - blind - keep, 0.0, 1.0) * valid
        distill = (torch.abs(output.prediction - teacher) * simulated_missing).sum() / simulated_missing.sum().clamp_min(1.0)
        loss = values.total + 0.25 * distill
        return loss, {
            "self_loss": float(values.total.detach()), "blind_loss": float(values.blind.detach()),
            "spectral_loss": float(values.spectral.detach()), "gradient_loss": float(values.gradient.detach()),
            "delta_loss": float(values.delta.detach()), "distill_l1": float(distill.detach()),
        }
    raise ValueError(stage)
