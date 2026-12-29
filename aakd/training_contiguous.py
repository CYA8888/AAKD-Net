from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def require(condition, message):
    if not condition:
        raise ValueError(message)


def weighted_masked_mse(prediction, target, mask):
    return (((prediction - target) ** 2) * mask).sum() / mask.sum().clamp_min(1.0)


def forward_stage_hole(runtime, stage, condition, target, blind, keep, valid):
    """Compute the stage-specific loss for contiguous missing traces."""
    model, frozen = runtime.models[stage], {k: v for k, v in runtime.models.items() if k != stage}
    yy, mm = condition[:, 0:1], condition[:, 1:2]
    if stage == "Foundation":
        prediction = model(condition)
        blind_value = weighted_masked_mse(prediction, target, blind)
        keep_value = weighted_masked_mse(prediction, target, keep)
        loss = blind_value + 0.05 * keep_value
        return loss, {"blind_loss": float(blind_value.detach()), "keep_loss": float(keep_value.detach())}
    with torch.no_grad():
        ff = frozen["Foundation"](condition)
    if stage == "Generic":
        delta = model(yy, mm, ff); prediction = ff + delta
        blind_value = weighted_masked_mse(prediction, target, blind)
        delta_value = ((delta ** 2) * blind).sum() / blind.sum().clamp_min(1.0)
        loss = blind_value + 0.01 * delta_value
        return loss, {"blind_loss": float(blind_value.detach()), "delta_loss": float(delta_value.detach())}
    if stage == "Local":
        output = model(ff, yy, mm)
        values = runtime.binding.sgsr_loss(output.prediction, target, blind, keep, output.delta,
            spectral_weight=0.05, gradient_weight=0.02, delta_weight=0.01)
        return values.total, {"blind_loss": float(values.blind.detach()),
            "spectral_loss": float(values.spectral.detach()), "gradient_loss": float(values.gradient.detach()),
            "delta_loss": float(values.delta.detach())}
    if stage == "Student":
        with torch.no_grad():
            generic = ff + np.float32(0.25) * frozen["Generic"](yy, mm, ff)
            local = frozen["Local"](ff, yy, mm).prediction
            teacher = mm * yy + (1.0 - mm) * (np.float32(0.25) * generic + np.float32(0.75) * local)
        output = model(ff, yy, mm)
        values = runtime.binding.sgsr_loss(output.prediction, target, blind, keep, output.delta,
            spectral_weight=0.05, gradient_weight=0.02, delta_weight=0.01)
        # Apply the student distillation loss only to valid voxels in the blind hole.
        distill_support = blind * valid
        require(bool(distill_support.sum() > 0), "EMPTY_SINGLE_HOLE_DISTILL_SUPPORT")
        distill = (torch.abs(output.prediction - teacher) * distill_support).sum() / distill_support.sum()
        loss = values.total + 0.25 * distill
        return loss, {"self_loss": float(values.total.detach()), "blind_loss": float(values.blind.detach()),
            "spectral_loss": float(values.spectral.detach()), "gradient_loss": float(values.gradient.detach()),
            "delta_loss": float(values.delta.detach()), "distill_l1": float(distill.detach()),
            "distill_support_voxels": int(distill_support.sum().detach())}
    raise ValueError(stage)
