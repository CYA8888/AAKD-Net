from __future__ import annotations

from dataclasses import dataclass
import torch


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    expanded = mask.expand_as(value)
    return (value * expanded).sum() / expanded.sum().clamp_min(1.0)


def blind_mse(prediction: torch.Tensor, target: torch.Tensor, blind: torch.Tensor) -> torch.Tensor:
    return _masked_mean((prediction - target) ** 2, blind)


def normalized_trace_spectral_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    blind: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    predicted_spectrum = torch.fft.rfft(prediction, dim=2)
    target_spectrum = torch.fft.rfft(target, dim=2)
    predicted_magnitude = torch.abs(predicted_spectrum)
    target_magnitude = torch.abs(target_spectrum)
    predicted_normalized = predicted_magnitude / (
        predicted_magnitude.mean(dim=2, keepdim=True) + float(eps)
    )
    target_normalized = target_magnitude / (
        target_magnitude.mean(dim=2, keepdim=True) + float(eps)
    )
    trace_mask = blind[:, :, :1]
    return _masked_mean(torch.abs(predicted_normalized - target_normalized), trace_mask)


def _edge_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    blind: torch.Tensor,
    originally_observed: torch.Tensor,
    dim: int,
) -> torch.Tensor:
    pred_gradient = torch.diff(prediction, dim=dim)
    target_gradient = torch.diff(target, dim=dim)
    first = [slice(None)] * prediction.ndim
    second = [slice(None)] * prediction.ndim
    first[dim] = slice(0, -1)
    second[dim] = slice(1, None)
    observed_edge = originally_observed[tuple(first)] * originally_observed[tuple(second)]
    touches_blind = torch.maximum(blind[tuple(first)], blind[tuple(second)])
    legal_edge = observed_edge * touches_blind
    return _masked_mean(torch.abs(pred_gradient - target_gradient), legal_edge)


def spatial_gradient_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    blind: torch.Tensor,
    keep: torch.Tensor,
) -> torch.Tensor:
    originally_observed = torch.clamp(blind + keep, 0.0, 1.0)
    inline = _edge_loss(prediction, target, blind, originally_observed, dim=3)
    crossline = _edge_loss(prediction, target, blind, originally_observed, dim=4)
    return inline + crossline


@dataclass
class SGSRLosses:
    total: torch.Tensor
    blind: torch.Tensor
    spectral: torch.Tensor
    gradient: torch.Tensor
    delta: torch.Tensor


def sgsr_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    blind: torch.Tensor,
    keep: torch.Tensor,
    delta: torch.Tensor,
    spectral_weight: float = 0.05,
    gradient_weight: float = 0.02,
    delta_weight: float = 0.01,
) -> SGSRLosses:
    blind_value = blind_mse(prediction, target, blind)
    spectral_value = normalized_trace_spectral_loss(prediction, target, blind)
    gradient_value = spatial_gradient_loss(prediction, target, blind, keep)
    delta_value = torch.mean(torch.abs(delta))
    total = (
        blind_value
        + float(spectral_weight) * spectral_value
        + float(gradient_weight) * gradient_value
        + float(delta_weight) * delta_value
    )
    return SGSRLosses(
        total=total,
        blind=blind_value,
        spectral=spectral_value,
        gradient=gradient_value,
        delta=delta_value,
    )
