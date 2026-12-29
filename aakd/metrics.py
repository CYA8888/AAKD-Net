from __future__ import annotations

from typing import Any
import numpy as np
from scipy.ndimage import minimum_filter
from skimage.metrics import structural_similarity

SSIM = {"implementation": "skimage.metrics.structural_similarity", "gaussian_weights": False,
        "win_size": 7, "use_sample_covariance": True, "K1": 0.01, "K2": 0.03,
        "data_range": "2 * observed-only abs-P99 per block"}


def fixed_range(target: np.ndarray, observed2: np.ndarray) -> float:
    values = np.abs(target[:, observed2].astype(np.float64))
    if not values.size:
        raise RuntimeError("VAL block has no visible support")
    p99 = float(np.percentile(values, 99.0))
    if not np.isfinite(p99) or p99 <= 0:
        raise RuntimeError("VAL observed-only P99 is not positive finite")
    return 2.0 * p99


def _gradient(target: np.ndarray, prediction: np.ndarray, support2: np.ndarray, axis: int) -> tuple[float | None, int, float]:
    error = np.diff(prediction.astype(np.float64), axis=axis) - np.diff(target.astype(np.float64), axis=axis)
    if axis == 0:
        edges = support2
    elif axis == 1:
        edges = support2[:-1] & support2[1:]
    elif axis == 2:
        edges = support2[:, :-1] & support2[:, 1:]
    else:
        raise ValueError(axis)
    values = error[:, edges]
    count = int(values.size)
    if count == 0:
        return None, 0, 0.0
    sse = float(np.sum(values * values, dtype=np.float64))
    return math.sqrt(sse / count), count, sse


def valid_center_ssim(target: np.ndarray, prediction: np.ndarray, valid2: np.ndarray, data_range: float) -> tuple[float | None, int]:
    _, ssim_map = structural_similarity(
        target.astype(np.float32, copy=False), prediction.astype(np.float32, copy=False),
        data_range=float(data_range), win_size=SSIM["win_size"], gaussian_weights=SSIM["gaussian_weights"],
        use_sample_covariance=SSIM["use_sample_covariance"], K1=SSIM["K1"], K2=SSIM["K2"],
        channel_axis=None, full=True,
    )
    radius = SSIM["win_size"] // 2
    spatial_centers = minimum_filter(valid2.astype(np.uint8), size=(SSIM["win_size"], SSIM["win_size"]), mode="constant", cval=0) > 0
    centers = np.broadcast_to(spatial_centers[None], target.shape).copy()
    centers[:radius] = False; centers[-radius:] = False
    centers[:, :radius] = False; centers[:, -radius:] = False
    centers[:, :, :radius] = False; centers[:, :, -radius:] = False
    count = int(centers.sum())
    if count == 0:
        return None, 0
    value = float(np.mean(ssim_map[centers].astype(np.float64)))
    return value, count


def block_metrics(target: np.ndarray, prediction: np.ndarray, observed: np.ndarray, mask2: np.ndarray, valid2: np.ndarray, data_range: float) -> dict[str, Any]:
    valid2 = valid2 > 0.5
    observed2 = (mask2 > 0.5) & valid2
    missing2 = (mask2 <= 0.5) & valid2
    nmiss = int(missing2.sum()) * int(target.shape[0])
    if nmiss == 0:
        return {"status": "UNDEFINED_NO_MISSING_SUPPORT", "Nmiss": 0}
    truth = target[:, missing2].astype(np.float64)
    residual = prediction[:, missing2].astype(np.float64) - truth
    sse = float(np.sum(residual * residual, dtype=np.float64))
    egt = float(np.sum(truth * truth, dtype=np.float64))
    mse = sse / nmiss
    snr = None if egt == 0 else (math.inf if sse == 0 else 10.0 * math.log10(egt / sse))
    psnr = math.inf if mse == 0 else 10.0 * math.log10(float(data_range) ** 2 / mse)
    ssim, ssim_count = valid_center_ssim(target, prediction, valid2, data_range)
    gradients = [_gradient(target, prediction, missing2, axis) for axis in range(3)]
    edge_count = sum(row[1] for row in gradients)
    edge_sse = sum(row[2] for row in gradients)
    hard = np.abs(prediction[:, observed2].astype(np.float64) - observed[:, observed2].astype(np.float64))
    return {
        "status": "COMPLETE" if snr is not None and ssim is not None else "PARTIAL_UNDEFINED",
        "snr": snr, "psnr": psnr, "ssim": ssim, "mse": mse,
        "mse_obsnorm": mse / (float(data_range) ** 2), "Nmiss": nmiss, "Egt": egt, "SSE": sse,
        "R": float(data_range), "harddc": float(hard.max()) if hard.size else 0.0,
        "time_gradient_rmse": gradients[0][0], "inline_gradient_rmse": gradients[1][0],
        "crossline_gradient_rmse": gradients[2][0],
        "gradient_rmse": math.sqrt(edge_sse / edge_count) if edge_count else None,
        "gradient_edge_count": edge_count, "ssim_valid_center_count": ssim_count,
    }


def zero_fill_sanity(target: np.ndarray, observed: np.ndarray, mask2: np.ndarray, valid2: np.ndarray, data_range: float) -> dict[str, Any]:
    metrics = block_metrics(target, observed.copy(), observed, mask2, valid2, data_range)
    return {"snr": metrics.get("snr"), "pass": metrics.get("snr") is not None and abs(float(metrics["snr"])) <= 1e-10}
