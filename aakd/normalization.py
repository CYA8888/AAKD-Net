from __future__ import annotations

import numpy as np


def observed_only_p99(target: np.ndarray, spatial_visible: np.ndarray) -> tuple[float | None, str | None, int]:
    count = int(spatial_visible.sum()) * int(target.shape[0])
    if count == 0:
        return None, "NO_VISIBLE_SUPPORT", 0
    values = np.abs(target[:, spatial_visible])
    scale = float(np.percentile(values, 99.0))
    if not np.isfinite(scale):
        raise FloatingPointError("NONFINITE_VISIBLE_SCALE")
    if scale == 0.0:
        return None, "ZERO_VISIBLE_SCALE", count
    if scale < 0.0:
        raise FloatingPointError("NEGATIVE_VISIBLE_SCALE")
    return scale, None, count


def observed_p99_with_zero_identity(observed: np.ndarray, spatial_visible: np.ndarray) -> tuple[float | None, str | None, str | None, int]:
    """Observed-only P99 with an exact-zero identity boundary.

    ``observed`` must already have hidden samples removed.  The function never
    receives or inspects a hidden target.  Exact all-zero visible input uses a
    unit scale; sparse non-zero input whose P99 is zero remains an error.
    """
    count = int(spatial_visible.sum()) * int(observed.shape[0])
    if count == 0:
        return None, None, "NO_VISIBLE_SUPPORT", 0
    values = observed[:, spatial_visible]
    if not np.isfinite(values).all():
        return None, None, "NONFINITE_VISIBLE_VALUES", count
    absolute = np.abs(values)
    if np.count_nonzero(absolute) == 0:
        return 1.0, "ZERO_OBS_IDENTITY", None, count
    scale = float(np.percentile(absolute, 99.0))
    if not np.isfinite(scale):
        return None, None, "NONFINITE_VISIBLE_SCALE", count
    if scale == 0.0:
        return None, None, "SPARSE_NONZERO_P99_ZERO", count
    if scale < 0.0:
        return None, None, "NEGATIVE_VISIBLE_SCALE", count
    return scale, "P99", None, count


def gsdr_observed_p99_with_sparse_positive(
        observed: np.ndarray, spatial_visible: np.ndarray
) -> tuple[float | None, str | None, str | None, int, dict[str, int | float | None]]:
    """Scale visible amplitudes by P99 with a sparse-positive fallback.

    All-zero visible amplitudes use a unit scale. If visible amplitudes contain
    nonzero values but their absolute P99 is zero, compute P99 over the nonzero
    absolute amplitudes.
    """
    scale, mode, rejection, count = observed_p99_with_zero_identity(observed, spatial_visible)
    values = np.abs(observed[:, spatial_visible]) if count else np.empty(0, dtype=np.float32)
    positive = values[values > 0]
    full_p99 = float(np.percentile(values, 99.0)) if values.size and np.isfinite(values).all() else None
    stats: dict[str, int | float | None] = {
        "visible_voxel_count": int(values.size),
        "positive_count": int(positive.size),
        "positive_fraction": float(positive.size / values.size) if values.size else 0.0,
        "full_visible_p99": full_p99,
        "positive_support_p99": None,
    }
    if rejection != "SPARSE_NONZERO_P99_ZERO":
        return scale, mode, rejection, count, stats
    positive_p99 = float(np.percentile(positive, 99.0))
    stats["positive_support_p99"] = positive_p99
    if not np.isfinite(positive_p99):
        return None, None, "NONFINITE_POSITIVE_SUPPORT_P99", count, stats
    if positive_p99 <= 0.0:
        return None, None, "NONPOSITIVE_POSITIVE_SUPPORT_P99", count, stats
    return positive_p99, "SPARSE_NONZERO_POSITIVE_P99", None, count, stats
