"""Run a synthetic check or reconstruct one observed seismic block with AAKD-Net."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .inference import hard_dc, make_model, predict_foundation_norm, predict_refiner_norm
from .normalization import gsdr_observed_p99_with_sparse_positive


def validate_observations(volume, observed, valid):
    if volume.ndim != 3 or min(volume.shape) < 2:
        raise ValueError("observed_volume must be a T × I × J volume")
    if observed.shape != volume.shape[1:] or valid.shape != volume.shape[1:]:
        raise ValueError("observed_mask and valid_mask must both have shape I × J")
    for name, mask in (("observed_mask", observed), ("valid_mask", valid)):
        if not np.isin(mask, (0, 1)).all():
            raise ValueError(f"{name} must be binary")
    visible = observed.astype(bool) & valid.astype(bool)
    safe_volume = np.where(visible[None], volume, 0).astype(np.float32)
    return safe_volume, visible, valid.astype(bool)


def reconstruct(volume, observed, valid, foundation, student, device):
    safe, visible, valid = validate_observations(volume, observed, valid)
    scale, mode, rejection, _, _ = gsdr_observed_p99_with_sparse_positive(safe, visible)
    if rejection or scale is None:
        raise ValueError(f"Input scale is undefined: {rejection}")
    if mode == "ZERO_OBS_IDENTITY":
        return hard_dc(np.zeros_like(safe), safe, visible, valid)
    base = predict_foundation_norm(foundation, safe, visible, valid, scale, device)
    refined = predict_refiner_norm(student, "Student", safe, visible, valid, scale, base, device)
    result = hard_dc(refined * np.float32(scale), safe, visible, valid)
    if not np.isfinite(result).all():
        raise FloatingPointError("The model produced a non-finite output")
    return result


def synthetic_sample():
    rng = np.random.default_rng(2026)
    time, inline, crossline = np.indices((32, 16, 16), dtype=np.float32)
    reference = np.cos(0.48 * time + 0.16 * inline - 0.09 * crossline)
    valid = np.ones(reference.shape[1:], dtype=bool)
    valid[0, 0] = False
    observed = (rng.random(valid.shape) > 0.25) & valid
    observed[6:10, 6:10] = False
    return np.where(observed[None], reference, 0), observed, valid


def run_demo(output):
    device = torch.device("cpu")
    torch.manual_seed(2026)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    foundation = make_model("Foundation", device)
    student = make_model("Student", device)
    volume, observed, valid = synthetic_sample()
    result = reconstruct(volume, observed, valid, foundation, student, device)
    if result.shape != volume.shape or not np.array_equal(result[:, observed], volume[:, observed]):
        raise AssertionError("Shape or hard data consistency check failed")
    if np.any(result[:, ~valid]):
        raise AssertionError("Invalid spatial traces were not zeroed")
    report = {
        "mode": "randomly_initialized_synthetic_smoke_test",
        "shape": list(result.shape),
        "foundation_parameters": sum(p.numel() for p in foundation.parameters()),
        "student_parameters": sum(p.numel() for p in student.parameters()),
        "observed_values_preserved_exactly": True,
        "invalid_traces_zeroed": True,
    }
    if output:
        np.savez_compressed(output, reconstruction=result, observed_volume=volume, observed_mask=observed, valid_mask=valid)
    print(json.dumps(report, indent=2))


def run_prediction(input_file, weights, output, device_name):
    device = torch.device(device_name)
    with np.load(input_file, allow_pickle=False) as inputs:
        volume = inputs["observed_volume"]
        observed = inputs["observed_mask"]
        valid = inputs["valid_mask"]
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    states = checkpoint.get("model_states", checkpoint.get("states", checkpoint))
    foundation = make_model("Foundation", device)
    student = make_model("Student", device)
    foundation.load_state_dict(states["Foundation"], strict=True)
    student.load_state_dict(states["Student"], strict=True)
    result = reconstruct(volume, observed, valid, foundation, student, device)
    np.savez_compressed(output, reconstruction=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="mode", required=True)
    demo = mode.add_parser("demo", help="check the published model path on synthetic data")
    demo.add_argument("--output", type=Path)
    predict = mode.add_parser("predict", help="run inference with a trained model checkpoint")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--weights", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.mode == "demo":
        run_demo(args.output)
    else:
        run_prediction(args.input, args.weights, args.output, args.device)


if __name__ == "__main__":
    main()
