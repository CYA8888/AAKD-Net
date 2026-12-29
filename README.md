# AAKD-Net

AAKD-Net reconstructs missing traces in three-dimensional seismic volumes. It combines a residual 3-D U-Net with sequential axial attention, dual-teacher residual refinement and a lightweight student. Deployment runs Foundation and Student with hard data consistency.

## Install

Use Python 3.10 or later in a virtual environment. Install [PyTorch](https://pytorch.org/get-started/locally/) for your CPU or CUDA version, then install the remaining scientific dependencies.

```bash
python -m pip install -r requirements.txt
```

The synthetic example was checked with Python 3.12, PyTorch 2.11.0, NumPy 2.5.2 and SciPy 1.16.1 on CPU. Full survey training requires a CUDA GPU and the corresponding survey inputs, split and mask manifests, and run configurations.

## Quick start

```bash
python -m aakd.cli demo --output synthetic_example.npz
```

The example constructs a 32 × 16 × 16 synthetic volume with random missing traces and a rectangular gap. It runs the Foundation and Student inference path and checks that observed amplitudes are preserved exactly and invalid traces are zeroed. The example uses randomly initialized weights. Its output is a functional check and carries no reconstruction accuracy claim.

## User guide

```bash
python -m aakd.cli predict --input observed_block.npz --weights trained_weights.pt --output reconstructed.npz --device cpu
```

| Input | Format |
|---|---|
| `observed_volume` | Float array of shape `[time, inline, crossline]`. Supply measured values on observed traces. |
| `observed_mask` | Binary array of shape `[inline, crossline]` with 1 for observed traces. |
| `valid_mask` | Binary array of shape `[inline, crossline]` with 1 for valid survey coverage. |
| `trained_weights.pt` | PyTorch tensor-only checkpoint with strict `Foundation` and `Student` state dictionaries. The dictionaries can also be inside a `model_states` or `states` key. |
| `--device` | `cpu` or a valid PyTorch CUDA device such as `cuda:0`. |

The output NPZ contains `reconstruction` of the same shape as the input volume. Loading uses `allow_pickle=False` for NPZ input and `weights_only=True` for the checkpoint. The runner ignores amplitudes on hidden and invalid traces, applies observed-amplitude P99 scaling, reconstructs the normalized volume using overlapping windows and restores observed values in physical units.

## Contents

| Path | Role |
|---|---|
| `aakd/foundation.py`, `aakd/generic.py`, `aakd/refiner.py` | Foundation, Generic, Local and Student model definitions |
| `aakd/training_random.py`, `aakd/training_contiguous.py`, `aakd/losses.py` | Stage objectives for random and contiguous trace loss |
| `aakd/inference.py`, `aakd/normalization.py` | Evaluation tiling, blending, P99 normalization and hard data consistency |
| `aakd/metrics.py` | Block metrics code used in Stratton evaluation |
| `baselines/` | Local reimplementations used for the 3-D CNN, MSJ-WaveNet and Fast SSL comparisons |
| `third_party/pocs_net/` | POCS-Net 3-D model source under its upstream license |
| `SOURCE_PROVENANCE.json`, `baselines/SOURCE_PROVENANCE.json` | Original source fingerprints and extracted symbols |

The [experiment guide](EXPERIMENTS.md) maps the code to the paper protocols and gives the requirements for reproducing published scores. The current repository includes the model, objectives, inference, baseline modules and a synthetic example. The survey-specific data split and mask manifests, trained weights, full experiment drivers and table-generation inputs are needed to reproduce the numerical tables.

## License

The local implementation is provided under the MIT license. POCS-Net in `third_party/pocs_net/` retains its separate upstream license. Upstream sources and paper citations are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
