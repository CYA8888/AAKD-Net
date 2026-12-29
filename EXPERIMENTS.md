# Experiment guide

## Random and contiguous trace loss

The main comparisons use F3, Kerry and Penobscot. The base training schedule also samples from Parihaka. In the paper, one Q is 67,904 sample presentations.

| Manuscript experiment | Code component | Protocol |
|---|---|---|
| Random loss at 50%, 75% and 95% | `aakd.training_random.forward_stage` | 24Q mixed-rate training from initialization. The four stages run in order, one Q per stage. |
| Contiguous gaps, group A | `aakd.training_contiguous.forward_stage_hole` | 24Q contiguous-only training from initialization. The supervised target is on hidden traces of training blocks. |
| Mixed training across gap types | Both stage objectives | Alternate random and contiguous tasks according to the manuscript schedule. |
| Contiguous gaps, group B | Contiguous stage objective | Continue for 8Q from the 16Q 50% random-loss endpoint used by this group. |
| Stratton transfer | Contiguous stage objective and `aakd.metrics` | Divide Stratton 20%/20%/60% for training, validation and testing. Fine-tune each model with supervised learning for 4Q from its 24Q contiguous-loss checkpoint and score the 20 fixed test blocks. |
| Stage ablation and deployment efficiency | `aakd.inference` | Use frozen checkpoints for reconstruction and use matched block masks for the base, fused-teacher and student configurations. Deployment timing includes normalization, tiling, forward inference, blending, inverse scaling and hard data consistency. |
| Fast SSL | `baselines.fast_ssl_model`, `baselines.fast_ssl_method`, `baselines.plateau` | Fit each random-loss case on its observed traces. Use observed-data masked MAE for stopping. |
| MSJ-WaveNet | `baselines.msj_wavenet` | Use the implementation identified by the source hash and the train-only calibration and 32-cube inference configuration reported in the paper. |
| 3-D CNN and POCS-Net | `baselines.chai_3d_cnn`, `third_party/pocs_net/models.py` | Supervised comparisons using each model's own training inputs and final checkpoints. |

The objective functions operate on explicit training tensors. For random loss, the stage function receives a two-channel amplitude-and-mask condition, target and the blind, retained and valid supports. For contiguous loss, the stage function additionally receives a runtime with the four models and the shared loss binding. Use masks broadcast along time in B × 1 × T × I × J layout. Keep the pretrained teacher parameters frozen on student steps.

## Reproduction inputs

Reproducing the paper scores requires the exact survey volume versions and amplitude processing, valid masks, train/validation/test bounds, held-out block identifiers, sampling order, evaluation masks, and checkpoint identifiers for each training schedule. For the tables, apply the paper's per-block metrics and survey-level aggregation. The synthetic example checks inference with explicit inputs and output. It does not replace these training and evaluation materials.
