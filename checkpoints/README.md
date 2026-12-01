# Checkpoints

Trained MASOR 2.2 weights are **not** stored in Git history. They are published as **GitHub Release** assets (`*.pt` is git-ignored). Weights larger than 100 MB cannot be pushed to the repository and belong in a Release.

## Available weights

Experiment `masor22_full_case_s42` (MASOR-2.2, ConvNeXt-Tiny, 224 px, five-fold **case-grouped** cross-validation, seed 42):

| Fold | File | best_epoch | bin_threshold | prior_lambda |
|--:|:--|--:|--:|--:|
| 0 | masor22_full_case_s42_fold_0_final.pt | 36 | 0.35 | 1.0 |
| 1 | masor22_full_case_s42_fold_1_final.pt | 62 | 0.40 | 2.0 |
| 2 | masor22_full_case_s42_fold_2_final.pt | 39 | 0.50 | 0.25 |
| 3 | masor22_full_case_s42_fold_3_final.pt | 35 | 0.50 | 2.0 |
| 4 | masor22_full_case_s42_fold_4_final.pt | 11 | 0.45 | 2.0 |

Per-fold SHA-256 hashes are in `../results/checkpoint_manifest.csv`.

## Provenance

Two SHA-256 families appear in the exports for a simple reason. `fold_comparison.csv` hashes the raw training checkpoints (`fold_{k}_best.pt`), while `checkpoint_manifest.csv` hashes the released `*_final.pt` files. Each `*_final.pt` re-saves the same `model` state_dict with calibration and run metadata, and stores the raw file's hash as `original_checkpoint_sha256`. For all five folds that stored hash equals the `checkpoint_sha256` in `fold_comparison.csv`.

The saved fold-4 CPU revalidation (`../results/revalidation_fold_4.json`) reports 399 held-out images, all 399 image-grade predictions identical, and a maximum class-probability difference of 6.92 × 10⁻⁷. Binary and macro foreground Dice differ by approximately 0.004. The local documentation attributes this to reference-mask re-encoding; the JSON records identical pixel confusion counts for 2/399 images. The original prediction masks and revalidation masks are not supplied, so exact pixel-level prediction equivalence and the causal explanation cannot be verified from these exports alone. Folds 0–3 have the embedded original hash chain but have not been re-run.

The embedded original hashes were independently checked by statically inspecting the final checkpoints' serialized metadata, without executing the pickle or importing PyTorch. See `../results/clinical_analysis/checkpoint_hash_audit.csv`. Raw training checkpoint tensors were not available for comparison.

To re-check another fold:

```bash
python ../evaluate_fold.py --fold 0 --weights masor22_full_case_s42_fold_0_final.pt --data-root /path/containing/EBHI-SEG
```
