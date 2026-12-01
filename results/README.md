# Evaluation exports

MASOR 2.2, experiment `masor22_full_case_s42`. Five outer test folds, grouped at the **case level (267 cases)**, with 356, 315, 342, 282 and 399 image records respectively (1,694 total). The OOF bootstrap export uses 5,000 replicates.

Files:
- `OOF_headline_results.json` — headline OOF metrics with 95% intervals (segmentation + image-level ordinal grading)
- `OOF_bootstrap_ci.csv` — OOF bootstrap means and confidence intervals
- `fold_comparison.csv` — per-fold test metrics and checkpoint hashes
- `master_manifest.csv` — data grouping and fold allocation. Image/mask paths are relative to a data root containing `EBHI-SEG/`. The SHA-256 `ed399191…` recorded in `fold_comparison.csv` and inside the checkpoints is of the original export, which differed only by the absolute Kaggle prefix `/kaggle/input/datasets/orvile/ebhi-seg-colorectal-cancer/` on those two columns. Per-file image/mask hashes are unchanged.
- `run_config.json` — full training configuration and library/hardware environment of the run
- `OOF_per_image.csv` — per-image OOF predictions (grade probabilities, per-class pixel TP/FP/FN, ordinal projection)
- `OOF_image_confusion.csv`, `OOF_image_per_class.csv` — image-level grade confusion and per-class sensitivity/specificity
- `fold_0_confusion_counts.csv` … `fold_4_confusion_counts.csv` — pixel-level test confusion per fold
- `fold_*_prototype_gaps.csv`, `prototype_gap_audit.csv` — learned prototype gaps per fold and vs initialisation
- `high_grade_error_summary.csv` — where high-grade pixels/images go (from `analysis/prototype_and_error_analysis.py`)
- `checkpoint_manifest.csv` / `checkpoint_manifest.json` — model metadata and provenance
- `fold_0_prototype_centers.csv` … `fold_4_prototype_centers.csv` — fold-specific prototype metadata

Interpretation: internal case-grouped OOF evaluation; not clinical external validation. For checkpoint provenance (the two SHA-256 families) see `../checkpoints/README.md`.
