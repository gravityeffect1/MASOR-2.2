# MASOR 2.2
### Multi-task, ordinal-aware segmentation of colorectal histopathology

**Sara-Mihaela Șova · Leonard Savu** — Computational pathology research, “Victor Babeș” National Institute of Pathology, Bucharest, Romania.

MASOR is an annotation-aware deep learning framework for **foreground localisation, ordinal-aware semantic tissue mapping and image-level histological grading** in H&E colorectal biopsy images. A ConvNeXt-Tiny/FPN encoder-decoder combines independent foreground supervision with ordered morphology prototypes, contrastive H&E perturbation learning and EMA-based weak-label refinement.

## Methodological framework

![MASOR 2.2 architecture](figures/MASOR_2.2_Figure1.png)

### Figure 1. Annotation-aware ordinal morphology learning in MASOR 2.2

**(a) Architecture and inference pathway.** H&E-stained colorectal histopathology images are processed through an ImageNet-pretrained ConvNeXt-Tiny encoder and a multi-scale feature pyramid decoder. Independent foreground localisation and dense 64-dimensional morphology projection decouple tissue detection from histological grade assignment. Spatial prototype-distance logits are aggregated through foreground-masked log-sum-exp pooling to obtain image-level grade probabilities. These probabilities are subsequently incorporated as a semantic prior, refining the final pixel-level predictions.

**(b) Ordered morphology prototype geometry.** Histological categories are represented through trainable prototypes positioned along a learned ordinal axis, with strictly positive inter-centre distances and regularised residual vectors. Spatial grade logits are derived from temperature-scaled squared Euclidean distances between morphology embeddings and class prototypes.

**(c) Multi-objective training framework.** Annotation-aware binary and weak semantic supervision are integrated with feature-level H&E stain contrastive learning, exponential-moving-average SoftGrade refinement and high-grade neighbour-margin regularisation. Training-specific operations are distinguished from the inference pathway.

Histological examples and prediction overlays originate from saved MASOR 2.2 out-of-fold evaluation outputs. Feature representations and prototype-space projections are schematic illustrations of the implemented mathematical formulation.

## Dataset and experimental design

![MASOR 2.2 validation framework](figures/MASOR_2.2_Figure2.png)

### Figure 2. Dataset characterisation, annotation provenance and case-grouped validation

**(a) Dataset selection and cohort construction.** MASOR 2.2 was evaluated on a four-category subset of the EBHI-Seg colorectal histopathology dataset, comprising 1,694 H&E image–mask pairs distributed across 267 inferred case groups.

**(b) Histological composition.** The evaluation dataset includes 76 normal, 637 low-grade intraepithelial neoplasia, 186 high-grade intraepithelial neoplasia and 795 adenocarcinoma images. Representative histological examples illustrate the four categories and their associated class imbalance.

**(c) Annotation hierarchy and weak semantic supervision.** Independently supplied foreground annotations and image-level histological diagnoses are combined to construct derived semantic reference masks. Histological grade labels are assigned to annotated foreground pixels, while background pixels retain a separate class index.

**(d) Case-grouped partitioning and leakage prevention.** Related images are assigned to common inferred case groups before outer-fold partitioning. Manifest-based integrity checks identified no recorded case groups or identical source-image SHA-256 hashes shared across outer test folds.

**(e) Cross-validation protocol.** Five case-grouped outer folds provide held-out evaluation partitions. Group-aware development splits are used for model optimisation, checkpoint selection and calibration, independently of the corresponding outer test set.

**(f) Out-of-fold aggregation and statistical evaluation.** Held-out predictions are pooled across all five folds to evaluate tissue segmentation, ordinal grading and clinically motivated discrimination endpoints. Case-cluster bootstrap resampling provides uncertainty estimates while preserving within-group dependence.

The experimental design supports retrospective image-level evaluation. Inferred case identifiers do not constitute independently verified patient identities, and derived semantic references should not be interpreted as independently delineated microscopic grade boundaries.


**1,694 images · 267 inferred case groups · five case-grouped outer folds · 28.6M parameters**

## Clinical findings at a glance

| Endpoint | Pooled out-of-fold estimate | 95% case-bootstrap interval |
|:--|--:|:--|
| Binary foreground Dice | **0.940** | 0.935–0.945 |
| Macro foreground semantic Dice | **0.786** | 0.745–0.822 |
| Quadratic weighted kappa (image grade) | **0.949** | 0.936–0.961 |
| Normal vs neoplasia AUROC | **0.983** | 0.965–0.998 |
| Advanced neoplasia AUROC (HG/ADK vs normal/LG) | **0.991** | 0.984–0.996 |
| ADK vs other grades AUROC | **0.981** | 0.971–0.990 |

The model localises annotated foreground consistently, recognises advanced neoplasia well in this retrospective image benchmark, and has difficulty with the exact high-grade category. The clinical endpoints are **image-level research proxies**, not independently validated patient-level diagnostic tests. No model was retrained or re-run for this results re-analysis.

## 1. Histological class-specific segmentation

| Reference class | Images | Semantic Dice (95% CI) | IoU | Pixel precision | Pixel recall | Binary localisation Dice within class |
|:--|--:|:--|--:|--:|--:|--:|
| Normal gland | 76 | 0.784 (0.666–0.888) | 0.644 | 0.823 | 0.748 | 0.957 |
| Low-grade intraepithelial neoplasia | 637 | **0.902** (0.877–0.923) | 0.821 | 0.881 | 0.924 | 0.961 |
| High-grade intraepithelial neoplasia | 186 | 0.591 (0.505–0.658) | 0.419 | 0.574 | 0.608 | 0.938 |
| Adenocarcinoma (dataset label `adk_invasion`) | 795 | **0.869** (0.846–0.888) | 0.768 | 0.854 | 0.884 | 0.923 |

![Localisation versus semantic Dice](figures/clinical_analysis/01_class_segmentation.png)

**Localisation is not grade recognition.** The binary foreground score within high-grade images is 0.938, whereas the high-grade semantic Dice is 0.591. The gap indicates that finding annotated foreground and assigning the correct morphology are distinct tasks. Semantic Dice is pooled one-vs-rest pixel overlap across the evaluation images; binary Dice within a grade is foreground/background overlap restricted to images of that reference grade. The difference is descriptive, not a paired causal decomposition.

Background Dice is 0.875 (0.863–0.885), pooled binary Dice is 0.940, and mean per-image binary Dice is 0.936 (0.930–0.942). The grade-specific semantic masks are weak/derived references, not independently delineated microscopic grade boundaries. The ADK label should not be interpreted as separately verified invasive-front segmentation.

[Full pixel-level metrics, counts and intervals](results/clinical_analysis/pixel_per_class.csv) · [Pooled pixel confusion counts](results/clinical_analysis/pixel_confusion_counts.csv)

## 2. Clinically motivated image-level discrimination

For each binary endpoint, ROC analysis uses the sum of the saved class probabilities belonging to the positive class. The observed operating point collapses the **existing four-class argmax predictions** into positive and negative categories. No new threshold was selected on OOF data.

| Endpoint | AUROC (95% CI) | Sensitivity | Specificity | TP / FN | TN / FP |
|:--|:--|--:|--:|:--|:--|
| Neoplasia vs normal | 0.983 (0.965–0.998) | **99.20%** | 85.53% | 1605 / 13 | 65 / 11 |
| Advanced neoplasia (HG + ADK) vs normal + LG | **0.991 (0.984–0.996)** | **96.74%** | **96.35%** | 949 / 32 | 687 / 26 |
| Adenocarcinoma vs all other grades | 0.981 (0.971–0.990) | 94.97% | 94.66% | 755 / 40 | 851 / 48 |

![Clinical ROC curves](figures/clinical_analysis/03_clinical_roc.png)

The advanced-neoplasia endpoint is especially relevant to grade-sensitive triage research: 949 of 981 HG/ADK images were recognised as advanced at the existing operating point. Sensitivity was 96.74% (95% case-bootstrap CI 94.7–98.4%) and specificity 96.35% (94.8–97.7%). The original export separately reports sensitivity of 0.981 (0.961–0.993) at 90% specificity for advanced neoplasia, a retrospective ROC-derived estimate rather than a prospectively fixed threshold.

The normal-vs-neoplasia specificity estimate is based on only 76 normal images (95% case-bootstrap CI approximately 75.0–97.4%). Predictive values in the export reflect the study's selected class distribution and should not be extrapolated to screening populations.

[Clinical endpoints: confusion counts, sensitivity, specificity, PPV, NPV and CIs](results/clinical_analysis/clinical_endpoints.csv) · [ROC coordinates](results/clinical_analysis/roc_curves.csv)

## 3. Exact image-level grade and failure analysis

| Grade | Correct / total | Sensitivity (95% CI) | Precision | Specificity | F1 |
|:--|:--|:--|--:|--:|--:|
| Normal | 65 / 76 | 0.855 (0.750–0.974) | 0.833 | 0.992 | 0.844 |
| Low-grade | 599 / 637 | 0.940 (0.917–0.960) | 0.934 | 0.960 | 0.937 |
| High-grade | 109 / 186 | 0.586 (0.487–0.683) | 0.634 | 0.958 | 0.609 |
| Adenocarcinoma | 755 / 795 | 0.950 (0.924–0.971) | 0.940 | 0.947 | 0.945 |

![Image-level classification by class](figures/clinical_analysis/04_image_per_class.png)

![Ordinal confusion matrix](figures/clinical_analysis/02_ordinal_confusion.png)

- 1,528/1,694 images (90.20%) received the exact reference grade; 83 were undergraded and 83 overgraded.
- 162/166 misclassified images (97.59%) differed by one ordinal step. Four differed by two or more steps; two of these were undergradings (ADK → LG). No ADK image was predicted normal.
- Among 186 high-grade images, 30 (16.13%) were classified low-grade and 47 (25.27%) adenocarcinoma. The latter is a grade error even though it remains positive for the advanced-neoplasia endpoint.
- Among 795 ADK images, 38 were classified high-grade and two low-grade.

| Overall image-level metric | Pooled OOF estimate | 95% case-bootstrap CI |
|:--|--:|:--|
| Accuracy | 0.902 | 0.879–0.923 |
| Balanced accuracy | 0.833 | 0.796–0.871 |
| Macro F1 | 0.834 | 0.800–0.864 |
| Quadratic weighted kappa | 0.949 | 0.936–0.961 |
| Ordinal mean absolute error | 0.100 | 0.079–0.124 |
| Macro one-vs-rest AUROC | 0.956 | 0.942–0.969 |
| Expected calibration error (15 bins) | 0.025 | 0.016–0.047 |
| Multiclass Brier score (exported definition) | 0.159 | 0.127–0.195 |

High overall ordinal agreement does not imply reliable recognition of every grade: high-grade is the clear error bottleneck. More detailed pathology annotation and independent evaluation would be needed to determine whether errors arise from biological overlap, label ambiguity, training imbalance or other causes.

[Per-class image metrics](results/clinical_analysis/image_per_class.csv) · [Confusion matrix counts](results/clinical_analysis/image_confusion_counts.csv) · [Ordinal errors](results/clinical_analysis/ordinal_errors.csv)

## 4. Fold stability and image-prior comparison

![Fold-level class stability](figures/clinical_analysis/05_fold_stability.png)

| Outer fold | Images | Case groups | Localisation Dice | Macro foreground Dice | HG Dice | ADK Dice |
|--:|--:|--:|--:|--:|--:|--:|
| 0 | 356 | 55 | 0.944 | 0.761 | 0.499 | 0.871 |
| 1 | 315 | 51 | 0.934 | 0.809 | 0.572 | 0.890 |
| 2 | 342 | 53 | 0.940 | 0.754 | 0.698 | 0.884 |
| 3 | 282 | 53 | 0.952 | 0.835 | 0.639 | 0.877 |
| 4 | 399 | 55 | 0.932 | 0.767 | 0.494 | 0.823 |

Binary localisation remains strong across all folds (0.932–0.952); high-grade semantic Dice spans approximately 0.494–0.698. Normal-gland Dice also varies substantially (0.568–0.894), consistent with limited normal-class support.

![Paired comparison of image prior](figures/clinical_analysis/06_prior_comparison.png)

The supplied paired comparison of `full` and `full+no_prior` (seed 42) reports:

| Endpoint | No prior | Full | Paired improvement (95% CI) |
|:--|--:|--:|:--|
| Macro foreground Dice | 0.662 | 0.786 | +0.124 (0.090–0.156) |
| High-grade Dice | 0.421 | 0.591 | +0.170 (0.101–0.241) |
| Binary localisation Dice | 0.939 | 0.940 | +0.001 (0.00033–0.00089) |

Image-level balanced accuracy, macro F1 and QWK are unchanged in the comparison. The pattern supports the role of the image-grade prior in semantic assignment rather than foreground detection. The no-prior per-image predictions are not included in this archive; paired estimates and intervals are reported from the supplied aggregate export, not independently recomputed. This is not a full component-training ablation.

[Fold metrics](results/clinical_analysis/fold_metrics.csv) · [Exported paired comparison](results/clinical_analysis/prior_comparison.csv)

## 5. Synthetic stain robustness

![Stain perturbation results](figures/clinical_analysis/07_stain_robustness.png)

Under the strongest synthetic H&E perturbation (strength 3, three repeats configured), exported foreground/background agreement with clean predictions is 0.950; foreground grade stability is 0.886 and image-grade flips occur in 7.67% of perturbation evaluations. Foreground Dice in this audit falls from 0.928 to 0.906, a 0.022 absolute drop. The stain audit uses its own aggregation and is not the pooled semantic Dice in section 1. Synthetic perturbations are not evidence of cross-hospital, scanner or stain-protocol generalisation.

[Stain audit summary](results/clinical_analysis/stain_robustness.csv)

## 6. Prototype geometry and high-grade failure examples

The existing Mac repository also contains qualitative examples and prototype analyses, retained here separately from the aggregate clinical plots. These are illustrative saved examples, not a random sample or an estimate of performance.

![Saved prediction examples](figures/prediction_examples_01.png)

![Saved prediction examples, second panel](figures/prediction_examples_02.png)

Generated from the saved exports by `python analysis/prototype_and_error_analysis.py` (add `--data-root` for example tiles).

**Prototype spacing stays almost uniform.** The three gaps between ordinal prototypes start at 0.793 (softplus(0) + 0.1) and end, as mean ± SD across folds, at **0.760 ± 0.017** (normal → low-grade), **0.729 ± 0.007** (low-grade → high-grade) and **0.733 ± 0.015** (high-grade → adenocarcinoma). All three shrink by only 4–8% and remain close to equal. The learned spacing stays close to uniform on this axis; this does not establish that the full feature space encodes equal biological distances. Non-uniform spacing remains a possible future experiment.

![Prototype spacing](figures/prototype_spacing.png)

**High-grade errors go both ways, slightly more towards adenocarcinoma.** Of reference high-grade pixels in pooled OOF predictions, 61% are labelled high-grade, 16% low-grade, 20% adenocarcinoma and 4% background. Among high-grade pixels graded as a different foreground class, 44% go to low-grade and **56% to adenocarcinoma**. At image level, 109/186 high-grade images are correct, 30 are called low-grade and **47 adenocarcinoma**. False high-grade calls also come mostly from adenocarcinoma: 1.58 M adenocarcinoma pixels vs 0.73 M low-grade pixels are predicted as high-grade. The high-grade/adenocarcinoma border is the larger problem, though the low-grade side is not negligible. Counts are in `results/high_grade_error_summary.csv`.

![High-grade error structure](figures/high_grade_errors.png)

![Misgraded high-grade examples](figures/high_grade_error_tiles.png)

## Dataset and validation

[EBHI-Seg](https://figshare.com/articles/dataset/EBHI-SEG/21540159) is a public H&E colorectal biopsy histopathology dataset described by Shi et al. (2023), with 2,228 image–mask pairs and six original diagnostic categories. MASOR uses a four-category subset of 1,694 images at 224 × 224 pixels (76 normal, 637 low-grade, 186 high-grade, 795 adenocarcinoma); background is an additional pixel label, not an image diagnosis.

The saved `master_manifest.csv` and OOF records match by sample ID, reference grade, case group and outer fold. There are 267 distinct case groups and no case group or exact source-image SHA-256 shared across outer test folds. This checks recorded case grouping and exact duplicates, not unrecorded relatedness, near-duplicate leakage or verified patient identities.

Five case-grouped outer folds were evaluated; fold-specific localisation thresholds and image-prior strengths were selected using the validation partition. The configuration records seed 42, ConvNeXt-Tiny pretrained backbone, 128-dimensional FPN, 64-dimensional morphology projection, and four-way test-time augmentation.

## Methodological contributions

1. **Decoupled localisation and grading:** an independently supervised binary foreground head learns localisation; a weakly supervised grade head assigns morphology within foreground.
2. **Ordered trainable morphology prototypes:** ConvNeXt-Tiny/FPN features are mapped to a dense 64-D representation. Positive softplus-parameterised gaps define ordered prototype positions along a common axis (normal → LG → HG → ADK), with learned biases and small residuals.
3. **Feature-level stain invariance:** spatially matched clean/H&E-perturbed views provide InfoNCE-style contrastive supervision on morphology features.
4. **EMA weak-label refinement:** a teacher supplies confidence-weighted, ordinal-adjacent soft targets after warm-up.
5. **Grade-sensitive supervision:** masked log-sum-exp pooling, group-aware sampling, fold-specific class weighting and a high-grade neighbour-margin objective address the imbalanced morphology categories.
6. **Validation-selected post-processing:** foreground thresholds (0.35, 0.40, 0.50, 0.50, 0.45) and prior strengths (1.0, 2.0, 0.25, 2.0, 2.0) vary by fold.

The proposal is the integration of annotation-aware localisation/grade decomposition and explicitly ordered prototype geometry with stain contrastive learning and weak-label refinement. Individual ingredients have precedents; comparative superiority and individual component effects require further controlled experiments.

Related work:
- Shi L. et al. *EBHI-Seg: A novel enteroscope biopsy histopathological hematoxylin and eosin image dataset for image segmentation tasks.* Frontiers in Medicine (2023). [DOI](https://doi.org/10.3389/fmed.2023.1114673).
- Safdari R. et al. *Weakly-supervised semantic segmentation in histology images using contrastive learning and self-training* (2025). [DOI](https://doi.org/10.1016/j.compbiomed.2025.110321).
- Tang Q. et al. *Prototype-Based Image Prompting for Weakly Supervised Histopathological Image Segmentation* (CVPR 2025). [Paper](https://openaccess.thecvf.com/content/CVPR2025/html/Tang_Prototype-Based_Image_Prompting_for_Weakly_Supervised_Histopathological_Image_Segmentation_CVPR_2025_paper.html).

## Reproduce the results analysis — no training or inference

The published clinical analysis was derived from the saved `masor22_full_case_s42_EXPORT.zip`. It reads `OOF_per_image.csv`, `master_manifest.csv`, original bootstrap distributions, fold confusion counts, aggregate comparison tables and checkpoint bytes (for hashing only).

```bash
python -m pip install numpy pandas matplotlib scikit-learn
python scripts/analyse_saved_oof.py path/to/masor22_full_case_s42_EXPORT.zip --out .
```

All new aggregate CSVs and figures (PNG, SVG and PDF) are generated by this script. It does not import PyTorch, load weights or run inference. Original point estimates are **observed pooled OOF statistics**, not means of the bootstrap replicates. The original 95% intervals are retained for exported metrics, and the original 5,000-draw distribution quantiles are verified. New per-class and operating-point intervals use 5,000 case-cluster resamples with seed 20261201; the new ADK AUROC interval uses 2,000 draws. Intervals reflect fixed OOF predictions and observed case composition; they do not capture retraining or external-site uncertainty.

The full export ZIP is not redistributed here. It contains checkpoint binaries and case-level identifiers; use the authorised local export to regenerate the analysis. It contains no raw images or predicted masks. The qualitative panels in section 6 are retained from the existing Mac repository, not generated from this archive.

## Checkpoints and training reproducibility

Training notebook and pinned experiment settings remain in the repository. The saved run used timm 1.0.19, scikit-learn 1.5.2, scikit-image 0.24.0, PyTorch 2.10.0+cu128, and a Tesla T4; reported TTA latency was approximately 27.1 ms/image on that run.

Weights are distributed separately via GitHub Releases (existing fold-4 release `weights-v2.2-fold4`), rather than committed to Git. All five exported checkpoint file SHA-256 values match `checkpoint_manifest.csv`. The raw training checkpoint hashes recorded in the fold results differ from the final packaged files, but all five final files embed an `original_checkpoint_sha256` value equal to the respective original fold hash. This metadata chain explains the two hash families; it does not independently prove equality of the original and packaged tensors (the raw training checkpoint binaries are not in the supplied export).

**Saved fold-4 CPU revalidation.** `results/revalidation_fold_4.json` documents 399 held-out images, 399 identical grade predictions and a maximum absolute class-probability difference of 6.92 × 10⁻⁷. Binary Dice was 0.9361 versus 0.9321 in the original fold, and macro foreground Dice 0.7709 versus 0.7668. The local documentation attributes the difference to a different EBHI-Seg reference-mask encoding; the JSON records identical pixel confusion counts for only 2 of 399 images. The underlying image pairs, masks and pixel predictions are not included here, so pixelwise equivalence and the proposed explanation cannot be independently established from these files alone. Folds 0–3 have not been independently re-run.

[Checkpoint hash audit](results/clinical_analysis/checkpoint_hash_audit.csv) · [OOF integrity checks](results/clinical_analysis/audit.json) · [Saved CPU revalidation](results/revalidation_fold_4.json) · [Checkpoint notes](checkpoints/README.md)

```bash
python infer.py path/to/image.png --weights masor22_full_case_s42_fold_4_final.pt --out overlay.png
```

The repository also includes `evaluate_fold.py` for held-out re-scoring, `requirements.txt` for the training environment, and `CITATION.cff`. No inference or retraining is required for the clinical analysis above.

## Repository organisation

```text
notebooks/MASOR_2_2.ipynb     Training/evaluation notebook
notebooks/archive/            Superseded 2.1 notebook
infer.py                      Single-image inference
evaluate_fold.py              Held-out checkpoint re-scoring
analysis/                     Prototype geometry and error analysis
scripts/analyse_saved_oof.py   Aggregate clinical analysis (no inference)
results/                      Original OOF results and revalidation
results/clinical_analysis/    New aggregate tables and audit
figures/                      Existing qualitative examples and architecture
figures/clinical_analysis/    New PNG, SVG and PDF figures
docs/                         Internal annotation protocol
baselines/                    Separate YOLO26 experiment
preprocessing/                Slide/tissue extraction utilities
checkpoints/                  Checkpoint provenance
requirements.txt              Training dependencies
CITATION.cff                  Citation metadata
```

The earlier YOLO26m experiment uses 407 paired tiles from 62 source slides, six pixel labels and a separate slide-level split. Its held-out mIoU of 0.402 and pixel accuracy of 0.644 are not directly comparable with MASOR 2.2.

## Scope and limitations

This is a retrospective case-grouped image-level benchmark on a defined dataset subset, not a clinical trial, patient-level diagnostic validation, or independent external-hospital evaluation. Weak/derived semantic masks do not establish independently annotated grade boundaries. Class imbalance, small normal/high-grade subsets and uncertainty in dataset case identifiers limit interpretation. High-grade recognition is the main observed weakness; the ordinal assumption does not establish a biological progression model or prove that errors follow a true temporal trajectory. No claims of clinical deployment readiness are made.

## Acknowledgements

**Sara-Mihaela Șova and Leonard Savu** — joint research and development, including model development, experimental implementation, evaluation and interpretation; medical students at Carol Davila University of Medicine and Pharmacy (UMFCD), Bucharest.

**Research institution:** “Victor Babeș” National Institute of Pathology, Laboratory of Ultrastructural Pathology (*Laboratorul de Patologie Ultrastructurală*), Bucharest.

**Research supervisor:** Dr. Emanuel Tudor Fertig, Head of the Laboratory of Ultrastructural Pathology. We acknowledge the laboratory team, including doctors, medical residents and bioinformaticians, for their guidance and support.

*Research software — not for clinical diagnosis.*
