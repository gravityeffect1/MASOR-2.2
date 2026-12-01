# MASOR 2.2
### Multi-task, ordinal-aware segmentation of colorectal histopathology

**Sara-Mihaela Șova · Leonard Savu**  
Laboratory of Ultrastructural Pathology, “Victor Babeș” National Institute of Pathology, Bucharest, Romania.

MASOR is an annotation-aware deep learning framework for foreground localisation, semantic tissue mapping and ordinal histological grading in H&E colorectal histopathology. The framework separates foreground localisation from morphology assignment, combining a ConvNeXt-Tiny/FPN encoder-decoder with trainable ordered morphology prototypes and weakly supervised learning.

## Architecture

![MASOR 2.2 architecture](figures/MASOR_2.2_Figure1.png)

**Figure 1. Annotation-aware ordinal morphology learning.** (a) Independent foreground localisation and dense 64-dimensional morphology projection, followed by prototype-distance scoring, foreground-masked log-sum-exp pooling and image-grade prior fusion. (b) Ordered trainable prototypes with positive inter-centre gaps and regularised residual vectors. (c) Multi-objective supervision integrating binary and weak semantic targets, H&E stain contrastive learning, EMA-based refinement and high-grade neighbour-margin regularisation. Architecture and feature-space representations are schematic; histology and prediction examples are drawn from saved evaluation outputs.

## Dataset and experimental design

The evaluation uses a four-category subset of [EBHI-Seg](https://figshare.com/articles/dataset/EBHI-SEG/21540159), a public colorectal histopathology dataset (Shi et al., 2023).

**1,694 H&E images · 267 inferred case groups · 5 case-grouped outer folds · 28.6M parameters**

| Histological category | Images |
|:--|--:|
| Normal glands | 76 |
| Low-grade intraepithelial neoplasia (LG) | 637 |
| High-grade intraepithelial neoplasia (HG) | 186 |
| Adenocarcinoma (ADK) | 795 |

Binary reference annotations and image-level grades define the derived semantic targets. The training and validation partitions are group-aware; localisation thresholds and image-prior strengths are selected on validation data. No recorded case group or identical source-image SHA-256 hash is shared across outer test folds.

## Segmentation and ordinal grading

All results below are pooled out-of-fold estimates. Confidence intervals are obtained by case-cluster bootstrap.

| Endpoint | Estimate | 95% CI |
|:--|--:|:--|
| Binary foreground Dice | **0.940** | 0.935–0.945 |
| Macro foreground semantic Dice | **0.786** | 0.745–0.822 |
| Image-level accuracy | 0.902 | 0.879–0.923 |
| Balanced accuracy | 0.833 | 0.796–0.871 |
| Macro F1 | 0.834 | 0.800–0.864 |
| Quadratic weighted kappa | **0.949** | 0.936–0.961 |
| Ordinal mean absolute error | 0.100 | 0.079–0.124 |
| Expected calibration error (15 bins) | 0.025 | 0.016–0.047 |

### Class-specific segmentation

| Reference class | Semantic Dice (95% CI) | IoU | Pixel precision | Pixel recall | Foreground Dice within class |
|:--|:--|--:|--:|--:|--:|
| Normal | 0.784 (0.666–0.888) | 0.644 | 0.823 | 0.748 | 0.957 |
| LG | 0.902 (0.877–0.923) | 0.821 | 0.881 | 0.924 | 0.961 |
| HG | 0.591 (0.505–0.658) | 0.419 | 0.574 | 0.608 | 0.938 |
| ADK | 0.869 (0.846–0.888) | 0.768 | 0.854 | 0.884 | 0.923 |

![Foreground localisation and semantic segmentation](figures/clinical_analysis/01_class_segmentation.png)

**Figure 2. Class-specific segmentation performance.** High-grade images retain high foreground localisation accuracy (Dice 0.938), whereas high-grade semantic Dice is 0.591. The metrics use different aggregation definitions: pooled one-vs-rest semantic overlap and foreground/background overlap restricted to images of the corresponding reference grade.

### Representative histopathological predictions

![Saved histopathological predictions](figures/prediction_examples_01.png)

![Additional histopathological predictions](figures/prediction_examples_02.png)

Selected out-of-fold H&E images, derived reference masks and model predictions.

## Image-level discrimination

Binary endpoints are constructed from the saved four-class probabilities. Sensitivity and specificity are evaluated by collapsing existing four-class argmax predictions; no threshold is optimised on the pooled test predictions.

| Endpoint | AUROC (95% CI) | Sensitivity | Specificity |
|:--|:--|--:|--:|
| Neoplasia vs normal | 0.983 (0.965–0.998) | 99.20% | 85.53% |
| Advanced neoplasia (HG + ADK) vs normal + LG | **0.991 (0.984–0.996)** | **96.74%** | **96.35%** |
| Adenocarcinoma vs other grades | 0.981 (0.971–0.990) | 94.97% | 94.66% |

![Image-level ROC curves](figures/clinical_analysis/03_clinical_roc.png)

### Ordinal error analysis

| Reference grade | Correct / total | Recall | Precision | F1 |
|:--|--:|--:|--:|--:|
| Normal | 65 / 76 | 0.855 | 0.833 | 0.844 |
| LG | 599 / 637 | 0.940 | 0.934 | 0.937 |
| HG | 109 / 186 | 0.586 | 0.634 | 0.609 |
| ADK | 755 / 795 | 0.950 | 0.940 | 0.945 |

![Ordinal confusion matrix](figures/clinical_analysis/02_ordinal_confusion.png)

Of 166 image-level errors, 162 (97.59%) differ from the reference by one ordinal step. Among 186 high-grade images, 30 are classified as low-grade and 47 as adenocarcinoma. No high-grade image is classified as normal.

![High-grade error structure](figures/high_grade_errors.png)

## Scope of evaluation

This is a retrospective, internally case-grouped image-level benchmark. Case identifiers are inferred from the dataset; the semantic reference masks are derived from foreground annotations and image-level diagnoses rather than independently delineated microscopic grade boundaries. The results do not establish patient-level diagnostic accuracy or external-site generalisation. High-grade discrimination remains the principal observed performance limitation.

## Research resources

- [Training and evaluation notebook](notebooks/MASOR_2_2.ipynb) · [Inference](infer.py) · [Fold evaluation](evaluate_fold.py)
- [Experiment configuration](results/run_config.json) · [Data manifest](results/master_manifest.csv) · [Fold results](results/fold_comparison.csv)
- [Class-specific pixel metrics](results/clinical_analysis/pixel_per_class.csv) · [Image-level metrics](results/clinical_analysis/image_per_class.csv) · [Discrimination endpoints](results/clinical_analysis/clinical_endpoints.csv) · [ROC coordinates](results/clinical_analysis/roc_curves.csv)
- [Analysis script](scripts/analyse_saved_oof.py) · [Dependencies](requirements.txt) · [Checkpoint information](checkpoints/README.md) · [Citation metadata](CITATION.cff)

The aggregate evaluation is derived from saved out-of-fold predictions. The analysis script requires the corresponding authorised experiment export; the full export is not redistributed in this repository.

## Reference

Shi L. et al. *EBHI-Seg: A novel enteroscope biopsy histopathological hematoxylin and eosin image dataset for image segmentation tasks.* Frontiers in Medicine (2023). [doi:10.3389/fmed.2023.1114673](https://doi.org/10.3389/fmed.2023.1114673).

## Acknowledgements

Joint research and development by Sara-Mihaela Șova and Leonard Savu, under the supervision of Dr. Emanuel Tudor Fertig, Head of the Laboratory of Ultrastructural Pathology, “Victor Babeș” National Institute of Pathology, Bucharest.

*Research software — not for clinical diagnosis.*
