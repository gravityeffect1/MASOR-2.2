# Model Card — MASOR 2.2

## Model overview

MASOR (Multi-task, ordinal-aware segmentation of colorectal histopathology) is an annotation-aware deep learning framework for foreground localisation, semantic tissue mapping and ordinal histological grading of colorectal H&E images.

**Developers:** Sara-Mihaela Șova and Leonard Savu.

**Research institution:** Laboratory of Ultrastructural Pathology, Victor Babeș National Institute of Pathology, Bucharest, Romania.

**Research supervisor:** Dr. Emanuel Tudor Fertig.

## Model specifications

| Property | Specification |
|---|---|
| Backbone | ConvNeXt-Tiny |
| Decoder | Feature Pyramid Network |
| Parameters | 28.6 million |
| Input resolution | 224 × 224 pixels |
| Morphological representation | 64-dimensional |
| Framework | PyTorch |
| Training seed | 42 |
| Evaluation | Five-fold case-grouped cross-validation |

## Intended use

Research into computational histopathology, morphological representation learning, ordinal-aware segmentation and retrospective evaluation of colorectal neoplasia recognition.

The model is not intended for autonomous clinical diagnosis, treatment decisions or replacement of histopathological examination by qualified professionals.

## Training and evaluation data

The model was evaluated on a four-category subset of the public EBHI-Seg dataset, comprising 1,694 images from 267 inferred case groups.

| Histological category | Images |
|---|---:|
| Normal glands | 76 |
| Low-grade intraepithelial neoplasia | 637 |
| High-grade intraepithelial neoplasia | 186 |
| Adenocarcinoma | 795 |

Background constitutes an additional pixel-level segmentation category.

## Performance

### Semantic segmentation

| Category | Dice | 95% case-bootstrap CI |
|---|---:|---|
| Normal glands | 0.784 | 0.666–0.888 |
| Low-grade | 0.902 | 0.877–0.923 |
| High-grade | 0.591 | 0.505–0.658 |
| Adenocarcinoma | 0.869 | 0.846–0.888 |

Binary foreground localisation Dice: 0.940.

Macro foreground semantic Dice: 0.786.

### Image-level grading

- Accuracy: 0.902
- Balanced accuracy: 0.833
- Macro F1: 0.834
- Quadratic weighted kappa: 0.949
- Ordinal mean absolute error: 0.100

### Clinically motivated research endpoints

| Endpoint | AUROC | Sensitivity | Specificity |
|---|---:|---:|---:|
| Neoplasia vs normal | 0.983 | 99.20% | 85.53% |
| Advanced neoplasia vs normal/low-grade | 0.991 | 96.74% | 96.35% |
| Adenocarcinoma vs other grades | 0.981 | 94.97% | 94.66% |

These endpoints represent retrospective image-level evaluation, not validated patient-level diagnostic performance.

## Known limitations

- High-grade intraepithelial neoplasia is the principal observed classification and segmentation bottleneck.
- The evaluation dataset exhibits substantial class imbalance.
- Semantic reference masks include derived weak labels rather than independently annotated microscopic grade boundaries.
- Case identifiers are inferred from dataset metadata.
- External hospital validation has not been established.
- Synthetic stain robustness does not establish generalisation across clinical laboratories.
- Exact pixel-level reproducibility of the packaged checkpoints has not been independently demonstrated.

## Reproducibility

Training configuration, checkpoint provenance, out-of-fold predictions, statistical exports and figure-generation scripts are documented in the repository.

A saved CPU revalidation of fold 4 reports identical image-grade predictions for all 399 evaluated images.

## Ethical considerations

MASOR is experimental research software. Clinical application would require independent validation, appropriate regulatory review and assessment of performance across representative patient populations.

## Citation and licensing

See CITATION.cff for software citation metadata and LICENSE for software licensing terms. External datasets remain subject to their respective conditions of use and redistribution.

## References

Shi et al. EBHI-Seg: A novel enteroscope biopsy histopathological hematoxylin and eosin image dataset for image segmentation tasks. Frontiers in Medicine, 2023.

https://doi.org/10.3389/fmed.2023.1114673