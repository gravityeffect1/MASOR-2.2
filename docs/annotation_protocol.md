# Annotation protocol — internal colorectal WSI cohort (DRAFT v0.1)

**Status:** draft for discussion with the Laboratory of Ultrastructural Pathology. Items marked **[DECIDE]** need a lab decision before annotation starts.
**Purpose:** build a pixel-level, multi-grade reference for (a) external validation of MASOR on an independent cohort and (b) measuring how much expert pathologists disagree, so model error can be read against human variability.

---

## 1. Why two independent annotators

EBHI-Seg gives one label per image, so every grade map inherits the image-level label. On whole slides, adenoma, high-grade dysplasia and invasive carcinoma often coexist in the same field. To evaluate *within-image* grade segmentation we need region-level labels, and to judge whether a model error is a real error we need to know where experts themselves disagree. Two pathologists annotate the same subset **independently and blinded to each other and to model output**. Their agreement becomes the ceiling we compare MASOR against.

## 2. Governance (start first: longest lead time)

| Item | Owner | Notes |
|:--|:--|:--|
| Ethics committee approval for retrospective use of archived slides | **[DECIDE]** | Required before slides leave the archive. Cite the protocol version. |
| De-identification | Lab IT / data steward | Strip patient identifiers from slide labels and filenames; keep the key file offline, inside the institute. |
| GDPR basis and data-sharing terms | Institute DPO | Decide now whether de-identified tiles and masks may ever be published. That decision drives what the paper can release. |
| Authorship and acknowledgement of annotators | Supervisor | Agree on this before work starts. |

## 3. Case selection

- **Population:** colorectal endoscopic biopsies and polypectomy or resection specimens, H&E, from **[DECIDE: years]**.
- **Target size:** about **60 to 100 cases** total, stratified to oversample high-grade dysplasia and mixed-grade lesions, since that is where MASOR is weakest (high-grade Dice 0.59; high-grade errors split roughly 44% to low-grade and 56% to adenocarcinoma at pixel level).
- **Suggested mix** (cases): normal mucosa 10 · low-grade adenoma 20 · high-grade dysplasia 20 · invasive adenocarcinoma 20 · serrated lesions (SSL/TSA) 10 · hyperplastic polyp 5. **[DECIDE]**
- **Overlap subset for agreement:** at least **30 cases** annotated by both pathologists, chosen by stratified random sampling *before* anyone sees the slides. The rest is single-annotated to save time.
- **Exclusions:** severe artefact, crush, out of focus, non-H&E stains. Log every exclusion with its reason.

## 4. Scanning

- Scanner and objective **[DECIDE]**; record scanner model, objective (20×/40×) and µm/px for every slide.
- File format: vendor native plus a pyramidal TIFF export. Store checksums (SHA-256) in a slide manifest.

## 5. Label set

Region labels are drawn as polygons. The first four map directly to MASOR's ordinal classes, and serrated classes support the planned tree-structured extension.

| Code | Label | MASOR index | Definition / notes |
|:--|:--|:--:|:--|
| N | Normal colonic mucosa | 0 | Non-dysplastic crypts, including reactive change. |
| LGD | Low-grade dysplasia (conventional adenoma) | 1 | WHO 2019 criteria. |
| HGD | High-grade dysplasia / intramucosal carcinoma | 2 | Architectural complexity (cribriforming, back-to-back glands) and/or severe cytological atypia. **[DECIDE]** whether intramucosal carcinoma is labelled separately. |
| ADC | Invasive adenocarcinoma | 3 | Invasion through the muscularis mucosae, or desmoplastic stroma around infiltrating glands. |
| SSL | Sessile serrated lesion (± dysplasia) | branch | Serrated pathway. |
| TSA | Traditional serrated adenoma | branch | Serrated pathway. |
| HP | Hyperplastic polyp | branch | |
| STR | Non-neoplastic stroma / lamina propria | — | Only where it can be separated reliably. |
| X | Exclude / uncertain | — | Artefact, or a region the annotator cannot grade. **Use instead of guessing.** |

Unannotated tissue is treated as "not evaluated", not as background.

## 6. Annotation procedure

1. **Tool:** QuPath **[DECIDE: version]**, one project per annotator, using a shared class list (exported `classes.json`) so label names match exactly.
2. **Calibration session** (before the overlap subset): both annotators label 3 to 5 training slides that are *not* part of the study, compare them, and agree on written conventions (minimum region size, how to handle the HGD/ADC border, cautery). Record the conventions in §9.
3. **Independent annotation:** each pathologist annotates the overlap subset alone, without seeing the other's work or any model output. The order is randomised per annotator.
4. **Granularity:** polygons at about 10× to 20× viewing, minimum region about 200 µm across. In mixed lesions, outline each grade region separately. Do not label an entire lesion by its worst grade.
5. **Confidence:** tag each region *certain* or *uncertain*. Uncertain regions are kept and analysed separately.
6. **Slide-level label:** also record the overall diagnosis and highest grade per slide, so image-level metrics (QWK) can be compared with EBHI-Seg.
7. **Time log:** minutes per slide, which is needed for planning and is a useful reported number.

## 7. Agreement analysis (overlap subset)

Computed on the overlap subset before any adjudication:

- **Pixel level, inside tissue both annotated:** per-class Dice between annotators; Cohen's κ; **linearly weighted κ over the ordinal classes N < LGD < HGD < ADC**, so disagreeing by one grade counts less than by two.
- **Region level:** for each annotator-A region, the grade assigned by B to the same area (confusion matrix A vs B).
- **Slide level:** quadratic weighted κ on the highest grade.
- **Uncertainty:** report agreement separately for regions tagged *certain*.
- Bootstrap 95% CIs by **case** (5,000 resamples), matching the MASOR evaluation.

Planned comparison: MASOR's agreement with each pathologist vs. the pathologists' agreement with each other. Of particular interest is whether pixels that MASOR places *between* prototypes on its ordinal axis fall where the annotators disagree.

## 8. Adjudication and reference standard

- After the agreement analysis is frozen, discordant regions in the overlap subset are reviewed jointly (or by a third senior pathologist **[DECIDE]**) to produce a consensus reference.
- Keep **both raw annotation sets and the consensus**. Never overwrite raw annotations.

## 9. Conventions agreed at calibration

_To be filled in after the calibration session._

## 10. Data layout and export

```text
internal_cohort/
  slides_manifest.csv        slide_id, case_id, scanner, objective, mpp, sha256, split
  annotations/
    annotator_A/<slide_id>.geojson
    annotator_B/<slide_id>.geojson
    consensus/<slide_id>.geojson
  conventions.md             §9, versioned
```

GeoJSON is exported from QuPath with class names that exactly match §5. A script will rasterise polygons to masks at the model's working resolution.

## 11. Timeline (indicative)

| Step | Duration |
|:--|:--|
| Ethics submission → approval | 4–12 weeks |
| Case retrieval, de-identification, scanning | 2–4 weeks |
| Calibration session | 1 day |
| Independent annotation of overlap subset (≈30 cases × 2) | 3–6 weeks |
| Agreement analysis, then adjudication | 1–2 weeks |
| Remaining single-annotator cases | in parallel |
