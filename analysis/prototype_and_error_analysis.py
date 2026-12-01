"""Zero-GPU analyses from the saved MASOR 2.2 exports.

1. Prototype spacing: learned ordinal centres and gaps per fold vs. their initial value.
2. High-grade error structure: pooled pixel- and image-level confusion (where does high-grade go?).
3. Optional example tiles of misgraded high-grade images (needs --data-root with EBHI-SEG/).

Usage:
    python analysis/prototype_and_error_analysis.py [--data-root /dir/containing/EBHI-SEG]

Writes figures/prototype_spacing.png, figures/high_grade_errors.png,
figures/high_grade_error_tiles.png (if --data-root) and results/high_grade_error_summary.csv.
"""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
GRADES = ["normal_gland", "low_grade", "high_grade", "adk_invasion"]
SHORT = {"background": "BG", "normal_gland": "Normal", "low_grade": "LGD", "high_grade": "HGD", "adk_invasion": "ADC"}
GAP_INIT = math.log(2) + 0.1  # softplus(0) + PROTO_MIN_GAP
COL = "#3b5ba5"


def prototype_spacing():
    centres = pd.concat([pd.read_csv(RES / f"fold_{f}_prototype_centers.csv").assign(fold=f) for f in range(5)])
    gaps = pd.concat([pd.read_csv(RES / f"fold_{f}_prototype_gaps.csv").assign(fold=f) for f in range(5)])
    order = ["normal_gland->low_grade", "low_grade->high_grade", "high_grade->adk_invasion"]

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.4, 1]})
    for f in range(5):
        c = centres[centres.fold == f].set_index("grade").loc[GRADES, "center"]
        ax[0].plot(c.values, [f] * 4, "-", color="#bbbbbb", lw=1, zorder=1)
        ax[0].scatter(c.values, [f] * 4, c=["#2e8b57", "#e0b000", "#e67e22", "#c0392b"], s=40, zorder=2)
    init = np.array([0, 1, 2, 3]) * GAP_INIT
    for x in init - init.mean():
        ax[0].axvline(x, color="k", ls=":", lw=0.8)
    for g, x in zip(GRADES, centres.groupby("grade").center.mean().loc[GRADES]):
        ax[0].text(x, 4.6, SHORT[g], ha="center", fontsize=9)
    ax[0].set_yticks(range(5), [f"fold {f}" for f in range(5)])
    ax[0].set_ylim(-0.6, 5.1)
    ax[0].set_xlabel("position on ordinal axis (dotted = initialisation)")
    ax[0].set_title("Learned prototype centres", fontsize=10, loc="left")

    g = gaps.pivot(index="fold", columns="gap", values="value")[order]
    ax[1].bar(range(3), g.mean(), yerr=g.std(ddof=1), color=COL, capsize=4, width=0.6)
    for i, col in enumerate(order):
        ax[1].scatter(np.full(5, i) + np.linspace(-0.12, 0.12, 5), g[col], color="k", s=8, zorder=3)
    ax[1].axhline(GAP_INIT, color="k", ls=":", lw=0.8)
    ax[1].text(2.32, GAP_INIT + 0.02, "init", va="bottom", ha="right", fontsize=8)
    ax[1].set_xticks(range(3), ["Normal→LGD", "LGD→HGD", "HGD→ADC"], fontsize=9)
    ax[1].set_ylim(0, 0.9)
    ax[1].set_ylabel("gap")
    ax[1].set_title("Gaps stay near-uniform (mean ± SD, 5 folds)", fontsize=10, loc="left")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "prototype_spacing.png", dpi=200)
    plt.close(fig)
    return g


def high_grade_errors():
    names = ["background", *GRADES]
    pix = sum(pd.read_csv(RES / f"fold_{f}_confusion_counts.csv", index_col=0).loc[names, names].to_numpy(np.int64)
              for f in range(5))
    img = pd.read_csv(RES / "OOF_image_confusion.csv", index_col=0).to_numpy(np.int64)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for a, m, labs, title in [(ax[0], pix, names, "Pixel level, pooled OOF (row %)"),
                              (ax[1], img, GRADES, "Image level, OOF (counts)")]:
        rn = m / m.sum(1, keepdims=True)
        a.imshow(rn, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(labs)):
            for j in range(len(labs)):
                txt = f"{100 * rn[i, j]:.0f}" if m is pix else f"{m[i, j]}"
                a.text(j, i, txt, ha="center", va="center", fontsize=9, color="white" if rn[i, j] > 0.55 else "black")
        a.set_xticks(range(len(labs)), [SHORT[l] for l in labs])
        a.set_yticks(range(len(labs)), [SHORT[l] for l in labs])
        a.set_xlabel("predicted"); a.set_ylabel("reference")
        a.set_title(title, fontsize=10, loc="left")
        hg = labs.index("high_grade")
        a.add_patch(plt.Rectangle((-0.5, hg - 0.5), len(labs), 1, fill=False, ec="#c0392b", lw=1.6))
    fig.tight_layout()
    fig.savefig(FIG / "high_grade_errors.png", dpi=200)
    plt.close(fig)

    hp, hi = pix[names.index("high_grade")], img[GRADES.index("high_grade")]
    hp_fg = hp[1:]  # reference-HGD pixels that the model called foreground
    rows = [
        {"level": "pixel", "n_reference_hgd": int(hp.sum()), **{f"to_{SHORT[n]}": int(v) for n, v in zip(names, hp)},
         "share_of_fg_errors_to_LGD": hp_fg[1] / (hp_fg.sum() - hp_fg[2]),
         "share_of_fg_errors_to_ADC": hp_fg[3] / (hp_fg.sum() - hp_fg[2])},
        {"level": "image", "n_reference_hgd": int(hi.sum()), "to_BG": 0, **{f"to_{SHORT[n]}": int(v) for n, v in zip(GRADES, hi)},
         "share_of_fg_errors_to_LGD": hi[1] / (hi.sum() - hi[2]),
         "share_of_fg_errors_to_ADC": hi[3] / (hi.sum() - hi[2])},
    ]
    # predicted-as-HGD: where do false HGD calls come from?
    col_p, col_i = pix[:, names.index("high_grade")], img[:, GRADES.index("high_grade")]
    rows += [{"level": "pixel_predicted_hgd", "n_reference_hgd": int(col_p.sum()),
              **{f"to_{SHORT[n]}": int(v) for n, v in zip(names, col_p)}},
             {"level": "image_predicted_hgd", "n_reference_hgd": int(col_i.sum()), "to_BG": 0,
              **{f"to_{SHORT[n]}": int(v) for n, v in zip(GRADES, col_i)}}]
    out = pd.DataFrame(rows)
    out.to_csv(RES / "high_grade_error_summary.csv", index=False)
    return out


def error_tiles(data_root, n_per_side=4):
    from PIL import Image
    per = pd.read_csv(RES / "OOF_per_image.csv")
    man = pd.read_csv(RES / "master_manifest.csv").set_index("sample_id")
    hg = per[per.true_idx == 2].copy()
    picks = []
    for k, lab in [(1, "→ LGD"), (3, "→ ADC")]:
        wrong = hg[hg.pred_idx == k].sort_values(f"p_{k}", ascending=False)
        # one tile per case so the panel isn't dominated by a single patient
        wrong = wrong.drop_duplicates("group_key").head(n_per_side)
        picks += [(r, lab, k) for _, r in wrong.iterrows()]
    fig, axes = plt.subplots(2, n_per_side, figsize=(2.6 * n_per_side, 7.2))
    for ax in axes.ravel():
        ax.axis("off")
    for i, (r, lab, k) in enumerate(picks):
        ax = axes[i // n_per_side, i % n_per_side]
        ax.imshow(Image.open(Path(data_root) / man.loc[r.sample_id, "image"]).convert("RGB"))
        ax.set_title(f"HGD {lab}\np(HGD)={r.p_2:.2f}  p(pred)={r[f'p_{k}']:.2f}\n{r.group_key}", fontsize=8)
    fig.suptitle("Misgraded high-grade images (OOF, most confident errors, one per case)", fontsize=10)
    fig.text(0.5, 0.01, "Images: EBHI-Seg (Shi et al., 2023), CC BY 4.0", ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(FIG / "high_grade_error_tiles.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    a = ap.parse_args()
    g = prototype_spacing()
    print("gap per fold:\n", g.round(3), "\nmean:", g.mean().round(3).to_dict(), "init:", round(GAP_INIT, 3))
    print("\nhigh-grade error summary:\n", high_grade_errors().to_string())
    if a.data_root:
        error_tiles(a.data_root)
        print("saved tiles")


if __name__ == "__main__":
    main()
