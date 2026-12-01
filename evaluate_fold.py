"""Re-score one released MASOR 2.2 fold checkpoint on that fold's held-out test images.

Uses the exact inference path in ``infer.py`` (TTA + prior fusion + fold threshold)
and the scoring of the training notebook (pooled confusion matrix -> Dice), then
compares against ``results/fold_comparison.csv``. Runs on CPU; fold 4 (399 images)
takes a few minutes.

Usage:
    python evaluate_fold.py --fold 4 \
        --weights masor22_full_case_s42_fold_4_final.pt \
        --data-root /path/to/dir_containing_EBHI-SEG \
        --out results/revalidation_fold_4.json

``--data-root`` is the folder that holds ``EBHI-SEG/`` (manifest paths are relative to it).
Optionally pass ``--reference-per-image fold_4_test_per_image.csv`` from the experiment
export to compare image by image.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from infer import IMAGE_SIZE, SEM_CLASS_NAMES, infer_logits, load_model, preprocess, semantic_from_logits

GRADE_NAMES = SEM_CLASS_NAMES[1:]
SOURCE_MASK_THRESHOLD = 128
HERE = Path(__file__).resolve().parent


def load_mask(path):
    m = Image.open(path).convert("L").resize((IMAGE_SIZE, IMAGE_SIZE), resample=Image.Resampling.NEAREST)
    return (np.asarray(m) >= SOURCE_MASK_THRESHOLD).astype(np.int64)


def dice(tp, fp, fn):
    return float(2 * tp / max(2 * tp + fp + fn, 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--manifest", default=str(HERE / "results" / "master_manifest.csv"))
    ap.add_argument("--fold-comparison", default=str(HERE / "results" / "fold_comparison.csv"))
    ap.add_argument("--reference-per-image", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    torch.set_grad_enabled(False)
    net, thr, lam = load_model(a.weights, a.device)
    print(f"fold {a.fold}: bin_threshold={thr} prior_lambda={lam}")

    mf = pd.read_csv(a.manifest)
    te = mf[mf.outer_fold == a.fold].reset_index(drop=True)
    root = Path(a.data_root)
    K = len(SEM_CLASS_NAMES)
    cm = np.zeros((K, K), dtype=np.int64)
    rows = []
    for i, r in te.iterrows():
        _, x = preprocess(root / r["image"])
        mask = load_mask(root / r["mask"])
        b, g = infer_logits(net, x.to(a.device), tta=True)
        sem, bin_prob, img_logits = semantic_from_logits(b.cpu(), g.cpu(), (IMAGE_SIZE, IMAGE_SIZE), thr, lam)
        sem = sem[0].numpy().astype(np.int64)
        gt = mask * (int(r["grade_idx"]) + 1)
        cmi = np.bincount(gt.ravel() * K + sem.ravel(), minlength=K * K).reshape(K, K)
        cm += cmi
        p = torch.softmax(img_logits[0].double(), 0).numpy()
        bp = (bin_prob[0].numpy() >= thr).astype(np.int64)
        row = {"sample_id": r["sample_id"], "true_idx": int(r["grade_idx"]), "pred_idx": int(p.argmax()),
               **{f"p_{k}": float(p[k]) for k in range(len(GRADE_NAMES))},
               "bin_tp": int(((bp == 1) & (mask == 1)).sum()),
               "bin_fp": int(((bp == 1) & (mask == 0)).sum()),
               "bin_fn": int(((bp == 0) & (mask == 1)).sum())}
        for c, n in enumerate(SEM_CLASS_NAMES):
            tp = int(cmi[c, c]); row[f"tp_{n}"] = tp
            row[f"fp_{n}"] = int(cmi[:, c].sum() - tp); row[f"fn_{n}"] = int(cmi[c, :].sum() - tp)
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(te)}", flush=True)

    per = pd.DataFrame(rows)
    dices = {n: dice(cm[c, c], cm[:, c].sum() - cm[c, c], cm[c, :].sum() - cm[c, c]) for c, n in enumerate(SEM_CLASS_NAMES)}
    res = {
        "fold": a.fold, "n_test_images": len(te), "bin_threshold": thr, "prior_lambda": lam,
        "binary_dice": dice(per.bin_tp.sum(), per.bin_fp.sum(), per.bin_fn.sum()),
        "macro_fg_dice": float(np.mean([dices[n] for n in GRADE_NAMES])),
        **{f"dice_{n}": v for n, v in dices.items()},
        "img_accuracy": float((per.pred_idx == per.true_idx).mean()),
        "pixel_confusion": {"labels": SEM_CLASS_NAMES, "counts": cm.tolist()},
        "torch": torch.__version__, "device": a.device,
    }

    fc = pd.read_csv(a.fold_comparison)
    ref = fc[fc.fold == a.fold].iloc[0]
    print(f"\n{'metric':<22}{'re-run':>10}{'reported':>10}{'diff':>10}")
    cmp = {}
    for k in ["binary_dice", "macro_fg_dice", *[f"dice_{n}" for n in SEM_CLASS_NAMES], "img_accuracy"]:
        cmp[k] = {"rerun": res[k], "reported": float(ref[k]), "abs_diff": abs(res[k] - float(ref[k]))}
        print(f"{k:<22}{res[k]:>10.4f}{float(ref[k]):>10.4f}{res[k] - float(ref[k]):>+10.4f}")
    res["comparison_to_fold_comparison_csv"] = cmp

    if a.reference_per_image:
        refp = pd.read_csv(a.reference_per_image).set_index("sample_id")
        j = per.set_index("sample_id").join(refp, rsuffix="_ref", how="inner")
        seg_cols = [c for c in per.columns if c.startswith(("tp_", "fp_", "fn_", "bin_"))]
        exact = (j[seg_cols].to_numpy() == j[[c + "_ref" for c in seg_cols]].to_numpy()).all(1)
        res["per_image"] = {"n_joined": int(len(j)), "pixel_counts_identical": int(exact.sum()),
                            "image_pred_identical": int((j.pred_idx == j.pred_idx_ref).sum()),
                            "max_abs_prob_diff": float(np.abs(j[[f"p_{k}" for k in range(4)]].to_numpy()
                                                              - j[[f"p_{k}_ref" for k in range(4)]].to_numpy()).max())}
        print("\nper-image:", res["per_image"])

    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))
        per.to_csv(Path(a.out).with_suffix(".per_image.csv"), index=False)
        print("saved:", a.out)


if __name__ == "__main__":
    main()
