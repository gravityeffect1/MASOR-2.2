"""Standalone MASOR 2.2 checkpoint loader + single-image inference.

Builds the MASOR network, loads a released fold checkpoint, and writes a
grade overlay for one H&E image. The model definition and the inference path
(bilinear resize to 224 px, ImageNet normalisation, 4-way flip/rot90 TTA,
foreground-masked LSE image prior fused with weight ``prior_lambda``, and the
fold's validation-selected ``bin_threshold``) follow the MASOR 2.2 training
notebook, so the released state_dict loads and scores without it.

Classes (per-pixel): 0 background, 1 normal, 2 low-grade, 3 high-grade,
4 adenocarcinoma. Foreground comes from the binary head (thresholded);
grade comes from the prototype logits fused with the image-level prior.

Re-validation: ``evaluate_fold.py`` uses these functions to re-score a fold's
held-out test images against the exported OOF results.

Treat output as a starting point for pathologist review, never as ground truth.

Usage:
    python infer.py image.png --weights masor22_full_case_s42_fold_4_final.pt --out overlay.png
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from PIL import Image

# --- hyperparameters, must match the checkpoint's run_config ---
BACKBONE = "convnext_tiny.in12k_ft_in1k"
IMAGE_SIZE = 224
FPN_DIM = 128
PROJ_DIM = 64
N_GRADES = 4
LSE_TAU = 0.2
TTA_OPS = ("id", "hflip", "vflip", "rot90")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PROTO_TEMP = 0.2
PROTO_MIN_GAP = 0.1
PROTO_RESIDUAL_SCALE = 0.05
SEM_CLASS_NAMES = ["background", "normal_gland", "low_grade", "high_grade", "adk_invasion"]
# overlay colours (RGB) indexed by final class id
PALETTE = np.array([[0, 0, 0], [60, 180, 75], [255, 225, 25], [245, 130, 48], [230, 25, 75]], dtype=np.uint8)


class FPNDecoder(nn.Module):
    def __init__(self, channels, out_dim=FPN_DIM):
        super().__init__()
        self.lateral = nn.ModuleList([nn.Conv2d(c, out_dim, 1) for c in channels])
        self.smooth = nn.ModuleList([
            nn.Sequential(nn.Conv2d(out_dim, out_dim, 3, padding=1, bias=False),
                          nn.GroupNorm(8, out_dim), nn.GELU())
            for _ in channels])

    def forward(self, feats):
        xs = [lat(f) for lat, f in zip(self.lateral, feats)]
        for i in range(len(xs) - 1, 0, -1):
            xs[i - 1] = xs[i - 1] + F.interpolate(xs[i], size=xs[i - 1].shape[-2:], mode="bilinear", align_corners=False)
        xs = [sm(x) for sm, x in zip(self.smooth, xs)]
        return xs[0]


class MASORNet(nn.Module):
    def __init__(self, backbone=BACKBONE, pretrained=False):
        super().__init__()
        self.encoder = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3))
        channels = self.encoder.feature_info.channels()
        self.decoder = FPNDecoder(channels, FPN_DIM)
        self.binary_head = nn.Conv2d(FPN_DIM, 1, 1)
        self.projector = nn.Sequential(nn.Conv2d(FPN_DIM, PROJ_DIM, 1, bias=False), nn.GroupNorm(8, PROJ_DIM), nn.GELU())
        self.ordinal_axis = nn.Parameter(torch.randn(PROJ_DIM) * 0.02)
        self.gap_raw = nn.Parameter(torch.zeros(N_GRADES - 1))
        self.proto_residual = nn.Parameter(torch.zeros(N_GRADES, PROJ_DIM))
        self.grade_bias = nn.Parameter(torch.zeros(N_GRADES))

    def prototypes(self):
        axis = F.normalize(self.ordinal_axis, dim=0)
        gaps = F.softplus(self.gap_raw) + PROTO_MIN_GAP
        centers = torch.cat([torch.zeros(1, device=gaps.device), torch.cumsum(gaps, dim=0)])
        centers = centers - centers.mean()
        protos = centers[:, None] * axis[None, :] + PROTO_RESIDUAL_SCALE * self.proto_residual
        return protos

    def forward(self, x):
        f = self.decoder(self.encoder(x))
        bin_logits = self.binary_head(f)
        z = F.normalize(self.projector(f), dim=1)
        protos = self.prototypes()
        d = ((z[:, None] - protos[None, :, :, None, None]) ** 2).sum(dim=2)
        grade_logits = -d / PROTO_TEMP + self.grade_bias.view(1, -1, 1, 1)
        return bin_logits, grade_logits


def load_model(weights, device="cpu"):
    """Return (net, bin_threshold, prior_lambda) from a released *_final.pt."""
    # weights_only keeps unpickling safe; TorchVersion appears in the checkpoint's "env" metadata.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ckpt = torch.load(weights, map_location=device, weights_only=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    net = MASORNet(pretrained=False).to(device).eval()
    net.load_state_dict(state, strict=True)
    meta = ckpt if isinstance(ckpt, dict) else {}
    return net, float(meta.get("bin_threshold", 0.5)), float(meta.get("prior_lambda", 0.5))


def preprocess(image_path):
    """RGB uint8 HxWx3 (resized like the notebook) and its normalised 1x3xHxW tensor."""
    rgb = Image.open(image_path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(rgb)
    x = (arr.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return arr, torch.from_numpy(x.transpose(2, 0, 1)).float()[None]


def _apply_tta(x, op):
    if op == "id": return x
    if op == "hflip": return torch.flip(x, dims=[3])
    if op == "vflip": return torch.flip(x, dims=[2])
    if op == "rot90": return torch.rot90(x, 1, dims=[2, 3])
    raise ValueError(op)


def _invert_tta(y, op):
    if op == "id": return y
    if op == "hflip": return torch.flip(y, dims=[3])
    if op == "vflip": return torch.flip(y, dims=[2])
    if op == "rot90": return torch.rot90(y, 3, dims=[2, 3])
    raise ValueError(op)


@torch.no_grad()
def infer_logits(net, x, tta=True):
    """Feature-resolution (bin_logits, grade_logits), averaged over TTA views."""
    bins, grades = [], []
    for op in (TTA_OPS if tta else ("id",)):
        b, g = net(_apply_tta(x, op))
        bins.append(_invert_tta(b.float(), op))
        grades.append(_invert_tta(g.float(), op))
    return torch.stack(bins).mean(0), torch.stack(grades).mean(0)


def masked_lse_pool(logits, mask, tau=LSE_TAU):
    """Foreground-masked log-sum-exp pooling. logits BxKxHxW, mask Bx1xHxW."""
    B, K = logits.shape[:2]
    outs = []
    for b in range(B):
        valid = mask[b, 0] > 0.5
        vals = logits[b, :, valid] if valid.any() else logits[b].reshape(K, -1)
        outs.append(tau * (torch.logsumexp(vals / tau, dim=1) - math.log(max(vals.shape[1], 1))))
    return torch.stack(outs, dim=0)


def semantic_from_logits(bin_logits, grade_logits, out_hw, bin_threshold, prior_lambda):
    """Return (semantic map Bx H x W in 0..4, foreground prob, image-level grade logits)."""
    bin_prob_small = torch.sigmoid(bin_logits)
    fg_small = (bin_prob_small >= bin_threshold).float()
    image_logits = masked_lse_pool(grade_logits, fg_small)
    fused = grade_logits + prior_lambda * F.log_softmax(image_logits, dim=1)[:, :, None, None]
    bin_prob = F.interpolate(bin_prob_small, size=out_hw, mode="bilinear", align_corners=False)[:, 0]
    grade_pred = F.interpolate(fused, size=out_hw, mode="bilinear", align_corners=False).argmax(dim=1) + 1
    sem = torch.where(bin_prob >= bin_threshold, grade_pred, torch.zeros_like(grade_pred))
    return sem, bin_prob, image_logits


@torch.no_grad()
def predict(net, thr, prior_lambda, image_path, device="cpu", tta=True):
    rgb, x = preprocess(image_path)
    b, g = infer_logits(net, x.to(device), tta=tta)
    sem, _, image_logits = semantic_from_logits(b.cpu(), g.cpu(), (IMAGE_SIZE, IMAGE_SIZE), thr, prior_lambda)
    return rgb, sem[0].numpy().astype(np.uint8), torch.softmax(image_logits[0], 0).numpy()


def save_overlay(rgb, cls, out):
    colour = PALETTE[cls]
    blend = (0.55 * rgb + 0.45 * colour).astype(np.uint8)
    blend[cls == 0] = rgb[cls == 0]
    Image.fromarray(blend).save(out)
    present = sorted(set(int(c) for c in np.unique(cls)))
    print("classes present:", [SEM_CLASS_NAMES[c] for c in present])
    print("saved:", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default="overlay.png")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-tta", action="store_true", help="single view (faster, not the reported setting)")
    a = ap.parse_args()
    net, thr, lam = load_model(a.weights, a.device)
    rgb, cls, p = predict(net, thr, lam, a.image, a.device, tta=not a.no_tta)
    print("image-level grade probabilities:", {n: round(float(v), 3) for n, v in zip(SEM_CLASS_NAMES[1:], p)})
    save_overlay(rgb, cls, a.out)


if __name__ == "__main__":
    main()
