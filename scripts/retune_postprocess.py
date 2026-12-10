#!/usr/bin/env python3
"""
retune_postprocess.py - SurfaceGuard AI: re-tune Top-4 ensemble post-processing
against the EXACT competition metric, then write a new submission.

Why: the metric is
    0.70 * mean Dice over pairs whose GT is NON-empty
  + 0.20 * FP score over pairs whose GT is empty
  + 0.10 * empty accuracy over pairs whose GT is empty
(an all-empty submission scored exactly 0.30000 on the LB, which confirms this split).
Missing a real defect costs ~12x more than a false positive, so gates / min_pixels
tuned for a Severstal-style metric are likely too conservative.

Stages (run in order):
  python retune_postprocess.py cache   --val-ids val_ids.txt   # ~15-25 min on RTX 3060
  python retune_postprocess.py tune                            # a few minutes, CPU
  python retune_postprocess.py predict                         # ~12 min on RTX 3060

Pipeline order reproduced from generate_trimmed_ensembles.py (LB 0.70776):
  4-pass TTA -> class-wise weighted blend -> pixel threshold -> spatial conflict
  resolver (argmax) -> image-level gate on blend peak -> MORPH_CLOSE ->
  min connected-area filter -> integer column-major RLE (" " for empty)
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

H, W = 128, 800
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
MEAN, STD = 0.45, 0.22

# id -> (smp class, encoder, [checkpoint files]).
# Several checkpoints of one architecture (extra seeds) are averaged into ONE
# probability map before the class-weighted blend, so WEIGHTS / tuning stay 4-wide.
# Missing files are skipped with a warning, so this works while seed runs are pending.
MODELS = {
    "m3": ("DeepLabV3Plus", "efficientnet-b2",
           ["best_model3_deeplabv3p.pth", "best_model3_deeplabv3p_seed2.pth",
            "best_model3_deeplabv3p_seed3.pth"]),
    "m5": ("FPN", "mit_b4", ["best_model5_segformer_mitb4.pth"]),
    "m6": ("Unet", "densenet121", ["best_model6_densenet121.pth"]),
    "m7": ("Unet", "se_resnext50_32x4d", ["best_model7_se_resnext50.pth"]),
}
MODEL_ORDER = ["m3", "m5", "m6", "m7"]

# Current production blend weights, order [M3, M5, M6, M7]
WEIGHTS = {
    "defect_a": [0.30, 0.20, 0.20, 0.30],
    "defect_b": [0.15, 0.10, 0.35, 0.40],
    "defect_c": [0.35, 0.30, 0.10, 0.25],
    "defect_d": [0.25, 0.40, 0.10, 0.25],
}

# Params behind LB 0.70776
BASELINE = {
    "threshold": {"defect_a": 0.38, "defect_b": 0.38, "defect_c": 0.40, "defect_d": 0.38},
    "gate": {"defect_a": 0.55, "defect_b": 0.55, "defect_c": 0.60, "defect_d": 0.48},
    "min_pixels": {"defect_a": 120, "defect_b": 160, "defect_c": 220, "defect_d": 120},
}

# cv2 ksize is (width, height): (7, 1) = 7 px wide horizontal bridge.
# Check this matches your script.
MORPH = {
    "defect_a": cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    "defect_b": cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    "defect_c": cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    "defect_d": cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1)),
}

GRID = {
    "threshold": [0.15, 0.18, 0.20, 0.22, 0.25, 0.28, 0.30, 0.34, 0.38, 0.44, 0.50],
    "min_pixels": [0, 25, 60, 100, 140, 200, 260, 320, 400, 500, 600, 800, 1000, 1300],
    "gate": [0.0, 0.30, 0.35, 0.40, 0.44, 0.48, 0.52, 0.55, 0.60, 0.65, 0.70],
}


# --------------------------------------------------------------------------- RLE
def rle_to_mask(rle):
    """Column-major, 1-indexed starts. Swap in your src/ decoder if it differs."""
    m = np.zeros(H * W, np.uint8)
    if isinstance(rle, str) and rle.strip():
        s = np.asarray(rle.split(), dtype=np.int64)
        for st, ln in zip(s[0::2] - 1, s[1::2]):
            m[st:st + ln] = 1
    return m.reshape((H, W), order="F")


def mask_to_rle(m):
    if m is None or not m.any():
        return " "
    pix = np.concatenate([[0], m.flatten(order="F").astype(np.uint8), [0]])
    runs = np.where(pix[1:] != pix[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(int(x)) for x in runs)


# ------------------------------------------------------------------- data utils
def read_train(path):
    df = pd.read_csv(path, keep_default_na=False)
    df["mask_rle"] = df["mask_rle"].astype(str)
    return df


def get_val_ids(args, train_df):
    if args.val_ids:
        p = Path(args.val_ids)
        if p.suffix == ".csv":
            ids = pd.read_csv(p)["image_id"].astype(str).tolist()
        else:
            ids = [l.strip() for l in p.read_text().splitlines() if l.strip()]
        print(f"[split] loaded {len(ids)} val ids from {p}")
        return ids
    print("[split] WARNING: no --val-ids given; trying to reproduce the seed=42 85/15 split.")
    print("        If this differs from the split your models were trained on, validation")
    print("        images leak into training and the tuning will be over-optimistic.")
    from sklearn.model_selection import train_test_split
    has = train_df.assign(h=train_df["mask_rle"].str.strip().ne(""))
    piv = (has.pivot_table(index="image_id", columns="defect_type", values="h", aggfunc="max")
              .reindex(columns=CLASSES).fillna(False).astype(int))
    strata = piv.astype(str).agg("".join, axis=1)
    _, val = train_test_split(piv.index.values, test_size=0.15, random_state=42, stratify=strata)
    print(f"[split] reproduced {len(val)} val ids (expected 1709)")
    return list(val)


def find_image(img_dir, image_id, ext):
    p = Path(img_dir) / f"{image_id}{ext}"
    if p.exists():
        return p
    hits = list(Path(img_dir).glob(f"{image_id}.*"))
    if not hits:
        raise FileNotFoundError(f"no image for {image_id} in {img_dir}")
    return hits[0]


def load_image(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"cannot read {path}")
    if img.shape != (H, W):
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    return img


# ------------------------------------------------------------------ inference
def build_model(arch, enc, ckpt, device):
    import torch
    import segmentation_models_pytorch as smp
    obj = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(obj, torch.nn.Module):
        model = obj
    else:
        sd = obj
        if isinstance(sd, dict):
            for k in ("model_state_dict", "state_dict", "model"):
                if k in sd and isinstance(sd[k], dict):
                    sd = sd[k]
                    break
        sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
        model = getattr(smp, arch)(encoder_name=enc, encoder_weights=None,
                                   in_channels=1, classes=4)
        model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def load_group(mid, model_dir, device):
    """Load every available checkpoint for one architecture."""
    arch, enc, files = MODELS[mid]
    found = [Path(model_dir) / f for f in files if (Path(model_dir) / f).exists()]
    for f in files:
        if not (Path(model_dir) / f).exists():
            print(f"  [warn] {mid}: {f} not found, skipped")
    if not found:
        raise FileNotFoundError(f"no checkpoints for {mid} in {model_dir}")
    print(f"  {mid}: averaging {len(found)} checkpoint(s): {[f.name for f in found]}")
    return [build_model(arch, enc, f, device) for f in found]


def group_probs(models, x):
    """Mean of 4-pass TTA probabilities over all checkpoints of one architecture."""
    return sum(tta_probs(m, x) for m in models) / len(models)


def tta_probs(model, x):
    import torch
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
        p = torch.sigmoid(model(x).float())
        p += torch.sigmoid(model(x.flip(-1)).float()).flip(-1)
        p += torch.sigmoid(model(x.flip(-2)).float()).flip(-2)
        p += torch.sigmoid(model(x.flip(-1, -2)).float()).flip(-1, -2)
    return (p / 4).cpu().numpy()


def batches(ids, img_dir, ext, bs):
    import torch
    for i in range(0, len(ids), bs):
        chunk = ids[i:i + bs]
        imgs = np.stack([load_image(find_image(img_dir, s, ext)) for s in chunk])
        x = (imgs.astype(np.float32) / 255.0 - MEAN) / STD
        yield i, chunk, torch.from_numpy(x[:, None])


# ------------------------------------------------------------ post-processing
def blend(probs_by_model, k):
    """probs_by_model: list (in MODEL_ORDER) of (..., 4, H, W) arrays -> class-k blend."""
    w = WEIGHTS[CLASSES[k]]
    out = None
    for wi, p in zip(w, probs_by_model):
        term = wi * p[..., k, :, :].astype(np.float32)
        out = term if out is None else out + term
    return out


def postprocess(probs, P):
    """probs: (4, H, W) float32 blended probabilities -> list of 4 uint8 masks or None."""
    thr = np.array([P["threshold"][c] for c in CLASSES], np.float32)[:, None, None]
    b = probs > thr
    multi = b.sum(0) > 1
    if multi.any():  # spatial conflict resolver: keep argmax among triggered classes
        am = np.where(b, probs, -1.0).argmax(0)
        for k in range(4):
            b[k][multi] = am[multi] == k
    out = []
    for k, c in enumerate(CLASSES):
        if probs[k].max() < P["gate"][c] or not b[k].any():
            out.append(None)
            continue
        m = cv2.morphologyEx(b[k].astype(np.uint8), cv2.MORPH_CLOSE, MORPH[c])
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        keep = np.zeros(n, bool)
        keep[1:] = st[1:, cv2.CC_STAT_AREA] >= P["min_pixels"][c]
        out.append(keep[lab].astype(np.uint8) if keep.any() else None)
    return out


# --------------------------------------------------------------------- metric
class Meter:
    """Exact metric under the binary assumption: FP score and empty accuracy both =
    fraction of GT-empty pairs predicted empty."""

    def __init__(self):
        self.dice = np.zeros(4)
        self.npos = np.zeros(4)
        self.empty = np.zeros(4)
        self.nneg = np.zeros(4)
        self.npred = np.zeros(4)

    def add(self, k, pred, gt):
        g = int(gt.sum())
        p = 0 if pred is None else int(pred.sum())
        self.npred[k] += p > 0
        if g > 0:
            self.npos[k] += 1
            if p > 0:
                self.dice[k] += 2.0 * int((pred & gt).sum()) / (p + g)
        else:
            self.nneg[k] += 1
            self.empty[k] += p == 0

    def score(self):
        fg = self.dice.sum() / max(self.npos.sum(), 1)
        em = self.empty.sum() / max(self.nneg.sum(), 1)
        return 0.7 * fg + 0.3 * em, fg, em

    def report(self, name):
        s, fg, em = self.score()
        print(f"  {name:<22} score {s:.5f} | FG dice {fg:.4f} | empty acc {em:.4f}")
        for k, c in enumerate(CLASSES):
            d = self.dice[k] / max(self.npos[k], 1)
            e = self.empty[k] / max(self.nneg[k], 1)
            print(f"      {c}: dice {d:.4f} (pos {int(self.npos[k])}) | "
                  f"empty {e:.4f} (neg {int(self.nneg[k])}) | predicted masks {int(self.npred[k])}")
        return s


# ---------------------------------------------------------------------- stages
def stage_cache(args):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_df = read_train(args.train_csv)
    val_ids = get_val_ids(args, train_df)
    out = Path(args.cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "val_ids.json").write_text(json.dumps(val_ids))
    N = len(val_ids)

    # Ground truth
    gt = np.lib.format.open_memmap(out / "gt.npy", mode="w+", dtype=np.uint8, shape=(N, 4, H, W))
    lut = {(r.image_id, r.defect_type): r.mask_rle for r in train_df.itertuples()}
    for i, s in enumerate(val_ids):
        for k, c in enumerate(CLASSES):
            gt[i, k] = rle_to_mask(lut.get((s, c), " "))
    gt.flush()
    del gt
    print(f"[cache] GT for {N} images cached")

    for mid in MODEL_ORDER:
        t0 = time.time()
        group = load_group(mid, args.model_dir, device)
        mm = np.lib.format.open_memmap(out / f"probs_{mid}.npy", mode="w+",
                                       dtype=np.uint8, shape=(N, 4, H, W))
        for i, chunk, x in batches(val_ids, args.train_img_dir, args.ext, args.bs):
            p = group_probs(group, x.to(device))
            mm[i:i + len(chunk)] = np.round(p * 255).astype(np.uint8)
        mm.flush()
        del mm, group
        torch.cuda.empty_cache()
        print(f"[cache] {mid} done in {time.time() - t0:.0f}s")


def load_cache(args):
    d = Path(args.cache_dir)
    ids = json.loads((d / "val_ids.json").read_text())
    gt = np.load(d / "gt.npy", mmap_mode="r")
    probs = [np.load(d / f"probs_{m}.npy", mmap_mode="r") for m in MODEL_ORDER]
    return ids, gt, probs


def eval_pipeline(gt, probs, P, chunk=64):
    """Full pipeline incl. conflict resolver; probs are uint8 memmaps."""
    meter = Meter()
    N = gt.shape[0]
    for s in range(0, N, chunk):
        pm = [np.asarray(p[s:s + chunk], dtype=np.float32) / 255.0 for p in probs]
        bl = np.stack([blend(pm, k) for k in range(4)], axis=1)
        g = np.asarray(gt[s:s + chunk])
        for j in range(bl.shape[0]):
            preds = postprocess(bl[j], P)
            for k in range(4):
                meter.add(k, preds[k], g[j, k])
    return meter


def tune_class(k, bl, gtk, n_pos_total, n_neg_total):
    """Exhaustive grid for one class (resolver ignored; checked afterwards).
    Returns list of (contribution, t, gate, min_pixels, n_pred) sorted desc."""
    c = CLASSES[k]
    N = bl.shape[0]
    gt_area = gtk.reshape(N, -1).sum(1).astype(np.float64)
    pos = gt_area > 0
    peak = bl.reshape(N, -1).max(1)
    res = []
    for t in GRID["threshold"]:
        idx_l, area_l, inter_l = [], [], []
        for i in range(N):
            b = (bl[i] > t).astype(np.uint8)
            if not b.any():
                continue
            b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, MORPH[c])
            n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
            if n <= 1:
                continue
            areas = st[1:, cv2.CC_STAT_AREA].astype(np.float64)
            if pos[i]:
                inter = np.bincount(lab[gtk[i] > 0], minlength=n)[1:].astype(np.float64)
            else:
                inter = np.zeros(n - 1)
            idx_l.append(np.full(n - 1, i))
            area_l.append(areas)
            inter_l.append(inter)
        if idx_l:
            idx, area, inter = map(np.concatenate, (idx_l, area_l, inter_l))
        else:
            idx = area = inter = np.zeros(0)
        idx = idx.astype(np.int64)
        for mp in GRID["min_pixels"]:
            keep = area >= mp
            A = np.bincount(idx[keep], weights=area[keep], minlength=N)
            I = np.bincount(idx[keep], weights=inter[keep], minlength=N)
            anyk = A > 0
            for g in GRID["gate"]:
                pred = anyk & (peak >= g)
                d = np.where(pred & pos, 2 * I / np.maximum(A + gt_area, 1), 0.0)
                dice_sum = d[pos].sum()
                empty_sum = (~pred[~pos]).sum()
                contrib = 0.7 * dice_sum / n_pos_total + 0.3 * empty_sum / n_neg_total
                res.append((contrib, t, g, mp, int(pred.sum())))
    res.sort(key=lambda r: -r[0])
    return res


def stage_tune(args):
    ids, gt, probs = load_cache(args)
    N = len(ids)
    pos_pairs = np.asarray(gt).reshape(N, 4, -1).max(2) > 0
    n_pos, n_neg = int(pos_pairs.sum()), int((~pos_pairs).sum())
    print(f"[tune] {N} val images | positive pairs {n_pos} | empty pairs {n_neg}")

    allempty = Meter()
    allempty.npos[:], allempty.nneg[:] = pos_pairs.sum(0), (~pos_pairs).sum(0)
    allempty.empty[:] = allempty.nneg
    print(f"[sanity] all-empty prediction scores {allempty.score()[0]:.5f} (LB gave 0.30000)")

    # Single-model sanity check (leakage shows up as scores far above your W&B val logs)
    print("\n[check] single models, baseline params (one-hot weights):")
    global WEIGHTS
    saved = WEIGHTS
    for mi, mid in enumerate(MODEL_ORDER):
        WEIGHTS = {c: [1.0 if j == mi else 0.0 for j in range(4)] for c in CLASSES}
        eval_pipeline(gt, probs, BASELINE).report(mid)
    WEIGHTS = saved

    print("\n[baseline] Top-4 ensemble, current params (LB 0.70776):")
    base_score = eval_pipeline(gt, probs, BASELINE).report("baseline")

    tuned = {"threshold": {}, "gate": {}, "min_pixels": {}}
    for k, c in enumerate(CLASSES):
        t0 = time.time()
        pm = [np.asarray(p[:, k], dtype=np.float32) / 255.0 for p in probs]
        bl = sum(w * p for w, p in zip(WEIGHTS[c], pm))
        res = tune_class(k, bl, np.asarray(gt[:, k]), n_pos, n_neg)
        base = [r for r in res if r[1] == BASELINE["threshold"][c] and r[2] == BASELINE["gate"][c]
                and r[3] == BASELINE["min_pixels"][c]]
        print(f"\n[tune] {c} ({time.time() - t0:.0f}s)  baseline contrib "
              f"{base[0][0]:.5f}" if base else f"\n[tune] {c}")
        print("   contrib   thr   gate  min_px  n_pred")
        for r in res[:args.show]:
            print(f"   {r[0]:.5f}  {r[1]:.2f}  {r[2]:.2f}  {r[3]:>5}  {r[4]:>6}")
        best = res[0]
        tuned["threshold"][c], tuned["gate"][c], tuned["min_pixels"][c] = best[1], best[2], best[3]
        del bl, pm

    print("\n[result] Top-4 ensemble, TUNED params (full pipeline incl. resolver):")
    tuned_score = eval_pipeline(gt, probs, tuned).report("tuned")
    print(f"\n[result] val gain: {tuned_score - base_score:+.5f}")
    Path(args.params).write_text(json.dumps(tuned, indent=2))
    print(f"[result] saved tuned params -> {args.params}")
    print(json.dumps(tuned, indent=2))


def stage_predict(args):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    P = json.loads(Path(args.params).read_text()) if args.params and Path(args.params).exists() else BASELINE
    if args.use_baseline:
        P = BASELINE
    print(f"[predict] params: {json.dumps(P)}")
    sub = pd.read_csv(args.sample_sub, keep_default_na=False)
    ids = list(dict.fromkeys(sub["image_id"].astype(str)))
    groups = [load_group(m, args.model_dir, device) for m in MODEL_ORDER]
    rle = {}
    t0 = time.time()
    for i, chunk, x in batches(ids, args.test_img_dir, args.ext, args.bs):
        x = x.to(device)
        pm = [group_probs(g, x) for g in groups]
        bl = np.stack([blend(pm, k) for k in range(4)], axis=1)
        for j, s in enumerate(chunk):
            for k, m in enumerate(postprocess(bl[j], P)):
                rle[(s, CLASSES[k])] = mask_to_rle(m)
        if i % (args.bs * 50) == 0:
            print(f"  {i + len(chunk)}/{len(ids)}  {time.time() - t0:.0f}s")
    sub["mask_rle"] = [rle[(s, c)] for s, c in zip(sub["image_id"].astype(str), sub["defect_type"])]
    sub.to_csv(args.out, index=False)

    chk = pd.read_csv(args.out, keep_default_na=False)
    assert len(chk) == len(sub) and list(chk.columns) == list(sub.columns)
    assert not (chk["mask_rle"] == "").any(), "empty strings found; must be ' '"
    assert not chk["mask_rle"].str.contains(r"\.").any(), "float tokens in RLE"
    n = (chk["mask_rle"].str.strip() != "").groupby(chk["defect_type"]).sum()
    print(f"[predict] wrote {args.out}: {int(n.sum())} positive masks | {n.to_dict()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["cache", "tune", "predict"])
    ap.add_argument("--data-dir", default="dataset")
    ap.add_argument("--train-csv", default=None)
    ap.add_argument("--sample-sub", default=None)
    ap.add_argument("--train-img-dir", default=None)
    ap.add_argument("--test-img-dir", default=None)
    ap.add_argument("--ext", default=".png", help="image file extension")
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--val-ids", default=None, help="txt (one id per line) or csv with image_id column")
    ap.add_argument("--cache-dir", default="cache_val")
    ap.add_argument("--params", default="tuned_params.json")
    ap.add_argument("--use-baseline", action="store_true", help="predict with LB-0.70776 params")
    ap.add_argument("--out", default="submission_top4_retuned.csv")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--show", type=int, default=8, help="top configs to print per class")
    args = ap.parse_args()
    d = Path(args.data_dir)
    args.train_csv = args.train_csv or d / "train.csv"
    args.sample_sub = args.sample_sub or d / "sample_submission.csv"
    args.train_img_dir = args.train_img_dir or d / "train_images"
    args.test_img_dir = args.test_img_dir or d / "test_images"
    {"cache": stage_cache, "tune": stage_tune, "predict": stage_predict}[args.stage](args)


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        exit_code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
