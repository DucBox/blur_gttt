#!/usr/bin/env python3
"""Run a train.py checkpoint on a folder and write one CSV row per image, scored like production
(idcard-quality-blur-detection-post: score = softmax[1], card_too_blur if score > threshold).

Inputs:
  - cards from cut_card.py (default), or
  - raw photos with --ocr-root: each one is cut exactly like production first (images production would reject
    - no card, several cards, card too small - are listed with that error and no score).
If the images sit in sub-folders named like the classes (<src>/<class>/...), accuracy / F1 / confusion are printed.

Usage:
    python predict.py --ckpt runs/blur_nano_576x352/best.pt --src data/blur_cls/val --out pred_val.csv
    python predict.py --ckpt runs/blur_nano_576x352/best.pt --src /data/raw_photos --ocr-root /data/ocr --out pred.csv
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from common import list_images, load_checkpoint, read_card_rgb
from prod import pre_transform_from_cfg

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kw):
        return x


class PredDataset(Dataset):
    def __init__(self, paths, input_cfg, ocr_root):
        self.paths, self.ocr_root = paths, ocr_root
        self.pre = pre_transform_from_cfg(input_cfg)
        self.shape = (3, int(input_cfg["height"]), int(input_cfg["width"]))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        rgb, err = read_card_rgb(self.paths[i], self.ocr_root)
        if rgb is None:
            return torch.zeros(self.shape), i, err
        return self.pre(torch.from_numpy(rgb)), i, ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--src", required=True, help="image folder (searched recursively)")
    ap.add_argument("--ocr-root", default=None, help="set when --src holds raw photos instead of cut cards")
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--threshold", type=float, default=None, help="default: post.threshold of the training config")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, ck = load_checkpoint(args.ckpt, device)
    net = net.to(memory_format=torch.channels_last)
    classes, ic = ck["classes"], ck["input"]
    thr = args.threshold if args.threshold is not None else ck["config"].get("post", {}).get("threshold", 0.5)
    pos = 1  # production post-processing: score = softmax[1]
    print(f"[model] {ck['model_name']} epoch {ck.get('epoch')} val {ck.get('val')} | classes {classes} | "
          f"{ic['width']}x{ic['height']} | score = p_{classes[pos]} > {thr}")

    src = Path(args.src)
    paths = list_images(src)
    if not paths:
        raise SystemExit(f"no images in {src}")
    dl = DataLoader(PredDataset(paths, ic, args.ocr_root), args.batch_size, num_workers=args.workers,
                    pin_memory=device.type == "cuda")

    probs = np.full((len(paths), len(classes)), np.nan, dtype=np.float32)
    errors = [""] * len(paths)
    with torch.no_grad():
        for x, idx, errs in tqdm(dl, desc="predict"):
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            p = net(x).float().softmax(1).cpu().numpy()
            for k, (i, e) in enumerate(zip(idx.tolist(), errs)):
                if e:
                    errors[i] = e
                else:
                    probs[i] = p[k]

    rel = [p.relative_to(src).parts for p in paths]
    labels = [r[0] if len(r) > 1 else "" for r in rel]
    has_gt = all(l in classes for l in labels)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "error", "score", "pred"] + (["label"] if has_gt else []) + [f"p_{c}" for c in classes])
        for i, p in enumerate(paths):
            if errors[i]:
                w.writerow([p, errors[i], "", ""] + ([labels[i]] if has_gt else []) + [""] * len(classes))
                continue
            score = probs[i, pos]
            if len(classes) == 2:
                pred = classes[1] if score > thr else classes[0]
            else:
                pred = classes[int(probs[i].argmax())]
            w.writerow([p, "", f"{score:.4f}", pred] + ([labels[i]] if has_gt else []) + [f"{v:.4f}" for v in probs[i]])
    n_err = sum(1 for e in errors if e)
    print(f"[out] {len(paths)} rows -> {args.out}" + (f" ({n_err} rejected before the model)" if n_err else ""))

    if has_gt and len(classes) == 2:
        ok = [i for i in range(len(paths)) if not errors[i]]
        y = np.array([classes.index(labels[i]) for i in ok])
        pred = (probs[ok, pos] > thr).astype(int)   # 1 = classes[1]
        cm = np.zeros((2, 2), dtype=np.int64)
        np.add.at(cm, (y, pred), 1)
        tp = np.diag(cm).astype(float)
        rec, prec = tp / np.maximum(cm.sum(1), 1), tp / np.maximum(cm.sum(0), 1)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
        present = cm.sum(1) > 0                         # a class with no image would drag macro-F1 down for nothing
        note = "" if present.all() else f" (over {[c for c, p in zip(classes, present) if p]} only)"
        print(f"[eval] threshold {thr} | acc {tp.sum() / cm.sum():.4f} | macro-F1 {f1[present].mean():.4f}{note}")
        for c, r, pc, rc in zip(classes, cm, prec, rec):
            print(f"  {c:>12s} {r.tolist()}  precision {pc:.3f} recall {rc:.3f}")


if __name__ == "__main__":
    main()
