#!/usr/bin/env python3
"""Run a checkpoint from train.py on a folder of images and write one CSV row per image.

If the images sit in sub-folders named like the classes (<src>/<class>/*.jpg), accuracy, macro-F1 and the
confusion matrix are printed as well.

Usage:
    python predict.py --ckpt runs/blur_nano_448/best.pt --src data/blur_cls/test --out pred_test.csv
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from common import build_empty, letterbox, list_images, load_image

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kw):
        return x


class PredDataset(Dataset):
    def __init__(self, paths, W, H, mean, std, landscape):
        self.paths, self.W, self.H, self.landscape = paths, W, H, landscape
        self.fill = tuple(int(round(m * 255)) for m in mean)
        self.to_tensor = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = letterbox(load_image(self.paths[i], self.landscape), self.W, self.H, self.fill)
        return self.to_tensor(img), i


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--src", required=True, help="image folder (searched recursively)")
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    classes, (W, H) = ck["classes"], ck["img_size"]
    model = build_empty(ck["model_name"], len(classes))
    model.load_state_dict(ck["state_dict"])
    model = model.to(device).eval().to(memory_format=torch.channels_last)
    print(f"[model] {ck['model_name']} epoch {ck.get('epoch')} val {ck.get('val')} | classes {classes} | {W}x{H}")

    src = Path(args.src)
    paths = list_images(src)
    if not paths:
        raise SystemExit(f"no images in {src}")
    dl = DataLoader(PredDataset(paths, W, H, ck["mean"], ck["std"], ck.get("landscape", True)),
                    args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda")

    probs = np.zeros((len(paths), len(classes)), dtype=np.float32)
    with torch.no_grad():
        for x, idx in tqdm(dl, desc="predict"):
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x)
            probs[idx.numpy()] = logits.float().softmax(1).cpu().numpy()
    pred = probs.argmax(1)

    # labels from the parent folder name, if it is a class name
    labels = [p.relative_to(src).parts[0] if len(p.relative_to(src).parts) > 1 else "" for p in paths]
    has_gt = all(l in classes for l in labels)

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "pred", "conf"] + (["label"] if has_gt else []) + [f"p_{c}" for c in classes])
        for p, l, k, pr in zip(paths, labels, pred, probs):
            w.writerow([p, classes[k], f"{pr[k]:.4f}"] + ([l] if has_gt else []) + [f"{v:.4f}" for v in pr])
    print(f"[out] {len(paths)} rows -> {args.out}")

    if has_gt:
        y = np.array([classes.index(l) for l in labels])
        cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
        np.add.at(cm, (y, pred), 1)
        tp = np.diag(cm).astype(float)
        rec, prec = tp / np.maximum(cm.sum(1), 1), tp / np.maximum(cm.sum(0), 1)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
        print(f"[eval] acc {tp.sum() / cm.sum():.4f} | macro-F1 {f1.mean():.4f}")
        for c, r, pc, rc in zip(classes, cm, prec, rec):
            print(f"  {c:>12s} {r.tolist()}  precision {pc:.3f} recall {rc:.3f}")


if __name__ == "__main__":
    main()
