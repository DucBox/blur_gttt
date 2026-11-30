#!/usr/bin/env python3
"""Fine-tune a timm ConvNeXt (offline weights) for image classification.

Data layout (one sub-folder per class, folder name = class name):
    <data>/train/<class>/*.jpg
    <data>/val/<class>/*.jpg          # optional: without it, --val-ratio of train is held out (stratified)

Weights: a folder with model.safetensors + config.json (from download_weights.py), passed as --weights-dir.

Images are letterboxed to --img-size W H (aspect ratio kept, padded with the ImageNet mean), with no blur,
downscale or JPEG augmentation, so the sharpness signal of the input is left intact. Train-time augmentation is
colour jitter + a random position inside the letterbox canvas (+ optional flip).

Usage:
    python train.py --data data/blur_cls --weights-dir weights/convnext_nano.in12k_ft_in1k \\
        --img-size 448 288 --epochs 30 --batch-size 32 --out runs/blur_nano_448
Outputs in --out: best.pt (best val macro-F1), last.pt, history.csv, val_pred_best.csv, args.json.
"""

import argparse
import csv
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from common import build_pretrained, letterbox, list_images, load_image, norm_stats

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional
    def tqdm(x, **kw):
        return x


# ---------------------------------------------------------------- data
def scan_split(folder, classes=None):
    folder = Path(folder)
    if classes is None:
        classes = sorted(d.name for d in folder.iterdir() if d.is_dir())
    items = []
    for ci, c in enumerate(classes):
        if (folder / c).is_dir():
            items += [(p, ci) for p in list_images(folder / c)]
    return items, classes


def stratified_split(items, ratio, seed):
    rng = random.Random(seed)
    by_cls = {}
    for it in items:
        by_cls.setdefault(it[1], []).append(it)
    tr, va = [], []
    for lst in by_cls.values():
        rng.shuffle(lst)
        n = max(1, round(len(lst) * ratio))
        va += lst[:n]
        tr += lst[n:]
    return tr, va


class ImgDataset(Dataset):
    def __init__(self, items, W, H, mean, std, train, hflip=False, landscape=True):
        self.items, self.W, self.H, self.train, self.landscape = items, W, H, train, landscape
        self.fill = tuple(int(round(m * 255)) for m in mean)
        aug = []
        if train:
            aug.append(T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.02))
            if hflip:
                aug.append(T.RandomHorizontalFlip())
        self.aug = T.Compose(aug)
        self.to_tensor = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        img = load_image(path, self.landscape)
        img = self.aug(img)
        img = letterbox(img, self.W, self.H, self.fill, rand_offset=self.train)
        return self.to_tensor(img), y, i


# ---------------------------------------------------------------- metrics
def metrics(cm):
    tp = np.diag(cm).astype(float)
    recall = tp / np.maximum(cm.sum(1), 1)
    precision = tp / np.maximum(cm.sum(0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return dict(acc=tp.sum() / max(cm.sum(), 1), macro_f1=f1.mean(), recall=recall, precision=precision)


@torch.no_grad()
def evaluate(model, loader, n_cls, device, amp_dtype):
    model.eval()
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    loss_sum, n = 0.0, 0
    rows = []
    ce = nn.CrossEntropyLoss(reduction="sum")
    for x, y, idx in tqdm(loader, desc="val", leave=False):
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(x)
        logits = logits.float()
        loss_sum += ce(logits, y).item()
        n += len(y)
        prob = logits.softmax(1).cpu().numpy()
        pred = prob.argmax(1)
        for t, p in zip(y.cpu().numpy(), pred):
            cm[t, p] += 1
        rows += [(int(i), int(t), int(p), pr) for i, t, p, pr in zip(idx, y.cpu().numpy(), pred, prob)]
    m = metrics(cm)
    m["loss"] = loss_sum / max(n, 1)
    return m, cm, rows


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder containing train/ (and optionally val/)")
    ap.add_argument("--weights-dir", required=True, help="folder with model.safetensors + config.json")
    ap.add_argument("--out", default="runs/convnext_cls")
    ap.add_argument("--img-size", type=int, nargs=2, default=[448, 288], metavar=("W", "H"),
                    help="input width height, both multiples of 32 (default 448 288 ~ ID card ratio)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--drop-path", type=float, default=0.1)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--balance", action="store_true", help="class-weighted loss (inverse frequency)")
    ap.add_argument("--hflip", action="store_true", help="random horizontal flip (off: mirrored text)")
    ap.add_argument("--no-landscape", action="store_true", help="do not rotate portrait images to landscape")
    ap.add_argument("--val-ratio", type=float, default=0.15, help="used only when <data>/val does not exist")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--amp", choices=["bf16", "fp16", "off"], default="bf16")
    ap.add_argument("--patience", type=int, default=0, help="early stop after N epochs without improvement (0=off)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    W, H = args.img_size
    if W % 32 or H % 32:
        raise SystemExit(f"--img-size {W} {H}: both must be multiples of 32")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "off": None}[args.amp]
    if device.type != "cuda" or (amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported()):
        amp_dtype = torch.float16 if device.type == "cuda" and args.amp != "off" else None
    print(f"[env] device={device} amp={amp_dtype}")

    # data
    data = Path(args.data)
    train_items, classes = scan_split(data / "train")
    if (data / "val").is_dir():
        val_items, _ = scan_split(data / "val", classes)
    else:
        train_items, val_items = stratified_split(train_items, args.val_ratio, args.seed)
        print(f"[data] no val/ folder: held out {args.val_ratio:.0%} of train")
    n_cls = len(classes)
    if n_cls < 2:
        raise SystemExit(f"need >= 2 class folders in {data / 'train'}, found {classes}")
    for name, items in (("train", train_items), ("val", val_items)):
        cnt = Counter(y for _, y in items)
        print(f"[data] {name}: {len(items)} images | " + ", ".join(f"{classes[c]}={cnt[c]}" for c in range(n_cls)))

    # model (way 1A)
    model, model_name = build_pretrained(args.weights_dir, n_cls, args.drop_path)
    mean, std = norm_stats(model)
    model = model.to(device).to(memory_format=torch.channels_last)

    landscape = not args.no_landscape
    ds_tr = ImgDataset(train_items, W, H, mean, std, train=True, hflip=args.hflip, landscape=landscape)
    ds_va = ImgDataset(val_items, W, H, mean, std, train=False, landscape=landscape)
    dl_kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    dl_tr = DataLoader(ds_tr, args.batch_size, shuffle=True, drop_last=len(ds_tr) > args.batch_size, **dl_kw)
    dl_va = DataLoader(ds_va, args.batch_size * 2, shuffle=False, **dl_kw)

    # loss / optim / schedule
    weight = None
    if args.balance:
        cnt = Counter(y for _, y in train_items)
        w = torch.tensor([len(train_items) / (n_cls * max(cnt[c], 1)) for c in range(n_cls)], dtype=torch.float)
        weight = w.to(device)
        print("[loss] class weights:", {classes[c]: round(float(w[c]), 3) for c in range(n_cls)})
    crit = nn.CrossEntropyLoss(weight=weight, label_smoothing=args.label_smoothing)

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim <= 1 or n.endswith(".gamma") else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    total = args.epochs * len(dl_tr)
    warm = int(args.warmup_epochs * len(dl_tr))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    use_scaler = amp_dtype == torch.float16
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    except (AttributeError, TypeError):  # torch < 2.3
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    meta = dict(model_name=model_name, classes=classes, img_size=[W, H], mean=mean, std=std, landscape=landscape)
    hist_f = open(out / "history.csv", "w", newline="")
    hist = csv.writer(hist_f)
    hist.writerow(["epoch", "train_loss", "val_loss", "val_acc", "val_macro_f1"]
                  + [f"recall_{c}" for c in classes] + ["lr", "sec"])
    best, bad = -1.0, 0

    for ep in range(1, args.epochs + 1):
        model.train()
        t0, loss_sum, n = time.time(), 0.0, 0
        for x, y, _ in tqdm(dl_tr, desc=f"ep {ep}/{args.epochs}", leave=False):
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = crit(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(y)
            n += len(y)

        m, cm, rows = evaluate(model, dl_va, n_cls, device, amp_dtype)
        sec = time.time() - t0
        lr = opt.param_groups[0]["lr"]
        hist.writerow([ep, f"{loss_sum / n:.4f}", f"{m['loss']:.4f}", f"{m['acc']:.4f}", f"{m['macro_f1']:.4f}"]
                      + [f"{r:.4f}" for r in m["recall"]] + [f"{lr:.2e}", f"{sec:.0f}"])
        hist_f.flush()
        rec = " ".join(f"{c}={r:.3f}" for c, r in zip(classes, m["recall"]))
        print(f"ep {ep:3d} | train_loss {loss_sum / n:.4f} | val_loss {m['loss']:.4f} acc {m['acc']:.4f} "
              f"F1 {m['macro_f1']:.4f} | recall {rec} | {sec:.0f}s")

        ckpt = dict(meta, state_dict=model.state_dict(), epoch=ep, val=dict(acc=float(m["acc"]),
                                                                              macro_f1=float(m["macro_f1"])))
        torch.save(ckpt, out / "last.pt")
        if m["macro_f1"] > best:
            best, bad = m["macro_f1"], 0
            torch.save(ckpt, out / "best.pt")
            with open(out / "val_pred_best.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["path", "label", "pred"] + [f"p_{c}" for c in classes])
                for i, t, p, pr in rows:
                    w.writerow([val_items[i][0], classes[t], classes[p]] + [f"{v:.4f}" for v in pr])
            print(f"         * best (macro-F1 {best:.4f}) saved | confusion (rows=true, cols=pred, {classes}):")
            for c, r in zip(classes, cm):
                print(f"           {c:>12s} {r.tolist()}")
        else:
            bad += 1
            if args.patience and bad >= args.patience:
                print(f"[early stop] no improvement for {bad} epochs")
                break

    hist_f.close()
    print(f"\nDone. best val macro-F1 {best:.4f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
