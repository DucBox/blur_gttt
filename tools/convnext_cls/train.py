#!/usr/bin/env python3
"""Fine-tune a timm ConvNeXt (offline weights) as the production blur classifier.

Data, with data.real.labels set (default):
    train = synthetic cards <data.root>/<class>/**.png (build_data.py cards/, no split; a split.py folder works too:
            its train/ is used, its val/ ignored) + real train cards (data.real.train_variant)
    val   = real val cards (data.real.val_variant): model selection (best.pt = best val macro-F1)
    test  = real test cards: best.pt is scored on them once at the end (test_pred.csv, test_report.txt)
    Real set = raw photos + labels.csv (file, set, slug, doc, label, group, was_wrong) + OCR export, cut like
    production by build_data.py (stage real) into data.real.cards; train.py reads <data.real.cards>/labels.csv.
    With data.real.ocr_root null, data.real.labels must already point at cards.
    Variants: merge = all 4 slugs (OK = ro_net + mo_doc_ro, NOK = mo_doc_kho + rat_mo), easy = ro_net + rat_mo,
    hard = mo_doc_ro + mo_doc_kho, none = no real image.
With data.real.labels null (old layout, split.py): <data.root>/train/<class>/** and <data.root>/val/<class>/**.

Input pipeline = production: card BGR -> RGB -> [train: colour cast / gamma / jitter on uint8] -> ScriptTransform
(Resize((H, W), bilinear, antialias) on the uint8 tensor, then /255). The ImageNet normalisation is part of
the model (common.Normalized), so the exported engine takes exactly what the production pre-transform outputs.

Usage:
    python train.py --config configs/blur_576x352.yaml
    python train.py --config configs/blur_576x352.yaml --set train.epochs=1 data.root=/data/blur_cls
Outputs in train.out: best.pt (best val macro-F1), last.pt, history.csv, val_pred_best.csv, config.yaml,
and with real data: val_report_best.txt, test_pred.csv, test_report.txt (per slug / doc / group / was_wrong).
"""

import argparse
import csv
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from common import build_pretrained, list_images
from config import add_config_args, load_config
from prod import card_to_rgb, pre_transform_from_cfg

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kw):
        return x

cv2.setNumThreads(0)  # DataLoader workers already run in parallel


# ---------------------------------------------------------------- data
def scan_split(folder, classes):
    items = []
    for ci, c in enumerate(classes):
        d = Path(folder) / c
        if not d.is_dir():
            raise SystemExit(f"class folder missing: {d}")
        items += [(p, ci) for p in list_images(d)]
    return items


REAL_VARIANTS = {"merge": {"ro_net", "mo_doc_ro", "mo_doc_kho", "rat_mo"}, "easy": {"ro_net", "rat_mo"},
                 "hard": {"mo_doc_ro", "mo_doc_kho"}, "none": set()}
META_KEYS = ("slug", "doc", "group", "was_wrong")


def synthetic_items(root, classes):
    """build_data.py cards/ (<root>/<class>/...) or a split.py folder (<root>/train/<class>/...: train only)."""
    root = Path(root)
    if (root / classes[0]).is_dir():
        return scan_split(root, classes)
    if (root / "train" / classes[0]).is_dir():
        print(f"[data] {root} is a split folder: using its train/ only (val comes from the real set)")
        return scan_split(root / "train", classes)
    raise SystemExit(f"no synthetic cards in {root}: expected {root}/{classes[0]}/ (build_data.py cards/)")


def real_items(labels_csv, set_name, variant, classes):
    """Real cards of one set ('train' / 'val' / 'test') and variant -> (items, meta per item)."""
    if variant not in REAL_VARIANTS:
        raise SystemExit(f"unknown real variant {variant!r} (use {', '.join(REAL_VARIANTS)})")
    base = Path(labels_csv).resolve().parent
    cls = {"OK": 0, "NOK": 1}
    items, meta = [], []
    with open(labels_csv, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["set"] != set_name or r["slug"] not in REAL_VARIANTS[variant]:
                continue
            p = base / r["file"]
            if not p.exists():
                raise SystemExit(f"missing real card {p} (run prepare_real.py?)")
            items.append((p, cls[r["label"].strip().upper()]))
            meta.append({k: str(r.get(k, "")) for k in META_KEYS})
    return items, meta


def check_cards(items, n=12):
    """Real labels.csv must point at cut cards (production input), not raw photos: cards are ~1.58:1 landscape."""
    ratios = []
    for p, _ in items[:: max(1, len(items) // n)][:n]:
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is not None:
            ratios.append(im.shape[1] / im.shape[0])
    if ratios and not 1.4 < float(np.median(ratios)) < 1.8:
        print(f"[data] WARNING: real images have median w/h {np.median(ratios):.2f}, not a card (~1.58): "
              "are they raw photos? Cut them with prepare_real.py first")


def breakdown(rows, meta, classes):
    """Text report of one evaluation: overall confusion, NOK miss rate (FAR) and OK false-alarm rate (FRR),
    then accuracy per slug / doc / group / was_wrong."""
    lines = []
    tot = Counter((t, p) for _, t, p, _ in rows)
    n_nok = tot[(1, 0)] + tot[(1, 1)]
    n_ok = tot[(0, 0)] + tot[(0, 1)]
    lines.append(f"n={len(rows)} | confusion (rows=true, cols=pred, {classes}): "
                 f"[[{tot[(0, 0)]}, {tot[(0, 1)]}], [{tot[(1, 0)]}, {tot[(1, 1)]}]]")
    lines.append(f"FAR (NOK -> OK) {tot[(1, 0)]}/{n_nok} = {tot[(1, 0)] / max(n_nok, 1):.4f} | "
                 f"FRR (OK -> NOK) {tot[(0, 1)]}/{n_ok} = {tot[(0, 1)] / max(n_ok, 1):.4f}")
    for key in META_KEYS:
        cnt = Counter()
        for i, t, p, _ in rows:
            v = meta[i][key]
            cnt[(v, "n")] += 1
            cnt[(v, "ok")] += int(t == p)
        lines.append(f"by {key}:")
        for v in sorted({k[0] for k in cnt}):
            lines.append(f"  {v:>14s}  {cnt[(v, 'ok')]:5d}/{cnt[(v, 'n')]:<5d} acc {cnt[(v, 'ok')] / cnt[(v, 'n')]:.4f}")
    return "\n".join(lines)


def write_pred(path, rows, items, meta, classes):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "pred"] + [f"p_{c}" for c in classes] + (list(META_KEYS) if meta else []))
        for i, t, p, pr in rows:
            w.writerow([items[i][0], classes[t], classes[p]] + [f"{v:.4f}" for v in pr]
                       + ([meta[i][k] for k in META_KEYS] if meta else []))


def group_of(path, regex):
    """Identity of an image: first match of `regex` in its path (e.g. pair_12345), else the file stem.
    An original and its synthetic blurs (and front/back) must stay on the same side of the split."""
    m = re.search(regex, str(path)) if regex else None
    return m.group(0) if m else Path(path).stem


class CardDataset(Dataset):
    def __init__(self, items, input_cfg, aug_cfg=None, train=False):
        self.items, self.train = items, train
        self.pre = pre_transform_from_cfg(input_cfg)
        aug_cfg = aug_cfg or {}
        j = float(aug_cfg.get("jitter", 0)) if train else 0.0
        # brightness x contrast scale edge strength multiplicatively: keep it mild (0.25 each made ~14% of
        # sharp cards lose >40% of their Laplacian energy, as much as a light blur)
        self.jitter = T.ColorJitter(brightness=j, contrast=j, saturation=j) if j > 0 else None
        self.hflip = train and bool(aug_cfg.get("hflip", False))
        # Photometric augments that keep the blur label (measured 2026-12-02 on sharp and L1-max cards: they move
        # the Laplacian energy / edge slope by < half the L1 max -> L2 min step). Linear brightness, contrast and
        # washout are left out: +-10% already moves those cues more than that.
        cc, gm = aug_cfg.get("color_cast") or {}, aug_cfg.get("gamma") or {}
        self.cast_p, self.cast_max = (float(cc.get("p", 0)), float(cc.get("max", 0))) if train else (0.0, 0.0)
        self.gamma_p = float(gm.get("p", 0)) if train else 0.0
        self.gamma_range = tuple(gm.get("range", (1.0, 1.0)))

    def photometric(self, rgb):
        """Colour cast (per-channel gain: R, B in 1 +- max, G in 1 +- max/2) and gamma (log-uniform in range),
        applied together as one per-channel LUT on the uint8 RGB card."""
        gains, g = np.ones(3), 1.0
        if self.cast_p > 0 and random.random() < self.cast_p:
            m = self.cast_max
            gains = np.array([random.uniform(1 - m, 1 + m), random.uniform(1 - m / 2, 1 + m / 2), random.uniform(1 - m, 1 + m)])
        if self.gamma_p > 0 and random.random() < self.gamma_p:
            lo, hi = self.gamma_range
            g = math.exp(random.uniform(math.log(lo), math.log(hi)))
        if g == 1.0 and np.all(gains == 1):
            return rgb
        x = (np.arange(256) / 255.0) ** g * 255.0
        lut = np.clip(np.stack([x * k for k in gains], 1), 0, 255).astype(np.uint8).reshape(256, 1, 3)
        return cv2.LUT(rgb, lut)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"cannot read {path}")
        rgb = card_to_rgb(bgr)                              # HWC uint8 RGB, = blur-detection-pre output
        if self.cast_p > 0 or self.gamma_p > 0:
            rgb = self.photometric(np.ascontiguousarray(rgb))
        img = torch.from_numpy(rgb)
        if self.jitter is not None or self.hflip:
            chw = img.permute(2, 0, 1)
            if self.jitter is not None:
                chw = self.jitter(chw)
            if self.hflip and random.random() < 0.5:
                chw = chw.flip(-1)
            img = chw.permute(1, 2, 0).contiguous()
        return self.pre(img), y, i                          # = pre-transform output, float CHW [0, 1]


# ---------------------------------------------------------------- metrics
def metrics(cm):
    tp = np.diag(cm).astype(float)
    recall = tp / np.maximum(cm.sum(1), 1)
    precision = tp / np.maximum(cm.sum(0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return dict(acc=tp.sum() / max(cm.sum(), 1), macro_f1=f1.mean(), recall=recall, precision=precision)


@torch.no_grad()
def evaluate(net, loader, n_cls, device, amp_dtype):
    net.eval()
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    loss_sum, n, rows = 0.0, 0, []
    ce = nn.CrossEntropyLoss(reduction="sum")
    for x, y, idx in tqdm(loader, desc="val", leave=False):
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = net(x)
        logits = logits.float()
        loss_sum += ce(logits, y).item()
        n += len(y)
        prob = logits.softmax(1).cpu().numpy()
        pred = prob.argmax(1)
        yt = y.cpu().numpy()
        np.add.at(cm, (yt, pred), 1)
        rows += [(int(i), int(t), int(p), pr) for i, t, p, pr in zip(idx, yt, pred, prob)]
    m = metrics(cm)
    m["loss"] = loss_sum / max(n, 1)
    return m, cm, rows


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    dc, ic, tc = cfg["data"], cfg["input"], cfg["train"]

    random.seed(tc["seed"])
    np.random.seed(tc["seed"])
    torch.manual_seed(tc["seed"])
    out = Path(tc["out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "off": None}[tc["amp"]]
    if device.type != "cuda":
        amp_dtype = None
    elif amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        amp_dtype = torch.float16
    print(f"[env] device={device} amp={amp_dtype} | input {ic['width']}x{ic['height']} "
          f"{ic.get('interpolation', 'bilinear')} antialias={ic.get('antialias', True)}")

    # data
    classes = list(dc["classes"])
    n_cls = len(classes)
    root = Path(dc["root"])
    rc = dc.get("real") or {}
    val_meta = test_items = test_meta = None
    if rc.get("labels"):
        if n_cls != 2:
            raise SystemExit("the real set is OK / NOK: data.classes must have 2 classes")
        if rc.get("ocr_root"):               # raw photos: cut by build_data.py (stage real) into real.cards
            cut = Path(rc["cards"]) / "labels.csv"
            if not cut.exists():
                raise SystemExit(f"{cut} missing: cut the real set first with "
                                 f"python build_data.py --config <this config> --stages real")
            rc = dict(rc, labels=str(cut))
        syn = synthetic_items(root, classes) if rc.get("synthetic", True) else []
        real_tr, _ = real_items(rc["labels"], "train", rc.get("train_variant", "merge"), classes)
        val_items, val_meta = real_items(rc["labels"], "val", rc.get("val_variant", "merge"), classes)
        if rc.get("test", True):
            test_items, test_meta = real_items(rc["labels"], "test", rc.get("test_variant", "merge"), classes)
        check_cards(val_items)
        rep = max(int(rc.get("train_repeat", 1)), 0)
        train_items = syn + real_tr * rep
        print(f"[data] train = synthetic {len(syn)} ({root}) + real train {len(real_tr)} x{rep} "
              f"({rc.get('train_variant', 'merge')}) | val = real val ({rc.get('val_variant', 'merge')}) | "
              f"test = real test ({rc.get('test_variant', 'merge') if test_items is not None else 'off'})")
    else:
        if not (root / "train").is_dir() or not (root / "val").is_dir():
            raise SystemExit(f"{root}/train and {root}/val are required: run split.py first "
                             "(or set data.real.labels)")
        train_items = scan_split(root / "train", classes)
        val_items = scan_split(root / "val", classes)
        regex = dc.get("group_regex")
        shared = {group_of(p, regex) for p, _ in val_items} & {group_of(p, regex) for p, _ in train_items}
        if shared:
            print(f"[data] WARNING: {len(shared)} identities in both train/ and val/ (e.g. {sorted(shared)[:3]})")
    print(f"[data] class index: {dict(enumerate(classes))} (production post reads index 1 as the blur score)")
    for name, items in (("train", train_items), ("val", val_items), ("test", test_items or [])):
        cnt = Counter(y for _, y in items)
        print(f"[data] {name}: {len(items)} images | " + ", ".join(f"{i}:{classes[i]}={cnt[i]}" for i in range(n_cls)))
    if not val_items:
        raise SystemExit("empty validation set")
    if not train_items:
        raise SystemExit("empty training set")

    # model
    net, model_name = build_pretrained(cfg["model"]["weights_dir"], n_cls, cfg["model"].get("drop_path", 0.0))
    net = net.to(device).to(memory_format=torch.channels_last)

    ds_tr = CardDataset(train_items, ic, cfg.get("augment"), train=True)
    ds_va = CardDataset(val_items, ic, train=False)
    kw = dict(num_workers=tc["workers"], pin_memory=device.type == "cuda", persistent_workers=tc["workers"] > 0)
    dl_tr = DataLoader(ds_tr, tc["batch_size"], shuffle=True, drop_last=len(ds_tr) > tc["batch_size"], **kw)
    dl_va = DataLoader(ds_va, tc["batch_size"] * 2, shuffle=False, **kw)

    # loss / optim / schedule
    weight = None
    if tc.get("balance"):
        cnt = Counter(y for _, y in train_items)
        w = torch.tensor([len(train_items) / (n_cls * max(cnt[c], 1)) for c in range(n_cls)], dtype=torch.float)
        weight = w.to(device)
        print("[loss] class weights:", {classes[c]: round(float(w[c]), 3) for c in range(n_cls)})
    crit = nn.CrossEntropyLoss(weight=weight, label_smoothing=tc["label_smoothing"])

    decay, no_decay = [], []
    for n_, p in net.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tc["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}], lr=tc["lr"])
    total = tc["epochs"] * len(dl_tr)
    warm = int(tc["warmup_epochs"] * len(dl_tr))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    use_scaler = amp_dtype == torch.float16
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    except (AttributeError, TypeError):  # torch < 2.3
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    meta = dict(model_name=model_name, classes=classes, input=ic, mean=net.mean.flatten().tolist(),
                std=net.std.flatten().tolist(), config=cfg)
    hist_f = open(out / "history.csv", "w", newline="")
    hist = csv.writer(hist_f)
    hist.writerow(["epoch", "train_loss", "val_loss", "val_acc", "val_macro_f1"]
                  + [f"recall_{c}" for c in classes] + [f"precision_{c}" for c in classes] + ["lr", "sec"])
    best, bad = -1.0, 0

    for ep in range(1, tc["epochs"] + 1):
        net.train()
        t0, loss_sum, n = time.time(), 0.0, 0
        for x, y, _ in tqdm(dl_tr, desc=f"ep {ep}/{tc['epochs']}", leave=False):
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = crit(net(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(y)
            n += len(y)

        m, cm, rows = evaluate(net, dl_va, n_cls, device, amp_dtype)
        sec = time.time() - t0
        lr = opt.param_groups[0]["lr"]
        hist.writerow([ep, f"{loss_sum / n:.4f}", f"{m['loss']:.4f}", f"{m['acc']:.4f}", f"{m['macro_f1']:.4f}"]
                      + [f"{r:.4f}" for r in m["recall"]] + [f"{r:.4f}" for r in m["precision"]]
                      + [f"{lr:.2e}", f"{sec:.0f}"])
        hist_f.flush()
        rec = " ".join(f"{c}={r:.3f}" for c, r in zip(classes, m["recall"]))
        print(f"ep {ep:3d} | train_loss {loss_sum / n:.4f} | val_loss {m['loss']:.4f} acc {m['acc']:.4f} "
              f"F1 {m['macro_f1']:.4f} | recall {rec} | {sec:.0f}s")

        ckpt = dict(meta, state_dict=net.state_dict(), epoch=ep,
                    val=dict(acc=float(m["acc"]), macro_f1=float(m["macro_f1"])))
        torch.save(ckpt, out / "last.pt")
        if m["macro_f1"] > best:
            best, bad = m["macro_f1"], 0
            torch.save(ckpt, out / "best.pt")
            write_pred(out / "val_pred_best.csv", rows, val_items, val_meta, classes)
            print(f"         * best (macro-F1 {best:.4f}) saved | confusion (rows=true, cols=pred, {classes}):")
            for c, r in zip(classes, cm):
                print(f"           {c:>12s} {r.tolist()}")
            if val_meta is not None:
                rep_txt = breakdown(rows, val_meta, classes)
                (out / "val_report_best.txt").write_text(f"epoch {ep}\n{rep_txt}\n")
                print("         " + rep_txt.splitlines()[1])
        else:
            bad += 1
            if tc.get("patience") and bad >= tc["patience"]:
                print(f"[early stop] no improvement for {bad} epochs")
                break

    hist_f.close()
    print(f"\nDone. best val macro-F1 {best:.4f} -> {out / 'best.pt'}")

    if test_items:
        ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
        net.load_state_dict(ck["state_dict"])
        dl_te = DataLoader(CardDataset(test_items, ic, train=False), tc["batch_size"] * 2, shuffle=False, **kw)
        m, cm, rows = evaluate(net, dl_te, n_cls, device, amp_dtype)
        write_pred(out / "test_pred.csv", rows, test_items, test_meta, classes)
        rep_txt = (f"best.pt epoch {ck['epoch']} | test acc {m['acc']:.4f} macro-F1 {m['macro_f1']:.4f}\n"
                   + breakdown(rows, test_meta, classes))
        (out / "test_report.txt").write_text(rep_txt + "\n")
        print(f"\n[test] real test set:\n{rep_txt}")


if __name__ == "__main__":
    main()
