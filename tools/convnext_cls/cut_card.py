#!/usr/bin/env python3
"""Cut ID cards out of raw photos exactly like production (idcard-quality-cut-card), to build training data.

Each image is matched to its OCR json (card_location, card_size, card_angle), warped to card_size with
cv2.warpPerspective (INTER_LINEAR) and rotated by card_angle - the same code as the Triton model (prod.py).
Blurred images from blur_augment.py keep the geometry of their source, so the source's OCR json is used.

Cards are written as PNG (lossless): in production the card array goes to the blur model without any
re-encoding, so saving JPEG here would add compression the model never sees at inference.
The relative path under --src is kept (so 'pair_<id>' stays in the path for the identity-grouped split).

Usage:
    # sharp class: the raw sources
    python cut_card.py --src data/sharp_src --ocr-root data/export_4788/ocr --out data/blur_cls/train/sharp
    # blur class: synthetic blurs (whole-card blur and wrong-focus-point blur)
    python cut_card.py --src data/blur_aug --glob "*/*/card/*.jpg" --ocr-root data/export_4788/ocr \\
        --out data/blur_cls/train/blur
    python cut_card.py --src data/blur_aug --glob "*/*/focus/*.jpg" --ocr-root data/export_4788/ocr \\
        --out data/blur_cls/train/blur
Writes <out>/cut_card_log.csv (one row per input: status, card size, card type).
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2

from common import find_ocr_json, list_images
from prod import cut_card

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kw):
        return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder of raw photos (or blur_augment.py outputs)")
    ap.add_argument("--glob", default="**/*", help="pattern under --src (default: all images, recursive)")
    ap.add_argument("--ocr-root", required=True, help="OCR export root: <root>/pair_<id>/<side>_<name>.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    paths = list_images(src, args.glob)
    if not paths:
        raise SystemExit(f"no images in {src} matching {args.glob}")
    out.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    with open(out / "cut_card_log.csv", "a", newline="") as f:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(["src", "out", "status", "card_w", "card_h", "card_type"])
        for p in tqdm(paths, desc="cut"):
            try:
                js = find_ocr_json(p, args.ocr_root)
            except LookupError as e:
                stats["ocr_ambiguous"] += 1
                w.writerow([p, "", f"ocr_ambiguous: {e}", "", "", ""])
                continue
            if js is None:
                stats["no_ocr_json"] += 1
                w.writerow([p, "", "no_ocr_json", "", "", ""])
                continue
            card, err, card_type = cut_card(p.read_bytes(), json.loads(js.read_text()))
            if card is None:
                stats[err] += 1
                w.writerow([p, "", err, "", "", card_type])
                continue
            dst = out / p.relative_to(src).with_suffix(".png")
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), card)
            stats["ok"] += 1
            w.writerow([p, dst, "ok", card.shape[1], card.shape[0], card_type])
    print(f"[cut_card] {len(paths)} images -> {out} | " + ", ".join(f"{k}={v}" for k, v in stats.most_common()))


if __name__ == "__main__":
    main()
