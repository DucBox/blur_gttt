#!/usr/bin/env python3
"""Real labelled photos -> production card cut, once, for train.py (real train / val / test).

Input: the real set index labels.csv (one row per image; `file` relative to the csv's folder):
    file, set (train/val/test), ls_label, slug (ro_net/mo_doc_ro/mo_doc_kho/rat_mo), doc, label (OK/NOK),
    group (easy/hard), was_wrong
Output: <out>/<same relative path>.png (lossless card, cut exactly like production) + <out>/labels.csv with the same
columns (`file` now points at the card, `source` = original photo). Photos production would reject (no OCR json,
no card, card too small) are listed in <out>/cut_log.csv and left out of labels.csv.

OCR lookup (common.find_ocr_json): pair_100000_2_back.jpg -> <ocr>/pair_100000/2_back.jpg.json,
pair_45326_1_t6r2a1x8g1x1x5n9.jpg -> <ocr>/pair_45326/1_t6r2a1x8g1x1x5n9.jpg.json.

build_data.py runs this as its `real` stage (config data.real.labels / ocr_root -> data.real.cards); this script
is the same cut by hand. Cards already in --out are kept unless --overwrite.

Usage:
    python prepare_real.py --labels build_blur_dataset/real_dataset/labels.csv \\
        --ocr-root build_blur_dataset/test_dataset/ocr --out build_blur_dataset/real_cards
"""

import argparse
import csv
import os
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from build_data import _init, cut_one

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kw):
        return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, required=True, help="real set labels.csv (file relative to its folder)")
    ap.add_argument("--ocr-root", type=Path, required=True, help="OCR export: <root>/pair_<id>/<side>_<name>.json")
    ap.add_argument("--out", type=Path, required=True, help="output folder (cards + labels.csv + cut_log.csv)")
    ap.add_argument("--workers", type=int, default=0, help="processes (default: cores - 1)")
    ap.add_argument("--overwrite", action="store_true", help="re-cut cards that already exist")
    a = ap.parse_args()
    prepare(a.labels, a.ocr_root, a.out, a.workers, a.overwrite)


def prepare(labels, ocr_root, out, workers=0, overwrite=False):
    """Cut every photo of `labels` into <out>/<same path>.png (cards already there are kept unless overwrite).
    Returns the path of <out>/labels.csv (rows of the cut cards only)."""
    labels, ocr_root = Path(labels), Path(ocr_root)
    src_root = labels.resolve().parent
    out = Path(out).resolve()
    if out == src_root:
        raise SystemExit("the cards folder must differ from the labels.csv folder")
    if not ocr_root.is_dir():
        raise SystemExit(f"OCR folder not found: {ocr_root}")
    with open(labels, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or "file" not in rows[0]:
        raise SystemExit(f"{labels}: no rows or no `file` column")

    jobs, done = [], {}
    for r in rows:
        img = src_root / r["file"]
        dst = out / Path(r["file"]).with_suffix(".png")
        if dst.exists() and not overwrite:
            done[str(img)] = (str(img), str(dst), "ok", "", "", "")
        else:
            jobs.append((str(img), str(img), str(dst), str(ocr_root)))
    out.mkdir(parents=True, exist_ok=True)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    res = dict(done)
    if jobs:
        with Pool(workers, initializer=_init) as pool:
            for row in tqdm(pool.imap_unordered(cut_one, jobs, chunksize=8), total=len(jobs), desc="cut"):
                res[row[0]] = row

    stats, kept = Counter(), []
    with open(out / "cut_log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["src", "out", "status", "card_w", "card_h", "card_type", "set", "slug", "doc"])
        for r in rows:
            img = str(src_root / r["file"])
            row = res[img]
            status = row[2] if not row[2].startswith("ocr_ambiguous") else "ocr_ambiguous"
            stats[(r.get("set", ""), status)] += 1
            w.writerow(list(row) + [r.get("set", ""), r.get("slug", ""), r.get("doc", "")])
            if row[2] == "ok":
                kept.append(dict(r, file=str(Path(row[1]).relative_to(out)), source=img))

    cols = list(rows[0].keys()) + ["source"]
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(kept)

    print(f"[real] {len(rows)} photos -> {len(kept)} cards in {out} ({len(done)} already cut, {len(jobs)} cut now)")
    for s in sorted({k[0] for k in stats}):
        print(f"  {s or '-':6s} " + ", ".join(f"{st}={n}" for (ss, st), n in sorted(stats.items()) if ss == s))
    return out / "labels.csv"


if __name__ == "__main__":
    main()
