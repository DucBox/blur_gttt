#!/usr/bin/env python3
"""Build the OK / NOK blur training set from a folder of sharp ID-card images.

Every input image is used exactly once, as one of
    orig     kept as is                                   -> OK
    aug_ok   ONE augmentation drawn inside an OK band     -> OK
    aug_nok  ONE augmentation drawn inside a NOK band     -> NOK
The split is done per document type (CC / CCCD x front / back) so every type gets the same ratio:
    --nok-share 0.55     share of the images that become NOK            (default: OK 45 : NOK 55)
    --aug-ok-share 0.5   share of the OK images that are augmented      (default: 22.5% orig + 22.5% aug OK)
    --nok-l3-share 0.4   share of the NOK images drawn from L3          (rest from L2, next to the OK/NOK border)
The blur cause of an augmented image follows BUILD_MIX in blur_augment.py (same mix for OK and NOK, so the cause
never predicts the label): defocus 40, wrong focus point 15, gaussian 10, motion 8, shake 8, low light 8,
low resolution 6, zoom 5 (%). Bands, OK/NOK split and kernels are the ones of blur_augment.py.
Originals are re-saved through the same JPEG encoder as the augmented images, so re-encoding is not a label cue.

Card geometry: blur sizes are fractions of the card width and the wrong-focus blur is laid out on the card, so
the card position is read from the OCR export when one is given (--ocr-root): an image
    <in-dir>/.../pair_<id>_<side>_<name>.jpg   is looked up as   <ocr-root>/pair_<id>/<side>_<name>.jpg.json
and any other name as <ocr-root>/**/<file name>.json. Without OCR (or when it is missing for an image) the whole
image is taken as the card and the document type is UNKNOWN; this is fine for card-cropped images, but sizes come
out slightly too strong when the card fills only part of the frame.

Usage:
    python blur_build_dataset.py --in-dir data/sharp_all --ocr-root data/export_4788/ocr --out-dir data/blur_train
    python blur_build_dataset.py --in-dir <folder> --out-dir <out> --dry-run      # only print the plan
Outputs:
    <out-dir>/OK/<DOCUMENT>/<name>.jpg, <out-dir>/NOK/<DOCUMENT>/<name>.jpg
    <out-dir>/manifest.csv   one row per image: source, document, label, role, blur, level, t, params
Tested with albumentations 1.4.18.
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blur_augment import (BUILD_MIX, CARD_LEVELS, FOCUS_LEVELS, apply_blur, card_geometry, draw,  # noqa: E402
                          focus_blur, focus_config, level_label, shake_path)

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------- inputs

def ocr_index(ocr_root):
    """file name of the image -> OCR json path, for names that do not follow pair_<id>_<side>_<name>."""
    idx = {}
    if ocr_root:
        for j in Path(ocr_root).rglob("*.json"):
            idx.setdefault(j.name[:-5], j)
    return idx


def find_ocr(img_path, ocr_root, idx):
    if not ocr_root:
        return None
    parts = img_path.stem.split("_", 2)
    if parts[0] == "pair" and len(parts) == 3:
        j = Path(ocr_root) / ("pair_" + parts[1]) / (parts[2] + img_path.suffix + ".json")
        if j.exists():
            return j
    return idx.get(img_path.name)


def card_info(img_path, ocr_root, idx):
    """(document, info with card_location + card_size, source of the geometry)."""
    j = find_ocr(img_path, ocr_root, idx)
    if j is not None:
        try:
            info = (json.loads(j.read_text(encoding="utf-8")).get("information") or [{}])[0]
            if info.get("card_location") and info.get("card_size"):
                return info.get("document") or "UNKNOWN", info, "ocr"
        except (ValueError, OSError):
            pass
    h, w = cv2.imread(str(img_path), cv2.IMREAD_REDUCED_GRAYSCALE_2).shape[:2]
    w, h = 2 * w, 2 * h
    return "UNKNOWN", {"card_location": [[0, 0], [w, 0], [w, h], [0, h]], "card_size": [w, h]}, "whole_image"


# ---------------------------------------------------------------- plan

def plan(items, a, rng):
    """Assign role, blur cause, level and value to every image (in the main process, so it is reproducible)."""
    kinds = list(BUILD_MIX)
    weights = np.array([BUILD_MIX[k] for k in kinds], float)
    weights /= weights.sum()
    by_doc = defaultdict(list)
    for it in items:
        by_doc[it["document"]].append(it)
    jobs = []
    for doc in sorted(by_doc):
        group = [by_doc[doc][i] for i in rng.permutation(len(by_doc[doc]))]
        n = len(group)
        n_nok = int(round(n * a.nok_share))
        n_aug_ok = int(round((n - n_nok) * a.aug_ok_share))
        roles = ["aug_nok"] * n_nok + ["aug_ok"] * n_aug_ok + ["orig"] * (n - n_nok - n_aug_ok)
        for it, role in zip(group, roles):
            job = {**it, "role": role, "label": "NOK" if role == "aug_nok" else "OK",
                   "blur": "", "level": "", "band": None, "t": None, "seed": int(rng.integers(1 << 31))}
            if role != "orig":
                kind = str(rng.choice(kinds, p=weights))
                levels = FOCUS_LEVELS if kind == "focus" else CARD_LEVELS[kind]
                cand = [(lb, b) for lb, b in levels if level_label(lb) == job["label"]]
                p = np.ones(len(cand))
                if job["label"] == "NOK" and len(cand) > 1:
                    p = np.array([a.nok_l3_share if lb == "L3" else (1 - a.nok_l3_share) / (len(cand) - 1)
                                  for lb, _ in cand])
                level, band = cand[int(rng.choice(len(cand), p=p / p.sum()))]
                job.update(blur=kind, level=level, band=band, t=float(rng.uniform()))
            jobs.append(job)
    return jobs


# ---------------------------------------------------------------- render

def render(job):
    try:
        bgr = cv2.imread(job["path"], cv2.IMREAD_COLOR)
        if bgr is None:
            return {**job, "error": "unreadable"}
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        info = job["info"]
        H, cw, quad = card_geometry(info)
        out, prm = img, {}
        if job["role"] != "orig":
            rng = np.random.default_rng(job["seed"])
            v = draw(job["band"], job["t"])
            if job["blur"] == "focus":
                out, prm = focus_blur(img, v["r"], cw, H, quad, info["card_size"], focus_config(rng, info["card_size"]))
                prm.pop("focus_line_px", None)
            else:
                seed = int(rng.integers(1 << 30))
                shared = {"angle": float(rng.uniform(0, 180)), "seed": seed,
                          "path": shake_path(np.random.default_rng(seed))}
                out, prm = apply_blur(job["blur"], img, v, cw, shared)
        f = Path(job["out"])
        f.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(f), cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        return {**job, "card_width_px": round(cw), "params": prm, "error": ""}
    except Exception as e:  # keep going, report at the end
        return {**job, "error": "%s: %s" % (type(e).__name__, e)}


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", required=True, type=Path, help="folder of sharp card images (searched recursively)")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--ocr-root", type=Path, help="OCR export with card_location / card_size / document (recommended)")
    ap.add_argument("--nok-share", type=float, default=0.55)
    ap.add_argument("--aug-ok-share", type=float, default=0.5)
    ap.add_argument("--nok-l3-share", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    a = ap.parse_args()

    paths = sorted(p for p in a.in_dir.rglob("*") if p.suffix.lower() in EXTS and not p.name.startswith("."))
    if not paths:
        sys.exit("no images in %s" % a.in_dir)
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, **_):
            return x

    idx = ocr_index(a.ocr_root)
    items, used_names = [], Counter()
    for p in tqdm(paths, desc="read OCR", unit="img"):
        doc, info, geo = card_info(p, a.ocr_root, idx)
        rel = p.relative_to(a.in_dir)
        stem = "__".join(rel.with_suffix("").parts)      # unique even with sub-folders
        items.append({"path": str(p), "source": str(rel), "document": doc, "info": info, "geometry": geo,
                      "stem": stem})
    rng = np.random.default_rng(a.seed)
    jobs = plan(items, a, rng)
    for j in jobs:
        j["out"] = str(a.out_dir / j["label"] / j["document"] / (j["stem"] + ".jpg"))

    print("\n%d images from %s (card geometry: %s)" % (
        len(jobs), a.in_dir, ", ".join("%s %d" % kv for kv in Counter(j["geometry"] for j in jobs).items())),
        file=sys.stderr)
    print("  %-16s %6s | %5s %5s %7s | %5s" % ("document", "n", "orig", "augOK", "OK", "NOK"), file=sys.stderr)
    for doc in sorted({j["document"] for j in jobs}) + ["(all)"]:
        js = [j for j in jobs if doc == "(all)" or j["document"] == doc]
        c = Counter(j["role"] for j in js)
        print("  %-16s %6d | %5d %5d %7s | %5d" % (doc, len(js), c["orig"], c["aug_ok"],
                                                   "%d %.0f%%" % (c["orig"] + c["aug_ok"],
                                                                  100.0 * (c["orig"] + c["aug_ok"]) / len(js)),
                                                   c["aug_nok"]), file=sys.stderr)
    aug = [j for j in jobs if j["role"] != "orig"]
    print("  augmented by cause:", file=sys.stderr)
    for k in BUILD_MIX:
        ok = sum(j["blur"] == k and j["label"] == "OK" for j in aug)
        nok = sum(j["blur"] == k and j["label"] == "NOK" for j in aug)
        lv = Counter(j["level"] for j in aug if j["blur"] == k)
        print("    %-9s %5d (%4.1f%%)  OK %4d  NOK %4d   %s" % (
            k, ok + nok, 100.0 * (ok + nok) / max(len(aug), 1), ok, nok,
            " ".join("%s:%d" % kv for kv in sorted(lv.items()))), file=sys.stderr)
    if a.dry_run:
        return

    a.out_dir.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as pool:
        done = list(tqdm(pool.imap_unordered(render, jobs, chunksize=4), total=len(jobs), desc="render", unit="img"))

    cols = ["source", "document", "geometry", "card_width_px", "label", "role", "blur", "level", "band", "t",
            "params", "output", "error"]
    with (a.out_dir / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        for j in sorted(done, key=lambda j: j["source"]):
            w.writerow({"source": j["source"], "document": j["document"], "geometry": j["geometry"],
                        "card_width_px": j.get("card_width_px", ""), "label": j["label"], "role": j["role"],
                        "blur": j["blur"], "level": j["level"], "band": json.dumps(j["band"]) if j["band"] else "",
                        "t": "" if j["t"] is None else round(j["t"], 3), "params": json.dumps(j.get("params", {})),
                        "output": j["out"] if not j["error"] else "", "error": j["error"]})
    bad = [j for j in done if j["error"]]
    print("\n%d written -> %s, %d failed%s" % (len(done) - len(bad), a.out_dir, len(bad),
                                               " (see the error column of manifest.csv)" if bad else ""),
          file=sys.stderr)


if __name__ == "__main__":
    main()
