#!/usr/bin/env python3
"""Build the OK / NOK blur training set from a folder of sharp ID-card images.

Every input image is used exactly once, in one bucket (share of the whole set, BUILD_SHARES):
    orig   kept as is                                     -> OK    15 %
    L1     ONE augmentation inside an OK band (L1-, L1)   -> OK    30 %
    L2     ONE augmentation inside an L2 band             -> NOK   40 %
    L3     ONE augmentation inside an L3 band             -> NOK   15 %  (very blurry = easy, kept smaller)
The split is exact per document type (CC / CCCD x front / back). The blur cause follows BUILD_MIX (smear 20,
regional 24, defocus 18, low light 10, motion 7, shake 7, gaussian 6, low resolution 4, zoom 4 %), over L1 and over
L2 + L3 separately, so the cause never predicts the label. Optional, off by default: 'benign' (add benign=0.12 to a full
--mix list, OK bucket only): one soft
area on the stamp / signature / left fingerprint or both fingerprints (CCCD back) or the national header + title
(fronts), heavy in its core, with a gradient that reaches the personal text only capped (small text <= ~L1 min,
MRZ <= ~1.2 x L1 max, QR sharp or lightly touched): local_blur.BENIGN, label OK. Card-mode causes may carry a second, lighter cause
(GLOBAL_COMBO in blur_augment.py: defocus / gaussian + shake or motion 45 %, motion / shake + defocus 50 %, smear +
shake or motion 20 %, low light + shake 40 %); region has its own shake / motion combos (local_blur.COMBO_PROB). 'region' (local_blur.py) blurs one text cluster or card half
(clusters 80 %, halves 20 %, size x0.75-1.30, fading edge) and is only possible for the 4 chip documents with
regions defined; other documents share its places among the other causes. A cause without an L2 (or L3) level would
send all its NOK images to the other bucket; the rest of that bucket is then filled by the other causes.
Originals are re-saved through the same JPEG encoder as the augmented images, so re-encoding is not a label cue.

Config: defaults live in blur_augment.py. Override them with
    --config my.json     any subset of the JSON printed by --print-config (shares, mix, card_levels, card,
                         region_levels, region, focus_levels, focus); a blur type listed under card_levels gets
                         exactly the levels given
    --shares orig=0.15,L1=0.30,L2=0.40,L3=0.15      --mix smear=0.20,region=0.24,...    (applied after --config)
The effective config is written to <out-dir>/config.json.

Card geometry: blur sizes are fractions of the card width and the wrong-focus blur is laid out on the card, so
the card position is read from the OCR export when one is given (--ocr-root): an image
    <in-dir>/.../pair_<id>_<side>_<name>.jpg   is looked up as   <ocr-root>/pair_<id>/<side>_<name>.jpg.json
and any other name as <ocr-root>/**/<file name>.json. Without OCR (or when it is missing for an image) the whole
image is taken as the card and the document type is UNKNOWN; this is fine for card-cropped images, but sizes come
out slightly too strong when the card fills only part of the frame.

Usage:
    python blur_build_dataset.py --in-dir data/sharp_all --ocr-root data/export_4788/ocr --out-dir data/blur_train
    python blur_build_dataset.py --in-dir <folder> --dry-run                      # only print the plan
    python blur_build_dataset.py --print-config > my.json                         # config template
Outputs:
    <out-dir>/OK/<DOCUMENT>/<name>.jpg, <out-dir>/NOK/<DOCUMENT>/<name>.jpg
    <out-dir>/manifest.csv   one row per image: source, document, label, role (orig / L1 / L2 / L3), blur, level,
                             t, region (region blur only), combo (second cause of a card-mode blur), params
    <out-dir>/config.json    the config used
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
from blur_augment import (BUILD_MIX, BUILD_SHARES, CARD_LEVELS, FOCUS_LEVELS, blur_card, pick_combo,  # noqa: E402
                          apply_config, benign_blur, card_geometry, current_config, draw, dump_config, focus_blur, focus_config, level_class, region_blur,
                          load_config, shake_path)
import local_blur as lb  # noqa: E402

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

def quotas(n, weights):
    """Split n into integer counts proportional to weights (largest remainder), so small groups stay exact."""
    keys = [k for k, w in weights.items() if w > 0]
    if not keys or n <= 0:
        return {k: 0 for k in weights}
    tot = sum(weights[k] for k in keys)
    raw = {k: n * weights[k] / tot for k in keys}
    out = {k: int(np.floor(v)) for k, v in raw.items()}
    for k in sorted(keys, key=lambda k: raw[k] - out[k], reverse=True)[:n - sum(out.values())]:
        out[k] += 1
    return out


def levels_of(kind):
    if kind == "benign":                       # OK only, any strength in the benign area
        return [("L1", {"r": lb.BENIGN_R})]
    if kind == "region":
        return [(lv, {"r": band}) for lv, band in lb.REGION_LEVELS.items()]
    return FOCUS_LEVELS if kind == "focus" else CARD_LEVELS[kind]


def mix_for(doc):
    """BUILD_MIX without the causes that cannot be rendered on this document type (region needs its regions)."""
    return {k: w for k, w in BUILD_MIX.items()
            if (k != "region" or doc in lb.REGIONS) and (k != "benign" or doc in lb.BENIGN)}


def plan(items, rng):
    """Assign bucket (orig / L1 / L2 / L3), blur cause, level and value to every image, per document type.

    Bucket sizes follow BUILD_SHARES exactly. NOK causes follow BUILD_MIX over L2 + L3 together; a cause without
    an L2 (or L3) level goes to the other bucket, and the remaining places are spread over the other causes, so
    the L2 / L3 shares hold. OK causes follow BUILD_MIX over L1."""
    classes = {k: {level_class(lb) for lb, _ in levels_of(k)} for k in BUILD_MIX}
    by_doc = defaultdict(list)
    for it in items:
        by_doc[it["document"]].append(it)
    jobs, warn = [], []
    for doc in sorted(by_doc):
        group = [by_doc[doc][i] for i in rng.permutation(len(by_doc[doc]))]
        q = quotas(len(group), BUILD_SHARES)
        n_l1, n_l2, n_l3 = q.get("L1", 0), q.get("L2", 0), q.get("L3", 0)
        mix = mix_for(doc)
        # L1: causes in proportion
        l1 = [k for k, c in quotas(n_l1, {k: w for k, w in mix.items() if "L1" in classes[k]}).items()
              for _ in range(c)]
        # NOK: causes in proportion over L2 + L3, then split
        nok = [k for k, c in quotas(n_l2 + n_l3, {k: w for k, w in mix.items()
                                                  if classes[k] & {"L2", "L3"}}).items() for _ in range(c)]
        rng.shuffle(nok)
        only3 = [i for i, k in enumerate(nok) if "L2" not in classes[nok[i]]]
        only2 = [i for i, k in enumerate(nok) if "L3" not in classes[nok[i]]]
        both = [i for i in range(len(nok)) if i not in set(only3) | set(only2)]
        free3 = n_l3 - len(only3)
        if free3 < 0 or free3 > len(both):
            warn.append("%s: L3 share cannot be met exactly with this mix (L3 %d, forced %d)" % (doc, n_l3, len(only3)))
            free3 = min(max(free3, 0), len(both))
        to3 = set(only3) | set(rng.permutation(both)[:free3].tolist())
        buckets = ["L1"] * len(l1) + ["L3" if i in to3 else "L2" for i in range(len(nok))]
        kinds = l1 + nok
        n_orig = len(group) - len(kinds)
        for it, bucket, kind in zip(group, ["orig"] * n_orig + buckets, [""] * n_orig + kinds):
            job = {**it, "role": bucket, "label": "NOK" if bucket in ("L2", "L3") else "OK",
                   "blur": kind, "level": "", "band": None, "t": None, "seed": int(rng.integers(1 << 31))}
            if bucket != "orig":
                cand = [(lb, b) for lb, b in levels_of(kind) if level_class(lb) == bucket]
                level, band = cand[int(rng.integers(len(cand)))]
                job.update(level=level, band=band, t=float(rng.uniform()))
                if kind == "region":
                    job["region"] = lb.pick_region(rng, doc)
                elif kind == "benign":
                    job["region"] = lb.pick_benign(rng, doc)
                elif kind in CARD_LEVELS:
                    job["combo"] = pick_combo(kind, rng)      # None or (second cause, angle)
            jobs.append(job)
    for w in warn:
        print("WARNING " + w, file=sys.stderr)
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
            if job["blur"] == "region":
                doc = job["document"]
                cfg = lb.region_config(rng, doc, job["region"], job["level"], t=job["t"])
                out, prm = region_blur(img, info, cfg, rng)
            elif job["blur"] == "benign":
                cfg = lb.benign_config(rng, job["document"], job["region"], t=job["t"])
                out, prm = benign_blur(img, info, cfg, rng)
            elif job["blur"] == "focus":
                out, prm = focus_blur(img, v["r"], cw, H, quad, info["card_size"], focus_config(rng, info["card_size"]))
                prm.pop("focus_line_px", None)
            else:
                seed = int(rng.integers(1 << 30))
                shared = {"angle": float(rng.uniform(0, 180)), "seed": seed,
                          "path": shake_path(np.random.default_rng(seed))}
                out, prm = blur_card(job["blur"], img, job["level"], job["t"], cw, shared, job.get("combo"))
        f = Path(job["out"])
        f.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(f), cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        return {**job, "card_width_px": round(cw), "params": prm, "error": ""}
    except Exception as e:  # keep going, report at the end
        return {**job, "error": "%s: %s" % (type(e).__name__, e)}


def report(jobs, in_dir):
    n = len(jobs)
    print("\n%d images from %s (card geometry: %s)" % (
        n, in_dir, ", ".join("%s %d" % kv for kv in Counter(j["geometry"] for j in jobs).items())), file=sys.stderr)
    buckets = ["orig", "L1", "L2", "L3"]
    print("  %-16s %6s | %s | %6s %6s" % ("document", "n", " ".join("%6s" % b for b in buckets), "OK", "NOK"),
          file=sys.stderr)
    for doc in sorted({j["document"] for j in jobs}) + ["(all)"]:
        js = [j for j in jobs if doc == "(all)" or j["document"] == doc]
        c = Counter(j["role"] for j in js)
        print("  %-16s %6d | %s | %6d %6d" % (doc, len(js), " ".join("%6d" % c[b] for b in buckets),
                                              c["orig"] + c["L1"], c["L2"] + c["L3"]), file=sys.stderr)
    print("  share of all     %6s | %s |" % ("", " ".join("%5.1f%%" % (100.0 * sum(j["role"] == b for j in jobs) / n)
                                                          for b in buckets)), file=sys.stderr)
    print("\n  cause       total   share |     L1     L2     L3   (levels)", file=sys.stderr)
    aug = [j for j in jobs if j["role"] != "orig"]
    for k in BUILD_MIX:
        js = [j for j in aug if j["blur"] == k]
        c = Counter(j["role"] for j in js)
        lv = Counter(j["level"] for j in js)
        print("  %-9s %7d  %5.1f%% | %6d %6d %6d   %s" % (
            k, len(js), 100.0 * len(js) / max(len(aug), 1), c["L1"], c["L2"], c["L3"],
            " ".join("%s:%d" % kv for kv in sorted(lv.items()))), file=sys.stderr)
    comb = [j for j in aug if j.get("combo")]
    if comb:
        print("\n  combos (main + second cause): %d of %d augmented (%.0f%%; region combos are drawn at render time)" % (
            len(comb), len(aug), 100.0 * len(comb) / max(len(aug), 1)), file=sys.stderr)
        for k in BUILD_MIX:
            js = [j for j in aug if j["blur"] == k]
            c = Counter(j["combo"][0] for j in js if j.get("combo"))
            if c:
                print("  %-9s %5.1f%% with a second cause: %s" % (k, 100.0 * sum(c.values()) / len(js),
                                                                 ", ".join("%s %d" % kv for kv in sorted(c.items()))), file=sys.stderr)
    ben = [j for j in aug if j["blur"] == "benign"]
    if ben:
        print("\n  benign blur (OK) per document / area", file=sys.stderr)
        for doc in sorted({j["document"] for j in ben}):
            c = Counter(j["region"] for j in ben if j["document"] == doc)
            print("  %s: %s" % (doc, ", ".join("%s %d" % (r, c[r]) for r in lb.BENIGN[doc])), file=sys.stderr)
    reg = [j for j in aug if j["blur"] == "region"]
    if reg:
        print("\n  region blur per document / region (L1 / L2 / L3)", file=sys.stderr)
        for doc in sorted({j["document"] for j in reg}):
            c = Counter((j["region"], j["role"]) for j in reg if j["document"] == doc)
            print("  %s: %s" % (doc, ", ".join("%s %d/%d/%d" % (r, c[(r, "L1")], c[(r, "L2")], c[(r, "L3")])
                                               for r in lb.REGIONS[doc])), file=sys.stderr)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", type=Path, help="folder of sharp card images (searched recursively)")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--ocr-root", type=Path, help="OCR export with card_location / card_size / document (recommended)")
    ap.add_argument("--config", type=Path,
                    help="JSON file overriding shares / mix / levels / focus settings (template: --print-config)")
    ap.add_argument("--shares", help="share of the whole set per bucket, e.g. orig=0.15,L1=0.30,L2=0.40,L3=0.15")
    ap.add_argument("--mix", help="share of each blur cause, e.g. defocus=0.4,focus=0.15,gaussian=0.1,...")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    ap.add_argument("--print-config", action="store_true", help="print the effective config as JSON and exit")
    a = ap.parse_args()
    load_config(a.config, a.mix, a.shares)
    if a.print_config:
        print(dump_config())
        return
    if a.in_dir is None or (a.out_dir is None and not a.dry_run):
        ap.error("--in-dir and --out-dir are required")
    a.out_dir = a.out_dir or Path("-")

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
    jobs = plan(items, rng)
    for j in jobs:
        j["out"] = str(a.out_dir / j["label"] / j["document"] / (j["stem"] + ".jpg"))
    report(jobs, a.in_dir)
    if a.dry_run:
        return

    a.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = current_config()
    (a.out_dir / "config.json").write_text(dump_config(cfg), encoding="utf-8")
    with Pool(a.workers, initializer=apply_config, initargs=(cfg,)) as pool:   # workers re-import the defaults
        done = list(tqdm(pool.imap_unordered(render, jobs, chunksize=4), total=len(jobs), desc="render", unit="img"))

    cols = ["source", "document", "geometry", "card_width_px", "label", "role", "blur", "level", "band", "t",
            "region", "combo", "params", "output", "error"]
    with (a.out_dir / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        for j in sorted(done, key=lambda j: j["source"]):
            w.writerow({"source": j["source"], "document": j["document"], "geometry": j["geometry"],
                        "card_width_px": j.get("card_width_px", ""), "label": j["label"], "role": j["role"],
                        "blur": j["blur"], "level": j["level"], "band": json.dumps(j["band"]) if j["band"] else "",
                        "t": "" if j["t"] is None else round(j["t"], 3),
                        "region": j.get("region", ""),
                        "combo": j["combo"][0] if j.get("combo") else "",
                        "params": json.dumps(j.get("params", {}), ensure_ascii=False),
                        "output": j["out"] if not j["error"] else "", "error": j["error"]})
    bad = [j for j in done if j["error"]]
    print("\n%d written -> %s, %d failed%s" % (len(done) - len(bad), a.out_dir, len(bad),
                                               " (see the error column of manifest.csv)" if bad else ""),
          file=sys.stderr)


if __name__ == "__main__":
    main()
