#!/usr/bin/env python3
"""Offline train/val split of the cut cards, by identity and stratified, so val covers every kind of image.

Input : cut_card.py outputs, one folder per class (names = data.classes):  <split.src>/<class>/**.png
Output: <data.root>/{train,val}/<class>/<same relative path>   (real copies by default, see split.link)
        <data.root>/split.csv           one row per image: split, class, identity, doc, resolution, blur, level
        <data.root>/split_report.txt    train / val counts per stratum

Rules
  - identity (data.group_regex, e.g. pair_<id>) is the unit: an original and all its blurred versions, front and
    back, stay on the same side, so val never contains near-copies of train images.
  - val gets ~split.val_ratio of the images AND of every stratum listed in split.stratify:
        class       OK / NOK folder
        doc         document type found in the path (split.doc_regex), e.g. CCCD_FRONT_CHIP
        res         card width bucket (split.res_buckets), the data has ~720 px and ~1450 px cards
        role        orig / L1 / L2 / L3 (needs split.meta): OK holds untouched originals AND light L1 blurs
        blur, level blur type / level from split.meta (manifest.csv of tools/blur/blur_build_dataset.py) or,
                    without it, parsed from the file name (split.blur_regex) with 'none' for the sharp class
        blur_level  blur x level
        tbin        position inside the level's band (manifest t, split.t_bins equal bins: t0 = lightest end ...
                    heaviest end), so val also holds the borderline images at both ends of every band
        level_tbin, blur_level_tbin   level x position, blur x level x position
  - phase 1 puts at least one identity of every stratum (present in >= 2 identities) into val,
    phase 2 fills val up to the ratio, rarest strata first, choosing identities that fill missing strata
    without overshooting others.

Usage:
    python split.py --config configs/blur_576x352.yaml
    python split.py --config configs/blur_576x352.yaml --set split.val_ratio=0.2 --overwrite
"""

import argparse
import csv
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from common import list_images
from config import add_config_args, load_config


def group_of(path, regex):
    m = re.search(regex, str(path)) if regex else None
    return m.group(0) if m else Path(path).stem


def res_label(width, buckets):
    edges = sorted(int(b) for b in buckets)
    lo = 0
    for e in edges:
        if width < e:
            return f"{lo}-{e}px"
        lo = e
    return f">={lo}px"


def load_meta(path):
    """manifest.csv of tools/blur/blur_build_dataset.py -> {file stem: (role, blur, level, t)}.
    t = position inside the level's band (0 = lightest end, 1 = heaviest end), None for originals.
    The cut cards keep the stem of the augmented image (only the extension changes), so the stem is the key."""
    meta, dup = {}, 0
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if not r.get("output"):
                continue                                   # failed render
            stem = Path(r["output"]).stem
            dup += stem in meta
            role = r.get("role") or "unknown"
            blur = r.get("blur") or ("none" if role == "orig" else "unknown")
            level = r.get("level") or ("0" if role == "orig" else "unknown")
            try:
                t = float(r["t"]) if r.get("t") not in (None, "") else None
            except ValueError:
                t = None
            meta[stem] = (role, blur, level, t)
    if dup:
        print(f"[split] WARNING: {dup} duplicated file stems in {path}, the last row wins")
    return meta


def describe(path, cls, neg_cls, sc, group_regex, meta=None):
    s = str(path)
    m = re.search(sc["doc_regex"], s)
    doc = m.group(0) if m else "unknown"
    with Image.open(path) as im:          # reads the header only
        w, h = im.size
    width = max(w, h)
    role, t = "n/a", None
    m = re.search(sc["blur_regex"], path.stem)
    if meta is not None and path.stem in meta:
        role, blur, level, t = meta[path.stem]
    elif m:
        blur, level = m.group("blur"), m.group("level")
    elif cls == neg_cls and meta is None:
        blur, level = "none", "0"
    else:
        blur, level = "unknown", "unknown"
    lv = level if level.startswith("L") or level == "unknown" else f"L{level}"
    # position inside the band, in t_bins equal bins: t0 = lightest end ... t{n-1} = heaviest end
    n_bins = int(sc.get("t_bins", 3))
    if t is not None:
        tbin = f"t{min(int(t * n_bins), n_bins - 1)}"
    else:
        tbin = "none" if blur == "none" else "n/a"
    return dict(group=group_of(path, group_regex), cls=cls, doc=doc, width=width, role=role,
                res=res_label(width, sc["res_buckets"]), blur=blur, level=level, blur_level=f"{blur}_{lv}",
                t=t, tbin=tbin, level_tbin=f"{lv}_{tbin}", blur_level_tbin=f"{blur}_{lv}_{tbin}")


def stratified_group_split(items, strata, ratio, seed, tolerance=0.25):
    """items: list of dicts. Returns the set of identities put in val.
    tolerance: phase 2 never lets a stratum exceed (1 + tolerance) x its val share (+1 image)."""
    rng = random.Random(seed)
    feats_of = defaultdict(Counter)                    # group -> Counter(feature -> images)
    for it in items:
        for s in strata:
            feats_of[it["group"]][f"{s}={it['cls'] if s == 'class' else it[s]}"] += 1
    total = Counter()
    groups_with = defaultdict(set)
    for g, c in feats_of.items():
        total.update(c)
        for f in c:
            groups_with[f].add(g)
    need = {f: ratio * n for f, n in total.items()}
    n_img = Counter(it["group"] for it in items)
    target = ratio * len(items)

    val, got, n_val = set(), Counter(), 0
    val_groups_with = Counter()                        # feature -> identities already in val
    keys = sorted(feats_of)
    rng.shuffle(keys)
    rank = {g: i for i, g in enumerate(keys)}          # random tie-break

    def allowed(g, cap=True):
        for f, v in feats_of[g].items():
            if len(groups_with[f]) - val_groups_with[f] < 2:      # keep >= 1 identity of every stratum in train
                return False
            if cap and got[f] + v > need[f] * (1 + tolerance) + 1:   # no stratum far above its val share
                return False
        return True

    def gain(g):
        # decrease of sum_f ((need_f - got_f) / need_f)^2 if g goes to val: favours the strata that are the most
        # behind relative to their own share, and is negative once a stratum would overshoot
        sc = 0.0
        for f, v in feats_of[g].items():
            d = need[f] - got[f]
            sc += (d * d - (d - v) * (d - v)) / (need[f] * need[f])
        return sc

    def add(g):
        nonlocal n_val
        val.add(g)
        got.update(feats_of[g])
        val_groups_with.update(feats_of[g].keys())
        n_val += n_img[g]

    # phase 1: coverage of every stratum that has >= 2 identities (one can go to val, one stays in train)
    for f in sorted(total, key=lambda f: (len(groups_with[f]), f)):
        if got[f] > 0 or len(groups_with[f]) < 2:
            continue
        cands = [g for g in groups_with[f] if g not in val and allowed(g, cap=False)]
        if cands:
            add(max(cands, key=lambda g: (gain(g), -rank[g])))

    # phase 2: greedy fill up to the ratio - each step takes the identity with the largest gain.
    # Identities with the same strata signature are interchangeable, so the gain is computed once per signature
    # and a random identity of the best signature is taken.
    by_sig = defaultdict(list)
    for g in keys:                                     # shuffled order -> random pick within a signature
        if g not in val:
            by_sig[tuple(sorted(feats_of[g].items()))].append(g)
    while n_val < target:
        best, best_gain = None, 0.0
        for sig, gl in by_sig.items():
            if not gl or not allowed(gl[-1]):
                continue
            gn = gain(gl[-1]) / n_img[gl[-1]]          # per image: no preference for identities with many images
            if gn > best_gain:
                best, best_gain = sig, gn
        if best is None:
            break
        add(by_sig[best].pop())
    return val


def report(items, val, strata, ratio):
    lines = []
    tr_n = sum(1 for it in items if it["group"] not in val)
    va_n = len(items) - tr_n
    n_g = len({it["group"] for it in items})
    lines.append(f"images: train {tr_n}  val {va_n} ({va_n / max(len(items), 1):.1%}, target {ratio:.0%}) | "
                 f"identities: train {n_g - len(val)}  val {len(val)}")
    warn = 0
    for s in strata:
        key = "cls" if s == "class" else s
        tr, va = Counter(), Counter()
        for it in items:
            (va if it["group"] in val else tr)[it[key]] += 1
        lines.append(f"\n[{s}]  {'value':<28s} {'train':>7s} {'val':>7s} {'val%':>6s}")
        for v in sorted(set(tr) | set(va), key=str):
            t, w = tr[v], va[v]
            share = w / max(t + w, 1)
            flag = ""
            if w == 0:
                flag = "  <-- NOT IN VAL"
            elif t == 0:
                flag = "  <-- NOT IN TRAIN"
            elif abs(share - ratio) > ratio * 0.5:
                flag = "  <-- off target"
            warn += bool(flag)
            lines.append(f"      {str(v):<28s} {t:7d} {w:7d} {share:6.1%}{flag}")
    return "\n".join(lines), warn


def materialize(items, val, src, out, link):
    for it in items:
        split = "val" if it["group"] in val else "train"
        rel = it["path"].relative_to(src)                 # <class>/...
        dst = out / split / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if link == "copy":
            shutil.copy2(it["path"], dst)
        elif link == "move":
            shutil.move(str(it["path"]), dst)
        elif link == "hardlink":
            os.link(it["path"], dst)
        elif link == "symlink":
            os.symlink(it["path"].resolve(), dst)
        else:
            raise SystemExit(f"split.link must be copy | move | hardlink | symlink, got {link!r}")
        it["split"], it["dst"] = split, dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--overwrite", action="store_true", help="delete an existing <data.root>/train and /val first")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    dc, sc = cfg["data"], cfg["split"]
    classes = list(dc["classes"])
    src, out = Path(sc["src"]), Path(dc["root"])
    strata = list(sc["stratify"])

    # scan
    meta = load_meta(sc["meta"]) if sc.get("meta") else None
    if meta is not None:
        print(f"[split] blur metadata: {len(meta)} rows from {sc['meta']}")
    items = []
    for cls in classes:
        d = src / cls
        if not d.is_dir():
            raise SystemExit(f"class folder missing: {d}")
        for p in list_images(d):
            it = describe(p, cls, classes[0], sc, dc.get("group_regex"), meta)
            it["path"] = p
            items.append(it)
    if not items:
        raise SystemExit(f"no images under {src}")
    # an image whose path has no document type takes the one of the other images of its identity
    doc_of = {}
    for it in items:
        if it["doc"] != "unknown":
            doc_of.setdefault(it["group"], it["doc"])
    for it in items:
        if it["doc"] == "unknown" and it["group"] in doc_of:
            it["doc"] = doc_of[it["group"]]
    # drop images by metadata, e.g. split.exclude: {blur: [focus]} (needs split.meta for blur / role / level / tbin)
    for field, values in (sc.get("exclude") or {}).items():
        values = {str(v) for v in (values if isinstance(values, (list, tuple)) else [values])}
        if items and field not in items[0]:
            raise SystemExit(f"split.exclude: unknown field {field!r} (use one of {sorted(items[0])})")
        before = len(items)
        items = [it for it in items if str(it[field]) not in values]
        print(f"[split] exclude {field} in {sorted(values)}: {before - len(items)} images dropped, {len(items)} kept")
        if field in ("blur", "role", "level", "tbin") and meta is None and before == len(items):
            print("[split] WARNING: nothing dropped - this field comes from split.meta, which is not set")
    if not items:
        raise SystemExit("split.exclude removed every image")
    unk = [it for it in items if it["blur"] == "unknown"]
    if unk:
        src_txt = "not in split.meta" if meta is not None else "not parsed by split.blur_regex (set split.meta)"
        print(f"[split] WARNING: blur type/level {src_txt} for {len(unk)} images, "
              f"e.g. {[it['path'].name for it in unk[:3]]}")

    val = stratified_group_split(items, strata, float(sc["val_ratio"]), int(cfg["train"]["seed"]))
    text, warn = report(items, val, strata, float(sc["val_ratio"]))
    print(text)

    # write
    for s in ("train", "val"):
        if (out / s).exists():
            if not args.overwrite:
                raise SystemExit(f"{out / s} exists: use --overwrite to replace it")
            shutil.rmtree(out / s)
    materialize(items, val, src, out, sc.get("link", "copy"))
    with open(out / "split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "class", "identity", "doc", "card_width", "res", "role", "blur", "level", "t", "tbin",
                    "src", "dst"])
        for it in items:
            w.writerow([it["split"], it["cls"], it["group"], it["doc"], it["width"], it["res"], it["role"],
                        it["blur"], it["level"], "" if it["t"] is None else round(it["t"], 3), it["tbin"],
                        it["path"], it["dst"]])
    (out / "split_report.txt").write_text(text + "\n")
    print(f"\n[split] {out}/train, {out}/val ({sc.get('link', 'copy')}), split.csv, split_report.txt"
          + (f" | {warn} strata flagged above" if warn else ""))


if __name__ == "__main__":
    main()
