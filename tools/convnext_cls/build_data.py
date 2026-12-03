#!/usr/bin/env python3
"""End to end: folder of sharp raw photos -> blurred OK / NOK set -> production card cut (= synthetic TRAIN set).

Validation and test are the real labelled set (prepare_real.py -> data.real.labels), so by default nothing is
split: train.py reads <out-root>/vN/cards directly. The split stage stays available (--stages build,cut,split)
for the old synthetic-val layout.

Every run writes a new version folder <out-root>/v1, v2, ... (never overwrites an older one):
    <out-root>/vN/raw/      blurred raw photos {OK,NOK}/<DOC>/<stem>.jpg + manifest.csv + config.json (blur config)
    <out-root>/vN/cards/    cut cards <class>/<DOC>/<stem>.png + cut_card_log.csv   (= data.root for train.py)
    <out-root>/vN/split/    only with the split stage: train/, val/, split.csv, split_report.txt
    <out-root>/vN/run.json  command, arguments, git commit, time of every run in that version

Stages (build,cut by default, or a subset with --stages on an existing --version):
    build   tools/blur/blur_build_dataset.py   raw photos -> <work>/raw/{OK,NOK}/<DOC>/<stem>.jpg + manifest.csv
            (every photo used once: orig / L1 -> OK, L2 / L3 -> NOK; shares, blur mix and bands from blur_augment.py,
            or --blur-config / --shares / --mix)
    cut     same code as production (prod.cut_card: warp to card_size + rotate), in parallel
            -> <work>/cards/<class>/<DOC>/<stem>.png (lossless), OK -> data.classes[0], NOK -> data.classes[1].
            The OCR json is the one of the SOURCE photo (blurring does not move the card).
    real    real labelled raw photos (config data.real.labels + data.real.ocr_root) -> production card cut into
            data.real.cards (<same path>.png + labels.csv + cut_log.csv; prepare_real.py). Shared by every version,
            not inside vN; cards already cut are reused, so re-running it is cheap. Skipped when ocr_root is null.
    split   (optional) split.py with split.src = <work>/cards and split.meta = <work>/raw/manifest.csv
            -> <work>/split/{train,val}/<class>/<DOC>/..., split.csv, split_report.txt

Usage:
    python build_data.py --in-dir data/sharp_all --ocr-root data/export_4788/ocr --out-root data/blur_data \\
        --config configs/blur_576x352.yaml                                   # -> data/blur_data/v<next>/cards
    # only (re)cut the real set:
    python build_data.py --out-root data/blur_data --config configs/blur_576x352.yaml --stages real
Then:  python train.py --config configs/blur_576x352.yaml --set data.root=data/blur_data/v3/cards
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2

from common import find_ocr_json
from config import add_config_args, load_config
from prod import cut_card

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent / "blur" / "blur_build_dataset.py"
STAGES = ("build", "cut", "real", "split")
DEFAULT_STAGES = ("build", "cut", "real")      # val / test = real set, no synthetic split

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kw):
        return x


def run(cmd):
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd])
    if r.returncode:
        raise SystemExit(f"stage failed (exit {r.returncode}): {cmd[1]}")


def fresh(d, overwrite):
    """Empty output folder: refuse to mix two runs unless --overwrite."""
    if d.exists() and any(d.iterdir()):
        if not overwrite:
            raise SystemExit(f"{d} is not empty: use --overwrite to replace it (or --stages to skip this stage)")
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- cut

def _init():
    cv2.setNumThreads(1)          # one process per core already


def cut_one(job):
    src, img, dst, ocr_root = job
    try:
        js = find_ocr_json(src, ocr_root)
    except LookupError as e:
        return img, "", f"ocr_ambiguous: {e}", "", "", ""
    if js is None:
        return img, "", "no_ocr_json", "", "", ""
    try:
        card, err, card_type = cut_card(Path(img).read_bytes(), json.loads(js.read_text()))
    except Exception as e:  # keep going, report at the end
        return img, "", f"{type(e).__name__}: {e}", "", "", ""
    if card is None:
        return img, "", err, "", "", card_type
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(dst, card)
    return img, dst, "ok", card.shape[1], card.shape[0], card_type


def stage_cut(raw, cards, in_dir, ocr_root, classes, workers):
    manifest = raw / "manifest.csv"
    if not manifest.exists():
        raise SystemExit(f"{manifest} missing: run the build stage first")
    cls_of = {"OK": classes[0], "NOK": classes[1]}
    jobs = []
    with open(manifest, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if not r["output"]:
                continue                                    # failed render
            out = Path(r["output"])
            rel = out.relative_to(raw)                      # <OK|NOK>/<DOC>/<stem>.jpg
            dst = cards / cls_of[rel.parts[0]] / Path(*rel.parts[1:]).with_suffix(".png")
            jobs.append((str(in_dir / r["source"]), str(out), str(dst), str(ocr_root)))
    stats = Counter()
    with open(cards / "cut_card_log.csv", "w", newline="") as f, Pool(workers, initializer=_init) as pool:
        w = csv.writer(f)
        w.writerow(["src", "out", "status", "card_w", "card_h", "card_type"])
        for row in tqdm(pool.imap_unordered(cut_one, jobs, chunksize=16), total=len(jobs), desc="cut"):
            w.writerow(row)
            stats[row[2] if not row[2].startswith("ocr_ambiguous") else "ocr_ambiguous"] += 1
    print(f"[cut] {len(jobs)} images -> {cards} | " + ", ".join(f"{k}={v}" for k, v in stats.most_common()))
    if not stats["ok"]:
        raise SystemExit("[cut] no card cut: check --in-dir / --ocr-root")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--in-dir", type=Path, help="sharp raw photos (searched recursively); needed by build and cut")
    ap.add_argument("--ocr-root", type=Path, help="OCR export: <root>/pair_<id>/<side>_<name>.json; build and cut")
    ap.add_argument("--out-root", type=Path, required=True, help="versions folder: <out-root>/v1, v2, ...")
    ap.add_argument("--version", help="existing version to (re)run stages on, e.g. v2 (default: a new v<next> "
                                      "when build runs, else the latest)")
    ap.add_argument("--stages", default=",".join(DEFAULT_STAGES),
                    help="comma list of build, cut, real, split (default build,cut,real: no split, "
                         "val/test = real set)")
    ap.add_argument("--blur-config", type=Path, help="JSON overriding blur shares / mix / levels (blur_build_dataset)")
    ap.add_argument("--shares", help="e.g. orig=0.15,L1=0.30,L2=0.40,L3=0.15 (blur_build_dataset)")
    ap.add_argument("--mix", help="e.g. defocus=0.2,region=0.35,... (blur_build_dataset)")
    ap.add_argument("--seed", type=int, default=0, help="blur build seed (the split uses train.seed)")
    ap.add_argument("--workers", type=int, default=0, help="processes for build and cut (default: cores - 1)")
    ap.add_argument("--overwrite", action="store_true", help="replace the outputs of the stages that run")
    ap.add_argument("--clean-raw", action="store_true", help="delete <work>/raw/{OK,NOK} after a successful cut "
                                                             "(keeps manifest.csv / config.json, saves disk)")
    a = ap.parse_args()
    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    bad = set(stages) - set(STAGES)
    if bad:
        ap.error(f"unknown stage(s) {sorted(bad)} (use {', '.join(STAGES)})")
    if {"build", "cut"} & set(stages) and (a.in_dir is None or a.ocr_root is None):
        ap.error("--in-dir and --ocr-root are needed by the build and cut stages")
    import os
    workers = a.workers or max(1, (os.cpu_count() or 2) - 1)
    cfg = load_config(a.config, a.set)                  # fail early on a bad config
    classes = list(cfg["data"]["classes"])
    rc = cfg["data"].get("real") or {}
    if "real" in stages:
        if rc.get("ocr_root"):
            from prepare_real import prepare
            print(f"\n[real] {rc['labels']} + OCR {rc['ocr_root']} -> {rc['cards']}", flush=True)
            prepare(rc["labels"], rc["ocr_root"], rc["cards"], workers, a.overwrite)
        else:
            print("[real] data.real.ocr_root is null: real set already cut, nothing to do")
        stages = [s for s in stages if s != "real"]
        if not stages:
            return
    a.out_root.mkdir(parents=True, exist_ok=True)
    have = sorted((int(d.name[1:]) for d in a.out_root.iterdir() if d.is_dir() and d.name[:1] == "v"
                   and d.name[1:].isdigit()))
    if a.version:
        version = a.version if a.version.startswith("v") else "v" + a.version
        if "build" not in stages and not (a.out_root / version).is_dir():
            raise SystemExit(f"{a.out_root / version} does not exist")
    elif "build" in stages:
        version = f"v{(have[-1] if have else 0) + 1}"
    elif have:
        version = f"v{have[-1]}"
    else:
        raise SystemExit(f"no version in {a.out_root}: run the build stage first")
    work = a.out_root / version
    raw, cards, split_dir = work / "raw", work / "cards", work / "split"
    work.mkdir(parents=True, exist_ok=True)
    sets = [f"data.root={split_dir}", *a.set]          # the version's split folder, unless --set data.root=...
    log = work / "run.json"
    runs = json.loads(log.read_text()) if log.exists() else []
    try:
        commit = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
    except OSError:
        commit = ""
    runs.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "stages": stages + ["real"] * ("real" in a.stages), "git": commit,
                 "argv": sys.argv, "in_dir": str(a.in_dir or ""), "ocr_root": str(a.ocr_root or ""),
                 "config": str(a.config), "set": sets, "seed": a.seed, "shares": a.shares, "mix": a.mix,
                 "blur_config": str(a.blur_config or "")})
    log.write_text(json.dumps(runs, indent=2, ensure_ascii=False))
    print(f"[build_data] version {version}: {work}")
    t0 = time.time()

    if "build" in stages:
        fresh(raw, a.overwrite)
        cmd = [sys.executable, BUILD, "--in-dir", a.in_dir, "--ocr-root", a.ocr_root, "--out-dir", raw,
               "--seed", a.seed, "--workers", workers]
        for flag, v in (("--config", a.blur_config), ("--shares", a.shares), ("--mix", a.mix)):
            if v:
                cmd += [flag, v]
        run(cmd)

    if "cut" in stages:
        fresh(cards, a.overwrite)
        stage_cut(raw, cards, a.in_dir, a.ocr_root, classes, workers)
        if a.clean_raw:
            for lb in ("OK", "NOK"):
                shutil.rmtree(raw / lb, ignore_errors=True)
            print(f"[cut] removed {raw}/OK and {raw}/NOK (manifest.csv kept)")

    if "split" in stages:
        if not (raw / "manifest.csv").exists() or not cards.is_dir():
            raise SystemExit(f"{raw / 'manifest.csv'} or {cards} missing: run build and cut first")
        cmd = [sys.executable, HERE / "split.py", "--config", a.config,
               "--set", f"split.src={cards}", f"split.meta={raw / 'manifest.csv'}", *sets]
        if a.overwrite:
            cmd.append("--overwrite")
        run(cmd)

    root = load_config(a.config, sets)["data"]["root"] if "split" in stages else cards
    print(f"\n[build_data] {version}: {', '.join(stages)} done in {(time.time() - t0) / 60:.1f} min\n"
          f"  train:  python train.py --config {a.config} --set data.root={root}")


if __name__ == "__main__":
    main()
