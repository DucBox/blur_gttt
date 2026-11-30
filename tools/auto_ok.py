#!/usr/bin/env python3
"""Auto "sharp card" labels, two ways, with a confidence floor.

    AUTO_OK_GT  : every field read correctly against ground truth (images.csv status ok from gt_compare.py)
                  and every field confidence >= --conf
    AUTO_OK_VLM : the VLM returned every field the OCR returned and read each one exactly like the OCR
                  (after normalisation), and every field confidence >= --conf

"Every field" = the OCR's `confidence` keys without `qrcode`, `issue_by` and `mrz1-3` (ignored everywhere).
Address-like fields (address, birthplace) are compared after dropping punctuation and collapsing spaces. The confidence floor is applied to the minimum over
those fields. As a sanity check for the VLM rule, the images that also have full ground truth are scored: how many
AUTO_OK_VLM images have a field that is wrong against ground truth (false OK).

Usage:
    python auto_ok.py --ocr-root data/export_4788/ocr --vlm-root data/export_4788/vlm \\
        --images-csv data/step2_4788/images.csv --fields-csv data/step2_4788/fields.csv --out data/auto_ok_4788.csv
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from gt_compare import norm, norm_sex

DOCS = ["CC_FRONT_CHIP", "CC_BACK_CHIP", "CCCD_FRONT_CHIP", "CCCD_BACK_CHIP"]
IGNORED = {"qrcode", "issue_by", "mrz1", "mrz2", "mrz3"}
ADDRESS_LIKE = {"address", "birthplace"}


def key_of(path):
    return "%s/%s" % (path.parent.name, path.name.removesuffix(".json"))


def addr_norm(s):
    return " ".join(re.sub(r"[,.;:\-]", " ", norm(s)).split())


def same(field, a, b):
    if field == "sex":
        return norm_sex(a) == norm_sex(b)
    if field in ADDRESS_LIKE:
        return addr_norm(a) == addr_norm(b)
    return norm(a) == norm(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ocr-root", required=True, type=Path)
    ap.add_argument("--vlm-root", required=True, type=Path)
    ap.add_argument("--images-csv", required=True, type=Path, help="images.csv from gt_compare.py")
    ap.add_argument("--fields-csv", required=True, type=Path, help="fields.csv from gt_compare.py")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--conf", type=float, default=0.99, help="confidence floor on every field (default 0.99)")
    a = ap.parse_args()

    with open(a.images_csv, encoding="utf-8-sig") as fh:
        status = {r["image"]: r["status"] for r in csv.DictReader(fh)}
    wrong_by_gt, gt_states = defaultdict(set), defaultdict(list)
    with open(a.fields_csv, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r["field"] in IGNORED:
                continue
            gt_states[r["image"]].append(r["status"])
            if r["status"] in ("wrong", "missing"):
                wrong_by_gt[r["image"]].add(r["field"])

    vlm = {}
    for f in a.vlm_root.rglob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("template_ok", True):
            vlm[key_of(f)] = d.get("fields") or {}

    rows = []
    for f in sorted(a.ocr_root.rglob("*.json")):
        info = (json.loads(f.read_text(encoding="utf-8")).get("information") or [{}])[0]
        key = key_of(f)
        conf = {k: v for k, v in (info.get("confidence") or {}).items()
                if k not in IGNORED and isinstance(v, (int, float))}
        low = [k for k, v in conf.items() if v < a.conf]
        min_conf = min(conf.values()) if conf else 0.0

        states = gt_states.get(key, [])
        gt_all_correct = bool(states) and all(x == "correct" for x in states)  # every field has GT and matches
        ok_gt = gt_all_correct and conf and not low

        v = vlm.get(key)
        diff = [k for k in conf if v is not None and not (k in v and info.get(k) and same(k, info.get(k, ""), v[k]))]
        vlm_all_same = v is not None and bool(conf) and not diff
        ok_vlm = vlm_all_same and not low
        rows.append({"image": key, "document": info.get("document", ""), "min_conf": "%.5f" % min_conf,
                     "low_conf_fields": ",".join(low), "gt_status": ("ok" if gt_all_correct else "need_b4" if wrong_by_gt.get(key) else status.get(key, "")),
                     "has_vlm": int(v is not None), "vlm_differs": ",".join(diff) if v is not None else "",
                     "gt_wrong_fields": ",".join(sorted(wrong_by_gt.get(key, []))),
                     "auto_ok_gt": int(bool(ok_gt)), "auto_ok_vlm": int(bool(ok_vlm))})

    cols = list(rows[0])
    with a.out.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)

    print("conf floor %.4f on every field -> %s" % (a.conf, a.out), file=sys.stderr)
    print("  %-16s %6s %8s | %-12s %-12s %-8s %-8s | %s" % ("document", "n", "has_vlm", "AUTO_OK_GT", "AUTO_OK_VLM",
                                                            "both", "either", "VLM-OK with a GT-wrong field"),
          file=sys.stderr)
    tot = Counter()
    for d in DOCS + ["(all)"]:
        rs = [r for r in rows if d == "(all)" or r["document"] == d]
        n, hv = len(rs), sum(r["has_vlm"] for r in rs)
        g, vv = sum(r["auto_ok_gt"] for r in rs), sum(r["auto_ok_vlm"] for r in rs)
        both = sum(r["auto_ok_gt"] and r["auto_ok_vlm"] for r in rs)
        either = sum(r["auto_ok_gt"] or r["auto_ok_vlm"] for r in rs)
        false_ok = sum(1 for r in rs if r["auto_ok_vlm"] and r["gt_wrong_fields"])
        gt_scored = sum(1 for r in rs if r["auto_ok_vlm"] and r["gt_status"] in ("ok", "need_b4"))
        print("  %-16s %6d %8d | %5d %5.1f%% %5d %5.1f%% %-8d %-8d | %d of %d scored vs full GT" % (
            d, n, hv, g, 100.0 * g / n, vv, 100.0 * vv / n, both, either, false_ok, gt_scored), file=sys.stderr)


if __name__ == "__main__":
    main()
