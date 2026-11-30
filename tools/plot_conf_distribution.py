#!/usr/bin/env python3
"""Distribution of the OCR field confidence per card type and per field, as one PDF.

Reads every OCR json under --ocr-root (`information[0].confidence`, one score per field) and draws:
  * page 1: heatmap of the mean confidence, field x card type (CC / CCCD x FRONT / BACK)
  * then one page per card type: one row per field, two histograms per row at growing zoom
        0.1   bins over 0.0 - 1.0
        0.01  bins over 0.9 - 1.0
    The y axis is the share of ALL that field's cells (so the zoomed charts show how much mass sits in
    the zoomed range); the share that falls below the range is written in the corner.

Every bar carries its share (%). With --images-csv (images.csv from gt_compare.py) the charts are restricted
to the images of --status (default ok = every field read correctly against ground truth), and an extra page
answers "which extra confidence constraint keeps the OK set clean": for each threshold t, how many OK images
have ALL fields at confidence >= t, and how many images with a wrong field (--wrong-status) would still pass.

Usage:
    python plot_conf_distribution.py --ocr-root data/export_4788/ocr --out conf_distribution.pdf
    python plot_conf_distribution.py --ocr-root data/export_4788/ocr --out auto_ok.pdf \
        --images-csv data/step2_4788/images.csv --status ok
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

DOCS = ["CC_FRONT_CHIP", "CC_BACK_CHIP", "CCCD_FRONT_CHIP", "CCCD_BACK_CHIP"]
# (title, lo, hi, bin width)
LEVELS = [("bins of 0.1", 0.0, 1.0, 0.1), ("bins of 0.01", 0.9, 1.0, 0.01)]

# Reference palette (light): blue is categorical slot 1; text tokens for all ink.
BAR = "#2a78d6"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#e3eefb", "#9cc3f0", "#2a78d6", "#123f78"])


def image_key(path):
    """pair_x/<img>.jpg for an OCR json path."""
    return "%s/%s" % (path.parent.name, path.name.removesuffix(".json"))


def load(ocr_root, keep=None):
    """({doc: {field: [conf, ...]}}, images per doc, per-image records) for the images in `keep` (all if None)."""
    conf, n_img, recs = defaultdict(lambda: defaultdict(list)), defaultdict(int), []
    for f in sorted(Path(ocr_root).rglob("*.json")):
        key = image_key(f)
        if keep is not None and key not in keep:
            continue
        try:
            info = (json.loads(f.read_text(encoding="utf-8")).get("information") or [{}])[0]
        except ValueError:
            continue
        doc = info.get("document", "")
        n_img[doc] += 1
        per = {k: float(v) for k, v in (info.get("confidence") or {}).items() if isinstance(v, (int, float))}
        for k, v in per.items():
            conf[doc][k].append(v)
        recs.append((doc, key, per))
    return conf, n_img, recs


def status_keys(images_csv, status):
    """{image key: status} for the images whose status is in `status`."""
    with open(images_csv, encoding="utf-8-sig") as fh:
        return {r["image"]: r["status"] for r in csv.DictReader(fh) if r["status"] in status}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=6, length=2, width=0.5)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def heatmap_page(pdf, conf, n_img):
    fields = sorted({k for d in DOCS for k in conf[d]})
    mean = np.full((len(fields), len(DOCS)), np.nan)
    cnt = np.zeros((len(fields), len(DOCS)), dtype=int)
    for j, d in enumerate(DOCS):
        for i, k in enumerate(fields):
            if conf[d].get(k):
                mean[i, j], cnt[i, j] = np.mean(conf[d][k]), len(conf[d][k])
    lo = np.nanmin(mean)
    fig, ax = plt.subplots(figsize=(8.27, 11.69 * 0.62))
    im = ax.imshow(np.ma.masked_invalid(mean), cmap=SEQ, vmin=lo, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(DOCS)), ["%s\n(%d images)" % (d.replace("_CHIP", ""), n_img[d]) for d in DOCS],
                  fontsize=7, color=INK)
    ax.set_yticks(range(len(fields)), fields, fontsize=7, color=INK)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(len(fields)):
        for j in range(len(DOCS)):
            if np.isnan(mean[i, j]):
                ax.text(j, i, "-", ha="center", va="center", fontsize=7, color=MUTED)
                continue
            dark = (mean[i, j] - lo) / (1.0 - lo + 1e-12) > 0.55
            ax.text(j, i, "%.4f" % mean[i, j], ha="center", va="center", fontsize=7,
                    color="#ffffff" if dark else INK)
    ax.set_xticks(np.arange(-.5, len(DOCS)), minor=True)
    ax.set_yticks(np.arange(-.5, len(fields)), minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=2)
    ax.tick_params(which="minor", length=0)
    fig.suptitle("Mean OCR confidence per field and card type", x=0.06, ha="left", fontsize=11, color=INK,
                 fontweight="bold")
    fig.text(0.06, 0.935, "Darker = higher mean confidence; colour scale starts at the lowest mean (%.4f). "
             "'-' = the OCR does not return that field for the card type." % lo, fontsize=7, color=INK2)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.ax.tick_params(labelsize=6, colors=INK2)
    cb.outline.set_visible(False)
    fig.subplots_adjust(left=0.2, right=0.93, top=0.84, bottom=0.04)
    pdf.savefig(fig)
    plt.close(fig)


def doc_page(pdf, doc, fields, n_img):
    nrow = len(fields)
    fig, axes = plt.subplots(nrow, len(LEVELS), figsize=(8.27, 11.69), squeeze=False)
    for i, (field, vals) in enumerate(fields):
        v = np.asarray(vals)
        for j, (title, lo, hi, w) in enumerate(LEVELS):
            ax = axes[i][j]
            edges = np.linspace(lo, hi, int(round((hi - lo) / w)) + 1)
            h, _ = np.histogram(v, bins=edges)
            pct = 100.0 * h / len(v)
            ax.bar(edges[:-1], pct, width=w, align="edge", color=BAR, edgecolor="#ffffff", linewidth=0.4)
            for x0, y0 in zip(edges[:-1], pct):
                if y0 >= 0.05:
                    ax.text(x0 + w / 2, y0, " %.1f%%" % y0, rotation=90, ha="center", va="bottom", fontsize=4.2,
                            color=INK2)
            ax.set_xlim(lo, hi)
            # nothing in this range: keep a sane y axis; otherwise leave headroom for the rotated labels
            ax.set_ylim(0, 100 if h.sum() == 0 else pct.max() * 1.3)
            ticks = np.linspace(lo, hi, 6)
            ax.set_xticks(ticks, ["%g" % round(t, 3) for t in ticks])
            ax.yaxis.set_major_formatter(lambda x, _: "%g%%" % x)
            style(ax)
            below = 100.0 * (v < lo).sum() / len(v)
            if lo > 0:
                ax.text(0.02, 0.93, "<%g: %.1f%%" % (lo, below), transform=ax.transAxes, fontsize=5.5,
                        color=INK2, va="top")
            if i == 0:
                ax.set_title(title, fontsize=7, color=INK2, loc="left")
            if j == 0:
                ax.set_ylabel("%s\nn=%d" % (field, len(v)), rotation=0, ha="right", va="center", fontsize=7,
                              color=INK, labelpad=6)
    fig.suptitle("%s: distribution of field confidence (%d images)" % (doc, n_img), x=0.06, ha="left",
                 fontsize=11, color=INK, fontweight="bold")
    fig.text(0.06, 0.955, "Bars = share of the field's cells in each bin. Zoomed charts show only the range; "
             "the share outside is written in the corner.", fontsize=7, color=INK2)
    fig.subplots_adjust(left=0.19, right=0.97, top=0.93, bottom=0.04, hspace=0.75, wspace=0.22)
    pdf.savefig(fig)
    plt.close(fig)


def threshold_page(pdf, recs, ok_keys, wrong_keys, wrong_status):
    """For each card type: how many OK images survive 'all fields >= t', and how many wrong-field images pass."""
    grid = [0.0, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999]
    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    ax.axis("off")
    fig.suptitle("Extra confidence constraint: min over the image's fields >= t", x=0.06, ha="left", fontsize=11,
                 color=INK, fontweight="bold")
    fig.text(0.06, 0.945, "OK = every field read correctly against ground truth.\n'Wrong' = images whose status is "
             "'%s' (some field wrong).\n'Wrong still passing' = wrong images that would be wrongly kept as OK at "
             "that t." % wrong_status, fontsize=7, color=INK2, va="top")
    y, lines = 0.89, []
    out = []
    for d in DOCS:
        ok = [min(f for k, f in per.items() if k != "qrcode") for doc, key, per in recs
              if doc == d and key in ok_keys and len(per) > 1]
        bad = [min(f for k, f in per.items() if k != "qrcode") for doc, key, per in recs
               if doc == d and key in wrong_keys and len(per) > 1]
        if not ok:
            continue
        out.append(d)
        rows = [["t", "OK kept", "% of OK", "wrong still passing", "% of wrong"]]
        for t in grid:
            k_ok, k_bad = sum(m >= t for m in ok), sum(m >= t for m in bad)
            rows.append(["%g" % t, str(k_ok), "%.1f%%" % (100.0 * k_ok / len(ok)), str(k_bad),
                         "%.1f%%" % (100.0 * k_bad / len(bad)) if bad else "-"])
            lines.append("%s t=%g: OK kept %d/%d, wrong passing %d/%d" % (d, t, k_ok, len(ok), k_bad, len(bad)))
        fig.text(0.06, y, "%s   (OK images: %d, wrong images: %d)" % (d, len(ok), len(bad)), fontsize=9, color=INK,
                 fontweight="bold")
        tb = ax.table(cellText=rows[1:], colLabels=rows[0], bbox=[0.04, y - 0.30 - 0.0, 0.9, 0.27],
                      transform=fig.transFigure, cellLoc="center")
        tb.auto_set_font_size(False)
        tb.set_fontsize(7)
        for (r, c), cell in tb.get_celld().items():
            cell.set_edgecolor(GRID)
            cell.set_text_props(color=INK if r else INK2)
            cell.set_facecolor("#ffffff" if r else "#f3f2ef")
        y -= 0.36
    pdf.savefig(fig)
    plt.close(fig)
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ocr-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--images-csv", type=Path, help="images.csv from gt_compare.py: restrict to --status")
    ap.add_argument("--status", default="ok", help="image status to plot (default ok)")
    ap.add_argument("--wrong-status", default="need_b4", help="status of images with a wrong field")
    a = ap.parse_args()

    keep = ok_keys = wrong_keys = None
    if a.images_csv:
        ok_keys = set(status_keys(a.images_csv, {a.status}))
        wrong_keys = set(status_keys(a.images_csv, {a.wrong_status}))
        keep = ok_keys | wrong_keys
    conf_all, n_all, recs = load(a.ocr_root, keep)
    if a.images_csv:
        conf, n_img, _ = load(a.ocr_root, ok_keys)
    else:
        conf, n_img = conf_all, n_all
    if not any(conf.values()):
        sys.exit("no confidence values found under %s" % a.ocr_root)
    pages = 0
    with PdfPages(a.out) as pdf:
        if not a.images_csv:
            heatmap_page(pdf, conf, n_img)
            pages += 1
        for d in DOCS:
            if conf[d]:
                doc_page(pdf, d, sorted(conf[d].items()), n_img[d])
                pages += 1
        if a.images_csv:
            for line in threshold_page(pdf, recs, ok_keys, wrong_keys, a.wrong_status):
                print(line, file=sys.stderr)
            pages += 1
        pdf.infodict()["Title"] = "OCR field confidence distribution"
    print("%s: %d pages, %d images" % (a.out, pages, sum(n_img.values())), file=sys.stderr)


if __name__ == "__main__":
    main()
