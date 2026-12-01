#!/usr/bin/env python3
"""Evaluate the regional 'dof' blur (local_blur.py) against the old 'focus' mode and against real false accepts.

1. geometry stats (no rendering, many random draws per document type), old focus L2 vs new dof L2:
     - share of the card left perfectly sharp (radius 0)
     - share of NOK draws whose blurriest small-text zone is still below the L2 band (labelled NOK, text readable)
     - share of draws where the big text (MRZ / id / name) is blurrier than the blurriest small-text zone
2. zone sharpness at the model input size (576x352): for every card, Laplacian variance per zone, divided by the
   median of the same zone on sharp cards of the same document type:
     big   = sharpness kept by the big text (MRZ ...),  fine = sharpness kept by the worst small-text zone
   real false accepts vs dof L2 / focus L2 / uniform defocus L2 rendered on sharp sources -> scatter plot
3. visual sheets: per source card original | focus L2 | dof L1 | dof L2 | dof L3 | dof L2 radius map, and
   a crop sheet of the small-text block next to the real false accepts.
Writes <out-dir>/index.html (+ jpg). The images are ID cards: keep the output local.

Usage:
    python local_blur_review.py --src-dir data/sharp_src --ocr-root data/export_4788/ocr \\
        --far-dir far_sample_20 --out-dir /tmp/local_blur_review
"""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "convnext_cls"))
from prod import cut_card                                   # noqa: E402  (exact production card cut)
import local_blur as lb                                     # noqa: E402

# old 'focus' mode of blur_augment.py (copied constants, L2 band of FOCUS_LEVELS)
F_EDGE_SHARE, F_EDGE_IN, F_MIN_OFF, F_TILT_SPREAD = 0.6, (0.03, 0.15), 0.15, 60
F_BAND, F_GAMMA, F_L2 = (0.05, 0.25), (0.7, 1.5), (0.0090, 0.0110)
DEFOCUS_L2 = (0.0040, 0.0054)
INPUT = (576, 352)


def focus_config(rng):
    if rng.uniform() < F_EDGE_SHARE:
        side, along, inward = int(rng.integers(4)), rng.uniform(0.03, 0.97), rng.uniform(*F_EDGE_IN)
        u, v = [(along, inward), (1 - inward, along), (along, 1 - inward), (inward, along)][side]
        ang = np.degrees(np.arctan2(0.5 - v, 0.5 - u)) + rng.uniform(-F_TILT_SPREAD, F_TILT_SPREAD)
    else:
        while True:
            u, v = rng.uniform(0.05, 0.95, size=2)
            if np.hypot(u - 0.5, v - 0.5) >= F_MIN_OFF:
                break
        ang = rng.uniform(0, 360)
    return {"uv": (u, v), "angle": ang, "band": rng.uniform(*F_BAND), "gamma": rng.uniform(*F_GAMMA),
            "R": rng.uniform(*F_L2)}


def focus_radius(cfg, u, v, w, h):
    """Old focus mode: radius 0 in a band through the focus point, R at the farthest card corner."""
    x, y = np.asarray(u, float) * w, np.asarray(v, float) * h
    p = np.array([cfg["uv"][0] * w, cfg["uv"][1] * h])
    n = np.array([np.cos(np.radians(cfg["angle"])), np.sin(np.radians(cfg["angle"]))])
    dist = np.abs((x - p[0]) * n[0] + (y - p[1]) * n[1])
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    dmax = max(float(np.abs((corners - p) @ n).max()), 1.0)
    hb = cfg["band"] / 2
    return np.clip((dist / dmax - hb) / (1 - hb), 0, 1) ** cfg["gamma"] * cfg["R"]


# ---------------------------------------------------------------- 1. geometry stats

def geometry_stats(n_draws, seed):
    rng = np.random.default_rng(seed)
    card = {"CCCD_BACK_CHIP": (1478, 943), "CC_BACK_CHIP": (1437, 863), "CCCD_FRONT_CHIP": (734, 471),
            "CC_FRONT_CHIP": (630, 400)}
    gu, gv = np.meshgrid(np.linspace(0, 1, 60), np.linspace(0, 1, 40))
    rows = []
    for doc, (w, h) in card.items():
        zf, zb = lb.ZONES[doc]["fine"], lb.ZONES[doc]["big"]
        res = {"focus": [], "dof": []}
        for _ in range(n_draws):
            c = focus_config(rng)
            rmap = focus_radius(c, gu, gv, w, h)
            fine = {z: focus_radius(c, *lb._zone_grid(b), w, h).mean() for z, b in zf.items()}
            big = max(focus_radius(c, *lb._zone_grid(b), w, h).mean() for b in zb.values())
            res["focus"].append(((rmap <= 1e-9).mean(), max(fine.values()), big))
            d = lb.dof_config(rng, doc, (w, h), "L2")
            rmap = lb.radius(d, gu, gv, w / h)
            zr = lb.zone_radii(d, doc, w / h)
            res["dof"].append(((rmap <= 1e-9).mean(), max(zr["fine"].values()), max(zr["big"].values())))
        for mode, vals in res.items():
            a = np.array(vals)
            rows.append({"doc": doc, "mode": mode,
                         "sharp_area": float(a[:, 0].mean()),
                         "nok_text_readable": float((a[:, 1] < DEFOCUS_L2[0]).mean()),
                         "big_blurrier_than_text": float((a[:, 2] > a[:, 1]).mean())})
    return rows


# ---------------------------------------------------------------- 2. zone sharpness

def model_input(card_bgr):
    return cv2.resize(card_bgr, INPUT, interpolation=cv2.INTER_AREA)


def zone_sharpness(card_bgr, doc):
    g = cv2.cvtColor(model_input(card_bgr), cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    W, H = INPUT
    out = {}
    for kind, zs in lb.ZONES[doc].items():
        for z, (u0, v0, u1, v1) in zs.items():
            out[(kind, z)] = float(lap[int(v0 * H):int(v1 * H), int(u0 * W):int(u1 * W)].var())
    return out


def profile(sharp, ref):
    """(big, fine): sharpness kept by the big text and by the worst small-text zone, vs sharp references."""
    big = np.mean([sharp[k] / ref[k] for k in sharp if k[0] == "big"])
    fine = min(sharp[k] / ref[k] for k in sharp if k[0] == "fine")
    return float(big), float(fine)


# ---------------------------------------------------------------- drawing

def label(img, text, h=26):
    img = cv2.copyMakeBorder(img, h, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(img, text, (4, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def radius_overlay(card_bgr, r_card, doc, target):
    """Heat map of the radius on the cut card + small-text (green) / big-text (blue) zones with their radius."""
    W, H = INPUT
    base = model_input(card_bgr)
    hm = cv2.applyColorMap(np.clip(r_card / (1.6 * target) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    out = cv2.addWeighted(base, 0.55, cv2.resize(hm, INPUT), 0.45, 0)
    for kind, col in (("fine", (0, 200, 0)), ("big", (255, 80, 0))):
        for z, (u0, v0, u1, v1) in lb.ZONES[doc][kind].items():
            p0, p1 = (int(u0 * W), int(v0 * H)), (int(u1 * W) - 1, int(v1 * H) - 1)
            cv2.rectangle(out, p0, p1, col, 1)
            rr = r_card[int(v0 * r_card.shape[0]):int(v1 * r_card.shape[0]),
                        int(u0 * r_card.shape[1]):int(u1 * r_card.shape[1])].mean()
            cv2.putText(out, f"{z} {rr / DEFOCUS_L2[0]:.2f}", (p0[0] + 2, p0[1] + 11), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def scatter(points, path, size=520):
    """points: {category: [(big, fine), ...]} -> scatter image (log-free, axes 0..1.3)."""
    cols = {"real false accept": (0, 0, 220), "dof L2 (new)": (0, 160, 0), "focus L2 (old)": (220, 120, 0),
            "defocus L2 (uniform)": (150, 150, 150), "dof L1 (new, OK)": (120, 220, 120)}
    m, lim = 60, 1.3
    img = np.full((size + m, size + m + 210, 3), 255, np.uint8)
    to = lambda x, y: (int(m + x / lim * size), int(size - y / lim * size))
    cv2.rectangle(img, to(0, 0), to(lim, lim), (0, 0, 0), 1)
    for t in np.arange(0, lim + 1e-6, 0.2):
        cv2.putText(img, f"{t:.1f}", (to(t, 0)[0] - 8, size + 18), 0, 0.4, (0, 0, 0), 1)
        cv2.putText(img, f"{t:.1f}", (12, to(0, t)[1] + 4), 0, 0.4, (0, 0, 0), 1)
    cv2.putText(img, "big text sharpness kept (MRZ / id / name)", (m + 40, size + 45), 0, 0.5, (0, 0, 0), 1)
    cv2.putText(img, "worst small-text zone", (2, 30), 0, 0.45, (0, 0, 0), 1)
    for i, (cat, pts) in enumerate(points.items()):
        for x, y in pts:
            cv2.circle(img, to(min(x, lim), min(y, lim)), 5 if cat == "real false accept" else 3, cols[cat], -1)
        cv2.circle(img, (size + m + 20, 40 + 22 * i), 5, cols[cat], -1)
        cv2.putText(img, cat, (size + m + 32, 45 + 22 * i), 0, 0.45, (0, 0, 0), 1)
    cv2.imwrite(str(path), img)


# ---------------------------------------------------------------- main

def find_json(name, ocr_root):
    m = re.search(r"pair_(\d+)_(\d+)_(.+?)(?:\.\w+)?$", name)
    cands = sorted((Path(ocr_root) / f"pair_{m[1]}").glob(f"{m[2]}_*.json")) if m else []
    return cands[0] if len(cands) == 1 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-dir", required=True, help="sharp raw photos pair_<id>_<side>_<name>.jpg")
    ap.add_argument("--ocr-root", required=True)
    ap.add_argument("--far-dir", required=True, help="real false-accept cards (already cut), names with pair_<id>_<side>")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--draws", type=int, default=3, help="dof / focus renders per source and level")
    ap.add_argument("--geo-draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    # 1. geometry
    geo = geometry_stats(a.geo_draws, a.seed)
    print("geometry (L2 draws):")
    for r in geo:
        print(f"  {r['doc']:16s} {r['mode']:6s} sharp area {r['sharp_area']:6.1%} | NOK with readable text "
              f"{r['nok_text_readable']:6.1%} | big text blurrier than small text {r['big_blurrier_than_text']:6.1%}")

    # sources
    srcs = []
    for p in sorted(Path(a.src_dir).glob("*.jpg")):
        js = find_json(p.name, a.ocr_root)
        if js is None:
            continue
        info = json.loads(js.read_text())
        card, err, _ = cut_card(p.read_bytes(), info)
        if card is None:
            continue
        srcs.append((p, info, info["information"][0], card))
    refs = {}
    for _, _, d, card in srcs:
        refs.setdefault(d["document"], []).append(zone_sharpness(card, d["document"]))
    ref = {doc: {k: float(np.median([s[k] for s in ss])) for k in ss[0]} for doc, ss in refs.items()}

    points = {"real false accept": [], "dof L2 (new)": [], "dof L1 (new, OK)": [], "focus L2 (old)": [],
              "defocus L2 (uniform)": []}
    crops = {"real false accept": [], "dof L2 (new)": [], "focus L2 (old)": [], "defocus L2 (uniform)": []}
    crop_box = {"CCCD_BACK_CHIP": (0.0, 0.0, 0.56, 0.32), "CC_BACK_CHIP": (0.0, 0.25, 0.75, 0.62),
                "CC_FRONT_CHIP": (0.25, 0.38, 0.95, 0.98), "CCCD_FRONT_CHIP": (0.25, 0.55, 1.0, 1.0)}

    def crop(card, doc):
        u0, v0, u1, v1 = crop_box[doc]
        im = model_input(card)
        W, H = INPUT
        c = im[int(v0 * H):int(v1 * H), int(u0 * W):int(u1 * W)]
        return cv2.resize(c, (int(c.shape[1] * 300 / c.shape[0]), 300), interpolation=cv2.INTER_CUBIC)

    # real false accepts
    for p in sorted(Path(a.far_dir).glob("*.png")):
        js = find_json(p.name.split("_", 2)[-1] if p.name.count("pair_") > 1 else p.name, a.ocr_root)
        if js is None:
            continue
        doc = json.loads(js.read_text())["information"][0]["document"]
        if doc not in ref:
            continue
        card = cv2.imread(str(p))
        points["real false accept"].append(profile(zone_sharpness(card, doc), ref[doc]))
        crops["real false accept"].append((doc, label(crop(card, doc), f"REAL {p.name[:26]}")))

    # synthetic renders
    sheets = []
    for si, (p, info, d, card) in enumerate(srcs):
        doc = d["document"]
        raw = cv2.imread(str(p))
        w, h = d["card_size"]
        row, heat = [label(model_input(card), f"original {doc}")], None
        for k in range(a.draws):
            c = focus_config(rng)
            u, v = lb.card_uv(raw.shape, d)
            fimg = lb.spatial_defocus(raw, focus_radius(c, u, v, w, h) * lb.card_geometry(d)[1])
            fcard = cut_card(cv2.imencode(".png", fimg)[1].tobytes(), info)[0]
            points["focus L2 (old)"].append(profile(zone_sharpness(fcard, doc), ref[doc]))
            if k == 0:
                row.append(label(model_input(fcard), "focus L2 (old)"))
                crops["focus L2 (old)"].append((doc, label(crop(fcard, doc), f"focus L2 {p.name[:20]}")))
            for lvl in ("L1", "L2", "L3"):
                if lvl != "L2" and k > 0:
                    continue
                cfg = lb.dof_config(rng, doc, (w, h), lvl)
                dimg, _ = lb.dof_blur(raw, d, cfg)
                dcard = cut_card(cv2.imencode(".png", dimg)[1].tobytes(), info)[0]
                if lvl in ("L1", "L2"):
                    points[f"dof {lvl} (new{', OK' if lvl == 'L1' else ''})"].append(
                        profile(zone_sharpness(dcard, doc), ref[doc]))
                if k == 0:
                    row.append(label(model_input(dcard), f"dof {lvl} (new) af={cfg['af']} axis={cfg['axis']}"))
                    if lvl == "L2":
                        gu, gv = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
                        heat = label(radius_overlay(dcard, lb.radius(cfg, gu, gv, w / h), doc, cfg["target"]),
                                     "dof L2 radius / L2 lower bound per zone")
                        crops["dof L2 (new)"].append((doc, label(crop(dcard, doc), f"dof L2 {p.name[:22]}")))
            r = rng.uniform(*DEFOCUS_L2) * lb.card_geometry(d)[1]
            ucard = cut_card(cv2.imencode(".png", cv2.filter2D(raw, -1, lb.disc_kernel(r)))[1].tobytes(), info)[0]
            points["defocus L2 (uniform)"].append(profile(zone_sharpness(ucard, doc), ref[doc]))
            if k == 0:
                crops["defocus L2 (uniform)"].append((doc, label(crop(ucard, doc), f"defocus L2 {p.name[:20]}")))
        row.append(heat)
        grid = [np.hstack(row[i:i + 3]) for i in range(0, 6, 3)]
        sheet = np.vstack(grid)
        f = out / f"sheet_{si:02d}_{doc}.jpg"
        cv2.imwrite(str(f), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        sheets.append((p.name, doc, f.name))
        print(f"rendered {p.name} ({doc})")

    scatter(points, out / "scatter.jpg")

    # crop sheets per document type: real false accepts next to each synthetic kind
    crop_files = []
    for doc in crop_box:
        rows = []
        for cat, items in crops.items():
            ims = [im for dd, im in items if dd == doc][:4]
            if ims:
                hh = max(i.shape[0] for i in ims)
                ims = [cv2.copyMakeBorder(i, 0, hh - i.shape[0], 0, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                       for i in ims]
                rows.append(np.hstack(ims))
        if rows:
            ww = max(r.shape[1] for r in rows)
            rows = [cv2.copyMakeBorder(r, 0, 10, 0, ww - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
                    for r in rows]
            f = out / f"crops_{doc}.jpg"
            cv2.imwrite(str(f), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
            crop_files.append((doc, f.name))

    summary = {cat: (np.median([p[0] for p in v]) if v else None, np.median([p[1] for p in v]) if v else None, len(v))
               for cat, v in points.items()}
    print("\nzone sharpness kept (median): category | big text | worst small-text zone | n")
    for cat, (b, fz, n) in summary.items():
        if n:
            print(f"  {cat:22s} {b:5.2f} {fz:5.2f} {n:3d}")

    html = ["<html><head><meta charset='utf-8'><title>Regional blur review</title>",
            "<style>body{font-family:sans-serif;margin:20px}img{max-width:100%;border:1px solid #ccc}"
            "td,th{padding:4px 10px;border-bottom:1px solid #ddd}</style></head><body>",
            "<h1>Regional blur: old 'focus' vs new 'dof'</h1>",
            "<h2>1. Geometry (L2 = NOK draws)</h2><table><tr><th>doc</th><th>mode</th><th>card area with no blur</th>"
            "<th>NOK but small text still readable</th><th>big text blurrier than small text</th></tr>"]
    html += [f"<tr><td>{r['doc']}</td><td>{r['mode']}</td><td>{r['sharp_area']:.1%}</td>"
             f"<td>{r['nok_text_readable']:.1%}</td><td>{r['big_blurrier_than_text']:.1%}</td></tr>" for r in geo]
    html += ["</table><h2>2. Zone sharpness vs real false accepts (model input 576x352)</h2>",
             "<p>Each dot is a card: x = sharpness kept by the big text, y = by the worst small-text zone "
             "(1 = as sharp as the sharp references). Real false accepts sit bottom-right: big text kept, small text "
             "gone.</p><table><tr><th>category</th><th>big text (median)</th><th>worst small text (median)</th>"
             "<th>n</th></tr>"]
    html += [f"<tr><td>{c}</td><td>{b:.2f}</td><td>{fz:.2f}</td><td>{n}</td></tr>"
             for c, (b, fz, n) in summary.items() if n]
    html += ["</table><img src='scatter.jpg'>", "<h2>3. Small-text block: real false accepts vs synthetic</h2>"]
    html += [f"<h3>{doc}</h3><p>rows: real false accept / dof L2 / focus L2 / uniform defocus L2</p>"
             f"<img src='{f}'>" for doc, f in crop_files]
    html += ["<h2>4. Per source card</h2><p>original | focus L2 (old) | dof L1 | dof L2 | dof L3 | "
             "dof L2 radius map (zone radius / L2 lower bound; green = small text, blue = big text)</p>"]
    html += [f"<h3>{n} ({doc})</h3><img src='{f}'>" for n, doc, f in sheets]
    html += ["</body></html>"]
    (out / "index.html").write_text("\n".join(html), encoding="utf-8")
    print(f"\n-> {out / 'index.html'}")


if __name__ == "__main__":
    main()
