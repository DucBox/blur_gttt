#!/usr/bin/env python3
"""Review page of the card-mode blur causes exactly as blur_build_dataset.py renders them: for every document type,
every cause of BUILD_MIX (region has its own page: local_blur_samples.py) alone and with each second cause of
GLOBAL_COMBO (smear with / without washout, lowlight dark / brightened back by the phone). Each row is one draw (angle, tremor path, noise, combo angle fixed)
rendered at L1 min | L1 max | L2 min | L2 max | L3 min | L3 max, as the model sees the card (576x352) with a 2x crop
of small text under it. --real-dir adds real cards (already cut, any image files, file names starting with the
document type) at the top of each document for comparison. The images are ID cards: keep the output local.

Usage:
    python blur_card_samples.py --src-dir data/sharp_src --ocr-root data/export_4788/ocr --out-dir /tmp/card_samples
    python blur_card_samples.py ... --kinds smear,lowlight --real-dir /tmp/missed_cards
"""

import argparse
import html as H
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "convnext_cls"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prod import cut_card                                    # noqa: E402
import blur_augment as ba                                    # noqa: E402
import local_blur as lb                                      # noqa: E402
from local_blur_review import find_json, model_input, INPUT  # noqa: E402
from local_blur_grid import PICK                             # noqa: E402

NAME = {"defocus": "defocus", "gaussian": "gaussian", "motion": "chuyển động thẳng", "shake": "rung tay",
        "smear": "mờ theo tương phản (khử nhiễu)", "lowlight": "thiếu sáng v2", "lowres": "độ phân giải thấp",
        "zoom": "zoom", "benign": "mờ vùng không quan trọng (luôn OK)"}
# small-text area per document (u0, v0, u1, v1 of the card), shown x2 under each card
CROP = {"CCCD_BACK_CHIP": (0.0, 0.0, 0.55, 0.32), "CC_BACK_CHIP": (0.0, 0.05, 0.55, 0.45),
        "CCCD_FRONT_CHIP": (0.28, 0.25, 0.85, 0.65), "CC_FRONT_CHIP": (0.26, 0.40, 0.82, 0.80)}


def crop(card, doc):
    W, Hh = INPUT
    u0, v0, u1, v1 = CROP.get(doc, (0.0, 0.0, 0.5, 0.4))
    m = model_input(card)[int(v0 * Hh):int(v1 * Hh), int(u0 * W):int(u1 * W)]
    return cv2.resize(m, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)


def variants(kind):
    """(title, combo kind or None, {module global: value} forced for the row) rows for one cause."""
    rows = []
    if kind == "smear":
        rows += [("không bạc màu", None, {"WASH_PROB": 0.0}), ("bạc màu", None, {"WASH_PROB": 1.0})]
    elif kind == "lowlight":
        rows += [("tối (không tự tăng sáng)", None, {"LOWLIGHT_AUTO": 0.0}),
                 ("điện thoại tự tăng sáng", None, {"LOWLIGHT_AUTO": 1.0})]
    else:
        rows.append(("chỉ " + NAME.get(kind, kind), None, {}))
    p, w = ba.GLOBAL_COMBO.get(kind, (0.0, {}))
    for k2 in sorted(w):
        rows.append(("+ " + NAME.get(k2, k2), k2, {}))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--ocr-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--kinds", help="comma list (default: every card-mode cause of BUILD_MIX)")
    ap.add_argument("--real-dir", help="optional folder of real cut cards named <DOCUMENT>_... to show for comparison")
    ap.add_argument("--n-real", type=int, default=6, help="real cards per document (default 6)")
    ap.add_argument("--config", type=Path, help="JSON config override (see blur_augment.py --print-config)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ba.load_config(a.config)
    kinds = a.kinds.split(",") if a.kinds else [k for k in ba.BUILD_MIX if k in ba.CARD_LEVELS or k == "benign"]
    out = Path(a.out_dir)
    (out / "img").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    cols = [(lv, end, t) for lv in ("L1", "L2", "L3") for end, t in (("min", 0.0), ("max", 1.0))]

    def save(card, doc, f):
        cv2.imwrite(str(out / "img" / f"{f}.jpg"), model_input(card), [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(out / "img" / f"{f}_c.jpg"), crop(card, doc), [cv2.IMWRITE_JPEG_QUALITY, 92])

    sections = []
    for doc, key in PICK.items():
        p = next(Path(a.src_dir).glob(f"{key}_*.jpg"))
        info = json.loads(find_json(p.name, a.ocr_root).read_text())
        d = info["information"][0]
        _, cw, _ = ba.card_geometry(d)
        raw = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        cut = lambda im: cut_card(cv2.imencode(".png", cv2.cvtColor(im, cv2.COLOR_RGB2BGR))[1].tobytes(), info)[0]  # noqa: E731
        save(cut(raw), doc, f"{doc}_orig")
        real = []
        if a.real_dir:
            for k, f in enumerate(sorted(Path(a.real_dir).glob(f"{doc}_*"))[:a.n_real]):
                c = cv2.imread(str(f))
                if c is not None:
                    save(c, doc, f"{doc}_real{k}")
                    real.append((f"{doc}_real{k}", f.stem[len(doc) + 1:][:40]))
        blocks = []
        for kind in kinds:
            rows = []
            if kind == "benign":
                if doc not in lb.BENIGN:
                    continue
                bcols = [(f"r {x:.4f}", t) for t in (0.0, 0.33, 0.67, 1.0)
                         for x in [lb.BENIGN_R[0] + t * (lb.BENIGN_R[1] - lb.BENIGN_R[0])]]
                for ri, reg in enumerate(lb.BENIGN[doc]):
                    for k in range(3):                         # 3 draws: position / size / gradient change
                        sd = int(rng.integers(1 << 30))
                        qr = (k % 2 == 0) if doc in lb.BENIGN_QR else None
                        cells = []
                        for ci, (lab, t) in enumerate(bcols + [("max + rung nhẹ", 1.0)]):
                            r_ = np.random.default_rng(sd)
                            cfg = lb.benign_config(r_, doc, reg, t=t, qr=qr)
                            keep = lb.BENIGN_SHAKE_PROB
                            lb.BENIGN_SHAKE_PROB = 1.0 if ci == len(bcols) else 0.0
                            try:
                                img, prm = ba.benign_blur(raw, d, cfg, r_)
                            finally:
                                lb.BENIGN_SHAKE_PROB = keep
                            f = f"{doc}_benign_{ri}_{k}_{ci}"
                            save(cut(img), doc, f)
                            caps = ", ".join(f"{c:.4f}" for _, c in cfg["caps"])
                            cells.append((lab, "L1", f, f"lõi r {cfg['target']:.4f} · lan {cfg['spread']:.2f} · "
                                          f"trần chữ / MRZ / QR {caps}" + (f" · {prm['combo']['kind']}" if prm.get("combo") else "")))
                        title = lb.BENIGN[doc][reg][0] + f" · mẫu {k + 1}"
                        if qr is not None:
                            title += " · lan sang QR" if qr else " · không chạm QR"
                        rows.append((title, cells))
                blocks.append((kind, rows))
                print(doc, kind, file=sys.stderr)
                continue
            for ri, (title, k2, force) in enumerate(variants(kind)):
                seed, ang = int(rng.integers(1 << 30)), float(rng.uniform(*ba.COMBO_ANGLE_G))
                shared = {"angle": float(rng.uniform(0, 180)), "seed": seed,
                          "path": ba.shake_path(np.random.default_rng(seed))}
                cells = []
                for lv, end, t in cols:
                    keep = {g: getattr(ba, g) for g in force}
                    for g, val in force.items():
                        setattr(ba, g, val)
                    try:
                        img, prm = ba.blur_card(kind, raw, lv, t, cw, dict(shared), (k2, ang) if k2 else None)
                    finally:
                        for g, val in keep.items():
                            setattr(ba, g, val)
                    f = f"{doc}_{kind}_{ri}_{lv}_{end}"
                    save(cut(img), doc, f)
                    cap = ", ".join(f"{k} {v}" for k, v in prm.items() if not isinstance(v, (list, dict)))[:150]
                    cells.append((f"{lv} {end}", lv, f, cap))
                head = title + (f" · góc tổ hợp {ang:.0f}°" if k2 else "")
                rows.append((head, cells))
            blocks.append((kind, rows))
            print(doc, kind, file=sys.stderr)
        sections.append((doc, p.name, real, blocks))

    css = """body{font-family:-apple-system,Segoe UI,Arial,sans-serif;margin:24px;color:#222}
h2{margin-top:36px;border-bottom:2px solid #333;padding-bottom:4px}h3{margin:22px 0 2px}
.howto{background:#f4f7fb;border-left:4px solid #3b7ddd;padding:10px 16px;line-height:1.6;max-width:1400px}
.head{margin:12px 0 4px;font-size:14px}.row{display:flex;gap:10px;overflow-x:auto;padding-bottom:8px;align-items:flex-start}
.cell{flex:0 0 auto;width:400px;font-size:11.5px;line-height:1.4}.cell img{display:block;border:1px solid #ccc;width:400px}
.cell img.c{margin-top:2px}.OK{color:#2e9d4a;font-weight:bold}.NOK{color:#d33;font-weight:bold}.REAL{color:#7a3db8;font-weight:bold}
.zoom{cursor:zoom-in}#lb{display:none;position:fixed;inset:0;background:rgba(0,0,0,.88);z-index:9;cursor:zoom-out;
align-items:center;justify-content:center;flex-direction:column;color:#eee;font-size:14px}
#lb img{max-width:96vw;max-height:88vh}#lb.on{display:flex}"""
    js = ("<div id='lb' onclick=\"this.classList.remove('on')\"><img id='lbi'><div id='lbc'></div>"
          "<div style='opacity:.6'>bấm bất kỳ đâu hoặc Esc để đóng</div></div><script>"
          "document.addEventListener('click',e=>{const t=e.target;if(t.classList&&t.classList.contains('zoom')){"
          "document.getElementById('lbi').src=t.src;document.getElementById('lbc').textContent=t.title||'';"
          "document.getElementById('lb').classList.add('on');}});"
          "document.addEventListener('keydown',e=>{if(e.key==='Escape')document.getElementById('lb')"
          ".classList.remove('on');});</script>")
    mix = ", ".join(f"{NAME.get(k, k)} {v:.0%}" for k, v in ba.BUILD_MIX.items())
    comb = "; ".join(f"{NAME.get(k, k)} {p:.0%} → " + "/".join(NAME.get(s, s) for s in w)
                     for k, (p, w) in ba.GLOBAL_COMBO.items())
    page = [f"<html><head><meta charset='utf-8'><title>Mờ toàn thẻ + tổ hợp</title><style>{css}</style></head><body>",
            "<h1>Mờ toàn thẻ: từng kiểu, riêng lẻ và tổ hợp × mức</h1><div class='howto'>"
            "<b>Mỗi dòng = một mẫu</b> (hướng, quỹ đạo rung, nhiễu, góc tổ hợp cố định); các cột là <b>L1 min | L1 max | "
            "L2 min | L2 max | L3 min | L3 max</b>, chỉ mức thay đổi. L1 = OK, L2 / L3 = NOK. Mỗi ô: thẻ ở cỡ model nhìn "
            "(576×352), dưới là vùng chữ nhỏ ×2. Bấm ảnh để phóng to, bấm / Esc để đóng.<br>"
            f"<b>Tỷ lệ kiểu mờ khi build:</b> {H.escape(mix)}.<br><b>Tổ hợp:</b> {H.escape(comb)}. Kiểu tuyến tính chia "
            f"độ nặng theo cầu phương (chính × cos, phụ × sin, góc {ba.COMBO_ANGLE_G[0]:.0f}–{ba.COMBO_ANGLE_G[1]:.0f}°); "
            "khử nhiễu / thiếu sáng giữ nguyên độ mạnh, mờ quang học phụ nhẹ đặt trước bước khử nhiễu.</div>"]
    for doc, name, real, blocks in sections:
        page.append(f"<h2>{doc} <span style='color:#666;font-size:14px'>({H.escape(name)})</span></h2><div class='row'>"
                    f"<div class='cell'><img class='zoom' title='Gốc' src='img/{doc}_orig.jpg'>"
                    f"<img class='c zoom' src='img/{doc}_orig_c.jpg'>Gốc (nét)</div></div>")
        if real:
            page.append("<div class='head'><span class='REAL'>Ảnh thật (để so)</span></div><div class='row'>")
            for f, cap in real:
                page.append(f"<div class='cell'><img class='zoom' title='{H.escape(cap)}' src='img/{f}.jpg'>"
                            f"<img class='c zoom' src='img/{f}_c.jpg'><span class='REAL'>thật</span> {H.escape(cap)}</div>")
            page.append("</div>")
        for kind, rows in blocks:
            page.append(f"<h3>{H.escape(NAME.get(kind, kind))} <span style='color:#666;font-size:13px'>"
                        f"({ba.BUILD_MIX.get(kind, 0):.0%} khi build)</span></h3>")
            for head, cells in rows:
                page.append(f"<div class='head'>{H.escape(head)}</div><div class='row'>")
                for lab, lv, f, cap in cells:
                    tag = "OK" if lv == "L1" else "NOK"
                    page.append(f"<div class='cell'><img class='zoom' title='{H.escape(lab)} {tag}' src='img/{f}.jpg'>"
                                f"<img class='c zoom' src='img/{f}_c.jpg'><span class='{tag}'>{lab} {tag}</span> · "
                                f"{H.escape(cap)}</div>")
                page.append("</div>")
    page.append(js + "</body></html>")
    (out / "index.html").write_text("\n".join(page), encoding="utf-8")
    print(f"-> {out / 'index.html'}")


if __name__ == "__main__":
    main()
