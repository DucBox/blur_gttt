#!/usr/bin/env python3
"""Readable side-by-side page: old 'focus' vs new regional 'dof' blur, next to real false accepts.

One row per source card, columns: original | focus L2 (old, NOK) | dof light (OK) | dof NOK | dof heavy NOK.
Every cell = the full card as the model sees it (576x352, yellow box = zoomed area) + a 2x zoom of the small-text
block + (synthetic) a blur map (blue = sharp, red = blurry). A second section shows the real false accepts the same
way. Captions are in the HTML (Vietnamese). The images are ID cards: keep the output local.

Usage:
    python local_blur_compare.py --src-dir data/sharp_src --ocr-root data/export_4788/ocr \\
        --far-dir far_sample_20 --out-dir /tmp/local_blur_compare [--bands proposed|current] [--per-doc 2]
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "convnext_cls"))
from prod import cut_card                                    # noqa: E402
import local_blur as lb                                      # noqa: E402
from local_blur_review import focus_config, focus_radius, find_json, model_input, INPUT   # noqa: E402

BANDS = {
    "current": {"L1": (0.0018, 0.0033), "L2": (0.0040, 0.0054), "L3": (0.0060, 0.0080)},
    # from the 20 real false accepts (small-text sharpness kept: median 0.19 -> r 0.0025); the lightest quartile
    # (r ~0.0017) was judged too sharp by eye (noise / JPEG inflate the Laplacian of real photos), so NOK starts
    # at 0.0022 and 0.0014-0.0022 is left as a gap
    "proposed": {"L1": (0.0006, 0.0014), "L2": (0.0022, 0.0040), "L3": (0.0045, 0.0065)},
}
ZOOM = {"CCCD_BACK_CHIP": (0.0, 0.0, 0.56, 0.32), "CC_BACK_CHIP": (0.0, 0.25, 0.75, 0.62),
        "CC_FRONT_CHIP": (0.25, 0.38, 0.95, 0.98), "CCCD_FRONT_CHIP": (0.25, 0.55, 1.0, 1.0)}
ZOOM_NAME = {"CCCD_BACK_CHIP": "đặc điểm nhận dạng + ngày cấp + Cục trưởng",
             "CC_BACK_CHIP": "nơi đăng ký khai sinh + ngày cấp / hết hạn",
             "CC_FRONT_CHIP": "các trường chữ nhỏ (ngày sinh, giới tính, quốc tịch)",
             "CCCD_FRONT_CHIP": "ngày sinh, quê quán, nơi thường trú"}


def views(card, doc, rmap=None, vmax=None):
    """full card (with zoom box) + 2x zoom of the small-text block (+ blur map)."""
    W, H = INPUT
    full = model_input(card)
    u0, v0, u1, v1 = ZOOM[doc]
    zoom = full[int(v0 * H):int(v1 * H), int(u0 * W):int(u1 * W)]
    zoom = cv2.resize(zoom, (zoom.shape[1] * 2, zoom.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(full, (int(u0 * W), int(v0 * H)), (int(u1 * W) - 1, int(v1 * H) - 1), (0, 215, 255), 2)
    hm = None
    if rmap is not None:
        hm = cv2.applyColorMap(np.clip(rmap / vmax * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
        hm = cv2.addWeighted(cv2.resize(full, INPUT), 0.35, cv2.resize(hm, INPUT), 0.65, 0)
    return full, zoom, hm


def save(img, out, name):
    if img is None:
        return ""
    cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--ocr-root", required=True)
    ap.add_argument("--far-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bands", choices=list(BANDS), default="proposed")
    ap.add_argument("--per-doc", type=int, default=2, help="source cards per document type")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out_dir)
    (out / "img").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    lb.DOF_LEVELS.update(BANDS[a.bands])

    srcs, per = [], {}
    for p in sorted(Path(a.src_dir).glob("*.jpg")):
        js = find_json(p.name, a.ocr_root)
        if js is None:
            continue
        info = json.loads(js.read_text())
        d = info["information"][0]
        card = cut_card(p.read_bytes(), info)[0]
        if card is None or per.get(d["document"], 0) >= a.per_doc:
            continue
        per[d["document"]] = per.get(d["document"], 0) + 1
        srcs.append((p, info, d, card))
    srcs.sort(key=lambda s: s[2]["document"])

    cols = [("original", "Ảnh gốc (nét)", "OK"),
            ("focus", "focus CŨ — mức L2", "NOK"),
            ("L1", "dof MỚI — mờ nhẹ", "OK"),
            ("L2", "dof MỚI — mờ NOK", "NOK"),
            ("L3", "dof MỚI — mờ nặng", "NOK")]
    rows = []
    for i, (p, info, d, card) in enumerate(srcs):
        doc = d["document"]
        raw = cv2.imread(str(p))
        w, h = d["card_size"]
        gu, gv = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
        vmax = BANDS[a.bands]["L3"][1]
        cells = []
        for key, title, lab in cols:
            if key == "original":
                f, z, hm = views(card, doc)
                note = ""
            elif key == "focus":
                c = focus_config(rng)
                u, v = lb.card_uv(raw.shape, d)
                img = lb.spatial_defocus(raw, focus_radius(c, u, v, w, h) * lb.card_geometry(d)[1])
                f, z, hm = views(cut_card(cv2.imencode(".png", img)[1].tobytes(), info)[0], doc,
                                 focus_radius(c, gu, gv, w, h), vmax)
                note = "vùng nét hoàn toàn + mờ dồn về 1 góc"
            else:
                cfg = lb.dof_config(rng, doc, (w, h), key)
                img, _ = lb.dof_blur(raw, d, cfg)
                f, z, hm = views(cut_card(cv2.imencode(".png", img)[1].tobytes(), info)[0], doc,
                                 lb.radius(cfg, gu, gv, w / h), vmax)
                zr = lb.zone_radii(cfg, doc, w / h)
                big = max(zr["big"].values())
                note = (f"nét vào {'chữ to (MRZ/số/tên)' if cfg['af'] == 'big_text' else 'điểm ngẫu nhiên'}, "
                        f"thẻ nghiêng {'trên/dưới' if cfg['axis'] == 'vertical' else 'trái/phải' if cfg['axis'] == 'horizontal' else 'chéo'}; "
                        f"{cfg['text_share_at_target']:.0%} diện tích chữ nhỏ mờ ≥ mức của cột; vùng mờ nhất: {cfg['worst_zone']}; "
                        f"chữ nhỏ mờ gấp {cfg['target'] / max(big, 1e-9):.1f}× chữ to")
            base = f"r{i:02d}_{key}"
            cells.append({"title": title, "label": lab, "note": note,
                          "full": save(f, out / "img", base + "_full.jpg"),
                          "zoom": save(z, out / "img", base + "_zoom.jpg"),
                          "map": save(hm, out / "img", base + "_map.jpg")})
        rows.append((p.name, doc, cells))
        print(f"rendered {p.name} ({doc})")

    far = []
    for p in sorted(Path(a.far_dir).glob("*.png")):
        js = find_json(p.name.split("_", 2)[-1], a.ocr_root)
        if js is None:
            continue
        doc = json.loads(js.read_text())["information"][0]["document"]
        f, z, _ = views(cv2.imread(str(p)), doc)
        far.append((p.name, doc, save(f, out / "img", f"far_{p.stem}_full.jpg"),
                    save(z, out / "img", f"far_{p.stem}_zoom.jpg")))

    bands = BANDS[a.bands]
    css = """body{font-family:-apple-system,Segoe UI,Arial,sans-serif;margin:24px;color:#222;max-width:2300px}
h1{font-size:24px}h2{margin-top:36px;border-bottom:2px solid #333;padding-bottom:4px}
.howto{background:#f4f7fb;border-left:4px solid #3b7ddd;padding:10px 16px;margin:12px 0;line-height:1.6}
table{border-collapse:collapse}td{vertical-align:top;padding:6px;border:1px solid #ddd}
th{background:#333;color:#fff;padding:8px;font-size:15px}td img{width:576px;display:block;margin-bottom:4px}
.tag{display:inline-block;padding:2px 8px;border-radius:10px;color:#fff;font-weight:bold;font-size:12px}
.OK{background:#2e9d4a}.NOK{background:#d33}.note{font-size:12px;color:#555;margin-top:4px}
.rowh{background:#fafafa;font-weight:bold;width:auto}.far td img{width:576px}"""
    html = [f"<html><head><meta charset='utf-8'><title>So sánh blur cục bộ</title><style>{css}</style></head><body>",
            "<h1>Blur cục bộ: <i>focus</i> cũ vs <i>dof</i> mới, so với ảnh thật bị lọt (FAR)</h1>",
            "<div class='howto'><b>Cách đọc:</b> mỗi ô có 3 ảnh từ trên xuống: "
            "<b>(1)</b> nguyên thẻ đúng như model nhìn (576×352, hiển thị đúng kích thước, không thu nhỏ), khung <b style='color:#d9a400'>vàng</b> là vùng được phóng to; "
            "<b>(2)</b> vùng chữ nhỏ phóng to 2×; "
            "<b>(3)</b> bản đồ độ mờ: <b style='color:#2a5bd7'>xanh = nét</b>, <b style='color:#d33'>đỏ = mờ</b>.<br>"
            "Cần thấy ở cột <i>dof MỚI</i>: không còn vùng nét tuyệt đối; chữ to (MRZ / số / tên) nét hơn; "
            "chữ nhỏ ở vùng khung vàng mờ — giống ảnh thật ở mục 2. "
            f"Cột <i>focus CŨ</i>: có dải nét hoàn toàn, chỗ mờ nhất thường rơi vào QR / vân tay / MRZ.<br>"
            f"Dải dùng cho dof ({a.bands}): mờ nhẹ (OK) bán kính {bands['L1'][0]:.4f}–{bands['L1'][1]:.4f}, "
            f"NOK {bands['L2'][0]:.4f}–{bands['L2'][1]:.4f}, nặng {bands['L3'][0]:.4f}–{bands['L3'][1]:.4f} "
            "× chiều rộng thẻ (đo tại vùng chữ nhỏ mờ nhất).</div>",
            "<h2>1. Cùng một thẻ, các kiểu blur</h2><table><tr>"
            + "".join(f"<th>{t}</th>" for _, t, _ in cols) + "</tr>"]
    for name, doc, cells in rows:
        html.append(f"<tr><td class='rowh' colspan='{len(cols)}'>{doc} — {name} — vùng phóng to: {ZOOM_NAME[doc]}</td></tr><tr>")
        for c in cells:
            html.append(f"<td><span class='tag {c['label']}'>{c['label']}</span> <b>{c['title']}</b>"
                        f"<img src='img/{c['full']}'><img src='img/{c['zoom']}'>"
                        + (f"<img src='img/{c['map']}'>" if c["map"] else "")
                        + (f"<div class='note'>{c['note']}</div>" if c["note"] else "") + "</td>")
        html.append("</tr>")
    html.append("</table><h2>2. Ảnh thật bị lọt (FAR, production gán NOK)</h2>"
                "<div class='howto'>So vùng phóng to ở đây với cột <i>dof MỚI — mờ NOK</i> ở mục 1: "
                "mức mờ và vị trí mờ nên tương tự.</div><table class='far'><tr>")
    for k, (name, doc, f, z) in enumerate(far):
        if k and k % 3 == 0:
            html.append("</tr><tr>")
        html.append(f"<td><b>{doc}</b><br><span class='note'>{name}</span><img src='img/{f}'><img src='img/{z}'></td>")
    html.append("</tr></table></body></html>")
    (out / "index.html").write_text("\n".join(html), encoding="utf-8")
    print(f"-> {out / 'index.html'}")


if __name__ == "__main__":
    main()
