#!/usr/bin/env python3
"""Every combination region x level x band end, rendered on one card per document type.

Rows = blur regions of local_blur.REGIONS, columns = original | L1 min | L1 max | L2 min | L2 max | L3 min | L3 max
(the two ends of every level band, nothing random). Each row also shows the full card at L2 max with the region
box (as the model sees it, 576x352) and its blur map. Crops are the region (+ the fade-out) at 2x the model input
scale. Writes <out-dir>/index.html. The images are ID cards: keep the output local.

Usage:
    python local_blur_grid.py --src-dir data/sharp_src --ocr-root data/export_4788/ocr --out-dir /tmp/local_blur_grid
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
from local_blur_review import find_json, model_input, INPUT  # noqa: E402

SPREAD, BASE = 0.12, 0.3          # fixed for the grid (training draws them at random)
PICK = {"CCCD_BACK_CHIP": "pair_93651", "CC_BACK_CHIP": "pair_12151", "CCCD_FRONT_CHIP": "pair_10531",
        "CC_FRONT_CHIP": "pair_13486"}


def render(raw, info, cfg):
    d = info["information"][0]
    img, _ = lb.dof_blur(raw, d, cfg)
    return cut_card(cv2.imencode(".png", img)[1].tobytes(), info)[0]


def crop_box(box, aspect, pad):
    u0, v0, u1, v1 = box
    return (max(0, u0 - pad), max(0, v0 - pad * aspect), min(1, u1 + pad), min(1, v1 + pad * aspect))


def crop(card, box):
    W, H = INPUT
    im = model_input(card)
    u0, v0, u1, v1 = box
    c = im[int(v0 * H):int(v1 * H), int(u0 * W):int(u1 * W)]
    s = 2 if c.shape[1] < 400 else 1
    return cv2.resize(c, (c.shape[1] * s, c.shape[0] * s), interpolation=cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--ocr-root", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    (out / "img").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    W, H = INPUT

    cols = [("orig", None, None, "Gốc", "OK")]
    for lv in ("L1", "L2", "L3"):
        lo, hi = lb.REGION_LEVELS[lv]
        tag = "OK" if lv == "L1" else "NOK"
        cols += [(lv, 0.0, lo, f"{lv} min", tag), (lv, 1.0, hi, f"{lv} max", tag)]

    sections = []
    for doc, key in PICK.items():
        p = next(Path(a.src_dir).glob(f"{key}_*.jpg"))
        info = json.loads(find_json(p.name, a.ocr_root).read_text())
        d = info["information"][0]
        w, h = d["card_size"]
        aspect = w / h
        raw = cv2.imread(str(p))
        card = cut_card(p.read_bytes(), info)[0]
        gu, gv = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
        rows = []
        for ri, (reg, (title, boxes, heavy)) in enumerate(lb.REGIONS[doc].items()):
            box = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes),
                   max(b[3] for b in boxes))
            cb = crop_box(box, aspect, SPREAD * 0.8)
            if heavy:
                title += f" — bán kính ×{lb.HEAVY_FACTOR}"
            cells = []
            for lv, t, r, name, tag in cols:
                if lv == "orig":
                    im = card
                else:
                    cfg = lb.region_config(rng, doc, reg, lv, t=t, spread=SPREAD, base=BASE, jitter=0,
                                           seed=1000 + ri, area=1.0)  # same shape at every level
                    r = cfg["target"]
                    im = render(raw, info, cfg)
                    if lv == "L2" and t == 1.0:
                        full = model_input(im)
                        hm = cv2.applyColorMap(np.clip(lb.radius(cfg, gu, gv, aspect) / lb.REGION_LEVELS["L3"][1]
                                                       * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
                        hm = cv2.addWeighted(full, 0.35, cv2.resize(hm, INPUT), 0.65, 0)
                        for img_ in (full, hm):
                            for b in boxes:
                                cv2.rectangle(img_, (int(b[0] * W), int(b[1] * H)),
                                              (int(b[2] * W) - 1, int(b[3] * H) - 1), (0, 215, 255), 2)
                        cv2.imwrite(str(out / "img" / f"{doc}_{reg}_full.jpg"), full, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        cv2.imwrite(str(out / "img" / f"{doc}_{reg}_map.jpg"), hm, [cv2.IMWRITE_JPEG_QUALITY, 90])
                        for ar, nm_ in ((lb.REGION_AREA[0], "amin"), (lb.REGION_AREA[1], "amax")):
                            c2 = lb.region_config(rng, doc, reg, lv, t=t, spread=SPREAD, base=BASE, jitter=0,
                                                  seed=1000 + ri, area=ar)
                            m2 = cv2.applyColorMap(np.clip(lb.radius(c2, gu, gv, aspect) / lb.REGION_LEVELS["L3"][1]
                                                           * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
                            m2 = cv2.addWeighted(model_input(card), 0.35, cv2.resize(m2, INPUT), 0.65, 0)
                            cv2.imwrite(str(out / "img" / f"{doc}_{reg}_{nm_}.jpg"), m2, [cv2.IMWRITE_JPEG_QUALITY, 85])
                f = f"{doc}_{reg}_{lv}_{name.split()[-1]}.jpg"
                cv2.imwrite(str(out / "img" / f), crop(im, cb), [cv2.IMWRITE_JPEG_QUALITY, 92])
                cells.append((name, tag, r, f))
            rows.append((reg, title, cells))
            print(f"{doc} {reg}")
        sections.append((doc, p.name, rows))

    css = """body{font-family:-apple-system,Segoe UI,Arial,sans-serif;margin:24px;color:#222}
h2{margin-top:40px;border-bottom:2px solid #333;padding-bottom:4px}h3{margin:26px 0 6px}
.howto{background:#f4f7fb;border-left:4px solid #3b7ddd;padding:10px 16px;line-height:1.6;max-width:1400px}
.row{display:flex;gap:10px;align-items:flex-start;overflow-x:auto;padding-bottom:6px}
.cell{flex:0 0 auto;text-align:center;font-size:13px}.cell img{height:210px;display:block;border:1px solid #ccc}
.ctx img{height:210px}.tag{display:inline-block;padding:1px 7px;border-radius:9px;color:#fff;font-weight:bold;font-size:11px}
.OK{background:#2e9d4a}.NOK{background:#d33}.r{color:#666;font-size:11px}"""
    lv_txt = ", ".join(f"{k}: {v[0]:.4f}–{v[1]:.4f}" for k, v in lb.REGION_LEVELS.items())
    html = [f"<html><head><meta charset='utf-8'><title>Tổ hợp vùng mờ × mức</title><style>{css}</style></head><body>",
            "<h1>Blur theo vùng: mọi tổ hợp vùng × mức (2 đầu dải)</h1>",
            "<div class='howto'><b>Cách đọc:</b> mỗi dòng là một <b>vùng mờ</b>. Hai ảnh đầu: nguyên thẻ ở mức "
            "<b>L2 max</b> (khung vàng = vùng mờ) và bản đồ mờ (xanh = nét, đỏ = mờ). Các ảnh sau: vùng đó "
            "(kèm phần chuyển tiếp xung quanh) ở <b>Gốc | L1 min | L1 max | L2 min | L2 max | L3 min | L3 max</b>, "
            "phóng to đúng tỉ lệ model nhìn (576×352) ×2.<br>"
            f"Bán kính mờ trong vùng (× chiều rộng thẻ) — {lv_txt}; vùng có MRZ nhân ×{lb.HEAVY_FACTOR}. "
            "L1 = hơi mềm nhưng đọc được (<b>OK</b>), L2 / L3 = <b>NOK</b> (cùng dải với mờ đều cả thẻ – defocus); "
            f"{lb.REGION_LEVELS['L1'][1]:.4f}–{lb.REGION_LEVELS['L2'][0]:.4f} bỏ trống. "
            f"Khi tạo dữ liệu, diện tích vùng thay đổi ngẫu nhiên ×{lb.REGION_AREA[0]}–{lb.REGION_AREA[1]} "
            "(xem 2 bản đồ vùng nhỏ nhất / lớn nhất), vị trí dịch ±3%. "
            "Ngoài vùng: mờ giảm dần (chuyển tiếp ~12% chiều rộng thẻ, viền không thẳng), phần còn lại giữ mờ nền "
            "= 30% mức trong vùng.<br>Cần đánh giá: (1) <b>L1 max</b> còn đọc được không, (2) <b>L2 min</b> đã đáng "
            "NOK chưa, (3) vùng mờ có đủ rộng / giống ảnh thật không.</div>"]
    for doc, name, rows in sections:
        html.append(f"<h2>{doc} <span class='r'>({name})</span></h2>")
        for reg, title, cells in rows:
            html.append(f"<h3>{title}</h3><div class='row'>"
                        f"<div class='cell ctx'><img src='img/{doc}_{reg}_full.jpg'>nguyên thẻ (L2 max)</div>"
                        f"<div class='cell ctx'><img src='img/{doc}_{reg}_map.jpg'>bản đồ mờ</div>"
                        f"<div class='cell ctx'><img src='img/{doc}_{reg}_amin.jpg'>vùng nhỏ nhất (×{lb.REGION_AREA[0]} diện tích)</div>"
                        f"<div class='cell ctx'><img src='img/{doc}_{reg}_amax.jpg'>vùng lớn nhất (×{lb.REGION_AREA[1]} diện tích)</div>")
            for nm, tag, r, f in cells:
                rr = "" if r is None else f" <span class='r'>r={r:.4f}</span>"
                html.append(f"<div class='cell'><img src='img/{f}'><span class='tag {tag}'>{tag}</span> {nm}{rr}</div>")
            html.append("</div>")
    html.append("</body></html>")
    (out / "index.html").write_text("\n".join(html), encoding="utf-8")
    print(f"-> {out / 'index.html'}")


if __name__ == "__main__":
    main()
