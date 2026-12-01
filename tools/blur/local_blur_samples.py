#!/usr/bin/env python3
"""Random region-blur draws exactly as blur_build_dataset.py makes them (region, size, base, gradient, tilt,
shake / motion), N draws per document type and combination (defocus only / + shake / + motion). Each draw is one
row rendered at L1 min .. L3 max (only the level changes), as the model sees the card (576x352) with the blur map. Writes <out-dir>/index.html. The images are ID cards: keep the output local.

Usage:
    python local_blur_samples.py --src-dir data/sharp_src --ocr-root data/export_4788/ocr --out-dir /tmp/lb_samples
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
from blur_augment import region_blur                         # noqa: E402
from local_blur_review import find_json, model_input, INPUT  # noqa: E402
from local_blur_grid import PICK                             # noqa: E402

COMBO_NAME = {"shake": "rung tay", "motion": "chuyển động thẳng"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--ocr-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=2, help="draws per document type and combination")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out_dir)
    (out / "img").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rmax = lb.REGION_LEVELS["L3"][1] * lb.HEAVY_FACTOR
    tot = sum(lb.COMBO_KINDS.values())
    combos = [("Chỉ defocus vùng", False, 1 - lb.COMBO_PROB)] + [
        (f"Defocus vùng + {COMBO_NAME.get(k, k)}", k, lb.COMBO_PROB * w / tot) for k, w in lb.COMBO_KINDS.items()]
    cols = [(lv, end, t) for lv in ("L1", "L2", "L3") for end, t in (("min", 0.0), ("max", 1.0))]
    sections = []
    for doc, key in PICK.items():
        p = next(Path(a.src_dir).glob(f"{key}_*.jpg"))
        info = json.loads(find_json(p.name, a.ocr_root).read_text())
        d = info["information"][0]
        w, h = d["card_size"]
        gu, gv = np.meshgrid(np.linspace(0, 1, w // 4), np.linspace(0, 1, h // 4))
        raw = cv2.imread(str(p))
        cv2.imwrite(str(out / "img" / f"{doc}_orig.jpg"), model_input(cut_card(p.read_bytes(), info)[0]),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows = []
        for ci, (cname, kind, share) in enumerate(combos):
            for i in range(a.n):
                region, sd = lb.pick_region(rng, doc), int(rng.integers(1 << 30))
                cells, head = [], ""
                for lv, end, t in cols:
                    r_ = np.random.default_rng(sd)          # same draw in every column: only the level changes
                    cfg = lb.region_config(r_, doc, region, lv, t=t, combo=kind)
                    img, prm = region_blur(raw, d, cfg, r_)
                    card = model_input(cut_card(cv2.imencode(".png", img)[1].tobytes(), info)[0])
                    m = lb.radius(cfg, gu, gv, w / h)
                    hm = cv2.applyColorMap(np.clip(m / rmax * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
                    hm = cv2.resize(hm, (INPUT[0] // 2, INPUT[1] // 2))
                    f = f"{doc}_{ci}_{i}_{lv}_{end}"
                    cv2.imwrite(str(out / "img" / f"{f}.jpg"), card, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    cv2.imwrite(str(out / "img" / f"{f}_map.jpg"), hm, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    c = cfg["combo"]
                    cap = f"r vùng (defocus) = {cfg['target']:.4f}"
                    if c:
                        cap += f" · {c['kind']} {prm['combo'].get('extent_px', prm['combo'].get('length_px'))} px"
                    cells.append((f"{lv} {end}", lv, f, cap))
                    head = (f"<b>{cname}</b> — {lb.REGIONS[doc][region][0]} · nền {cfg['base']:.0%} ({cfg['style']}) "
                            f"· lan {cfg['spread']:.2f} · nghiêng {cfg['tilt']:.2f}"
                            + (f" · tỉ lệ {c['kind']} {c['frac']:.0%} / defocus "
                               f"{np.cos(np.radians(c['angle_deg'])):.0%}" if c else ""))
                rows.append((head, cells))
            print(doc, cname)
        sections.append((doc, p.name, rows))

    css = """body{font-family:-apple-system,Segoe UI,Arial,sans-serif;margin:24px;color:#222}
h2{margin-top:36px;border-bottom:2px solid #333;padding-bottom:4px}
.howto{background:#f4f7fb;border-left:4px solid #3b7ddd;padding:10px 16px;line-height:1.6;max-width:1400px}
.head{margin:20px 0 4px;font-size:14px}
.row{display:flex;gap:10px;overflow-x:auto;padding-bottom:8px;align-items:flex-start}
.cell{flex:0 0 auto;width:460px;font-size:12px;line-height:1.45}.cell img{display:block;border:1px solid #ccc;width:460px}
.cell img.map{width:230px}.OK{color:#2e9d4a;font-weight:bold}.NOK{color:#d33;font-weight:bold}
.zoom{cursor:zoom-in}#lb{display:none;position:fixed;inset:0;background:rgba(0,0,0,.88);z-index:9;cursor:zoom-out;
align-items:center;justify-content:center;flex-direction:column;color:#eee;font-size:14px}
#lb img{max-width:96vw;max-height:88vh;image-rendering:auto}#lb.on{display:flex}"""
    js = ("<div id='lb' onclick=\"this.classList.remove('on')\"><img id='lbi'><div id='lbc'></div>"
          "<div style='opacity:.6'>bấm bất kỳ đâu hoặc Esc để đóng</div></div><script>"
          "document.addEventListener('click',e=>{const t=e.target;if(t.classList&&t.classList.contains('zoom')){"
          "document.getElementById('lbi').src=t.src;document.getElementById('lbc').textContent=t.title||'';"
          "document.getElementById('lb').classList.add('on');}});"
          "document.addEventListener('keydown',e=>{if(e.key==='Escape')document.getElementById('lb')"
          ".classList.remove('on');});</script>")
    lv_txt = ", ".join(f"{k} {v[0]:.4f}–{v[1]:.4f}" for k, v in lb.REGION_LEVELS.items())
    mix_txt = ", ".join(f"{n.lower()} {sh:.0%}" for n, _, sh in combos)
    html = [f"<html><head><meta charset='utf-8'><title>Tổ hợp blur vùng</title><style>{css}</style></head>"
            "<body><h1>Blur vùng v2: các tổ hợp × mức (min / max)</h1><div class='howto'>"
            "<b>Mỗi dòng = một mẫu</b> (vùng, nền, độ lan, nghiêng, hướng rung… cố định), các cột là "
            "<b>L1 min | L1 max | L2 min | L2 max | L3 min | L3 max</b>: chỉ mức mờ thay đổi. Dưới mỗi thẻ là bản "
            "đồ mờ defocus (xanh = nét, đỏ = mờ, cùng thang). Ảnh hiện nhỏ hơn: bấm vào ảnh để phóng to, bấm lần nữa / Esc để đóng.<br>"
            f"<b>Tổ hợp khi build dữ liệu:</b> {mix_txt}. Mức tổng giữ đúng dải: defocus × cos, rung × sin "
            f"(góc {lb.COMBO_ANGLE[0]:.0f}–{lb.COMBO_ANGLE[1]:.0f}° ngẫu nhiên).<br>"
            f"Cả thẻ đều mềm: nền {lb.REGION_BASE[0]:.0%}–{lb.REGION_BASE[1]:.0%} mức vùng (đo trên 85 ảnh mờ "
            "thật: không ảnh nào có nửa nét căng, chênh 2 nửa tối đa ~2.3 lần), chuyển tiếp {lb.REGION_SPREAD[0]}–{lb.REGION_SPREAD[1]} chiều rộng "
            f"thẻ, nghiêng mờ cả thẻ. Bán kính vùng: {lv_txt} (MRZ ×{lb.HEAVY_FACTOR}); L1 = OK, L2 / L3 = NOK.</div>"]
    for doc, name, rows in sections:
        html.append(f"<h2>{doc} <span style='color:#666;font-size:14px'>({name})</span></h2>"
                    f"<div class='row'><div class='cell'><img class='zoom' title='Gốc' src='img/{doc}_orig.jpg'>"
                    "Gốc</div></div>")
        for head, cells in rows:
            html.append(f"<div class='head'>{head}</div><div class='row'>")
            for name, lv, f, cap in cells:
                tag = "OK" if lv == "L1" else "NOK"
                html.append(f"<div class='cell'><img class='zoom' title='{name} {tag}' src='img/{f}.jpg'>"
                            f"<img class='map' src='img/{f}_map.jpg'><span class='{tag}'>{name} {tag}</span> "
                            f"· {cap}</div>")
            html.append("</div>")
    html.append(js + "</body></html>")
    (out / "index.html").write_text("\n".join(html), encoding="utf-8")
    print(f"-> {out / 'index.html'}")


if __name__ == "__main__":
    main()
