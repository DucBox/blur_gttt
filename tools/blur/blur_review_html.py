#!/usr/bin/env python3
"""HTML viewer for blur_augment.py output (band ends).

Left side tabs: one per blur mode (Blur card = whole image, Blur vùng = wrong focus point).
Top tabs: one per card type. Each row = one severity band of one blur type: the lightest end (left) and the
heaviest end (right) of the band. In focus mode the focus point is marked with a red dot (drawn by the page,
the images are untouched). Filters: blur type, level.

The page references the images by relative path, so it is written inside --aug-dir and must stay there.

Usage:
    python blur_review_html.py --aug-dir data/blur_aug
"""

import argparse
import csv
import html
import json
from collections import defaultdict
from pathlib import Path

DOCS = [("CC_FRONT_CHIP", "CC mặt trước"), ("CC_BACK_CHIP", "CC mặt sau"),
        ("CCCD_FRONT_CHIP", "CCCD mặt trước"), ("CCCD_BACK_CHIP", "CCCD mặt sau")]
MODES = [("card", "Blur card", "Làm mờ toàn ảnh theo nguyên nhân. Mỗi dòng là một mức (dải hẹp): trái là đầu nhẹ "
                               "nhất của dải, phải là đầu nặng nhất."),
         ("focus", "Blur vùng", "Lấy nét sai trên thẻ hơi nghiêng: nét theo một dải (nét đứt đỏ) đi qua điểm lấy nét "
                                "(chấm đỏ), càng xa dải theo hướng nghiêng càng mờ. Điểm, hướng, độ rộng dải và độ dốc "
                                "bốc ngẫu nhiên mỗi dòng. Trái là đầu nhẹ nhất của mức, phải là đầu nặng nhất.")]
LEVEL_ORDER = ["L1-", "L1", "L1+", "L2-", "L2", "L2+", "L3"]
UNIT = {"r": "bán kính, % bề rộng thẻ", "len": "độ dài, % bề rộng thẻ", "sigma": "sigma, % bề rộng thẻ",
        "factor": "hệ số zoom", "width": "bề rộng thẻ sau thu nhỏ, px", "jpeg_q": "chất lượng JPEG",
        "noise": "nhiễu sigma"}
PCT = {"r", "len", "sigma"}

PAGE = """<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blur augmentation review</title>
<style>
:root { --bg:#fcfcfb; --panel:#ffffff; --ink:#0b0b0b; --ink2:#52514e; --line:#e2e1dc; --accent:#2a78d6;
        --accent-soft:#e3eefb; --chip:#f0efeb; }
@media (prefers-color-scheme: dark) { :root { --bg:#1a1a19; --panel:#232322; --ink:#f0efec; --ink2:#c3c2b7;
        --line:#3a3a38; --accent:#3987e5; --accent-soft:#1f3350; --chip:#2e2e2c; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 system-ui,-apple-system,"Segoe UI",Arial,sans-serif; }
.layout { display:grid; grid-template-columns:230px minmax(0,1fr); min-height:100vh; }
aside { position:sticky; top:0; height:100vh; background:var(--panel); border-right:1px solid var(--line); padding:16px 12px; }
aside h1 { font-size:15px; margin:0 0 14px 6px; }
.side { display:block; width:100%; text-align:left; border:1px solid var(--line); background:var(--bg); color:var(--ink);
        border-radius:10px; padding:14px 14px; margin-bottom:10px; cursor:pointer; font:inherit; }
.side .t { display:block; font-size:16px; font-weight:650; }
.side .n { display:block; font-size:12.5px; color:var(--ink2); margin-top:2px; }
.side[aria-selected="true"] { background:var(--accent-soft); border-color:var(--accent); }
.side[aria-selected="true"] .t { color:var(--accent); }
.content { min-width:0; }
header { position:sticky; top:0; z-index:5; background:var(--bg); border-bottom:1px solid var(--line); padding:12px 16px 0; }
.desc { color:var(--ink2); font-size:12.5px; margin-bottom:10px; }
.tabs { display:flex; gap:4px; flex-wrap:wrap; }
.tab { border:1px solid var(--line); border-bottom:none; background:var(--chip); color:var(--ink); padding:7px 14px;
       border-radius:8px 8px 0 0; cursor:pointer; font:inherit; }
.tab[aria-selected="true"] { background:var(--panel); color:var(--accent); font-weight:600; }
.filters { display:flex; gap:10px; flex-wrap:wrap; padding:10px 0; align-items:center; }
.filters label { font-size:12.5px; color:var(--ink2); display:flex; gap:6px; align-items:center; }
select { font:inherit; padding:4px 6px; border:1px solid var(--line); border-radius:6px; background:var(--panel); color:var(--ink); }
.count { font-size:12.5px; color:var(--ink2); margin-left:auto; }
main { padding:12px 16px 40px; }
.row { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px; margin-bottom:12px; }
.head { font-size:13px; margin-bottom:8px; overflow-wrap:anywhere; }
.head .band { color:var(--ink2); }
.pair { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
.cell { min-width:0; }
.cap { font-size:12.5px; color:var(--ink2); margin-bottom:6px; overflow-wrap:anywhere; }
.cap b { color:var(--ink); }
.tag { display:inline-block; background:var(--chip); border-radius:4px; padding:0 6px; margin-right:4px; font-size:12.5px;
       color:var(--ink); font-weight:600; }
img { width:100%; height:auto; display:block; border-radius:6px; background:var(--chip); cursor:zoom-in; }
.imgwrap { position:relative; }
.dot, .dotkey { width:16px; height:16px; border-radius:50%; background:#e34948; border:3px solid #ffffff;
  box-shadow:0 0 0 1.5px #e34948, 0 1px 4px rgba(0,0,0,.5); pointer-events:none; }
.dot { position:absolute; transform:translate(-50%,-50%); display:none; }
.dotkey { display:inline-block; width:11px; height:11px; border-width:2px; vertical-align:-1px; box-shadow:0 0 0 1px #e34948; }
.fline { position:absolute; inset:0; width:100%; height:100%; pointer-events:none; overflow:visible; }
.hidden { display:none !important; }
#lb { display:none; position:fixed; inset:0; background:rgba(0,0,0,.9); z-index:50; cursor:zoom-out;
      flex-direction:column; align-items:center; justify-content:center; gap:8px; color:#eee; font-size:13px; }
#lb.on { display:flex; }
#lb img { width:auto; max-width:97vw; max-height:90vh; border-radius:0; cursor:zoom-out; background:none; }
@media (max-width:760px) {
  .layout { grid-template-columns:1fr; }
  aside { position:static; height:auto; display:flex; gap:8px; padding:10px 16px; border-right:none; border-bottom:1px solid var(--line); }
  aside h1 { display:none; }
  .side { margin:0; padding:10px; }
  .pair { grid-template-columns:1fr; }
}
</style></head><body>
<div class="layout">
<aside role="tablist" aria-orientation="vertical">
  <h1>Blur augmentation review</h1>
  __SIDES__
</aside>
<div class="content">
<header>
  <div class="desc" id="desc"></div>
  <div class="tabs" role="tablist">__TABS__</div>
</header>
<main>
  <div class="filters">
    <label>Loại mờ <select id="f-blur"></select></label>
    <label>Mức <select id="f-level"></select></label>
    <span class="count" id="count"></span>
  </div>
  __PANELS__
</main>
</div>
</div>
<div id="lb"><img id="lbi" alt=""><div id="lbc"></div><div style="opacity:.6">bấm bất kỳ đâu hoặc Esc để đóng</div></div>
<script>
const DESC = __DESC__;
const ORDER = __ORDER__;
const sides = [...document.querySelectorAll('.side')];
const tabs = [...document.querySelectorAll('.tab')];
const panels = [...document.querySelectorAll('.panel')];
const rows = [...document.querySelectorAll('.row')];
const f = { blur: document.getElementById('f-blur'), level: document.getElementById('f-level') };
let mode = sides[0].dataset.mode, doc = tabs[0].dataset.doc;
// #focus or #card in the URL opens that side tab
if (sides.some(s => '#' + s.dataset.mode === location.hash)) mode = location.hash.slice(1);

function options(sel, values) {
  const keep = sel.value;
  sel.innerHTML = '<option value="">Tất cả</option>' + values.map(v => `<option value="${v}">${v}</option>`).join('');
  sel.value = values.includes(keep) ? keep : '';
}
const inDoc = (r, d) => r.closest('.panel').dataset.doc === d;
function refresh() {
  sides.forEach(s => s.setAttribute('aria-selected', s.dataset.mode === mode ? 'true' : 'false'));
  tabs.forEach(t => {
    t.setAttribute('aria-selected', t.dataset.doc === doc ? 'true' : 'false');
    t.querySelector('.c').textContent = rows.filter(r => r.dataset.mode === mode && inDoc(r, t.dataset.doc)).length;
  });
  document.getElementById('desc').textContent = DESC[mode];
  const here = rows.filter(r => r.dataset.mode === mode && inDoc(r, doc));
  options(f.blur, [...new Set(here.map(r => r.dataset.blur))]);
  options(f.level, [...new Set(here.map(r => r.dataset.level))].sort((a, b) => ORDER.indexOf(a) - ORDER.indexOf(b)));
  apply();
}
function apply() {
  let n = 0;
  panels.forEach(p => p.classList.toggle('hidden', p.dataset.doc !== doc));
  rows.forEach(r => {
    const ok = r.dataset.mode === mode && inDoc(r, doc)
            && (!f.blur.value || r.dataset.blur === f.blur.value) && (!f.level.value || r.dataset.level === f.level.value);
    r.classList.toggle('hidden', !ok); if (ok) n++;
  });
  document.getElementById('count').textContent = n + ' dòng';
}
sides.forEach(s => s.addEventListener('click', () => { mode = s.dataset.mode; history.replaceState(null, '', '#' + mode); refresh(); window.scrollTo(0, 0); }));
tabs.forEach(t => t.addEventListener('click', () => { doc = t.dataset.doc; refresh(); window.scrollTo(0, 0); }));
Object.values(f).forEach(s => s.addEventListener('change', apply));
// click an image: enlarge it in the page (click anywhere / Esc closes)
const lb = document.getElementById('lb');
document.addEventListener('click', e => {
  if (lb.classList.contains('on')) { lb.classList.remove('on'); return; }
  if (e.target.tagName === 'IMG') {
    document.getElementById('lbi').src = e.target.src;
    const cell = e.target.closest('.cell'), cap = cell && cell.querySelector('.cap');
    document.getElementById('lbc').textContent = cap ? cap.textContent : '';
    lb.classList.add('on');
  }
});
document.addEventListener('keydown', e => { if (e.key === 'Escape') lb.classList.remove('on'); });
// place each focus-point dot at its pixel position, scaled to the displayed image
// sharp band line: SVG in the image's own pixel space
document.querySelectorAll('.fline').forEach(s => {
  const img = s.previousElementSibling, [[x1, y1], [x2, y2]] = JSON.parse(s.dataset.line);
  const draw = () => {
    s.setAttribute('viewBox', `0 0 ${img.naturalWidth} ${img.naturalHeight}`);
    s.setAttribute('preserveAspectRatio', 'none');
    const w = img.naturalWidth / 250;
    s.innerHTML = `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#fff" stroke-width="${w * 2.2}" stroke-dasharray="${w * 6} ${w * 4}"/>`
                + `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#e34948" stroke-width="${w}" stroke-dasharray="${w * 6} ${w * 4}"/>`;
  };
  if (img.complete && img.naturalWidth) draw(); else img.addEventListener('load', draw);
});
document.querySelectorAll('.dot').forEach(d => {
  const img = d.parentElement.querySelector('img');
  const place = () => {
    d.style.left = (100 * d.dataset.fx / img.naturalWidth) + '%';
    d.style.top = (100 * d.dataset.fy / img.naturalHeight) + '%';
    d.style.display = 'block';
  };
  if (img.complete && img.naturalWidth) place(); else img.addEventListener('load', place);
});
refresh();
</script>
</body></html>
"""


def fmt(v, key):
    if key in PCT:
        return ("%.3f" % (100 * v)).rstrip("0").rstrip(".").replace(".", ",") + "%"
    return ("%g" % v).replace(".", ",")


def band_text(band):
    return "; ".join("%s %s–%s" % (UNIT.get(k, k), fmt(lo, k), fmt(hi, k)) for k, (lo, hi) in band.items())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aug-dir", required=True, type=Path, help="output folder of blur_augment.py")
    a = ap.parse_args()

    with (a.aug_dir / "manifest.csv").open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    root = a.aug_dir.resolve()

    def rel(p):
        return Path(p).resolve().relative_to(root).as_posix()

    # group the two ends of every band: (doc, mode, blur, level) -> {"min": row, "max": row}
    groups = defaultdict(dict)
    for r in rows:
        groups[(r["document"], r["mode"], r["blur"], r["level"])][r["end"]] = r
    present_modes = [m for m in MODES if any(r["mode"] == m[0] for r in rows)]

    def image(r):
        params = json.loads(r["params"])
        dot = ""
        if "focus_px" in params:
            line = params.get("focus_line_px")
            dot = ('<svg class="fline" data-line="%s"></svg>' % html.escape(json.dumps(line)) if line else "") + \
                  '<span class="dot" data-fx="%s" data-fy="%s" title="điểm lấy nét"></span>' % tuple(params["focus_px"])
        prm = ", ".join("%s=%s" % kv for kv in params.items()
                        if kv[0] not in ("focus_uv", "focus_px", "focus_line_px", "sharp_share"))
        return prm, '<div class="imgwrap"><img loading="lazy" src="%s" alt="ảnh làm mờ">%s</div>' % (rel(r["output"]), dot)

    sides = ['<button class="side" role="tab" data-mode="%s"><span class="t">%s</span><span class="n">%d ảnh</span></button>'
             % (m, name, sum(r["mode"] == m for r in rows)) for m, name, _ in present_modes]
    tabs, panels = [], []
    for doc, name in DOCS:
        keys = [k for k in groups if k[0] == doc]
        if not keys:
            continue
        tabs.append('<button class="tab" role="tab" data-doc="%s">%s (<span class="c"></span>)</button>' % (doc, name))
        out = []
        for k in keys:
            _, mode, blur, level = k
            g = groups[k]
            if "min" not in g or "max" not in g:
                continue
            band = json.loads(g["min"]["band"])
            pmin, imin = image(g["min"])
            pmax, imax = image(g["max"])
            focus = ""
            if mode == "focus":
                fp = json.loads(g["min"]["params"])
                focus = (' · <span class="dotkey"></span> điểm nét %s (%s) · hướng nghiêng %s° · dải nét %s%% · độ dốc %s'
                         % (fp["focus_uv"], "sát mép" if fp.get("zone") == "edge" else "trong thẻ", fp.get("tilt_deg"),
                            round(100 * fp.get("sharp_band", 0)), fp.get("gamma")))
            out.append(
                '<div class="row" data-mode="%s" data-blur="%s" data-level="%s">'
                '<div class="head"><span class="tag">%s</span><span class="tag">%s</span><span class="tag">%s</span> '
                '<span class="band">dải: %s%s · thẻ rộng %s px</span></div>'
                '<div class="pair"><div class="cell"><div class="cap"><b>Nhẹ nhất (min)</b> · %s</div>%s</div>'
                '<div class="cell"><div class="cap"><b>Nặng nhất (max)</b> · %s</div>%s</div></div></div>'
                % (mode, html.escape(blur), html.escape(level), html.escape(blur), html.escape(level),
                   html.escape(g["min"].get("label", "")),
                   html.escape(band_text(band)), focus, g["min"]["card_width_px"], html.escape(pmin), imin,
                   html.escape(pmax), imax))
        panels.append('<section class="panel" data-doc="%s">%s</section>' % (doc, "".join(out)))

    page = (PAGE.replace("__SIDES__", "".join(sides))
            .replace("__TABS__", "".join(tabs))
            .replace("__PANELS__", "\n".join(panels))
            .replace("__ORDER__", json.dumps(LEVEL_ORDER))
            .replace("__DESC__", json.dumps({m: d for m, _, d in present_modes}, ensure_ascii=False)))
    out = a.aug_dir / "review.html"
    out.write_text(page, encoding="utf-8")
    print("%s: %d images in %d bands, %d modes x %d card types" % (out, len(rows), len(groups), len(present_modes), len(tabs)))


if __name__ == "__main__":
    main()
