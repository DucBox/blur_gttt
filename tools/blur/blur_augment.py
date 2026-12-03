#!/usr/bin/env python3
"""Synthesise blurred ID-card images from sharp ones, by physical cause, with graded severity bands.

Blur types (each tied to how a phone capture actually goes blurry):
    defocus     camera did not focus / card too close: disc PSF (fractional radius, custom kernel)
    motion      card or camera moved in a straight line during exposure: line PSF (custom kernel)
    shake       hand tremor during exposure: random curvilinear trajectory PSF (custom kernel)
    gaussian    soft / smudged lens, generic optical low-pass                       (albumentations GaussianBlur)
    zoom        phone moved toward / away from the card during exposure          (albumentations ZoomBlur)
    lowres      card too small in frame, digital zoom, transmission: downscale + JPEG (Downscale + ImageCompression)
    smear       phone noise reduction erasing faint detail (2026-12-02, from the production misses): strong edges
                (MRZ, fingerprints, signature, stamp) stay crisp, thin low-contrast text and background print are
                smeared like watercolour; light defocus + noise + edge-preserving smoothing, often washed out
    lowlight    dim light (v2, 2026-12-02): under-exposure + sensor noise + strong noise reduction (smear) + a
                colour cast; half of them brightened back by the phone (gain before the noise reduction: normal
                brightness, amplified noise smeared away); the old version (motion + raw noise ~10x real) is gone,
                motion now comes as a combo

Combos (2026-12-02): real blurry cards mostly mix causes (defocus with a directional smear in 45-60% of the very
blurry ones), so a card-mode blur can carry a second, lighter cause (GLOBAL_COMBO): severity is split in quadrature
(main x cos a, second x sin a, same level and band position) for the linear blurs; smear / lowlight keep their full
strength and get a light optical blur before the noise reduction (optics come before the phone processing).

Two modes:
    card    the whole image is blurred with one of the types above
    focus   the camera focused on the wrong point of a slightly tilted card: the card is a plane, so the sharp zone
            is a band through the focus point (across the tilt) and defocus grows with the distance from it along
            the tilt. Point, tilt direction, band width and blur ramp are drawn at random per image (focus_config),
            with the point biased to the card edges; geometry is in card coordinates mapped by the card homography.
            No longer in the default dataset mix (replaced by 'region'), kept for review / experiments.
    region  (local_blur.py) blur on a chosen text cluster or card half, fading out with an organic edge, light base
            blur elsewhere; the level is the radius inside the region. Used by blur_build_dataset.py only.

Severity: every level is a narrow BAND, written (lightest, heaviest). Synthetic data draws a value inside the band
(--samples K); for review the two ends are rendered (min = lightest, max = heaviest, default). Sizes are fractions
of the card width in the image, so a level looks alike on a 500 px and a 1500 px card. Levels named L1-, L1+, L2-,
L2+ sit just below / above L1 / L2 (they were added after looking at the first calibration). The random parts
(motion angle, tremor trajectory, random focus point) are shared by the two ends of a band, so only the band moves.

Input images are named pair_<id>_<side>_<name>.jpg and looked up in the OCR export as
<ocr-root>/pair_<id>/<side>_<name>.jpg.json (card_location, card_size, document).

Tested with albumentations 1.4.18 (2.x renamed some arguments, e.g. GaussNoise var_limit -> std_range).

Usage:
    python blur_augment.py --src-dir data/sharp_src --ocr-root data/export_4788/ocr --out-dir data/blur_aug --per-type 1
    python blur_augment.py ... --samples 5        # 5 random draws inside every band instead of the two ends
The OK / NOK training set is built by blur_build_dataset.py (same blur types, bands and mix).
Outputs: <out-dir>/<DOCUMENT>/<pair_side>/{original.jpg, card/<type>_<level>_<min|max|sN>.jpg, focus/...},
         <out-dir>/manifest.csv (one row per output: band, value drawn, exact pixel parameters).
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import albumentations as A
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_blur as lb  # noqa: E402

# Bands per level: {parameter: (lightest, heaviest)}. r / len / sigma are fractions of the card width;
# factor is the zoom factor; width is the card width in px after downscale; noise is a sigma on 0-255.
# Bands agreed after visual review (2026-11-30): L1 = still OK, L2 / L3 = NOK (see LEVEL_LABEL).
# 2026-12-01 (production FAR high): L1 max ~10% lighter and L2 min ~7-8% lighter for every type, so the OK class
# stops at milder blur and NOK starts earlier.
CARD_LEVELS = {
    "defocus": [("L1", {"r": (0.0018, 0.0030)}), ("L2", {"r": (0.0037, 0.0054)}), ("L3", {"r": (0.0060, 0.0080)})],
    "motion": [("L1", {"len": (0.0050, 0.0065)}), ("L2", {"len": (0.0083, 0.0143)}),
               ("L3", {"len": (0.0180, 0.0220)})],
    "shake": [("L1", {"len": (0.0040, 0.0068)}), ("L2", {"len": (0.0108, 0.0143)}),
              ("L3", {"len": (0.0180, 0.0220)})],
    "gaussian": [("L1", {"sigma": (0.00135, 0.0020)}), ("L2", {"sigma": (0.0023, 0.0033)}),
                 ("L3", {"sigma": (0.0035, 0.0044)})],
    "zoom": [("L1", {"factor": (1.011, 1.015)}), ("L2", {"factor": (1.029, 1.038)}),
             ("L3", {"factor": (1.046, 1.054)})],
    "lowres": [("L1", {"width": (340, 310), "jpeg_q": (87, 84)}), ("L2", {"width": (270, 215), "jpeg_q": (74, 63)}),
               ("L3", {"width": (190, 170), "jpeg_q": (58, 52)})],
    # pre = light defocus radius, noise = sensor noise sigma before the noise reduction, sc = colour sigma of the
    # edge-preserving filter (edges with more contrast than ~2 sc survive), ss = its spatial sigma (fraction of the
    # card width), it = passes, wash = washout strength when drawn (WASH_PROB). Calibrated 2026-12-02 on the production
    # misses, by eye on the small text (the detail index under-reads the flat, edge-kept smear): L2 on CCCD back keeps
    # strong-edge detail 0.90x of sharp (real 'rat mo' misses 0.91) while the small text is as smeared as theirs.
    "smear": [("L1", {"pre": (0.0008, 0.0013), "noise": (2.0, 3.0), "sc": (14.0, 22.0), "ss": (0.0020, 0.0028),
                      "it": (2.0, 2.0), "wash": (0.05, 0.12)}),
              ("L2", {"pre": (0.0018, 0.0022), "noise": (3.0, 5.0), "sc": (32.0, 45.0), "ss": (0.0033, 0.0040),
                      "it": (2.0, 2.0), "wash": (0.12, 0.25)}),
              ("L3", {"pre": (0.0024, 0.0030), "noise": (5.0, 7.0), "sc": (45.0, 60.0), "ss": (0.0040, 0.0050),
                      "it": (3.0, 3.0), "wash": (0.20, 0.35)})],
    # exp = exposure gain (dimmer), pre / noise / sc / ss / it as smear (2026-12-02: pre added, the edge-preserving
    # filter alone left L2 min looking sharp). The colour cast is drawn apart (LOWLIGHT_CAST),
    # the same at every level, so the cast never tells the label.
    "lowlight": [("L1", {"exp": (0.82, 0.70), "pre": (0.0008, 0.0014), "noise": (3.0, 5.0), "sc": (14.0, 24.0),
                         "ss": (0.0022, 0.0030), "it": (2.0, 2.0)}),
                 ("L2", {"exp": (0.66, 0.58), "pre": (0.0020, 0.0026), "noise": (6.0, 8.0), "sc": (32.0, 42.0),
                         "ss": (0.0034, 0.0042), "it": (2.0, 2.0)}),
                 ("L3", {"exp": (0.56, 0.46), "pre": (0.0028, 0.0036), "noise": (8.0, 10.0), "sc": (44.0, 58.0),
                         "ss": (0.0042, 0.0052), "it": (3.0, 3.0)})],
}
WASH_PROB = 0.4                 # smear: share of images also washed out (veiling glare / over-exposure)
LOWLIGHT_CAST = (0.03, 0.12)    # lowlight: per-channel gain deviation of the colour cast (any level)
LOWLIGHT_AUTO = 0.5             # lowlight: share where the phone brightens the dim shot back (gain before the noise
LOWLIGHT_AUTO_GAIN = (0.75, 1.0)  # reduction, so the noise is amplified then smeared): x 1/exp x this
# Second cause per card-mode blur: {main: (probability, {second: weight})}; COMBO_ANGLE_G = quadrature split (deg).
GLOBAL_COMBO = {"defocus": (0.45, {"shake": 0.6, "motion": 0.4}),
                "gaussian": (0.45, {"shake": 0.6, "motion": 0.4}),
                "motion": (0.50, {"defocus": 1.0}),
                "shake": (0.50, {"defocus": 1.0}),
                "smear": (0.20, {"shake": 0.6, "motion": 0.4}),
                "lowlight": (0.40, {"shake": 1.0})}
COMBO_ANGLE_G = (20.0, 55.0)    # 0 = main cause only, 90 = second only
SMEAR_COMBO_FRAC = (0.25, 0.55)  # smear / lowlight: the optical second cause at this share of its band value
SIZE_KEY = {"defocus": "r", "gaussian": "sigma", "motion": "len", "shake": "len"}
# Wrong focus point: L1-, L1 = OK, L2, L3 = NOK.
FOCUS_LEVELS = [("L1-", {"r": (0.0036, 0.0044)}), ("L1", {"r": (0.0054, 0.0059)}),
                ("L2", {"r": (0.0090, 0.0110)}), ("L3", {"r": (0.0135, 0.0165)})]


def level_label(level):
    return "OK" if level in ("L1-", "L1") else "NOK"


def level_class(level):
    """Dataset bucket of a level: L1 (every OK level), L2 or L3."""
    return "L1" if level_label(level) == "OK" else ("L3" if level == "L3" else "L2")


# Dataset build (blur_build_dataset.py): share of each blur cause among the augmented images, the same for OK and NOK so the
# cause never predicts the label. Grounded in 65 real blurry cards from production (tap_anh_do_net: 53 slightly,
# 12 very blurry), classified by eye: ~60% uniform defocus, ~10% defocus varying across the card (wrong focus point),
# ~10% motion / tremor (3 of the 12 very blurry), ~12% dim light (grain + noise-reduction smear), ~5% low resolution.
# Motion and zoom are kept above what was seen so the model still meets them.
# 2026-12-01: production FAR comes from REGIONAL blur on the small text (date block, Cuc truong, finger labels...)
# that the model never saw: 'focus' (wrong focus point) is replaced by 'region' (local_blur.py: blur on text clusters
# / card halves), defocus 35 -> 20. 2026-12-01 (2): region 35, motion 8, shake 7, lowlight 6 (its noise is far above
# real cards, kept small until fixed).
# 2026-12-02 (333 production cards: 160 FA 'mo va doc kho', 100 'rat mo' missed, 43 caught): the caught ones are the
# uniform blurs the synthetic set already had; 76% of the missed 'rat mo' keep their strong edges sharp and lose only
# faint detail -> new 'smear' 20%; lowlight v2 10%; region 35 -> 24; gaussian 11 -> 6 (a defocus variant);
# lowres 7 -> 4 and zoom 6 -> 4 (never seen on real cards); defocus 20 -> 18; combos in GLOBAL_COMBO.
BUILD_MIX = {"smear": 0.20, "region": 0.24, "defocus": 0.18, "lowlight": 0.10, "motion": 0.07, "shake": 0.07,
             "gaussian": 0.06, "lowres": 0.04, "zoom": 0.04}
# 'benign' (local_blur.BENIGN, off by default since 2026-12-03): one soft area on the stamp / signature / fingerprints
# (back) or the national header + title (front), personal text only reached by a capped gradient -> OK (production
# false rejects). OK bucket only, so its weight is a share of L1. --mix replaces the whole mix, so turn it on with the
# full list: --mix smear=0.20,region=0.24,defocus=0.18,lowlight=0.10,motion=0.07,shake=0.07,gaussian=0.06,
# lowres=0.04,zoom=0.04,benign=0.12  (0.12 of 1.12 ~ 11% of L1 ~ 3% of all).
# Wrong focus on a tilted card. The card is a plane, so points at equal depth lie on a LINE: the sharp zone is a
# band through the focus point, and defocus grows with the distance from that band along the tilt direction.
# Every image draws its own configuration (nothing fixed):
FOCUS_EDGE_SHARE = 0.6         # focus point near an edge / corner (else anywhere off-centre)
FOCUS_EDGE_IN = (0.03, 0.15)   # edge points: this far in from the nearest edge (share of the card side)
FOCUS_MIN_OFF = 0.15           # other points: at least this far from the centre
FOCUS_TILT_SPREAD = 60         # edge points: tilt direction = towards the centre +- this many degrees (else any)
FOCUS_BAND = (0.05, 0.25)      # width of the sharp band, share of the largest distance on the card
FOCUS_GAMMA = (0.7, 1.5)       # blur ramp: < 1 rises quickly next to the band, > 1 stays sharp longer then rises
LEVEL_ORDER = ["L1-", "L1", "L1+", "L2-", "L2", "L2+", "L3"]

# Dataset build: share of the WHOLE set per bucket (orig = sharp image kept as is). L3 is kept small: it is so
# blurry that it teaches little; the weight goes to L2, next to the OK / NOK border.
BUILD_SHARES = {"orig": 0.15, "L1": 0.30, "L2": 0.40, "L3": 0.15}   # 2026-12-01: weight on the OK / NOK border


# ---------------------------------------------------------------- config (JSON file / command line)

FOCUS_KEYS = {"edge_share": "FOCUS_EDGE_SHARE", "edge_in": "FOCUS_EDGE_IN", "min_off": "FOCUS_MIN_OFF",
              "tilt_spread": "FOCUS_TILT_SPREAD", "band": "FOCUS_BAND", "gamma": "FOCUS_GAMMA"}
# region mode settings (globals of local_blur.py)
REGION_KEYS = {"heavy_factor": "HEAVY_FACTOR", "spread": "REGION_SPREAD", "base": "REGION_BASE",
               "wobble": "REGION_WOBBLE", "core_var": "REGION_CORE_VAR", "jitter": "REGION_JITTER",
               "area": "REGION_AREA", "half_share": "REGION_HALF_SHARE", "base_contrast": "REGION_BASE_CONTRAST",
               "contrast_share": "REGION_CONTRAST_SHARE", "tilt": "REGION_TILT", "max": "REGION_MAX",
               "combo_prob": "COMBO_PROB", "combo_kinds": "COMBO_KINDS", "combo_angle": "COMBO_ANGLE",
               "benign_r": "BENIGN_R", "benign_rest": "BENIGN_REST", "benign_spread": "BENIGN_SPREAD",
               "benign_shake_prob": "BENIGN_SHAKE_PROB", "benign_shake_frac": "BENIGN_SHAKE_FRAC",
               "benign_jitter": "BENIGN_JITTER", "benign_area": "BENIGN_AREA", "small_cap": "SMALL_CAP",
               "mrz_cap": "MRZ_CAP", "qr_cap": "QR_CAP", "qr_touch": "QR_TOUCH", "protect_fade": "PROTECT_FADE"}
# card-mode combos and the smear / lowlight extras (globals of this module)
CARD_KEYS = {"wash_prob": "WASH_PROB", "lowlight_cast": "LOWLIGHT_CAST", "lowlight_auto": "LOWLIGHT_AUTO",
             "lowlight_auto_gain": "LOWLIGHT_AUTO_GAIN", "combo": "GLOBAL_COMBO",
             "combo_angle": "COMBO_ANGLE_G", "smear_combo_frac": "SMEAR_COMBO_FRAC"}


def current_config():
    """Everything tunable, as plain JSON (also the template printed by --print-config)."""
    def lv(levels):
        return {lb: {k: list(v) for k, v in b.items()} for lb, b in levels}
    return {"card_levels": {k: lv(v) for k, v in CARD_LEVELS.items()},
            "focus_levels": lv(FOCUS_LEVELS),
            "mix": dict(BUILD_MIX),
            "shares": dict(BUILD_SHARES),
            "focus": {k: (list(globals()[g]) if isinstance(globals()[g], tuple) else globals()[g])
                      for k, g in FOCUS_KEYS.items()},
            "region_levels": {k: list(v) for k, v in lb.REGION_LEVELS.items()},
            "region": {k: (list(getattr(lb, g)) if isinstance(getattr(lb, g), tuple) else getattr(lb, g))
                       for k, g in REGION_KEYS.items()},
            "card": {"wash_prob": WASH_PROB, "lowlight_cast": list(LOWLIGHT_CAST), "lowlight_auto": LOWLIGHT_AUTO,
                     "lowlight_auto_gain": list(LOWLIGHT_AUTO_GAIN),
                     "combo": {k: [p, dict(w)] for k, (p, w) in GLOBAL_COMBO.items()},
                     "combo_angle": list(COMBO_ANGLE_G), "smear_combo_frac": list(SMEAR_COMBO_FRAC)}}


def dump_config(cfg=None):
    """JSON text with every [lo, hi] band on one line."""
    import re
    text = json.dumps(cfg or current_config(), indent=2, ensure_ascii=False)
    return re.sub(r"\[\s+([^\[\]{}]+?)\s+\]", lambda m: "[" + ", ".join(x.strip() for x in m.group(1).split(",")) + "]",
                  text)


def apply_config(cfg):
    """Override the defaults IN PLACE (so modules that imported the names see the change). Any subset of the keys
    of current_config() may be given; a blur type listed under card_levels gets exactly the levels given."""
    def lv(d):
        return [(lb, {k: tuple(v) for k, v in b.items()}) for lb, b in d.items()]
    for kind, levels in (cfg.get("card_levels") or {}).items():
        CARD_LEVELS[kind] = lv(levels)
    if cfg.get("focus_levels"):
        FOCUS_LEVELS[:] = lv(cfg["focus_levels"])
    if cfg.get("mix"):
        unknown = set(cfg["mix"]) - set(CARD_LEVELS) - {"focus", "region", "benign"}
        if unknown:
            raise ValueError("mix: unknown blur type(s) %s" % sorted(unknown))
        BUILD_MIX.clear()
        BUILD_MIX.update({k: float(v) for k, v in cfg["mix"].items() if float(v) > 0})
    if cfg.get("shares"):
        unknown = set(cfg["shares"]) - {"orig", "L1", "L2", "L3"}
        if unknown:
            raise ValueError("shares: unknown bucket(s) %s (use orig, L1, L2, L3)" % sorted(unknown))
        BUILD_SHARES.clear()
        BUILD_SHARES.update({k: float(v) for k, v in cfg["shares"].items()})
    for k, v in (cfg.get("focus") or {}).items():
        if k not in FOCUS_KEYS:
            raise ValueError("focus: unknown key %s (use %s)" % (k, ", ".join(FOCUS_KEYS)))
        globals()[FOCUS_KEYS[k]] = tuple(v) if isinstance(v, list) else v
    if cfg.get("region_levels"):
        unknown = set(cfg["region_levels"]) - {"L1", "L2", "L3"}
        if unknown:
            raise ValueError("region_levels: unknown level(s) %s (use L1, L2, L3)" % sorted(unknown))
        lb.REGION_LEVELS.clear()
        lb.REGION_LEVELS.update({k: tuple(v) for k, v in cfg["region_levels"].items()})
    for k, v in (cfg.get("region") or {}).items():
        if k not in REGION_KEYS:
            raise ValueError("region: unknown key %s (use %s)" % (k, ", ".join(REGION_KEYS)))
        setattr(lb, REGION_KEYS[k], tuple(v) if isinstance(v, list) else v)
    for k, v in (cfg.get("card") or {}).items():
        if k not in CARD_KEYS:
            raise ValueError("card: unknown key %s (use %s)" % (k, ", ".join(CARD_KEYS)))
        if k == "combo":
            unknown = set(v) - set(CARD_LEVELS)
            if unknown:
                raise ValueError("card.combo: unknown blur type(s) %s" % sorted(unknown))
            GLOBAL_COMBO.clear()
            GLOBAL_COMBO.update({m: (float(p), {s: float(x) for s, x in w.items()}) for m, (p, w) in v.items()})
        else:
            globals()[CARD_KEYS[k]] = tuple(v) if isinstance(v, list) else v


def parse_pairs(text):
    """'defocus=0.4,focus=0.15' -> {'defocus': 0.4, 'focus': 0.15}"""
    out = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        k, _, v = part.partition("=")
        out[k.strip()] = float(v)
    return out


def load_config(path=None, mix=None, shares=None):
    """--config file first, then --mix / --shares on top."""
    if path:
        apply_config(json.loads(Path(path).read_text(encoding="utf-8")))
    if mix:
        apply_config({"mix": parse_pairs(mix)})
    if shares:
        apply_config({"shares": parse_pairs(shares)})


# ---------------------------------------------------------------- geometry

def card_geometry(info):
    """Homography card frame -> image, and the card width in image pixels."""
    quad = np.float32(info["card_location"])
    w, h = info["card_size"]
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), quad)
    cw = 0.5 * (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3]))
    return H, float(cw), quad


# ---------------------------------------------------------------- kernels

def disc_kernel(r):
    """Defocus PSF: a disc of fractional radius r with an anti-aliased edge (A.Defocus only takes integer radii,
    which would make the two ends of a narrow band identical on a small card)."""
    n = 2 * int(np.ceil(r)) + 3
    c = n // 2
    yy, xx = np.mgrid[0:n, 0:n]
    k = np.clip(r + 0.5 - np.hypot(xx - c, yy - c), 0, 1).astype(np.float32)
    return k / k.sum()


def splat(pts):
    """Kernel from sub-pixel points (bilinear weights), centred, normalised."""
    n = int(np.ceil(2 * np.abs(pts).max())) + 3 | 1
    k = np.zeros((n, n), np.float32)
    c = n // 2
    for x, y in pts:
        x0, y0 = int(np.floor(x + c)), int(np.floor(y + c))
        fx, fy = x + c - x0, y + c - y0
        for xx, yy, w in ((x0, y0, (1 - fx) * (1 - fy)), (x0 + 1, y0, fx * (1 - fy)),
                          (x0, y0 + 1, (1 - fx) * fy), (x0 + 1, y0 + 1, fx * fy)):
            if 0 <= xx < n and 0 <= yy < n:
                k[yy, xx] += w
    return k / k.sum()


def line_kernel(length, angle_deg):
    """Linear motion PSF of fractional length (sampled along the segment, so 4.5 px and 5.5 px differ)."""
    s = np.linspace(-length / 2, length / 2, max(16, int(np.ceil(length * 8))))
    d = np.array([np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))])
    return splat(s[:, None] * d[None, :])


def shake_path(rng, steps=200):
    """Hand-tremor trajectory: a random walk with inertia, centred, scaled to radius of gyration 1."""
    v = rng.normal(size=2)
    v /= np.linalg.norm(v)
    pos, pts = np.zeros(2), []
    for _ in range(steps):
        v = 0.9 * v + 0.35 * rng.normal(size=2)   # inertia + jitter
        v /= max(np.linalg.norm(v), 1e-6)
        pos = pos + v
        pts.append(pos.copy())
    pts = np.array(pts)
    pts -= pts.mean(0)
    return pts / max(np.sqrt((pts ** 2).sum(1).mean()), 1e-6)


def shake_kernel(path, extent):
    """Rasterise the path so that its spread matches a straight line of length `extent` (rg = extent / sqrt(12)),
    with bilinear sub-pixel weights so short exposures still give a smooth kernel."""
    return splat(path * extent / np.sqrt(12))


def odd(x):
    return max(3, int(np.ceil(x)) | 1)


# ---------------------------------------------------------------- blur by cause

def apply_blur(kind, img, v, cw, shared):
    """Blur `img` with the band values `v` (already drawn); `shared` holds the random parts. -> (image, params)."""
    if kind == "defocus":
        r = v["r"] * cw
        return cv2.filter2D(img, -1, disc_kernel(r)), {"radius_px": round(r, 2)}
    if kind == "motion":
        L = max(1.5, v["len"] * cw)
        return cv2.filter2D(img, -1, line_kernel(L, shared["angle"])), {"length_px": round(L, 1),
                                                                         "angle_deg": round(shared["angle"], 1)}
    if kind == "shake":
        L = max(1.5, v["len"] * cw)
        return cv2.filter2D(img, -1, shake_kernel(shared["path"], L)), {"extent_px": round(L, 1),
                                                                         "path_seed": shared["seed"]}
    if kind == "gaussian":
        s = max(0.3, v["sigma"] * cw)
        t = A.GaussianBlur(blur_limit=(odd(6 * s), odd(6 * s)), sigma_limit=(s, s), p=1.0)
        return t(image=img)["image"], {"sigma_px": round(s, 2)}
    if kind == "zoom":
        m = v["factor"]
        t = A.ZoomBlur(max_factor=(m, m), step_factor=((m - 1) / 24, (m - 1) / 24), p=1.0)
        return t(image=img)["image"], {"max_factor": round(m, 4)}
    if kind == "lowres":
        s = min(1.0, v["width"] / cw)
        q = int(round(v["jpeg_q"]))
        t = A.Compose([
            A.Downscale(scale_range=(s, s), interpolation_pair={"downscale": cv2.INTER_AREA, "upscale": cv2.INTER_LINEAR},
                        p=1.0),
            A.ImageCompression(quality_range=(q, q), p=1.0),
        ])
        return t(image=img)["image"], {"scale": round(s, 3), "card_width_after_px": round(s * cw), "jpeg_q": q}
    if kind == "smear":
        rng = np.random.default_rng(shared["seed"] + 7)
        x = img.astype(np.float32)
        wash = float(v["wash"]) if rng.uniform() < WASH_PROB else 0.0
        if wash > 0:                                   # veiling glare / over-exposure: optics, before the sensor
            x = x * (1 - wash) + 255.0 * wash
        x = cv2.filter2D(x, -1, disc_kernel(v["pre"] * cw))
        x = optical_second(x, shared, cw)
        out, prm = noise_reduce(x, v, cw, rng)
        return out, {"wash": round(wash, 3), "pre_px": round(v["pre"] * cw, 2), **prm, **shared.get("second_prm", {})}
    if kind == "lowlight":
        rng = np.random.default_rng(shared["seed"] + 11)
        x = cv2.filter2D(img.astype(np.float32), -1, disc_kernel(v.get("pre", 0.0) * cw))   # wide aperture / long
        x = optical_second(x, shared, cw) * float(v["exp"])                                    # exposure; less light
        gain = 1.0
        if rng.uniform() < LOWLIGHT_AUTO:              # auto exposure: digital gain before the noise reduction
            gain = float(rng.uniform(*LOWLIGHT_AUTO_GAIN)) / float(v["exp"])
        out, prm = noise_reduce(x, v, cw, rng, gain)
        m = rng.uniform(*LOWLIGHT_CAST)                # colour cast of the dim light / white balance
        gains = np.clip(1 + rng.uniform(-m, m, 3), 0.7, 1.3)
        out = np.clip(out.astype(np.float32) * gains[None, None, :], 0, 255).astype(np.uint8)
        return out, {"exposure": round(float(v["exp"]), 3), "pre_px": round(v.get("pre", 0.0) * cw, 2),
                     "auto_gain": round(gain, 3), **prm, "cast_gains": [round(float(g), 3) for g in gains],
                     **shared.get("second_prm", {})}
    raise ValueError(kind)


def noise_reduce(x, v, cw, rng, gain=1.0):
    """Sensor noise (luma + weaker chroma), optional digital gain (noise amplified with the signal), then the phone's
    edge-preserving noise reduction (bilateral, `it` passes): edges with more contrast than ~2 sc (after the gain)
    survive, fainter detail is smoothed away. x: float RGB -> uint8."""
    n = float(v["noise"])
    x = (x + rng.normal(0, n, x.shape[:2])[..., None] + rng.normal(0, 0.4 * n, x.shape)) * gain
    out = np.clip(x, 0, 255).astype(np.uint8)
    ss = max(0.6, v["ss"] * cw)
    it = int(round(v["it"]))
    for _ in range(it):
        out = cv2.bilateralFilter(out, 0, float(v["sc"]), ss)
    return out, {"noise_sigma": round(n, 2), "nr_sigma_color": round(float(v["sc"]), 1), "nr_sigma_space_px": round(ss, 2),
                 "nr_passes": it}


def optical_second(x, shared, cw):
    """smear / lowlight combo: the light optical blur (shared['second']) applied before the noise reduction."""
    s = shared.get("second")
    if not s:
        return x
    out, prm = apply_blur(s["kind"], np.clip(x, 0, 255).astype(np.uint8), s["v"], cw, shared)
    shared["second_prm"] = {"second": s["kind"], "second_frac": round(s["frac"], 3), **{"second_" + k: p for k, p in prm.items()}}
    return out.astype(np.float32)


def pick_combo(kind, rng):
    """None, or (second kind, angle in degrees) drawn from GLOBAL_COMBO."""
    p, w = GLOBAL_COMBO.get(kind, (0.0, {}))
    if not w or rng.uniform() >= p:
        return None
    names = sorted(w)
    pr = np.array([w[k] for k in names], float)
    return names[int(rng.choice(len(names), p=pr / pr.sum()))], float(rng.uniform(*COMBO_ANGLE_G))


def blur_card(kind, img, level, t, cw, shared, combo=None):
    """Card-mode blur of `kind` at `level` / band position t, with an optional second cause combo = (kind2, angle):
    linear blurs split the severity in quadrature (main x cos a, second x sin a, same level and t); smear / lowlight
    keep their strength and get the second as a light optical blur (SMEAR_COMBO_FRAC of its band value) before the
    noise reduction. -> (image, params)."""
    v = draw(dict(CARD_LEVELS[kind])[level], t)
    shared.pop("second", None)
    shared.pop("second_prm", None)
    if not combo:
        return apply_blur(kind, img, v, cw, shared)
    k2, ang = combo
    v2 = draw(dict(CARD_LEVELS[k2])[level], t)
    key2 = SIZE_KEY[k2]
    if kind in ("smear", "lowlight"):
        lo, hi = SMEAR_COMBO_FRAC
        frac = lo + (hi - lo) * (ang - COMBO_ANGLE_G[0]) / max(COMBO_ANGLE_G[1] - COMBO_ANGLE_G[0], 1e-6)
        shared["second"] = {"kind": k2, "v": {key2: v2[key2] * frac}, "frac": frac}
        return apply_blur(kind, img, v, cw, shared)
    c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    key = SIZE_KEY[kind]
    out, p1 = apply_blur(kind, img, {**v, key: v[key] * c}, cw, shared)
    out, p2 = apply_blur(k2, out, {key2: v2[key2] * s}, cw, shared)
    return out, {**p1, "second": k2, "combo_angle_deg": round(ang, 1), **{"second_" + k: p for k, p in p2.items()}}


def region_blur(img, info, cfg, rng):
    """Regional defocus (local_blur.region_config) on the raw photo, then the uniform shake / motion of cfg['combo']
    (same band position t and level, scaled by its share). -> (image, params)."""
    _, cw, _ = card_geometry(info)
    out, _ = lb.dof_blur(img, info, cfg)
    prm = {"region": cfg["region"], "style": cfg["style"], "heavy": cfg["heavy"], "r_frac": round(cfg["target"], 5),
           "r_px": round(cfg["target"] * cw, 2), "base": round(cfg["base"], 3), "spread": round(cfg["spread"], 3),
           "area": round(cfg["area"], 3), "tilt": round(cfg["tilt"], 3), "seed": cfg["seed"],
           "boxes": [[round(x, 3) for x in b] for b in cfg["boxes"]]}
    c = cfg.get("combo")
    if c:
        v = draw(dict(CARD_LEVELS[c["kind"]])[cfg["level"]], cfg["t"])
        v = {"len": v["len"] * c["frac"]}
        seed = int(rng.integers(1 << 30))
        shared = {"angle": float(rng.uniform(0, 180)), "seed": seed, "path": shake_path(np.random.default_rng(seed))}
        out, p2 = apply_blur(c["kind"], out, v, cw, shared)
        prm["combo"] = {"kind": c["kind"], "frac": round(c["frac"], 3), **p2}
    return out, prm


def benign_blur(img, info, cfg, rng):
    """Benign local blur (local_blur.benign_config): defocus on the benign boxes only, personal text kept below L1,
    then with BENIGN_SHAKE_PROB a light whole-card shake / motion (L1 band x BENIGN_SHAKE_FRAC). Always OK."""
    _, cw, _ = card_geometry(info)
    out, _ = lb.dof_blur(img, info, cfg)
    prm = {"benign": cfg["region"], "r_frac": round(cfg["target"], 5), "r_px": round(cfg["target"] * cw, 2),
           "rest_frac": round(cfg["r0"], 5), "spread": round(cfg["spread"], 3), "area": round(cfg["area"], 3),
           "caps": [round(c, 5) for _, c in cfg["caps"]], "qr_touch": cfg.get("qr_touch"), "seed": cfg["seed"]}
    if rng.uniform() < lb.BENIGN_SHAKE_PROB:
        kind = "shake" if rng.uniform() < 0.6 else "motion"
        v = draw(dict(CARD_LEVELS[kind])["L1"], float(rng.uniform()))
        v = {"len": v["len"] * float(rng.uniform(*lb.BENIGN_SHAKE_FRAC))}
        seed = int(rng.integers(1 << 30))
        shared = {"angle": float(rng.uniform(0, 180)), "seed": seed, "path": shake_path(np.random.default_rng(seed))}
        out, p2 = apply_blur(kind, out, v, cw, shared)
        prm["combo"] = {"kind": kind, **p2}
    return out, prm


def spatial_defocus(img, tmap, rmax, n_layers=7):
    """Defocus whose disc radius varies per pixel: tmap in [0, 1] -> radius tmap * rmax (layers blended linearly)."""
    radii = np.linspace(0, rmax, n_layers)
    layers = [img.astype(np.float32)] + [cv2.filter2D(img, -1, disc_kernel(r)).astype(np.float32) for r in radii[1:]]
    pos = tmap * (len(layers) - 1)
    lo = np.floor(pos).astype(int).clip(0, len(layers) - 2)
    w = (pos - lo)[..., None]
    stack = np.stack(layers)
    out = (1 - w) * np.take_along_axis(stack, lo[None, ..., None].repeat(3, -1), 0)[0] \
        + w * np.take_along_axis(stack, (lo + 1)[None, ..., None].repeat(3, -1), 0)[0]
    return np.clip(out, 0, 255).astype(np.uint8)


def focus_config(rng, card_size):
    """Random wrong-focus configuration: point (u, v) in the card, tilt angle, sharp band width, blur ramp."""
    w, h = card_size
    if rng.uniform() < FOCUS_EDGE_SHARE:
        zone = "edge"
        side, along, inward = int(rng.integers(4)), rng.uniform(0.03, 0.97), rng.uniform(*FOCUS_EDGE_IN)
        u, v = [(along, inward), (1 - inward, along), (along, 1 - inward), (inward, along)][side]
        to_centre = np.degrees(np.arctan2((0.5 - v) * h, (0.5 - u) * w))
        angle = to_centre + rng.uniform(-FOCUS_TILT_SPREAD, FOCUS_TILT_SPREAD)
    else:
        zone = "inner"
        while True:
            u, v = rng.uniform(0.05, 0.95, size=2)
            if np.hypot(u - 0.5, v - 0.5) >= FOCUS_MIN_OFF:
                break
        angle = rng.uniform(0, 360)
    return {"zone": zone, "uv": (round(float(u), 3), round(float(v), 3)), "angle": round(float(angle) % 360, 1),
            "band": round(float(rng.uniform(*FOCUS_BAND)), 3), "gamma": round(float(rng.uniform(*FOCUS_GAMMA)), 2)}


def focus_line(cfg, card_size, H):
    """The sharp line (through the focus point, across the tilt) clipped to the card, in image pixels."""
    w, h = card_size
    p = np.array([cfg["uv"][0] * w, cfg["uv"][1] * h])
    t = np.radians(cfg["angle"] + 90)
    d = np.array([np.cos(t), np.sin(t)])
    ss = []
    for k, lim in ((0, w), (1, h)):
        if abs(d[k]) > 1e-9:
            ss += [(0 - p[k]) / d[k], (lim - p[k]) / d[k]]
    pts = [p + s * d for s in ss]
    pts = [q for q in pts if -1e-6 <= q[0] <= w + 1e-6 and -1e-6 <= q[1] <= h + 1e-6]
    a, b = min(pts, key=lambda q: (q - p) @ d), max(pts, key=lambda q: (q - p) @ d)
    ends = cv2.perspectiveTransform(np.float32([[a, b]]), H)[0]
    return [[round(float(x)), round(float(y))] for x, y in ends]


def focus_blur(img, r_frac, cw, H, quad, card_size, cfg):
    """Wrong focus on a tilted card: sharp in a band through cfg['uv'] across the tilt direction cfg['angle'];
    defocus grows with the distance from that band (measured on the card, so perspective is respected) and reaches
    the band maximum at the farthest card corner."""
    w, h = card_size
    Hinv = np.linalg.inv(H)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]].astype(np.float32)
    cc = cv2.perspectiveTransform(np.dstack([xx, yy]).reshape(-1, 1, 2), Hinv).reshape(img.shape[0], img.shape[1], 2)
    p = np.array([cfg["uv"][0] * w, cfg["uv"][1] * h], np.float32)
    n = np.array([np.cos(np.radians(cfg["angle"])), np.sin(np.radians(cfg["angle"]))], np.float32)
    dist = np.abs((cc - p) @ n)
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dmax = max(float(np.abs((corners - p) @ n).max()), 1.0)
    hb = cfg["band"] / 2
    tmap = np.clip((dist / dmax - hb) / (1 - hb), 0, 1) ** cfg["gamma"]
    rmax = r_frac * cw
    fp = cv2.perspectiveTransform(np.float32([[p]]), H)[0, 0]
    return spatial_defocus(img, tmap, rmax), {
        "zone": cfg["zone"], "focus_uv": list(cfg["uv"]), "tilt_deg": cfg["angle"], "sharp_band": cfg["band"],
        "gamma": cfg["gamma"], "max_radius_px": round(rmax, 2),
        "focus_px": [round(float(fp[0])), round(float(fp[1]))], "focus_line_px": focus_line(cfg, card_size, H)}


def draw(band, t):
    """Value at position t (0 = lightest end, 1 = heaviest end) for every parameter of a band."""
    return {k: lo + t * (hi - lo) for k, (lo, hi) in band.items()}


# ---------------------------------------------------------------- driver

def select_sources(src_dir, ocr_root, per_type, only=None):
    """Pick the `per_type` sources with the widest card for each document type (or the ones named in `only`)."""
    by = defaultdict(list)
    for p in sorted(Path(src_dir).glob("*.jpg")):
        if only and not any(o in p.name for o in only):
            continue
        parts = p.stem.split("_", 2)
        if len(parts) < 3:
            continue
        pid, rest = "pair_" + parts[1], parts[2]
        j = Path(ocr_root) / pid / (rest + ".jpg.json")
        if not j.exists():
            print("no OCR for %s, skipped" % p.name, file=sys.stderr)
            continue
        info = (json.loads(j.read_text(encoding="utf-8")).get("information") or [{}])[0]
        if not info.get("card_location") or not info.get("card_size"):
            continue
        _, cw, _ = card_geometry(info)
        by[info.get("document", "")].append((cw, p, pid, rest, info))
    return {d: sorted(v, key=lambda x: -x[0])[:per_type or None] for d, v in by.items()}


def lapvar(img, quad, size=(1000, 630)):
    W, Hh = size
    M = cv2.getPerspectiveTransform(np.float32(quad), np.float32([[0, 0], [W, 0], [W, Hh], [0, Hh]]))
    card = cv2.warpPerspective(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), M, (W, Hh))
    return float(cv2.Laplacian(card, cv2.CV_64F).var())


def safe(label):
    return label.replace("+", "p").replace("-", "m")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-dir", type=Path)
    ap.add_argument("--ocr-root", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--per-type", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--modes", default="card,focus", help="comma list of card, focus (default both)")
    ap.add_argument("--focus-configs", type=int, default=3,
                    help="review: random wrong-focus configurations per level and card (default 3)")
    ap.add_argument("--only", help="comma list of name parts: only these source images")
    ap.add_argument("--samples", type=int, default=0,
                    help="random draws per band; 0 (default) renders the two ends of every band instead")
    ap.add_argument("--config", type=Path, help="JSON file overriding levels / focus settings (see --print-config)")
    ap.add_argument("--print-config", action="store_true", help="print the current config as JSON and exit")
    a = ap.parse_args()
    load_config(a.config)
    if a.print_config:
        print(dump_config())
        return
    for k in ("src_dir", "ocr_root", "out_dir"):
        if getattr(a, k) is None:
            ap.error("--%s is required" % k.replace("_", "-"))
    modes = set(a.modes.split(","))

    def positions():
        if a.samples > 0:
            return [("s%d" % (k + 1), float(rng.uniform())) for k in range(a.samples)]
        return [("min", 0.0), ("max", 1.0)]

    rng = np.random.default_rng(a.seed)
    srcs = select_sources(a.src_dir, a.ocr_root, a.per_type, a.only.split(",") if a.only else None)
    rows = []
    for doc in sorted(srcs):
        for cw, path, pid, rest, info in srcs[doc]:
            img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            H, cw, quad = card_geometry(info)
            base = a.out_dir / doc / ("%s_%s" % (pid, rest.split("_")[0]))
            for m in modes:
                (base / m).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(base / "original.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            lv0 = lapvar(img, quad)
            common = {"document": doc, "source": path.name, "pair": pid, "card_width_px": round(cw)}
            n0 = len(rows)

            def emit(mode, blur, label, band, end, t, out, prm):
                f = base / mode / ("%s_%s_%s.jpg" % (blur, safe(label), end))
                cv2.imwrite(str(f), cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append({**common, "mode": mode, "blur": blur, "level": label, "label": level_label(label),
                         "end": end, "t": round(t, 3),
                             "band": json.dumps(band), "params": json.dumps(prm),
                             "sharpness_ratio": round(lapvar(out, quad) / lv0, 4), "output": str(f)})

            for kind in (CARD_LEVELS if "card" in modes else {}):
                for label, band in CARD_LEVELS[kind]:
                    seed = int(rng.integers(1 << 30))
                    shared = {"angle": float(rng.uniform(0, 180)), "seed": seed,
                              "path": shake_path(np.random.default_rng(seed))}
                    for end, t in positions():
                        out, prm = apply_blur(kind, img, draw(band, t), cw, shared)
                        emit("card", kind, label, band, end, t, out, prm)

            for label, band in (FOCUS_LEVELS if "focus" in modes else ()):
                for k in range(a.focus_configs):
                    cfg = focus_config(rng, info["card_size"])   # shared by the two ends of the band
                    for end, t in positions():
                        out, prm = focus_blur(img, draw(band, t)["r"], cw, H, quad, info["card_size"], cfg)
                        emit("focus", "focus_%d" % (k + 1), label, band, end, t, out, prm)

            print("%-16s %-40s card width %4d px -> %d outputs" % (doc, path.name, cw, len(rows) - n0), file=sys.stderr)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    with (a.out_dir / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # sanity: mean sharpness ratio per type and level (should drop as the level rises)
    print("\nmean card sharpness ratio (blurred / original):", file=sys.stderr)
    for kind in dict.fromkeys(r["blur"] for r in rows):
        labels = sorted({r["level"] for r in rows if r["blur"] == kind}, key=LEVEL_ORDER.index)
        vals = ["%s %.3f" % (lb, np.mean([r["sharpness_ratio"] for r in rows if r["blur"] == kind and r["level"] == lb]))
                for lb in labels]
        print("  %-20s %s" % (kind, "  ".join(vals)), file=sys.stderr)
    print("%d images -> %s" % (len(rows), a.out_dir), file=sys.stderr)


if __name__ == "__main__":
    main()
