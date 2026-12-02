#!/usr/bin/env python3
"""Regional (depth-of-field) blur for ID cards, labelled by the blur on the small text.

Why (vs the 'focus' mode of blur_augment.py): production false accepts are cards where the small, low-contrast
text (issue date block, 'Cuc truong ...' block, finger labels, right part of the feature line, front labels) is
unreadable while the big black text (MRZ, id number, name) is still sharp. 'focus' (1) leaves a band with no blur
at all, (2) labels an image by the blur at the farthest card corner, which is often a QR code, fingerprints or the
photo, so many NOK images keep readable text, (3) is not tied to where autofocus actually locks.

Model ('dof'), in card coordinates (u, v in [0, 1], x = u, y = v * h / w so distances are in card widths):
  - autofocus locks on high-contrast big text (MRZ / id / name) with probability AF_ON_BIG, else anywhere;
  - the card is a tilted plane: depth grows along a direction n (mostly around the horizontal axis, i.e. top /
    bottom farther, AXIS_PROBS); blur grows with |depth| (power gamma), slower in front of the focus plane (asym);
  - every point keeps a base blur r0 = beta * target (no perfectly sharp area: the whole card is a bit soft);
  - the scale is solved so that TEXT_QUANTILE (half) of the SMALL-TEXT AREA reaches the target radius, drawn
    inside the level band (L1 = still OK, L2 / L3 = NOK): one blurry corner of one zone does not make a NOK;
  - a draw is rejected if it is not regional (the sharpest small-text zone must stay below MIN_CONTRAST x target)
    or if the blur elsewhere (QR, fingerprints, photo corners) exceeds CAP x target.
The blur is applied on the raw photo through the card homography (as the camera does), so the training card is
then cut exactly like production.
"""

import numpy as np
import cv2

# Text zones per document type, (u0, v0, u1, v1) on the warped card. 'fine' = small / low-contrast text that
# decides readability, 'big' = high-contrast text where autofocus tends to lock. Measured on the OCR
# text_location medians (export_4788) and checked on the cards; the template text blocks have no OCR field.
ZONES = {
    "CCCD_BACK_CHIP": {
        "fine": {"feature": (0.00, 0.00, 0.52, 0.12), "issue_date": (0.00, 0.12, 0.54, 0.19),
                 "cuc_truong": (0.12, 0.19, 0.50, 0.30), "finger_labels": (0.55, 0.47, 0.98, 0.57),
                 "signer": (0.25, 0.56, 0.47, 0.63)},
        "big": {"mrz": (0.02, 0.66, 0.96, 0.93)}},
    "CC_BACK_CHIP": {
        "fine": {"residence": (0.00, 0.00, 0.60, 0.13), "birthplace": (0.00, 0.15, 0.45, 0.29),
                 "issue_date": (0.30, 0.30, 0.72, 0.42), "expiry": (0.30, 0.41, 0.72, 0.52),
                 "issue_by": (0.27, 0.50, 0.73, 0.59)},
        "big": {"mrz": (0.04, 0.66, 0.96, 0.93)}},
    "CCCD_FRONT_CHIP": {
        "fine": {"header": (0.25, 0.02, 0.78, 0.21), "labels": (0.27, 0.60, 0.98, 0.76),
                 "origin_address": (0.27, 0.76, 0.98, 0.99), "expiry": (0.00, 0.86, 0.27, 0.97)},
        "big": {"id": (0.37, 0.38, 0.75, 0.49), "name": (0.27, 0.52, 0.72, 0.62)}},
    "CC_FRONT_CHIP": {
        "fine": {"header": (0.25, 0.05, 0.72, 0.25), "id_label": (0.27, 0.41, 0.82, 0.47),
                 "name_label": (0.27, 0.57, 0.80, 0.63), "fields": (0.27, 0.72, 0.90, 0.95)},
        "big": {"id": (0.28, 0.47, 0.62, 0.55), "name": (0.28, 0.62, 0.64, 0.70)}},
}

# radius bands = fraction of the card width (same as the uniform defocus bands of blur_augment.CARD_LEVELS)
DOF_LEVELS = {"L1": (0.0018, 0.0033), "L2": (0.0040, 0.0054), "L3": (0.0060, 0.0080)}
AF_ON_BIG = 0.65                 # autofocus on a big-text zone (else a random point)
AXIS_PROBS = {"vertical": 0.5, "horizontal": 0.3, "any": 0.2}   # tilt axis: depth grows top<->bottom, left<->right
AXIS_JITTER = 25                 # degrees around the chosen axis
BASE = (0.25, 0.55)              # r0 = BASE x target: blur everywhere, even at the focus
GAMMA = (1.0, 1.6)               # blur growth with depth (> 1: stays crisp near focus, then rises)
ASYM = (0.5, 1.0)                # in front of the focus plane blur grows this much slower
CAP = 2.2                        # nowhere more than CAP x target (corners: QR / fingerprints / photo)
MIN_CONTRAST = 0.6               # sharpest small-text zone <= MIN_CONTRAST x target, else not regional
TEXT_QUANTILE = 0.5              # label = blur reached by this share of the small-text AREA (0.5: at least half of
                                 # the small text is at the target or worse; one blurry corner is not enough)


def _zone_grid(box, n=(12, 6)):
    u0, v0, u1, v1 = box
    uu, vv = np.meshgrid(np.linspace(u0, u1, n[0]), np.linspace(v0, v1, n[1]))
    return uu.ravel(), vv.ravel()


def _fine_points(doc, step=0.01):
    """Points spread evenly over the AREA of all small-text zones (so a long zone weighs more than a short one)."""
    us, vs = [], []
    for u0, v0, u1, v1 in ZONES[doc]["fine"].values():
        uu, vv = np.meshgrid(np.arange(u0, u1, step), np.arange(v0, v1, step))
        us.append(uu.ravel())
        vs.append(vv.ravel())
    return np.concatenate(us), np.concatenate(vs)


def text_blur(cfg, doc, aspect, q=None):
    """Radius that a share q of the small-text area reaches or exceeds (q = 0.5: the median small-text radius)."""
    q = TEXT_QUANTILE if q is None else q
    return float(np.quantile(radius(cfg, *_fine_points(doc), aspect), 1 - q))


# ---------------------------------------------------------------- region mode
# Blur on chosen text clusters: the cluster (one or several boxes) gets the level radius, the blur fades out
# gradually around it (wide cosine fade, wobbly edge from low-frequency noise, so it spreads like a real soft
# area instead of a sharp-edged patch), and the rest of the card keeps a light base blur.
# Each region: (title, [boxes (u0, v0, u1, v1) on the warped card], heavy). heavy = the region holds the big MRZ
# text, which stays readable longer, so its radius is HEAVY_FACTOR x the level band.
REGIONS = {
    "CCCD_BACK_CHIP": {
        "dac_diem_ngay": ("Đặc điểm nhận dạng + ngày tháng", [(0.00, 0.00, 0.54, 0.19)], False),
        "dac_diem_ngay_cuc_ky": ("Đặc điểm + ngày + Cục trưởng + tên người ký", [(0.00, 0.00, 0.54, 0.64)], False),
        "giua_the": ("Giữa thẻ: month/year → ngón trỏ trái → tên người ký (lan nhẹ MRZ1)",
                     [(0.22, 0.10, 0.76, 0.63)], False),
        "nua_tren": ("Nửa trên", [(0.00, 0.00, 1.00, 0.50)], False),
        "nua_duoi": ("Nửa dưới (có MRZ → nặng hơn)", [(0.00, 0.50, 1.00, 1.00)], True),
        "nua_trai": ("Nửa trái", [(0.00, 0.00, 0.50, 1.00)], False),
        "nua_phai": ("Nửa phải (có MRZ → nặng hơn)", [(0.50, 0.00, 1.00, 1.00)], True)},
    "CC_BACK_CHIP": {
        "cu_tru_khai_sinh": ("Nơi cư trú + nơi đăng ký khai sinh", [(0.00, 0.00, 0.60, 0.29)], False),
        "khai_sinh_ngay": ("Nơi đăng ký khai sinh + ngày cấp / hết hạn",
                           [(0.00, 0.15, 0.45, 0.29), (0.30, 0.30, 0.72, 0.52)], False),
        "ngay_bo_cong_an": ("Cụm ngày cấp / hết hạn + Bộ Công an", [(0.27, 0.30, 0.73, 0.59)], False),
        "nua_tren": ("Nửa trên", [(0.00, 0.00, 1.00, 0.50)], False),
        "nua_duoi": ("Nửa dưới (có MRZ → nặng hơn)", [(0.00, 0.50, 1.00, 1.00)], True),
        "nua_trai": ("Nửa trái", [(0.00, 0.00, 0.50, 1.00)], False),
        "nua_phai": ("Nửa phải", [(0.50, 0.00, 1.00, 1.00)], False)},
    "CCCD_FRONT_CHIP": {
        "cccd_so_ten": ("CĂN CƯỚC CÔNG DÂN + số + họ tên", [(0.25, 0.22, 0.78, 0.62)], False),
        "ten_ngay_sinh": ("Họ tên + ngày sinh / giới tính / quốc tịch", [(0.27, 0.50, 0.98, 0.76)], False),
        "que_quan_thuong_tru": ("Quê quán / thường trú", [(0.27, 0.76, 0.98, 0.99)], False),
        "het_han_que_quan": ("Ngày hết hạn + quê quán / thường trú",
                             [(0.00, 0.84, 0.27, 0.97), (0.27, 0.76, 0.98, 0.99)], False),
        "cum_giua": ("Cả cụm thông tin giữa thẻ", [(0.27, 0.30, 0.92, 0.92)], False),
        "nua_tren": ("Nửa trên", [(0.00, 0.00, 1.00, 0.50)], False),
        "nua_duoi": ("Nửa dưới", [(0.00, 0.50, 1.00, 1.00)], False),
        "nua_trai": ("Nửa trái", [(0.00, 0.00, 0.50, 1.00)], False),
        "nua_phai": ("Nửa phải", [(0.50, 0.00, 1.00, 1.00)], False)},
    "CC_FRONT_CHIP": {
        "can_cuoc_so_ten": ("CĂN CƯỚC + nhãn số định danh / họ tên", [(0.27, 0.25, 0.82, 0.70)], False),
        "ngay_sinh_lan_ten": ("Ngày sinh / giới tính / quốc tịch (lan sang họ tên)", [(0.27, 0.60, 0.90, 0.95)],
                              False),
        "nua_tren": ("Nửa trên", [(0.00, 0.00, 1.00, 0.50)], False),
        "nua_duoi": ("Nửa dưới", [(0.00, 0.50, 1.00, 1.00)], False),
        "nua_trai": ("Nửa trái", [(0.00, 0.00, 0.50, 1.00)], False),
        "nua_phai": ("Nửa phải", [(0.50, 0.00, 1.00, 1.00)], False)},
}
# radius in the cluster, fraction of the card width: L1 = soft but readable (OK), L2 / L3 = NOK.
# Same bands as the uniform defocus (blur_augment.CARD_LEVELS['defocus']), so a text area blurred by r gets the
# same label whether the whole card or only that region is blurred (2026-12-01).
REGION_LEVELS = {"L1": (0.0018, 0.0030), "L2": (0.0037, 0.0054), "L3": (0.0060, 0.0080)}
HEAVY_FACTOR = 1.3               # regions holding the MRZ: radius x this
REGION_MARGIN = 0.015            # cluster = boxes grown by this (card widths)
# 2026-12-01 v2: a real out-of-focus area never sits next to a perfectly sharp one: the whole card is soft and the
# region is the blurriest part, with a long gradient. Calibrated on 85 real blurry cards (tap_anh_do_net + 20
# production false accepts; analysis spatial_real): cell sharpness of the sharper half / blurrier half is
# median 1.2-1.3, p90 1.5-1.7, max ~2.3 and NO card has one half sharp; the old bands (base 0.2-0.4) gave p90 3.6
# and up to 35x. No 'contrast' draws. Base <= 0.75 so the region is always visibly blurrier than the rest
# (>= 1.33x: a real sharp -> blurry gradient, never a near-uniform blur, which the uniform causes already cover).
REGION_SPREAD = (0.15, 0.40)     # width of the fade-out around the cluster (card widths)
REGION_BASE = (0.50, 0.75)       # base blur everywhere = this x cluster radius
REGION_BASE_CONTRAST = (0.35, 0.55)   # 'contrast' draws (sharper elsewhere), off by default
REGION_CONTRAST_SHARE = 0.0
REGION_TILT = (0.0, 0.35)        # + a linear ramp across the card (random direction), amplitude x cluster radius
REGION_MAX = 1.15                # radius nowhere above this x cluster radius
# Hand shake / motion during the exposure blurs the whole card the same way, on top of the regional defocus.
# Severity adds in quadrature: at band position t, defocus = band_r(t) x cos(a), shake = band_len(t) x sin(a).
COMBO_PROB = 0.4
COMBO_KINDS = {"shake": 0.6, "motion": 0.4}
COMBO_ANGLE = (20.0, 55.0)       # degrees: 0 = pure defocus, 90 = pure shake
REGION_WOBBLE = 0.35             # edge wobble: distance perturbed by up to this x spread (low-frequency noise)
REGION_CORE_VAR = 0.10           # radius inside the cluster varies by +- this share
REGION_JITTER = 0.03             # training: boxes shifted by up to this (card size share)
REGION_AREA = (0.75, 1.30)       # training: area of every box x this (same centre, clipped to the card)
REGION_HALF_SHARE = 0.2          # training: share of the 4 halves (nua_*) among the regions, the rest goes to the
                                 # text clusters (where the production false accepts are)


# ---------------------------------------------------------------- benign mode (2026-12-02)
# Regional blur that leaves the card readable -> label OK (production false rejects). ONE soft area, like a real
# out-of-focus patch: heavy in its core, a long wobbly gradient around it, the rest of the card sharp. The personal
# text only gets the tail of the gradient, capped: small text (dates, features, Cuc truong, front fields) at most
# ~L1, the MRZ (big, thick print, still readable) a bit more, never L2. Scenarios agreed with the labelling team:
#   CCCD back  'giua_the'   stamp + signature + signer name + left fingerprint, fading down into the MRZ (MRZ mild)
#   CCCD back  'van_tay'    both fingerprints, fading onto the end of the Cuc truong lines and the date (readable)
#   CCCD front 'tieu_de'    national header + CAN CUOC CONG DAN (+ emblem); half of them fade lightly onto the QR,
#                           half never touch it
#   CC front   'tieu_de'    national header + CAN CUOC (+ emblem)
# Boxes are jittered / resized per image (BENIGN_JITTER, BENIGN_AREA) so the area is never the same twice.
BENIGN = {
    "CCCD_BACK_CHIP": {
        "giua_the": ("Con dấu + chữ ký + tên người ký + ngón trỏ trái, lan nhẹ xuống MRZ",
                     [(0.22, 0.28, 0.53, 0.64), (0.53, 0.04, 0.77, 0.58)]),
        "van_tay": ("Hai vân tay, lan nhẹ sang cuối dòng Cục cảnh sát / trật tự xã hội và ngày tháng",
                    [(0.54, 0.00, 1.00, 0.56)])},
    "CCCD_FRONT_CHIP": {
        "tieu_de": ("Quốc hiệu + CĂN CƯỚC CÔNG DÂN (+ quốc huy)", [(0.10, 0.00, 0.78, 0.31)])},
    "CC_FRONT_CHIP": {
        "tieu_de": ("Quốc hiệu + CĂN CƯỚC (+ quốc huy)", [(0.10, 0.00, 0.78, 0.38)])},
}
# Caps on the personal text (ZONES names) and on the MRZ / QR: radius there = min(radius, cap), drawn per image.
BENIGN_SMALL = {"CCCD_BACK_CHIP": ["feature", "issue_date", "cuc_truong"],
                "CCCD_FRONT_CHIP": ["labels", "origin_address", "expiry", "id", "name"],
                "CC_FRONT_CHIP": ["id_label", "name_label", "fields", "id", "name"]}
BENIGN_MRZ = {"CCCD_BACK_CHIP": (0.00, 0.64, 1.00, 1.00)}
BENIGN_QR = {"CCCD_FRONT_CHIP": (0.79, 0.00, 1.00, 0.31)}
SMALL_CAP = (0.0015, 0.0028)     # small text: light spill only, readable (inside L1: 0.0018-0.0030)
MRZ_CAP = (0.0020, 0.0036)       # MRZ: up to ~1.2 x L1 max (HEAVY_FACTOR logic: big print reads longer), never L2
QR_CAP = (0.0012, 0.0035)        # QR when the spill reaches it
QR_TOUCH = 0.5                   # share of front images whose blur spills onto the QR (else the QR stays sharp)
PROTECT_FADE = 0.06              # width of the cap transition (card widths): wide, no hard sharp / blurry seam
MRZ_SOFT_PROB = 0.7              # CCCD back: share where the MRZ is also mildly soft (radius drawn in MRZ_CAP)
BENIGN_R = (0.0030, 0.0090)      # core radius of the area (card widths): soft to far past L3
BENIGN_REST = (0.0006, 0.0015)   # radius far from the area (card widths): a real card is never razor sharp next to
                                 # a heavy blur; stays below L1 min (0.0018)
BENIGN_SPREAD = (0.15, 0.35)     # gradient width around the core (card widths), wobbly edge (REGION_WOBBLE)
BENIGN_JITTER = 0.04             # area shifted by up to this (card size share)
BENIGN_AREA = (0.45, 0.90)       # core size x this: the core is smaller than the area, the gradient fills the rest
BENIGN_SHAKE_PROB = 0.3          # + light whole-card shake / motion ('hoi nhoe, rung nhe')
BENIGN_SHAKE_FRAC = (0.3, 0.8)   # its length = this x a draw in the L1 band of shake / motion


def pick_benign(rng, doc):
    names = list(BENIGN[doc])
    return names[int(rng.integers(len(names)))]


def benign_config(rng, doc, region, t=None, rest=None, spread=None, seed=None, qr=None):
    """region_radius-compatible config: one soft area at BENIGN_R(t) with a long gradient, caps on the personal text,
    MRZ and (unless qr) QR. qr: None = random (QR_TOUCH), True = the blur may spill onto the QR, False = QR sharp."""
    title, boxes = BENIGN[doc][region]
    t = float(rng.uniform()) if t is None else t
    target = BENIGN_R[0] + t * (BENIGN_R[1] - BENIGN_R[0])
    rest = float(rng.uniform(*BENIGN_REST)) if rest is None else rest
    spread = float(rng.uniform(*BENIGN_SPREAD)) if spread is None else spread
    area = float(rng.uniform(*BENIGN_AREA))
    du, dv = rng.uniform(-BENIGN_JITTER, BENIGN_JITTER, size=2)
    boxes = [scale_box((u0 + du, v0 + dv, u1 + du, v1 + dv), area) for u0, v0, u1, v1 in boxes]
    zones = {**ZONES[doc]["fine"], **ZONES[doc]["big"]}
    small = float(rng.uniform(*SMALL_CAP))
    caps = [(zones[z], small) for z in BENIGN_SMALL.get(doc, [])]
    floors = []
    if doc in BENIGN_MRZ:
        mrz = float(rng.uniform(*MRZ_CAP))
        caps.append((BENIGN_MRZ[doc], mrz))
        if rng.uniform() < MRZ_SOFT_PROB:          # mildly soft MRZ, whatever the scenario
            floors.append((BENIGN_MRZ[doc], float(rng.uniform(MRZ_CAP[0], mrz))))
    if doc in BENIGN_QR:
        qr = (rng.uniform() < QR_TOUCH) if qr is None else qr
        caps.append((BENIGN_QR[doc], float(rng.uniform(*QR_CAP)) if qr else rest))
    return {"mode": "region", "doc": doc, "region": region, "title": title, "boxes": boxes, "heavy": False,
            "caps": caps, "floors": floors, "qr_touch": bool(qr) if doc in BENIGN_QR else None,
            "level": "L1", "t": t, "target": target, "r0": rest, "base": rest / target, "style": "benign",
            "spread": spread, "area": area, "tilt": 0.0, "tilt_dir": 0.0, "combo": None,
            "seed": int(rng.integers(1 << 30)) if seed is None else seed}


def pick_region(rng, doc):
    """Random region of a document type: halves share REGION_HALF_SHARE, clusters the rest (evenly inside each)."""
    names = list(REGIONS[doc])
    halves = [n for n in names if n.startswith("nua_")]
    clusters = [n for n in names if n not in halves]
    if halves and clusters:
        group = halves if rng.uniform() < REGION_HALF_SHARE else clusters
    else:
        group = halves or clusters
    return group[int(rng.integers(len(group)))]


def _noise(seed, u, v, n=4):
    """Smooth noise in [-1, 1]: a few random low-frequency waves over the card (1-3 cycles per side)."""
    r = np.random.default_rng(seed)
    out = np.zeros(np.broadcast(u, v).shape)
    for _ in range(n):
        fu, fv = r.uniform(0.5, 3.0, size=2) * r.choice([-1, 1], size=2)
        out += np.sin(2 * np.pi * (fu * u + fv * v) + r.uniform(0, 2 * np.pi))
    return out / n


def scale_box(box, area):
    """Grow / shrink a box around its centre so that its area is x area, clipped to the card."""
    u0, v0, u1, v1 = box
    f = np.sqrt(area)
    cu, cv, hw, hh = (u0 + u1) / 2, (v0 + v1) / 2, (u1 - u0) / 2 * f, (v1 - v0) / 2 * f
    return (max(0.0, cu - hw), max(0.0, cv - hh), min(1.0, cu + hw), min(1.0, cv + hh))


def region_config(rng, doc, region, level, t=None, spread=None, base=None, jitter=None, seed=None, area=None,
                  tilt=None, combo=None):
    """combo: None = random (COMBO_PROB), False = defocus only, or a kind ('shake' / 'motion')."""
    title, boxes, heavy = REGIONS[doc][region]
    lo, hi = REGION_LEVELS[level]
    t = float(rng.uniform()) if t is None else t
    target = (lo + t * (hi - lo)) * (HEAVY_FACTOR if heavy else 1.0)
    if combo is None:
        combo = (str(rng.choice(list(COMBO_KINDS), p=np.array(list(COMBO_KINDS.values())) / sum(COMBO_KINDS.values())))
                 if rng.uniform() < COMBO_PROB else False)
    combo_cfg = None
    if combo:
        a = np.radians(rng.uniform(*COMBO_ANGLE))
        target *= float(np.cos(a))
        combo_cfg = {"kind": combo, "frac": float(np.sin(a)), "angle_deg": float(np.degrees(a))}
    spread = float(rng.uniform(*REGION_SPREAD)) if spread is None else spread
    style = "soft"
    if base is None:
        style = "contrast" if rng.uniform() < REGION_CONTRAST_SHARE else "soft"
        base = float(rng.uniform(*(REGION_BASE_CONTRAST if style == "contrast" else REGION_BASE)))
    tilt = float(rng.uniform(*REGION_TILT)) if tilt is None else tilt
    tilt_dir = float(rng.uniform(0, 2 * np.pi))
    jitter = REGION_JITTER if jitter is None else jitter
    area = float(rng.uniform(*REGION_AREA)) if area is None else area
    du, dv = rng.uniform(-jitter, jitter, size=2) if jitter else (0.0, 0.0)
    boxes = [scale_box((u0 + du, v0 + dv, u1 + du, v1 + dv), area) for u0, v0, u1, v1 in boxes]
    return {"mode": "region", "doc": doc, "region": region, "boxes": boxes, "heavy": heavy, "level": level, "t": t,
            "target": target, "r0": base * target, "base": base, "style": style, "spread": spread, "area": area,
            "tilt": tilt, "tilt_dir": tilt_dir, "combo": combo_cfg,
            "seed": int(rng.integers(1 << 30)) if seed is None else seed}


def region_radius(cfg, u, v, aspect):
    m = REGION_MARGIN
    u, v = np.asarray(u, float), np.asarray(v, float)
    d = None
    for u0, v0, u1, v1 in cfg["boxes"]:
        dx = np.maximum(np.maximum(u0 - m - u, u - u1 - m), 0)
        dy = np.maximum(np.maximum(v0 - m * aspect - v, v - v1 - m * aspect), 0) / aspect   # in card widths
        db = np.hypot(dx, dy)
        d = db if d is None else np.minimum(d, db)
    sp = cfg["spread"]
    # wobbly, organic edge OUTSIDE the cluster only (ramps in over the first quarter of the fade), so the inside of
    # the cluster always gets the full level radius
    d = np.maximum(d + REGION_WOBBLE * sp * _noise(cfg["seed"], u, v) * np.clip(d / (0.25 * sp), 0, 1), 0)
    fall = np.where(d < sp, 0.5 * (1 + np.cos(np.pi * np.clip(d / sp, 0, 1))), 0.0)   # 1 -> 0, smooth cosine
    core = cfg["target"] * (1 + REGION_CORE_VAR * 0.5 * (1 + _noise(cfg["seed"] + 1, u, v)))   # target .. +10 %
    base = np.full(np.broadcast(u, v).shape, cfg["r0"])
    if cfg.get("tilt"):                  # whole-card ramp on the base blur: one side of the card a bit blurrier
        th = cfg["tilt_dir"]
        ramp = (u - 0.5) * np.cos(th) + (v - 0.5) / aspect * np.sin(th)
        base = np.minimum(base + cfg["tilt"] * cfg["target"] * ramp, cfg["target"])
    r = base + (core - base) * fall
    r = np.clip(r, 0.1 * cfg["target"], REGION_MAX * cfg["target"])
    for box, fl in cfg.get("floors") or ():  # benign mode: mildly soft MRZ, smooth transition
        u0, v0, u1, v1 = box
        dx = np.maximum(np.maximum(u0 - u, u - u1), 0)
        dy = np.maximum(np.maximum(v0 - v, v - v1), 0) / aspect
        w = 0.5 * (1 + np.cos(np.pi * np.clip(np.hypot(dx, dy) / PROTECT_FADE, 0, 1)))
        r = np.maximum(r, fl * w)
    for box, cap in cfg.get("caps") or ():   # benign mode: personal text / MRZ / QR capped, smooth transition
        u0, v0, u1, v1 = box
        dx = np.maximum(np.maximum(u0 - u, u - u1), 0)
        dy = np.maximum(np.maximum(v0 - v, v - v1), 0) / aspect
        w = 0.5 * (1 + np.cos(np.pi * np.clip(np.hypot(dx, dy) / PROTECT_FADE, 0, 1)))   # smooth 1 -> 0
        r = r * (1 - w) + np.minimum(r, cap) * w
    return r


def growth(cfg, u, v, aspect):
    """g(u, v) >= 0: blur growth term at card point(s); radius = r0 + k * g."""
    x, y = np.asarray(u, float), np.asarray(v, float) / aspect
    ax, ay = cfg["anchor"][0], cfg["anchor"][1] / aspect
    th = np.radians(cfg["angle"])
    d = (x - ax) * np.cos(th) + (y - ay) * np.sin(th)
    return np.where(d >= 0, d, -cfg["asym"] * d) ** cfg["gamma"]


def radius(cfg, u, v, aspect):
    if cfg.get("mode") == "region":
        return region_radius(cfg, u, v, aspect)
    return cfg["r0"] + cfg["k"] * growth(cfg, u, v, aspect)


def zone_radii(cfg, doc, aspect):
    """Mean radius (card-width fraction) per zone: {'fine': {...}, 'big': {...}}."""
    out = {}
    for kind, zs in ZONES[doc].items():
        out[kind] = {z: float(radius(cfg, *_zone_grid(b), aspect).mean()) for z, b in zs.items()}
    return out


def dof_config(rng, doc, card_size, level, t=None, max_tries=200):
    """Random regional-blur configuration whose blurriest small-text zone sits at position t of the level band."""
    w, h = card_size
    aspect = w / h
    lo, hi = DOF_LEVELS[level]
    t = float(rng.uniform()) if t is None else t
    target = lo + t * (hi - lo)
    corners = (np.array([0, 1, 1, 0.]), np.array([0, 0, 1, 1.]))
    for _ in range(max_tries):
        if rng.uniform() < AF_ON_BIG:
            zs = list(ZONES[doc]["big"].values())
            u0, v0, u1, v1 = zs[int(rng.integers(len(zs)))]
            anchor, af = (rng.uniform(u0, u1), rng.uniform(v0, v1)), "big_text"
        else:
            anchor, af = (rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95)), "random"
        axis = rng.choice(list(AXIS_PROBS), p=list(AXIS_PROBS.values()))
        base = {"vertical": 90.0, "horizontal": 0.0}.get(axis, rng.uniform(0, 180))
        angle = (base + rng.uniform(-AXIS_JITTER, AXIS_JITTER) + 180 * rng.integers(2)) % 360
        cfg = {"anchor": (float(anchor[0]), float(anchor[1])), "af": af, "axis": str(axis), "angle": float(angle),
               "gamma": float(rng.uniform(*GAMMA)), "asym": float(rng.uniform(*ASYM)), "k": 0.0}
        g_fine = {z: float(growth(cfg, *_zone_grid(b), aspect).mean()) for z, b in ZONES[doc]["fine"].items()}
        # scale so that TEXT_QUANTILE of the small-text area reaches the target (not just one corner of one zone)
        D = float(np.quantile(growth(cfg, *_fine_points(doc), aspect), 1 - TEXT_QUANTILE))
        if D < 0.03:                       # the small text sits at the focus: nothing regional
            continue
        r0 = float(rng.uniform(*BASE)) * target
        k = (target - r0) / D
        cfg.update(r0=r0, k=k, target=target, level=level, t=t)
        if radius(cfg, *corners, aspect).max() > CAP * target:
            continue
        rf = [cfg["r0"] + k * g for g in g_fine.values()]
        if min(rf) > MIN_CONTRAST * target:
            continue
        cfg["worst_zone"] = max(g_fine, key=g_fine.get)
        pts = radius(cfg, *_fine_points(doc), aspect)
        cfg["text_share_at_target"] = float((pts >= target * 0.999).mean())
        return cfg
    raise RuntimeError(f"no regional configuration found for {doc} {level}")


# ---------------------------------------------------------------- rendering (raw photo, through the homography)

def disc_kernel(r):
    """Same anti-aliased disc PSF as blur_augment.disc_kernel."""
    n = 2 * int(np.ceil(r)) + 3
    c = n // 2
    yy, xx = np.mgrid[0:n, 0:n]
    k = np.clip(r + 0.5 - np.hypot(xx - c, yy - c), 0, 1).astype(np.float32)
    return k / k.sum()


def spatial_defocus(img, r_px):
    """Defocus with a per-pixel disc radius r_px (layers every ~0.5 px, blended linearly between the two nearest).
    Accumulated layer by layer, so memory stays at ~2 images whatever the number of layers."""
    rmax = float(r_px.max())
    n = int(np.clip(np.ceil(rmax / 0.5) + 1, 3, 16))
    radii = np.linspace(0, rmax, n)
    pos = np.clip(r_px / max(rmax, 1e-6), 0, 1) * (n - 1)
    out = np.zeros(img.shape, np.float32)
    for i, r in enumerate(radii):
        w = np.clip(1 - np.abs(pos - i), 0, 1).astype(np.float32)   # hat weight: sums to 1 over the layers
        if not w.any():
            continue
        layer = img if i == 0 else cv2.filter2D(img, -1, disc_kernel(r))
        out += layer.astype(np.float32) * (w[..., None] if img.ndim == 3 else w)
    return np.clip(out, 0, 255).astype(np.uint8)


def card_geometry(info):
    quad = np.float32(info["card_location"])
    w, h = info["card_size"]
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), quad)
    cw = 0.5 * (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3]))
    return H, float(cw)


def card_uv(shape, info, x0=0, y0=0):
    """(u, v) card coordinates of every pixel of the raw photo (or of a crop of it starting at x0, y0)."""
    H, _ = card_geometry(info)
    w, h = info["card_size"]
    yy, xx = np.mgrid[y0:y0 + shape[0], x0:x0 + shape[1]].astype(np.float32)
    cc = cv2.perspectiveTransform(np.dstack([xx, yy]).reshape(-1, 1, 2), np.linalg.inv(H)).reshape(shape[0], shape[1], 2)
    return cc[..., 0] / w, cc[..., 1] / h


def dof_blur(img, info, cfg):
    """Apply the regional blur cfg to the raw photo img (RGB or BGR). -> (image, radius map in px of the processed
    area). Only the card's bounding box (+ the largest kernel) is processed: production cuts the card, the rest of
    the photo is never seen by the model, and big photos would otherwise cost a lot of time and memory."""
    _, cw = card_geometry(info)
    w, h = info["card_size"]
    quad = np.float32(info["card_location"])
    pad = int(np.ceil(0.02 * cw)) + 4                       # > largest radius (L3 max x HEAVY_FACTOR ~ 0.0094 cw)
    x0, y0 = (np.floor(quad.min(0)).astype(int) - pad).clip(0)
    x1, y1 = np.ceil(quad.max(0)).astype(int) + pad
    x1, y1 = min(int(x1), img.shape[1]), min(int(y1), img.shape[0])
    crop = img[y0:y1, x0:x1]
    u, v = card_uv(crop.shape, info, x0, y0)
    r_px = radius(cfg, u, v, w / h) * cw
    out = img.copy()
    out[y0:y1, x0:x1] = spatial_defocus(crop, r_px)
    return out, r_px
