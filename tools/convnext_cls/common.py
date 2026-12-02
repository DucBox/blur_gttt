"""Shared pieces for the scripts: image listing / loading, OCR json lookup, model creation."""

import json
import re
from pathlib import Path

import cv2
import torch
import torch.nn as nn

from prod import card_to_rgb, cut_card

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(folder, pattern="**/*"):
    return sorted(p for p in Path(folder).glob(pattern) if p.is_file() and p.suffix.lower() in IMG_EXTS)


# ------------------------------------------------------------ OCR json lookup
def find_ocr_json(img_path, ocr_root):
    """OCR export layout: <ocr_root>/pair_<id>/<side>_<name>.json
    'pair_<id>_<side>' is searched anywhere in the file name, then in the parent folders, so these all work:
    - pair_<id>_<side>_<name>.jpg                      -> pair_<id>/<side>_<name>.jpg.json
    - <DOC>__pair_<id>_<side>_<name>[_<blur>].jpg       -> same (prefix / suffix ignored)
    - .../pair_<id>_<side>/card/<type>.jpg              -> the single pair_<id>/<side>_*.json
    """
    p, root = Path(img_path), Path(ocr_root)
    for name in [p.stem] + [q for q in reversed(p.parts[:-1])]:
        m = re.search(r"(?:^|[^0-9a-zA-Z])pair_(\d+)_(\d+)(?:_(.+))?$", name) or \
            re.search(r"(?:^|[^0-9a-zA-Z])pair_(\d+)_(\d+)", name)
        if not m:
            continue
        pdir = root / f"pair_{m[1]}"
        rest = m.group(3) if m.re.groups >= 3 else None
        if rest:  # exact name first, then the longest json name the file name starts with (blur suffix after it)
            exact = pdir / f"{m[2]}_{rest}{p.suffix}.json"
            if exact.exists():
                return exact
        cands = sorted(pdir.glob(f"{m[2]}_*.json"))
        if not cands:
            return None
        if rest and len(cands) > 1:
            pref = [c for c in cands if rest.startswith(c.name[len(m[2]) + 1:].split(".")[0])]
            if len(pref) == 1:
                return pref[0]
        if len(cands) == 1:
            return cands[0]
        raise LookupError(f"{len(cands)} OCR jsons for pair_{m[1]} side {m[2]} in {pdir}")
    return None


# ------------------------------------------------------------ loading
def read_card_rgb(path, ocr_root=None):
    """Card as the production blur model sees it (RGB uint8 HWC numpy).
    ocr_root=None: `path` is already a card from cut_card.py (PNG, lossless).
    ocr_root set:  `path` is a raw photo; the card is cut like production. Returns (rgb or None, error)."""
    if ocr_root is None:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            return None, "unreadable"
        return card_to_rgb(bgr), ""
    try:
        js = find_ocr_json(path, ocr_root)
    except LookupError:
        return None, "ocr_ambiguous"
    if js is None:
        return None, "no_ocr_json"
    card, err, _ = cut_card(Path(path).read_bytes(), json.loads(js.read_text()))
    if card is None:
        return None, err
    return card_to_rgb(card), ""


# ------------------------------------------------------------ model
class Normalized(nn.Module):
    """Production feeds RGB in [0, 1] (pre-transform does only /255): the ImageNet mean/std normalisation
    lives inside the model, so it is exported into the ONNX/TensorRT engine too."""

    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


def model_name_from_dir(weights_dir):
    cfg = json.loads((Path(weights_dir) / "config.json").read_text())
    arch = cfg["architecture"]
    tag = (cfg.get("pretrained_cfg") or {}).get("tag")
    return f"{arch}.{tag}" if tag else arch


def norm_stats(model):
    cfg = getattr(model, "pretrained_cfg", None) or {}
    return list(cfg.get("mean", (0.485, 0.456, 0.406))), list(cfg.get("std", (0.229, 0.224, 0.225)))


def build_pretrained(weights_dir, num_classes, drop_path_rate=0.0):
    """timm loads the local file through pretrained_cfg_overlay (the 1000-class head is dropped since
    num_classes differs), then we check every backbone tensor really came from the file."""
    import timm
    from safetensors.torch import load_file

    weights_dir = Path(weights_dir)
    wfile = weights_dir / "model.safetensors"
    name = model_name_from_dir(weights_dir)
    model = timm.create_model(name, pretrained=True, pretrained_cfg_overlay=dict(file=str(wfile)),
                              num_classes=num_classes, drop_path_rate=drop_path_rate)
    sd = load_file(str(wfile))
    msd = model.state_dict()
    keys = [k for k in sd if not k.startswith("head.fc")]
    same = sum(1 for k in keys if k in msd and msd[k].shape == sd[k].shape and torch.equal(msd[k].cpu(), sd[k]))
    print(f"[weights] {name}: {same}/{len(keys)} backbone tensors loaded from {wfile}")
    if same != len(keys):
        raise RuntimeError("pretrained weights did not load completely - check timm version / model name")
    mean, std = norm_stats(model)
    return Normalized(model, mean, std), name


def load_checkpoint(path, device="cpu"):
    """Rebuild the trained Normalized(model) from a train.py checkpoint. Returns (net, ckpt)."""
    import timm
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = timm.create_model(ck["model_name"], pretrained=False, num_classes=len(ck["classes"]))
    net = Normalized(model, ck["mean"], ck["std"])
    net.load_state_dict(ck["state_dict"])
    return net.to(device).eval(), ck
