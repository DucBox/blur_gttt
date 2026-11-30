"""Shared pieces for train.py / predict.py: image loading, letterbox resize, model creation."""

import json
import random
from pathlib import Path

import torch
from PIL import Image, ImageOps

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXTS)


def load_image(path, landscape=True):
    """RGB, EXIF orientation applied; portrait images turned to landscape (ID cards are landscape)."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if landscape and img.height > img.width:
        img = img.transpose(Image.Transpose.ROTATE_90)
    return img


def letterbox(img, W, H, fill, rand_offset=False):
    """Resize keeping aspect ratio into a WxH canvas (single resample, no stretching).
    rand_offset=True places the image at a random position instead of the centre (train-time shift
    augmentation that adds no extra interpolation, so it does not soften the image)."""
    w, h = img.size
    s = min(W / w, H / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    if (nw, nh) != (w, h):
        img = img.resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (W, H), fill)
    if rand_offset:
        x, y = random.randint(0, W - nw), random.randint(0, H - nh)
    else:
        x, y = (W - nw) // 2, (H - nh) // 2
    canvas.paste(img, (x, y))
    return canvas


def model_name_from_dir(weights_dir):
    """timm name '<architecture>.<tag>' read from the HF config.json next to model.safetensors."""
    cfg = json.loads((Path(weights_dir) / "config.json").read_text())
    arch = cfg["architecture"]
    tag = (cfg.get("pretrained_cfg") or {}).get("tag")
    return f"{arch}.{tag}" if tag else arch


def build_pretrained(weights_dir, num_classes, drop_path_rate=0.0):
    """Way 1A: timm loads the local file through pretrained_cfg_overlay; the 1000-class head is dropped
    automatically because num_classes differs. Then we check the backbone really got the file's weights."""
    import timm
    from safetensors.torch import load_file

    weights_dir = Path(weights_dir)
    wfile = weights_dir / "model.safetensors"
    name = model_name_from_dir(weights_dir)
    model = timm.create_model(
        name,
        pretrained=True,
        pretrained_cfg_overlay=dict(file=str(wfile)),
        num_classes=num_classes,
        drop_path_rate=drop_path_rate,
    )

    # sanity check: every non-head tensor in the file must equal the model's
    sd = load_file(str(wfile))
    msd = model.state_dict()
    keys = [k for k in sd if not k.startswith("head.fc")]
    same = sum(1 for k in keys if k in msd and msd[k].shape == sd[k].shape and torch.equal(msd[k].cpu(), sd[k]))
    print(f"[weights] {name}: {same}/{len(keys)} backbone tensors loaded from {wfile}")
    if same != len(keys):
        raise RuntimeError("pretrained weights did not load completely - check timm version / model name")
    return model, name


def build_empty(name, num_classes):
    import timm
    return timm.create_model(name, pretrained=False, num_classes=num_classes)


def norm_stats(model):
    cfg = getattr(model, "pretrained_cfg", None) or {}
    return tuple(cfg.get("mean", (0.485, 0.456, 0.406))), tuple(cfg.get("std", (0.229, 0.224, 0.225)))
