#!/usr/bin/env python3
"""Download timm ConvNeXt weights from the Hugging Face Hub, to carry to an offline GPU server.

Run this on a machine WITH internet. For every model it saves
    <out-dir>/<model_name>/model.safetensors
    <out-dir>/<model_name>/config.json
Copy <out-dir> to the server and pass the folder to train.py with --weights-dir.

Usage:
    pip install huggingface_hub
    python download_weights.py                                   # default: convnext nano + tiny (Apache-2.0)
    python download_weights.py --models convnextv2_nano.fcmae_ft_in22k_in1k   # V2: CC-BY-NC, research only

Manual alternative: open https://huggingface.co/timm/<model_name> -> "Files and versions",
download model.safetensors and config.json into a folder named <model_name>.
"""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

# Apache-2.0 (commercial use OK). The ConvNeXt V2 weights (convnextv2_*.fcmae_*) are CC-BY-NC-4.0:
# non-commercial only, so they are not the default for a production eKYC model.
DEFAULT_MODELS = [
    "convnext_nano.in12k_ft_in1k",       # ~15.6M params, ~2.5 GFLOPs @224
    "convnext_tiny.fb_in22k_ft_in1k",    # ~28.6M params, ~4.5 GFLOPs @224
]
FILES = ("model.safetensors", "config.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="timm model names (with pretrained tag)")
    ap.add_argument("--out-dir", default="weights")
    args = ap.parse_args()

    for name in args.models:
        dst = Path(args.out_dir) / name
        dst.mkdir(parents=True, exist_ok=True)
        for fn in FILES:
            p = hf_hub_download(repo_id=f"timm/{name}", filename=fn, local_dir=dst)
            print(f"{name}: {fn} -> {p} ({Path(p).stat().st_size / 1e6:.1f} MB)")
    print(f"\nDone. Copy '{args.out_dir}/' to the server.")


if __name__ == "__main__":
    main()
