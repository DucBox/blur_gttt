#!/usr/bin/env python3
"""Build the Triton model-repository changes the production blur check needs for a new input size.

The current pre-transform (idcard-quality-illumination-and-blur-pre-transform) is a TorchScript file with the
size (350, 550) baked in, and it is shared with the illumination check: its size cannot change. So this writes
a blur-only pre-transform (same module, new size) plus the configs that point the blur ensemble at it:

    <out>/<triton.pretransform_name>/config.pbtxt
    <out>/<triton.pretransform_name>/1/model.pt          TorchScript, prod.ScriptTransform(H, W)
    <out>/<triton.ensemble_name>/config.pbtxt            step 2 -> the new pre-transform
    <out>/<triton.infer_name>/config.pbtxt               x [3, H, W] (put model.plan from export_onnx.py in 1/)
    <out>/<triton.pre_name>/1/config.yml                 image_size / infer_module updated
    <out>/CHANGES.md                                     what to copy where

With --reference <existing pre-transform model.pt>, the old TorchScript and ours are run on the same random
cards at the reference size and must give identical outputs (proves the replica is exact).
Run it with the same torch version as the Triton server's libtorch, so the TorchScript file loads there.

Usage:
    python export_triton.py --config configs/blur_576x352.yaml --out triton_blur_576x352 \\
        --reference /path/to/idcard-quality-illumination-and-blur-pre-transform/1/model.pt
"""

import argparse
from pathlib import Path

import torch

from config import add_config_args, load_config
from prod import ScriptTransform, pre_transform_from_cfg

PRE_TRANSFORM_PBTXT = """name: "{name}"
platform: "pytorch_libtorch"
max_batch_size: 0
input [
  {{
    name: "image"
    data_type: TYPE_UINT8
    dims: [-1, -1, 3]
  }}
]
output [
  {{
    name: "resized_image"
    data_type: TYPE_FP32
    dims: [1, 3, {h}, {w}]
    reshape: {{ shape: [3, {h}, {w}] }}
  }}
]

parameters: {{
  key: "INFERENCE_MODE"
      value: {{
      string_value: "true"
      }}
}}

instance_group [
    {{
      count: 1
      kind: KIND_CPU
    }}
]

dynamic_batching {{
  default_queue_policy {{
    timeout_action: REJECT
    default_timeout_microseconds: 10000000
  }}
}}
"""

ENSEMBLE_PBTXT = """name: "{ensemble}"
platform: "ensemble"
max_batch_size: 0
input: [
  {{
    name: "card"
    data_type: TYPE_UINT8
    dims: [-1, -1, 3]
  }}
]
output: [
  {{
    name: "errors"
    data_type: TYPE_STRING
    dims: [1]
  }},
  {{
    name: "scores"
    data_type: TYPE_FP32
    dims: [1]
  }}
]
ensemble_scheduling: {{
  step: [
    {{
      model_name: "{pre}"
      model_version: -1
      input_map: {{
        key: "blur_detection_pre_input"
        value: "card"
      }}
      output_map: {{
        key: "blur_detection_pre_output"
        value: "pre-output"
      }}
    }},
    {{
      model_name: "{pretransform}"
      model_version: -1
      input_map: {{
        key: "image"
        value: "pre-output"
      }}
      output_map: {{
        key: "resized_image"
        value: "resized_image"
      }}
    }},
    {{
      model_name: "{infer}"
      model_version: -1
      input_map: {{
        key: "{in_name}"
        value: "resized_image"
      }}
      output_map: {{
        key: "{out_name}"
        value: "logits"
      }}
    }},
    {{
      model_name: "{post}"
      model_version: -1
      input_map: {{
        key: "blur_detection_post_input"
        value: "logits"
      }}
      output_map: {{
        key: "blur_detection_post_output_errors"
        value: "errors"
      }}
      output_map: {{
        key: "blur_detection_post_output_scores"
        value: "scores"
      }}
    }}
  ]
}}
"""

INFER_PBTXT = """name: "{infer}"
backend: "tensorrt"
max_batch_size: 0
input {{
  name: "{in_name}"
  data_type: TYPE_FP32
  dims: [ 3, {h}, {w} ]
}}

output {{
  name: "{out_name}"
  data_type: TYPE_FP32
  dims: [ {n_cls} ]
}}

instance_group [
  {{
    count: 1
    kind: KIND_GPU
  }}
]
"""

PRE_CONFIG_YML = """image_size: !!python/tuple [{h}, {w}]

infer_module: {infer_module}
infer_input_name: image
infer_output_name:
  - resized_image
"""


def random_cards(n=4):
    torch.manual_seed(0)
    sizes = [(863, 1437), (453, 720), (332, 532), (941, 1502)]
    return [torch.randint(0, 256, (h, w, 3), dtype=torch.uint8) for h, w in sizes[:n]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default=None, help="existing pre-transform model.pt to check the replica against")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    ic, tr, ex = cfg["input"], cfg["triton"], cfg.get("export", {})
    H, W = int(ic["height"]), int(ic["width"])
    out = Path(args.out)

    if args.reference:
        ref = torch.jit.load(args.reference, map_location="cpu").eval()
        rh, rw = ref.resize.size  # size baked into the reference
        mine = torch.jit.script(ScriptTransform(rh, rw, ic.get("interpolation", "bilinear"),
                                                bool(ic.get("antialias", True)))).eval()
        for img in random_cards():
            a, b = ref(img), mine(img)
            if a.shape != b.shape or not torch.equal(a, b):
                raise SystemExit(f"replica differs from the reference at {rh}x{rw} (max diff "
                                 f"{(a - b).abs().max().item() if a.shape == b.shape else 'shape'})")
        print(f"[check] prod.ScriptTransform == reference TorchScript at {rw}x{rh} (bit-exact on 4 random cards)")

    if ex.get("batch_dim", False):
        raise SystemExit("export.batch_dim=true does not match the ensemble (infer dims [3, H, W]); "
                         "adjust the templates first")

    pt_dir = out / tr["pretransform_name"] / "1"
    pt_dir.mkdir(parents=True, exist_ok=True)
    scripted = torch.jit.script(pre_transform_from_cfg(ic).eval())
    scripted.save(str(pt_dir / "model.pt"))
    eager = pre_transform_from_cfg(ic)
    reloaded = torch.jit.load(str(pt_dir / "model.pt"))
    for img in random_cards():
        o = reloaded(img)
        assert o.shape == (3, H, W) and torch.equal(o, eager(img))
    (out / tr["pretransform_name"] / "config.pbtxt").write_text(
        PRE_TRANSFORM_PBTXT.format(name=tr["pretransform_name"], h=H, w=W))

    names = dict(ensemble=tr["ensemble_name"], pre=tr["pre_name"], pretransform=tr["pretransform_name"],
                 infer=tr["infer_name"], post=tr["post_name"], in_name=ex.get("input_name", "x"),
                 out_name=ex.get("output_name", "linear_1"))
    (out / tr["ensemble_name"]).mkdir(parents=True, exist_ok=True)
    (out / tr["ensemble_name"] / "config.pbtxt").write_text(ENSEMBLE_PBTXT.format(**names))
    (out / tr["infer_name"] / "1").mkdir(parents=True, exist_ok=True)
    (out / tr["infer_name"] / "config.pbtxt").write_text(
        INFER_PBTXT.format(h=H, w=W, n_cls=len(cfg["data"]["classes"]), **names))
    (out / tr["pre_name"] / "1").mkdir(parents=True, exist_ok=True)
    infer_module = tr["pretransform_name"].removeprefix("idcard-quality-")
    (out / tr["pre_name"] / "1" / "config.yml").write_text(PRE_CONFIG_YML.format(h=H, w=W, infer_module=infer_module))

    (out / "CHANGES.md").write_text(f"""# Blur check: input {W}x{H}

Copy into the Triton model repository:

| Path | Change |
|---|---|
| `{tr['pretransform_name']}/` | NEW blur-only pre-transform: TorchScript Resize(({H}, {W}), {ic.get('interpolation', 'bilinear')}, antialias={ic.get('antialias', True)}) then /255. The shared `idcard-quality-illumination-and-blur-pre-transform` stays as is for illumination. |
| `{tr['ensemble_name']}/config.pbtxt` | step 2 now calls `{tr['pretransform_name']}` |
| `{tr['infer_name']}/config.pbtxt` | input `{names['in_name']}` dims `[3, {H}, {W}]`; put the new `model.plan` (trtexec from the ONNX of export_onnx.py) in `1/` |
| `{tr['pre_name']}/1/config.yml` | `image_size` ({H}, {W}) and `infer_module` (informational) |

Unchanged: idcard-quality-cut-card, idcard-quality-blur-detection-pre/1/model.py, idcard-quality-blur-detection-post
(score = softmax[1], threshold {cfg.get('post', {}).get('threshold', 0.5)}).
Build the TorchScript with the torch version of the server's libtorch if loading fails.
""")
    print(f"[triton] wrote {out}/ for {W}x{H}: {tr['pretransform_name']}, {tr['ensemble_name']}, "
          f"{tr['infer_name']}, {tr['pre_name']} (see CHANGES.md)")


if __name__ == "__main__":
    main()
