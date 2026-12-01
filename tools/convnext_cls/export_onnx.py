#!/usr/bin/env python3
"""Export a train.py checkpoint to ONNX for the TensorRT model idcard-quality-blur-detection-infer.

The graph takes exactly the pre-transform output (RGB float in [0, 1], [3, H, W]) and returns the 2 logits:
    x -> (x - mean) / std -> ConvNeXt -> linear_1
Names, shapes and the batch dim come from the `export` section of the training config
(default: input 'x' [3, H, W], output 'linear_1' [2], like the current infer config.pbtxt).

Usage:
    python export_onnx.py --ckpt runs/blur_nano_576x352/best.pt --out blur_576x352.onnx
Then on the Triton GPU machine (same TensorRT version as the server):
    trtexec --onnx=blur_576x352.onnx --saveEngine=model.plan      # add --fp16 only after checking the scores
If onnxruntime is installed, the ONNX output is compared with PyTorch.
"""

import argparse

import numpy as np
import torch
import torch.nn as nn

from common import load_checkpoint


class ExportWrapper(nn.Module):
    def __init__(self, net, batch_dim):
        super().__init__()
        self.net, self.batch_dim = net, batch_dim

    def forward(self, x):
        if self.batch_dim:
            return self.net(x)
        return self.net(x.unsqueeze(0)).squeeze(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=None, help="default: export.opset of the config")
    args = ap.parse_args()

    net, ck = load_checkpoint(args.ckpt, "cpu")
    ex = ck["config"].get("export", {})
    in_name, out_name = ex.get("input_name", "x"), ex.get("output_name", "linear_1")
    batch_dim = bool(ex.get("batch_dim", False))
    opset = args.opset or int(ex.get("opset", 17))
    H, W = int(ck["input"]["height"]), int(ck["input"]["width"])
    shape = (1, 3, H, W) if batch_dim else (3, H, W)

    model = ExportWrapper(net, batch_dim).eval()
    dummy = torch.rand(shape)
    torch.onnx.export(model, dummy, args.out, input_names=[in_name], output_names=[out_name],
                      opset_version=opset, do_constant_folding=True, dynamo=False)
    print(f"[onnx] {args.out}: {in_name} {list(shape)} -> {out_name} | {ck['model_name']} | classes {ck['classes']}")

    try:
        import onnxruntime as ort
    except ImportError:
        print("[check] onnxruntime not installed: skipped the ONNX vs PyTorch comparison")
        return
    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    worst = 0.0
    for _ in range(3):
        x = torch.rand(shape)
        with torch.no_grad():
            ref = model(x).numpy()
        got = sess.run([out_name], {in_name: x.numpy()})[0]
        worst = max(worst, float(np.abs(ref - got).max()))
    print(f"[check] max |onnx - torch| on logits = {worst:.2e} " + ("OK" if worst < 1e-3 else "TOO LARGE"))


if __name__ == "__main__":
    main()
