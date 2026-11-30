# convnext_cls: fine-tune ConvNeXt for classification on an offline GPU server

| File | Runs on | What it does |
|---|---|---|
| `download_weights.py` | machine with internet | downloads `model.safetensors` + `config.json` from `huggingface.co/timm/<model>` into `weights/<model>/` |
| `train.py` | GPU server | fine-tunes; weights loaded from the local file (timm `pretrained_cfg_overlay=dict(file=...)`) |
| `predict.py` | GPU server | runs `best.pt` on a folder and writes a CSV (with metrics if the folder has class sub-folders) |
| `common.py` | – | shared code (letterbox, model creation, check that the weights really loaded) |

Packages: `torch`, `torchvision`, `timm>=0.9`, `safetensors`, `numpy`, `pillow` (and `tqdm`, optional).
Only `huggingface_hub` is needed for the download step.

## 1. Download the weights (machine with internet)

```bash
pip install huggingface_hub
python download_weights.py --out-dir weights
# -> weights/convnext_nano.in12k_ft_in1k/{model.safetensors,config.json}
#    weights/convnext_tiny.fb_in22k_ft_in1k/{model.safetensors,config.json}
```
You can also download the two files by hand from the "Files and versions" tab of the repo. Keep them in a folder
named after the model. Then copy `weights/` together with this folder to the server.

**License:** the default `convnext_*` weights are Apache-2.0. The ConvNeXt V2 weights (`convnextv2_*.fcmae_*`)
are **CC-BY-NC-4.0, non-commercial**, so only use them for experiments.

## 2. Data

```
data/blur_cls/
  train/<class_a>/*.jpg   train/<class_b>/*.jpg ...
  val/<class_a>/*.jpg     ...        # optional: without it, 15% of train is held out (stratified)
```
The class names are the folder names, sorted alphabetically.

## 3. Train (GPU server)

```bash
python train.py --data data/blur_cls \
    --weights-dir weights/convnext_nano.in12k_ft_in1k \
    --img-size 448 288 --epochs 30 --batch-size 32 --balance \
    --out runs/blur_nano_448
```
At startup the log must show `[weights] ...: N/N backbone tensors loaded`. If not, the script stops.

Outputs in `--out`: `best.pt` (best val macro-F1), `last.pt`, `history.csv`, `val_pred_best.csv`, `args.json`.

Main options: `--img-size W H` (both multiples of 32, default 448 288, close to the ID card ratio),
`--balance` (class-weighted loss), `--hflip`, `--patience N`, `--amp bf16|fp16|off`, `--lr` (default 1e-4).

Preprocessing: images are rotated to landscape (`--no-landscape` turns this off), resized once with the aspect
ratio kept and padded (letterbox). Augmentation is colour jitter plus a random position in the canvas only. There
is no blur, downscale or JPEG augmentation, so the sharpness signal is left intact.

## 4. Predict

```bash
python predict.py --ckpt runs/blur_nano_448/best.pt --src data/blur_cls/test --out pred_test.csv
```
