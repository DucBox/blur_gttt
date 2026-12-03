# convnext_cls: ConvNeXt blur classifier matching the production pipeline

The production blur check (Triton) runs:
`cut-card` (perspective warp to `card_size` + rotate by `card_angle`) → BGR→RGB → pre-transform
(`Resize((H, W), bilinear, antialias)` on uint8, `/255`) → TensorRT model (`x [3,H,W]` → `linear_1`, 2 logits)
→ post (`softmax[1] > 0.5` = `card_too_blur`).
Training reproduces each step exactly (`prod.py`; the pre-transform replica is bit-exact with the production
TorchScript at 550x350).

| File | What it does |
|---|---|
| `configs/blur_576x352.yaml` | all settings (data, input size, augment, train, export). `blur_550x350.yaml` = current prod size |
| `download_weights.py` | (machine with internet) timm weights → `weights/<model>/{model.safetensors,config.json}` |
| `cut_card.py` | raw photos + OCR json → warped cards (PNG, lossless), same code as `idcard-quality-cut-card` |
| `prepare_real.py` | real labelled photos (`labels.csv`) → production card cut, once → real train / val / test cards |
| `split.py` | (old layout, optional) synthetic train/val split by identity, stratified |
| `train.py` | fine-tunes; mean/std normalisation is inside the model (prod feeds `[0,1]`) |
| `predict.py` | scores a folder of cards, or raw photos with `--ocr-root` (cut like prod first) |
| `export_onnx.py` | checkpoint → ONNX (`x [3,H,W]` → `linear_1`) for TensorRT |
| `export_triton.py` | blur-only pre-transform TorchScript + Triton configs for a new input size |
| `prod.py`, `common.py`, `config.py` | production replicas, shared code, YAML config (`_base_`, `--set`) |

Packages: `torch`, `torchvision`, `timm>=0.9`, `safetensors`, `opencv-python`, `pyyaml`, `numpy` (`tqdm` optional).

## 1. Weights (machine with internet)
```bash
python download_weights.py --out-dir weights      # convnext_nano.in12k_ft_in1k + convnext_tiny.fb_in22k_ft_in1k
```
Default weights are Apache-2.0. ConvNeXt V2 (`convnextv2_*.fcmae_*`) is CC-BY-NC-4.0: experiments only.

## Data plan
- **Train** = synthetic cards (build_data.py, no split) + the real train set.
- **Val** (picks `best.pt`) and **test** (scored once at the end) = the real labelled sets, never synthetic.

Real set (`build_blur_dataset/real_dataset/labels.csv`, one row per photo: `file, set, ls_label, slug, doc, label,
group, was_wrong`): `ro_net` + `mo_doc_ro` = OK, `mo_doc_kho` + `rat_mo` = NOK. Variants (config
`data.real.*_variant`): `merge` = all 4, `easy` = ro_net + rat_mo, `hard` = mo_doc_ro + mo_doc_kho, `none`.

## 2a. Synthetic train set: build_data.py
Sharp raw photos -> blurred OK / NOK set (`tools/blur/blur_build_dataset.py`) -> production card cut (parallel).
Every run is a new version `<out-root>/v1`, `v2`, ... (`raw/`, `cards/` = data.root, `run.json` = command + git commit):
```bash
python build_data.py --in-dir data/sharp_all --ocr-root data/export_4788/ocr --out-root data/blur_data \
    --config configs/blur_576x352.yaml                      # -> data/blur_data/v<next>/cards
```
Options: `--shares`, `--mix`, `--blur-config` (blur build), `--seed`, `--workers`, `--clean-raw` (delete the
blurred raw photos after the cut, keep `manifest.csv`). Logs: `vN/raw/manifest.csv`, `vN/cards/cut_card_log.csv`.
`--stages build,cut,split` still makes the old synthetic train/val split (section 3).

## 2b. Real train / val / test set (raw photos + OCR): build_data.py stage `real`
Config `data.real`: `labels` = `real_dataset/labels.csv` (raw photos), `ocr_root` = `test_dataset/ocr`
(`pair_100000_2_back.jpg` → `pair_100000/2_back.jpg.json`), `cards` = output folder. build_data.py (default
stages `build,cut,real`) cuts every photo like production (`prod.cut_card`: warp + rotate) into
`real_cards/<same path>.png` + `real_cards/labels.csv` (same columns + `source`), shared by all versions; cards
already cut are reused. Photos production would reject (no OCR json, card too small, ...) are in
`real_cards/cut_log.csv` and left out. train.py reads `real_cards/labels.csv`. Only the real set:
```bash
python build_data.py --out-root data/blur_data --config configs/blur_576x352.yaml --stages real
```
`ocr_root: null` = `labels` already points at cards (train.py warns when the images do not have a card's ~1.58
aspect ratio).

## 2. Cut the cards
Images: raw photos (not warped), names containing `pair_<id>_<side>` (a prefix such as `CCCD_FRONT_CHIP__` or a
blur suffix is fine). OCR: `<ocr-root>/pair_<id>/<side>_<name>.jpg.json`. Blurred images must keep the source
geometry (no crop/resize) so the source `card_location` applies.
```bash
B=build_blur_dataset
python cut_card.py --src $B/synthetic_dataset/OK  --ocr-root $B/ocr_dataset --out data/blur_cards/sharp
python cut_card.py --src $B/synthetic_dataset/NOK --ocr-root $B/ocr_dataset --out data/blur_cards/blur
```
Check `cut_card_log.csv` in each output folder for skipped images (`no_ocr_json`, `card_too_small`, ...).

## 3. Split train / val (old layout, `data.real.labels: null`)
```bash
python split.py --config configs/blur_576x352.yaml          # split.src -> data.root/{train,val} (real copies; split.link=move to save disk)
```
By identity (`pair_<id>`: an original and its blurs never cross), stratified on class, document type, card
resolution bucket, role (orig / L1 / L2 / L3), blur type, blur level and type x level (`split.stratify`), so val
holds ~15% of each. Role / blur / level come from `split.meta` = the `manifest.csv` that
`tools/blur/blur_build_dataset.py` writes next to `OK/` and `NOK/` (matched by file stem); without it they are
parsed from the file names (`split.blur_regex`) and show as `unknown` when the names do not carry them.
Read `split_report.txt` (flags strata missing from val or far off target); `split.csv` lists every image.

## 4. Train
```bash
python train.py --config configs/blur_576x352.yaml --set data.root=data/blur_data/v3/cards
# only the hard real images in train, 3x weight; or no synthetic at all:
python train.py --config configs/blur_576x352.yaml --set data.real.train_variant=hard data.real.train_repeat=3
python train.py --config configs/blur_576x352.yaml --set data.real.synthetic=false
```
- `data.root` = synthetic cards `<root>/<class>/<DOC>/*.png` (a split.py folder also works: its `train/` only).
- `data.real`: `labels`, `ocr_root`, `cards` (section 2b), `synthetic` (use the synthetic cards), `train_variant` / `train_repeat` (real images in
  train), `val_variant` (model selection), `test_variant`, `test`. `labels: null` = old layout `<root>/{train,val}`.
- `data.classes: [sharp, blur]`: blur must stay at index 1 (production reads `softmax[1]`).
- The log must show `[weights] ...: N/N backbone tensors loaded`.
- Outputs in `train.out`: `best.pt` (best real-val macro-F1), `last.pt`, `history.csv`, `val_pred_best.csv`,
  `val_report_best.txt`, `test_pred.csv`, `test_report.txt` (confusion, FAR = NOK→OK, FRR = OK→NOK, accuracy per
  slug / doc / group / was_wrong), `config.yaml`.

## 5. Predict
```bash
python predict.py --ckpt runs/blur_nano_576x352/best.pt --src data/blur_cls/val --out pred_val.csv
python predict.py --ckpt runs/blur_nano_576x352/best.pt --src /data/raw --ocr-root /data/ocr --out pred.csv
```

## 6. Deploy (later)
`export_onnx.py` → ONNX → `trtexec` → `model.plan`. A size other than 550x350 also needs `export_triton.py`:
the existing pre-transform is shared with the illumination check and has 350x550 baked into its TorchScript,
so a blur-only pre-transform is generated (see the `CHANGES.md` it writes).
