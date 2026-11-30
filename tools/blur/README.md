# Blur augmentation — sinh ảnh mờ từ ảnh thẻ nét

Bộ script tạo dữ liệu huấn luyện cho model kiểm tra mờ GTTT. Đầu vào là ảnh thẻ nét căng; mỗi ảnh được giữ nguyên hoặc được làm mờ theo **nguyên nhân thật** khi người dùng chụp thẻ, với **mức độ đã chốt OK / NOK**.

| Script | Dùng để |
|---|---|
| `blur_augment.py` | Sinh ảnh mẫu của mọi loại mờ, mọi mức để **review và chỉnh mức** |
| `blur_review_html.py` | Dựng trang HTML để xem kết quả của `blur_augment.py` |
| `blur_build_dataset.py` | **Dựng bộ dữ liệu OK / NOK** từ một thư mục ảnh nét |

Cấu hình (các loại mờ, dải mức, tỷ lệ nguyên nhân) nằm ở đầu `blur_augment.py`. `blur_build_dataset.py` dùng lại đúng cấu hình đó, nên muốn chỉnh mức thì chỉ sửa một chỗ.

## Cài đặt

```
pip install --only-binary=:all: albumentations==1.4.18 opencv-python-headless tqdm
```

Cần đúng albumentations 1.4.x (bản 2.x đổi tên tham số, ví dụ `GaussNoise var_limit` → `std_range`). Đặt `NO_ALBUMENTATIONS_UPDATE=1` để tắt kiểm tra phiên bản lúc import.

## Loại mờ

Mỗi loại ứng với một nguyên nhân khi chụp thẻ bằng điện thoại.

| Loại | Nguyên nhân | Cách làm |
|---|---|---|
| `defocus` | Camera không lấy nét được, thẻ quá gần | Kernel đĩa tròn, bán kính lẻ |
| `focus` (Blur vùng) | Lấy nét sai điểm trên thẻ hơi nghiêng | Nét theo một dải qua điểm lấy nét, càng xa dải theo hướng nghiêng càng mờ |
| `gaussian` | Ống kính bẩn/mềm, mờ quang học chung | `A.GaussianBlur` |
| `motion` | Tay hoặc thẻ di chuyển thẳng khi chụp | Kernel đường thẳng, độ dài lẻ |
| `shake` | Rung tay | Kernel theo quỹ đạo ngẫu nhiên |
| `zoom` | Đưa máy lại gần / ra xa khi chụp | `A.ZoomBlur` |
| `lowres` | Thẻ nhỏ trong khung, zoom số, nén khi gửi | `A.Downscale` + `A.ImageCompression` |
| `lowlight` | Thiếu sáng: phơi sáng lâu và nhiễu | Motion nhẹ + `A.GaussNoise` |

Kích thước mờ tính theo **% bề rộng thẻ trong ảnh**, nên cùng một mức trông giống nhau trên thẻ 400 px và thẻ 1500 px. Riêng `lowres` tính theo bề rộng thẻ (px) sau khi thu nhỏ.

**Blur vùng:** mỗi ảnh bốc ngẫu nhiên điểm lấy nét (60% sát mép, 40% trong thẻ và cách tâm ≥ 15%), hướng nghiêng, độ rộng dải nét (5–25%) và độ dốc (0,7–1,5).

## Mức đã chốt

Mỗi mức là một **dải** giá trị; khi sinh dữ liệu, giá trị được bốc ngẫu nhiên trong dải.

| Loại | OK | NOK |
|---|---|---|
| defocus (bán kính) | L1: 0,18–0,33% | L2: 0,40–0,54% · L3: 0,60–0,80% |
| motion (độ dài) | L1: 0,50–0,72% | L2: 0,90–1,43% · L3: 1,80–2,20% |
| shake (độ dài) | L1: 0,40–0,75% | L2: 1,17–1,43% · L3: 1,80–2,20% |
| gaussian (sigma) | L1: 0,135–0,22% | L2: 0,25–0,33% · L3: 0,35–0,44% |
| zoom (hệ số) | L1: 1,011–1,017 | L2: 1,032–1,038 · L3: 1,046–1,054 |
| lowres (bề rộng thẻ, JPEG) | L1: 340→300 px, q 87→83 | L2: 260→215 px, q 72→63 · L3: 190→170 px, q 58→52 |
| lowlight (độ dài, nhiễu) | L1: 0,36–0,44%, σ 4,5–5,5 | L2: 0,99–1,10%, σ 10–11 · L3: 1,10–1,21%, σ 11–12 |
| Blur vùng (bán kính tối đa) | L1-: 0,36–0,44% · L1: 0,54–0,59% | L2: 0,90–1,10% · L3: 1,35–1,65% |

Sửa ở `CARD_LEVELS` và `FOCUS_LEVELS` trong `blur_augment.py`. Nhãn OK / NOK theo tên mức: `L1-`, `L1` là OK, còn lại là NOK (`level_label`).

## Ảnh đầu vào và OCR

Script cần vị trí thẻ (`card_location`, `card_size`) và loại thẻ (`document`) từ JSON OCR. Ảnh tên `pair_<id>_<side>_<name>.jpg` được tìm ở:

```
<ocr-root>/pair_<id>/<side>_<name>.jpg.json
```

Riêng `blur_build_dataset.py` còn tìm theo tên file trong toàn bộ `--ocr-root` nếu tên ảnh không theo mẫu trên. Không có OCR thì script coi cả ảnh là thẻ và xếp loại `UNKNOWN`. Cách này ổn với ảnh đã crop sát thẻ; ảnh có nhiều nền thì độ mờ sẽ ra mạnh hơn dải đã chốt.

## 1. Review mức: `blur_augment.py` + `blur_review_html.py`

Sinh hai đầu (nhẹ nhất / nặng nhất) của mọi dải, mỗi loại thẻ 1 ảnh (thẻ rộng nhất), rồi dựng trang xem:

```
python tools/blur/blur_augment.py --src-dir data/sharp_src --ocr-root data/export_4788/ocr --out-dir data/blur_aug
python tools/blur/blur_review_html.py --aug-dir data/blur_aug
```

Mở `data/blur_aug/review.html`. Cột trái có 2 tab **Blur card** / **Blur vùng**; phía trên là 4 tab loại thẻ. Mỗi dòng là một mức: trái là **min**, phải là **max**, kèm nhãn OK / NOK. Ở Blur vùng, chấm đỏ là điểm lấy nét, nét đứt là dải nét. Bấm vào ảnh để mở ảnh gốc.

Tham số hay dùng:

| Tham số | Ý nghĩa |
|---|---|
| `--only a,b,c` | Chỉ dùng các ảnh có tên chứa các chuỗi này (ví dụ chọn đúng 4 ảnh) |
| `--per-type N` | Số ảnh mỗi loại thẻ (mặc định 1) |
| `--modes card,focus` | Chỉ sinh Blur card hoặc Blur vùng |
| `--focus-configs N` | Số cấu hình Blur vùng ngẫu nhiên mỗi mức (mặc định 3) |
| `--samples K` | Bốc K giá trị ngẫu nhiên trong mỗi dải thay vì hai đầu min/max |
| `--seed` | Hạt ngẫu nhiên (mặc định 0) |

Ví dụ dùng đúng 4 ảnh:

```
python tools/blur/blur_augment.py --src-dir data/sharp_src --ocr-root data/export_4788/ocr --out-dir data/blur_aug \
    --only pair_14020_1,pair_93651_2,pair_12226_2,pair_10531_1
```

Đầu ra: `data/blur_aug/<DOCUMENT>/<pair_side>/{original.jpg, card/*.jpg, focus/*.jpg}` và `manifest.csv` (một dòng một ảnh: mức, nhãn, dải, tham số pixel thực, tỷ lệ độ nét so với gốc). Cuối lần chạy script in độ nét trung bình theo mức để kiểm tra mức sau mờ hơn mức trước (`lowlight` không so được vì nhiễu làm tăng chỉ số).

## 2. Dựng bộ dữ liệu: `blur_build_dataset.py`

```
python tools/blur/blur_build_dataset.py --in-dir <thư mục ảnh nét> --ocr-root data/export_4788/ocr --out-dir data/blur_train
```

**Quy tắc:** mỗi ảnh đầu vào chỉ dùng **đúng 1 lần**, rơi vào một trong bốn nhóm (tỷ lệ trên toàn bộ dữ liệu, `BUILD_SHARES`):

| Nhóm | Tỷ lệ mặc định | 10k ảnh | Nhãn |
|---|---|---|---|
| `orig`: giữ nguyên | 25% | 2.500 | OK |
| `L1`: augment 1 lần trong dải OK (L1-, L1) | 25% | 2.500 | OK |
| `L2`: augment 1 lần trong dải L2 | 30% | 3.000 | NOK |
| `L3`: augment 1 lần trong dải L3 | 20% | 2.000 | NOK |

L3 để ít hơn L2 vì ảnh rất mờ, model dễ nhận ra; phần lớn NOK là L2, sát ranh giới OK/NOK. Việc chia làm riêng và đúng số lượng cho từng loại thẻ. Ảnh gốc cũng được lưu lại qua cùng bộ nén JPEG như ảnh augment, để model không dựa vào việc ảnh có bị nén lại hay không mà đoán nhãn.

**Tỷ lệ nguyên nhân** (`BUILD_MIX`), áp dụng riêng cho phần L1 và cho phần L2 + L3, nên loại mờ không gợi ý nhãn:

| defocus | Blur vùng | gaussian | motion | shake | lowlight | lowres | zoom |
|---|---|---|---|---|---|---|---|
| 35% | 15,7% | 10,7% | 8,7% | 8,7% | 8,7% | 6,7% | 5,7% |

Tỷ lệ này dựa trên 65 ảnh mờ thật trong `tap_anh_do_net` (53 hơi mờ, 12 rất mờ), phân loại bằng mắt: khoảng 60% mờ đều do lấy nét, 10% lấy nét sai vùng, 10% chuyển động, 12% thiếu sáng, 5% độ phân giải thấp. Defocus được hạ xuống 35% và phần 5% dư chia đều cho 7 loại còn lại, để model gặp đủ loại.

Ví dụ phân bố 10k ảnh với cấu hình mặc định (`--dry-run` in đúng bảng này):

| Loại mờ | L1 | L2 | L3 |
|---|---|---|---|
| defocus | 876 | 1.058 | 694 |
| Blur vùng | 392 | 481 | 303 |
| gaussian | 268 | 317 | 219 |
| motion | 220 | 272 | 164 |
| shake | 216 | 259 | 177 |
| lowlight | 216 | 248 | 188 |
| lowres | 168 | 199 | 137 |
| zoom | 144 | 166 | 118 |

### Cấu hình

Giá trị mặc định nằm ở đầu `blur_augment.py`. Không cần sửa code; ghi đè bằng:

| Tham số | Ý nghĩa |
|---|---|
| `--shares orig=0.25,L1=0.25,L2=0.30,L3=0.20` | Tỷ lệ 4 nhóm (tự chuẩn hoá về tổng 1) |
| `--mix defocus=0.4,focus=0.15,...` | Tỷ lệ nguyên nhân; loại nào không ghi hoặc bằng 0 thì bỏ |
| `--config my.json` | File JSON ghi đè bất kỳ phần nào: `shares`, `mix`, `card_levels`, `focus_levels`, `focus` |
| `--print-config` | In cấu hình đang dùng ra dạng JSON (dùng làm mẫu) |

`--shares` và `--mix` được áp dụng sau `--config`. Cấu hình thực tế của mỗi lần chạy được lưu ở `<out-dir>/config.json`.

Ví dụ:

```
python tools/blur/blur_build_dataset.py --print-config > my.json        # lấy mẫu, sửa rồi dùng lại
python tools/blur/blur_build_dataset.py --in-dir ... --ocr-root ... --out-dir ... --config my.json
python tools/blur/blur_build_dataset.py --in-dir ... --dry-run --shares orig=0.25,L1=0.25,L2=0.32,L3=0.18
```

File JSON chỉ cần ghi phần muốn đổi, ví dụ đổi dải motion và độ rộng dải nét của Blur vùng:

```json
{
  "card_levels": {"motion": {"L1": {"len": [0.005, 0.0072]}, "L2": {"len": [0.009, 0.0143]}, "L3": {"len": [0.018, 0.022]}}},
  "focus": {"band": [0.05, 0.2]}
}
```

Một loại mờ khai trong `card_levels` sẽ dùng đúng các mức được ghi, nên phải ghi đủ L1, L2, L3. `blur_augment.py` cũng nhận `--config` và `--print-config`, nên trang review dùng được cùng file cấu hình.

Tham số khác:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--workers` | số CPU − 1 | Số tiến trình song song |
| `--seed` | 0 | Cùng seed thì cùng kết quả |
| `--dry-run` | | Chỉ in kế hoạch chia, không ghi ảnh |

Đầu ra:

```
data/blur_train/OK/<DOCUMENT>/<tên ảnh>.jpg
data/blur_train/NOK/<DOCUMENT>/<tên ảnh>.jpg
data/blur_train/manifest.csv
data/blur_train/config.json
```

`manifest.csv` có các cột: `source, document, geometry` (`ocr` hoặc `whole_image`), `card_width_px, label, role` (`orig`, `L1`, `L2`, `L3`), `blur, level, band, t` (vị trí trong dải, 0 = nhẹ nhất, 1 = nặng nhất), `params` (tham số pixel thực), `output, error`. Ảnh lỗi không dừng cả lần chạy; lý do nằm ở cột `error`.
