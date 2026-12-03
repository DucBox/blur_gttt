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
| `smear` | Điện thoại khử nhiễu mạnh: cạnh đậm (MRZ, vân tay, chữ ký) vẫn nét, chữ nhỏ nhạt và hoa văn nền bị nhòe như màu nước; hay kèm bạc màu | Bạc màu (40% ảnh) → defocus nhẹ → nhiễu → lọc giữ cạnh (bilateral) |
| `lowlight` (v2) | Thiếu sáng: nhiễu + khử nhiễu mạnh + ám màu; 50% ảnh điện thoại tự kéo sáng lại | Giảm phơi sáng → nhiễu → (50%: tăng gain về độ sáng thường) → lọc giữ cạnh → ám màu (độ ám không theo mức) |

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
| smear (defocus nhẹ, sigma màu bộ lọc) | L1: 0,08–0,13%, 14–22 | L2: 0,18–0,22%, 32–45 · L3: 0,24–0,30%, 45–60 |
| lowlight (phơi sáng, defocus nhẹ, sigma màu bộ lọc) | L1: ×0,82–0,70, 0,08–0,14%, 14–24 | L2: ×0,66–0,58, 0,20–0,26%, 32–42 · L3: ×0,56–0,46, 0,28–0,36%, 44–58 |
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
| `orig`: giữ nguyên | 15% | 1.500 | OK |
| `L1`: augment 1 lần trong dải OK (L1-, L1) | 30% | 3.000 | OK |
| `L2`: augment 1 lần trong dải L2 | 40% | 4.000 | NOK |
| `L3`: augment 1 lần trong dải L3 | 15% | 1.500 | NOK |

L3 để ít hơn L2 vì ảnh rất mờ, model dễ nhận ra; phần lớn NOK là L2, sát ranh giới OK/NOK. Việc chia làm riêng và đúng số lượng cho từng loại thẻ. Ảnh gốc cũng được lưu lại qua cùng bộ nén JPEG như ảnh augment, để model không dựa vào việc ảnh có bị nén lại hay không mà đoán nhãn.

**Tỷ lệ nguyên nhân** (`BUILD_MIX`), áp dụng riêng cho phần L1 và cho phần L2 + L3, nên loại mờ không gợi ý nhãn:

| smear | Blur vùng (`region`) | defocus | lowlight | motion | shake | gaussian | lowres | zoom |
|---|---|---|---|---|---|---|---|---|
| 20% | 24% | 18% | 10% | 7% | 7% | 6% | 4% | 4% |

**`benign` mặc định TẮT** (từ 2026-12-03, không có trong `BUILD_MIX`); bật lại bằng `--mix` với đủ danh sách (`--mix` thay toàn bộ tỷ lệ):
`--mix smear=0.20,region=0.24,defocus=0.18,lowlight=0.10,motion=0.07,shake=0.07,gaussian=0.06,lowres=0.04,zoom=0.04,benign=0.12`
(trọng số 12, **chỉ vào nhóm OK**, khoảng 11% của L1, khoảng 3% toàn tập). Đây là các ảnh production bị báo nhầm NOK: có **một vùng mờ liền**, lõi rất mờ, gradient dài, mép lượn sóng. Vùng này dịch ±4% và co giãn ×0,7–1,3 ở mỗi ảnh, còn chữ thông tin vẫn đọc được:

| Kịch bản (`local_blur.BENIGN`) | Vùng mờ chính |
|---|---|
| CCCD mặt sau `giua_the` | con dấu + chữ ký + tên người ký + ngón trỏ trái, lan nhẹ xuống MRZ |
| CCCD mặt sau `van_tay` | hai vân tay, lan nhẹ sang cuối dòng Cục cảnh sát / trật tự xã hội và ngày tháng |
| CCCD mặt trước `tieu_de` | quốc hiệu + CĂN CƯỚC CÔNG DÂN (+ quốc huy); 50% lan nhẹ sang QR, 50% không chạm QR |
| CC mặt trước `tieu_de` | quốc hiệu + CĂN CƯỚC (+ quốc huy) |

Phần gradient chạm tới vùng quan trọng thì bị giới hạn (trần bốc ngẫu nhiên mỗi ảnh):

| Vùng | Trần bán kính | So với mức |
|---|---|---|
| Chữ nhỏ (đặc điểm, ngày, Cục trưởng; số, họ tên, ngày sinh, quê quán…) | 0,0010–0,0022 | quanh L1 min |
| MRZ (chữ to, nét dày, vẫn đọc được) | 0,0020–0,0036 | tối đa khoảng 1,2 × L1 max, dưới mức L2 của MRZ |
| QR (khi được lan tới) | 0,0012–0,0035 | |

Lõi vùng mờ có bán kính 0,0030–0,0090. 30% ảnh có thêm rung nhẹ toàn thẻ ở mức L1. CC mặt sau chưa có kịch bản.

Tỷ lệ này (2026-12-02) dựa trên 333 ảnh production: 160 ảnh "mờ và đọc khó" bị lọt, 100 ảnh "rất mờ" bị lọt, 43 ảnh "rất mờ" bắt được. Ảnh bắt được là loại mờ đều synthetic đã có. 76% ảnh "rất mờ" bị lọt giữ cạnh đậm nét và chỉ mất chi tiết nhạt, nên có `smear`. Zoom và lowres chưa thấy trên ảnh thật nên được giảm.

**Tổ hợp** (`GLOBAL_COMBO`): 45–60% ảnh "rất mờ" thật có thêm vệt theo một hướng, nên một ảnh mờ toàn thẻ có thể có thêm nguyên nhân phụ nhẹ hơn:

| Nguyên nhân chính | Xác suất có nguyên nhân phụ | Nguyên nhân phụ |
|---|---|---|
| defocus, gaussian | 45% | rung 60% / chuyển động 40% |
| motion, shake | 50% | defocus |
| smear | 20% | rung / chuyển động nhẹ |
| lowlight | 40% | rung |

Mờ tuyến tính chia độ nặng theo bình phương: chính × cos a, phụ × sin a, với a từ 20° đến 55°, cùng mức và vị trí trong dải, nên mức tổng vẫn đúng L1 / L2 / L3. Smear và lowlight giữ nguyên độ mạnh; nguyên nhân phụ là mờ quang học nhẹ đặt trước bước khử nhiễu. Blur vùng có tổ hợp riêng (`local_blur.COMBO_PROB`). Tính cả hai, khoảng 37% ảnh augment có 2 nguyên nhân. Dùng `--dry-run` để in phân bố và tổ hợp theo đúng dữ liệu của bạn.

Trang xem mẫu tất cả kiểu mờ toàn thẻ, riêng lẻ và tổ hợp, từ L1 min đến L3 max (có thể kèm ảnh thật để so; ảnh là thẻ thật nên chỉ giữ trong máy):

```
python tools/blur/blur_card_samples.py --src-dir data/sharp_src --ocr-root data/export_4788/ocr --out-dir /tmp/card_samples \
    [--kinds smear,lowlight] [--real-dir <thư mục thẻ thật đã cắt, tên bắt đầu bằng loại thẻ>]
```

### Cấu hình

Giá trị mặc định nằm ở đầu `blur_augment.py`. Không cần sửa code; ghi đè bằng:

| Tham số | Ý nghĩa |
|---|---|
| `--shares orig=0.15,L1=0.30,L2=0.40,L3=0.15` | Tỷ lệ 4 nhóm (tự chuẩn hoá về tổng 1) |
| `--mix defocus=0.4,focus=0.15,...` | Tỷ lệ nguyên nhân; loại nào không ghi hoặc bằng 0 thì bỏ |
| `--config my.json` | File JSON ghi đè bất kỳ phần nào: `shares`, `mix`, `card_levels`, `card` (tổ hợp, bạc màu, ám màu), `region_levels`, `region`, `focus_levels`, `focus` |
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
