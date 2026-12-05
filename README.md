# PRISM

**Pre-projection Residual Incremental Subspace Modeling** — gói cài đặt thống nhất, tinh gọn cho học tăng cường theo lớp không lưu mẫu (**Exemplar-Free CIL**) trên nền tảng Vision-Language (`CLIP ViT-B/16`), không sử dụng mô tả từ LLM ngoài.

> Xem chi tiết công thức toán học đầy đủ cho cả Phase 1 và Phase 2 tại [docs/METHOD.md](docs/METHOD.md).

---

## Kiến trúc 2 Pha của PRISM

1. **Làm giàu đầu vào không LLM ([prompts.py](src/prism/prompts.py), [tta.py](src/prism/tta.py)):**
   - **Prompt chuẩn (`clip_auto`):** Dùng $4$ mẫu tên miền chính thức của CLIP cho phân loại tinh (`aircraft`, `cub`, `cars`, `food`) và bộ $80$ mẫu chuẩn OpenAI ImageNet (`clip80`) cho `imagenet_r`, `imagenet_a`, `cifar100`.
   - **Multi-View TTA (tùy chọn, mặc định `none`):** Mặc định trích 1 góc nhìn chuẩn (`--tta none`) để giữ tốc độ tối đa; khi bật `--tta fivecrop` sẽ tạo $5$ góc nhìn xác định trên tensor (ảnh gốc + $4$ góc $0.875\times$ `bicubic`), chuẩn hóa $\ell_2$ từng góc/tầng rồi lấy trung bình.
2. **Phase 1 — Geometry-Preserving First-Session LoRA ([phase1.py](src/prism/phase1.py)):**
   - Gắn `PRISMLoRALinear` ($r=4, \alpha=8.0$) vào $6$ phép chiếu (`q_proj`, `k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2`) trên toàn bộ $12$ block ViT, huấn luyện duy nhất ở Task 0 bằng `Cosine-CE (20.0)` + phạt độ nhọn PC từ residual EMA ($\lambda_{\text{kurt}} = 0.05$) + phạt dịch chuyển Frobenius tương đối ($\lambda_{\text{disp}} = 1.0$).
   - Gộp đại số `W <- W_0 + s B A` và đóng băng vĩnh viễn sau Task 0 (`0` tham số phụ lúc suy luận, `0.00%` drift).
3. **Phase 2 — Bộ phân loại `PRISM` ([classifier.py](src/prism/classifier.py)):**
   - **Hai chế độ trong cùng 1 lớp thống nhất:**
     - **`hybrid` (`[L8..L10: 512d; L11: 768d]` = `2304d`, mặc định):** Tự chọn tầng bằng cổng Schur `Layer-SNR` ($\tau = 0.40$), chuẩn hóa $\epsilon_X$ bất biến chiều, vận chuyển hiệp phương sai bậc thấp kiểu Chan (`rank_k=16`, `~20–28 MB` fp16).
     - **`preproj` (`L11: 768d`):** QDA hiệp phương sai đầy đủ chính xác (`~2 MB`), cực nhẹ và tối ưu cho tập ít mẫu.
   - **Cốt lõi toán học:** CCA điều chuẩn theo mật độ mẫu ($\epsilon_{\text{base}} = \max(10^{-4}, 1/\bar{n}^2)$), nhánh trực giao sạch `b_clean` chặn hạng $\le K-1$, cổng Spill Variance Gate + suy giảm phổ, tâm cầu equinorm, Wishart `logdet_weight = 0.25`, và cổng trộn text dạng đóng `text_logit_gate="joint"` ($R^2_{\text{loo}} \times m_{\text{ang}}$).

---

## Cấu trúc Thư mục

```text
prism/
├── pyproject.toml
├── requirements.txt
├── README.md
├── src/prism/
│   ├── __init__.py
│   ├── tta.py          # FiveCrop / Multi-View TTA thuần tensor
│   ├── prompts.py      # CLIP80 & CLIP domain prompt ensembles (0 LLM)
│   ├── datasets.py     # Loader & chia task B0 Inc10 / Inc20
│   ├── backbones.py    # HF OpenAI CLIP, OpenCLIP->HF converter, FP16 AMP extractor
│   ├── phase1.py       # PRISM Phase-1 LoRA + lossless merge
│   ├── classifier.py   # Bộ phân loại thống nhất PRISM (Hybrid + Pre-Projection Exact)
│   ├── evaluate.py     # Vòng lặp CIL & xuất báo cáo JSON/Markdown
│   └── cli.py          # CLI entry point `prism`
└── tests/
    └── test_prism.py
```

---

## Cài đặt & Sử dụng Nhanh

```bash
pip install -r requirements.txt
pip install -e .
```

### 1. Chạy cấu hình tối ưu mặc định (`PRISM Hybrid 512d+768d`, `--tta none`)
```bash
prism \
  --dataset aircraft_lamda --archive aircraft --root /tmp/lamda \
  --split test --seed 1993 --amp
```

Để bật thêm `FiveCrop` TTA nhằm tối đa hóa độ chính xác trên tập phân loại tinh (`--tta fivecrop`):
```bash
prism \
  --dataset aircraft_lamda --archive aircraft --root /tmp/lamda \
  --tta fivecrop --tta-split both --split test --seed 1993 --amp
```

### 2. Chạy biến thể siêu gọn `PRISM Pre-Projection` (`768d`, `~2 MB` QDA)
```bash
prism \
  --dataset cub200_lamda --archive cub --root /tmp/lamda \
  --mode preproj --text-logit-gate loo --split test --seed 1993 --amp
```

### 3. API Python trực tiếp trên feature vector
```python
from prism import PRISM

clf = PRISM(
    feat_dim=2304,
    layer_dims=(512, 512, 512, 768),
    layer_snr_thresh=0.40,
    text_logit_weight=0.20,
    text_logit_gate="joint",
    text_embeddings=text_feats,
)
for x_task, y_task in stream:
    clf.add_task(x_task, y_task)
logits = clf.predict(x_test)
```

---

## Tóm tắt Kết quả Kiểm chứng (`TEST seed = 1993`)

| Nhóm thực nghiệm | Baseline `512d` (ref) | `PRISM-PreProj` (`768d`, `loo`) | `PRISM-Hyb050` (`0.50`, `margin`) | `PRISM-Hyb040` (`0.40`, `margin`) |
|---|---:|---:|---:|---:|
| **OpenAI CLIP — Mean 4 (`clip18`, no TTA)** | 73.45 / 80.24 | 74.06 / 80.65 | **74.19 / 80.73** | **74.19** / 80.72 |
| **OpenAI CLIP — Mean 4 (`clip_auto + FiveCrop`)** | 74.24 / 81.06 | 75.21 / 81.64 | 75.29 / **81.65** | **75.35** / 81.64 |
| **OpenAI CLIP — Mean 5 (+`Cars`, `clip_auto + FiveCrop`)** | 76.62 / 83.17 | 77.48 / 83.69 | 77.53 / **83.70** | **77.58 / 83.70** |
| **LAION-400M (`laion400m_e32`) — Mean 4 (`clip18`, no TTA)** | 70.22 / 77.30 | 71.15 / 77.97 | 71.86 / 78.26 | **71.95 / 78.33** |
| **CIFAR-100 (`clip_auto + FiveCrop`, `FZ` / `C2`)** | 80.91 / 83.23 | 81.43 / 83.38 | 81.50 / 83.65 | 81.50 / 83.65 |

*(Chỉ số: `A_last / A_avg (%)` trên trung bình `FZ + C2`; bảng LAION & OpenAI Mean 4 gồm `IMR`, `Aircraft`, `CUB`, `IN-A`.)*
