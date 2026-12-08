# Báo Cáo Kết Quả Thực Nghiệm — PRISM & PRISM-SD

> **Giao thức chuẩn:** `split=test`, `seed=1993`, `tta=none`, `prompt=clip_auto`, `amp=True` (`B0 Inc10` cho `Aircraft`, `Cars`, `CIFAR-100`, `Food-101`; `B0 Inc20` cho `CUB-200`, `ImageNet-R`, `ImageNet-A`).  
> **Chỉ số:** `A_last` (độ chính xác cuối, %), `A_avg` (trung bình gia tăng, %), `AF` (độ quên trung bình, %), và `Mem` (bộ nhớ trạng thái classifier ước tính ở `fp16`, MB).

---

## 1. Kết Quả Chính Trên OpenAI CLIP ViT-B/16 (5 Tập TEST)

So sánh **`PRISM-SD` (`Hyb+OrthoFGBG49_4B`: `[Patch_Ortho49_768, L9_512, L10_512, L11_768]`)** với các mốc của `PRISM` (`1L-512`, `PreProj-768`, `Depth Hyb040`).

### 1.1. Bảng tổng hợp `A_last` (%) và mức tăng so với `1L-512` / `Hyb040`

| Regime | Method | Aircraft | Cars | CUB | IN-R | IN-A | **Mean-5** | `A_avg` | `AF` | Mem TB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen` (VIS) | `PRISM_1L512` | 61.48 | 83.98 | **83.42** | 81.55 | 61.22 | 74.33 | 81.28 | 7.37 | 13.40 MB |
| `frozen` (VIS) | `PRISM_PreProj_768` | 63.46 | 84.20 | 83.08 | 81.75 | 61.88 | 74.87 | 81.60 | 7.13 | 19.16 MB |
| `frozen` (VIS) | `PRISM_Hyb040` | 64.06 | 84.59 | 82.99 | 82.42 | **62.15** | 75.24 | 81.66 | 6.73 | 24.40 MB |
| `frozen` (VIS) | **`PRISM-SD`** | **65.59** | **85.23** | 83.12 | **83.10** | 62.01 | **75.81** (`+0.57`) | **81.95** | **6.69** | 28.30 MB |
| `frozen` (+TXT) | `PRISM_Hyb040` | 64.30 | 84.77 | 83.16 | 82.55 | **62.08** | 75.37 | 81.78 | **6.74** | 24.40 MB |
| `frozen` (+TXT) | **`PRISM-SD`** | **65.53** | **85.30** | **83.33** | **83.25** | 62.01 | **75.88** (`+0.51`) | **82.08** | 6.76 | 28.30 MB |
| `prism_lora` (VIS) | `PRISM_1L512` | 66.67 | 87.29 | 85.03 | 83.82 | **64.25** | 77.41 | 83.64 | **6.27** | 15.47 MB |
| `prism_lora` (VIS) | `PRISM_PreProj_768` | 67.81 | 87.53 | 85.24 | 83.92 | 64.19 | 77.74 | 83.82 | 6.29 | 18.47 MB |
| `prism_lora` (VIS) | `PRISM_Hyb040` | 68.44 | 87.12 | **85.58** | 84.32 | 63.92 | 77.88 | 83.88 | 6.30 | 24.40 MB |
| `prism_lora` (VIS) | **`PRISM-SD`** | **69.61** | **88.32** | **85.58** | **85.18** | 63.86 | **78.51** (`+0.63`) | **84.30** | **6.24** | 28.30 MB |
| `prism_lora` (+TXT) | `PRISM_Hyb040` | 68.56 | 87.22 | 85.50 | 84.38 | **63.92** | 77.92 | 83.95 | 6.34 | 24.40 MB |
| `prism_lora` (+TXT) | **`PRISM-SD`** | **69.70** | **88.34** | **85.62** | **85.23** | **63.92** | **78.56** (`+0.65`) | **84.38** | **6.21** | 28.30 MB |

---

## 2. Phân Rã Đóng Góp (Ablation Trên 5 Tập, OpenAI CLIP ViT-B/16)

So sánh các biến thể trích xuất patch, số lượng block (`4B` bỏ `L8` vs `5B` giữ `L8`), và `DualSVD` trên cùng bộ dữ liệu TEST:

| Variant | Blocks | `frozen` VIS | `frozen` +TXT | `LoRA` VIS | `LoRA` +TXT | Mem TB |
|---|---|---:|---:|---:|---:|---:|
| `PRISM_Hyb040` | `L8..L11` (4B) | 75.24 | 75.37 | 77.88 | 77.92 | 24.40 MB |
| `PRISM_Hyb3B` | `L9..L11` (3B) | 75.25 | 75.32 | 77.85 | 77.86 | 17.34 MB |
| `Hyb+Top32_Post768` | `Top32 + L8..L11` (5B) | 75.71 | 75.72 | 78.42 | 78.46 | 36.87 MB |
| `Hyb+FGBG_768` (`fg - 0.5*bg`) | `FGBG49 + L8..L11` (5B) | 75.67 | 75.73 | 78.30 | 78.35 | 36.87 MB |
| `Hyb+AdaptTopK_4B` (`attn > 1/N`) | `AdaptFG + L9..L11` (4B) | 75.68 | 75.74 | 78.48 | 78.55 | 28.30 MB |
| `PRISM_SD_4B` (`Adapt + Ortho`) | `AdaptOrtho + L9..L11` (4B) | 75.60 | 75.68 | 78.45 | 78.50 | 28.30 MB |
| `PRISM_SD_4B_DualSVD` | `AdaptOrtho + L9..L11` (4B) | 75.60 | 75.70 | 78.45 | 78.52 | 36.72 MB |
| `PRISM_SD_5B_DualSVD` | `AdaptOrtho + L8..L11` (5B) | 75.65 | 75.71 | 78.49 | 78.52 | 47.69 MB |
| **`PRISM-SD` (`Hyb+OrthoFGBG49_4B`)** | **`Ortho49 + L9..L11` (4B)** | **75.81** | **75.88** | **78.51** | **78.56** | **28.30 MB** |

**Kết luận chính từ ablation:**
1. **Chiếu trực giao dương Gram-Schmidt (`u_fg - max(0, <u_fg, u_bg>) * u_bg`)** khắc phục hoàn toàn việc bơm nhiễu nền của `-0.5 * bg` trên `Cars`, đồng thời giữ đỉnh trên `ImageNet-R` (`85.23%`), đứng **#1 ở cả 4/4 bảng Mean-5**.
2. **Bỏ `L8` (`4B` thay cho `5B`)** giảm **23% RAM** (`36.87 MB → 28.30 MB`) mà hiệu năng vẫn nhỉnh hơn `5B`.
3. **Pre-projection `768d` post-LN patch > `512d` MaskCLIP projection** (`78.46%` vs `78.11%` ở `LoRA +TXT`), và **per-patch L2-norm** trước khi pool là bắt buộc để tránh token ngoại lai làm sập `mean_val512` (`55–57%`).

---

## 3. Hành Vi Cổng Schur-Residual SNR ($\tau = 0.40$)

Giá trị $\widehat{\mathrm{SNR}}_{j \mid L_{11}}$ đo sau task cuối (`L8` lấy từ run `PRISM_Hyb040`; `sp`, `L9`, `L10` lấy từ `PRISM-SD`):

| Dataset | Regime | `L8` *(Hyb040)* | **`sp` (`Patch`)** | `L9` | `L10` | Kept blocks (`PRISM-SD`) |
|---|---|---:|---:|---:|---:|---|
| **Aircraft** | `frozen` | 0.2746 | **0.5179** | **0.4204** | **0.5568** | `patch, 9, 10, 11` |
| **Aircraft** | `prism_lora` | 0.2505 | **0.5765** | 0.3869 | **0.5632** | `patch, 10, 11` |
| **Cars** | `frozen` | 0.0678 | **0.5735** | 0.1675 | **0.4222** | `patch, 10, 11` |
| **Cars** | `prism_lora` | 0.0629 | **0.6483** | 0.1992 | **0.4731** | `patch, 10, 11` |
| **CUB-200** | `frozen` | 0.3356 | **0.7333** | **0.4663** | **0.6153** | `patch, 9, 10, 11` |
| **CUB-200** | `prism_lora` | 0.3234 | **0.7333** | **0.4557** | **0.6412** | `patch, 9, 10, 11` |
| **ImageNet-R** | `frozen` | 0.3689 | **0.7762** | **0.5185** | **0.7017** | `patch, 9, 10, 11` |
| **ImageNet-R** | `prism_lora` | 0.3571 | **0.8124** | **0.5167** | **0.7062** | `patch, 9, 10, 11` |
| **ImageNet-A** | `frozen` | 0.2148 | *0.3851* | 0.3275 | **0.4810** | `10, 11` *(tự loại patch)* |
| **ImageNet-A** | `prism_lora` | 0.1956 | *0.3652* | 0.3106 | **0.4667** | `10, 11` *(tự loại patch)* |

---

## 4. So Sánh Các Head Giải Tích Trên Cùng Đặc Trưng (`Aircraft` & `ImageNet-R`)

Tất cả các head (`PRISM`, `SLDA`, `LR-RGDA`, `RanPAC M=10000`, `CCA-CL`, `NCM`) được đánh giá trên cùng đặc trưng tách từ cache `fp16` (`split=test`, `seed=1993`, `tta=none`).

### 4.1. Bản `frozen` (`A_last` %)
| Dataset | Features | `PRISM` (VIS / +TXT) | `SLDA` | `LR-RGDA` | `RanPAC` | `CCA-CL` | `NCM` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Aircraft** | `1L-512` | **61.48** / 61.60 | 59.38 | 61.03 | 59.23 | 55.18 | 47.16 |
| **Aircraft** | `1L-768` | **63.46** / 63.43 | 61.90 | 62.47 | 61.27 | 56.80 | 48.57 |
| **Aircraft** | `Depth L8..11` | 64.03 / 64.30 | **65.38** | 64.27 | 61.84 *(gated: 61.72)* | 54.22 | 44.97 |
| **Aircraft** | `PRISM-SD_4B` | 65.59 / 65.53 | **66.52** | 65.02 | 62.35 | 55.99 | 46.92 |
| **IN-R** | `1L-512` | **81.55** / 81.57 | 79.23 | 80.08 | 78.75 | 80.23 | 70.77 |
| **IN-R** | `1L-768` | **81.75** / 81.83 | 79.32 | 80.03 | 80.08 | 80.62 | 72.68 |
| **IN-R** | `Depth L8..11` | **82.42** / 82.55 | 79.62 | 79.62 | 76.77 *(gated: 77.83)* | 80.55 | 64.00 |
| **IN-R** | `PRISM-SD_4B` | **83.10** / 83.25 | 79.73 | 81.10 | 78.53 | 81.05 | 68.03 |

### 4.2. Bản `prism_lora` (`A_last` %)
| Dataset | Features | `PRISM` (VIS / +TXT) | `SLDA` | `LR-RGDA` | `RanPAC` | `CCA-CL` | `NCM` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Aircraft** | `1L-512` | **66.73** / 66.70 | 63.52 | 65.56 | 65.17 | 61.54 | 54.01 |
| **Aircraft** | `1L-768` | **67.90** / 67.87 | 65.92 | 66.64 | 66.34 | 62.74 | 54.79 |
| **Aircraft** | `Depth L8..11` | 68.44 / 68.53 | 68.59 | **68.71** | 67.03 *(gated: 66.73)* | 59.83 | 52.21 |
| **Aircraft** | `PRISM-SD_4B` | 69.61 / 69.67 | **71.02** | 70.78 | 68.26 *(gated: 68.83)* | 61.48 | 54.01 |
| **IN-R** | `1L-512` | **83.68** / 83.75 | 81.35 | 83.35 | 83.27 | 82.70 | 77.82 |
| **IN-R** | `1L-768` | **83.82** / 83.82 | 81.27 | 83.02 | 83.15 | 82.63 | 77.48 |
| **IN-R** | `Depth L8..11` | **84.37** / 84.55 | 81.40 | 83.15 | 82.43 *(gated: 80.68)* | 81.75 | 72.27 |
| **IN-R** | `PRISM-SD_4B` | **85.18** / 85.20 | 81.80 | 84.63 | 81.50 | 82.20 | 74.88 |

**Bộ nhớ `PRISM-SD_4B` (Aircraft / IN-R):** `NCM` `0.49 / 0.98 MB`, `SLDA` `12.99 / 13.48 MB`, `LR-RGDA` `20.80 / 29.10 MB`, `PRISM` `23.80 / 32.10 MB`, `CCA-CL` `36.01 / 36.01 MB`, `RanPAC` `241.47 / 243.38 MB`.

---

## 5. Kết Quả Trên OpenCLIP LAION-400M ViT-B/16 (`laion400m_e32`, 6 Tập TEST)

### 5.1. `PRISM (hybrid)` vs `PRISM-SD (spatial_depth)` (`A_last / A_avg / AF` %)

| Dataset | Regime | `PRISM (hybrid)` | **`PRISM-SD (spatial_depth)`** | `Δ A_last` | Kept (`PRISM-SD`) | Mem (`SD`) |
|---|---|---|---|---:|---|---:|
| **CIFAR-100** | `frozen` | 83.88 / 89.34 / 5.37 | **83.89** / 89.45 / 5.60 | `+0.01` | `patch, 9, 10, 11` | 23.8 MB |
| **ImageNet-R** | `frozen` | **81.83** / 86.73 / 4.80 | 81.67 / 86.83 / 4.95 | `-0.16` | `patch, 9, 10, 11` | 32.1 MB |
| **CUB-200** | `frozen` | 83.04 / 88.56 / 6.45 | **84.39** / 89.05 / 5.34 | **`+1.35`** | `patch, 9, 10, 11` | 32.1 MB |
| **Cars** | `frozen` | 90.79 / 94.28 / 3.28 | **90.86** / 94.27 / 3.17 | `+0.07` | `9, 10, 11` *(SNR=0.33)* | 23.8 MB |
| **Food-101** | `frozen` | 87.01 / 91.44 / 4.26 | **87.12** / 91.63 / 4.36 | `+0.11` | `patch, 9, 10, 11` | 23.8 MB |
| **Aircraft** | `frozen` | 67.24 / 73.31 / 7.25 | **67.66** / 73.09 / 6.42 | **`+0.42`** | `patch, 9, 10, 11` | 23.8 MB |
| **Mean-6** | `frozen` | 82.30 / 87.28 | **82.60 / 87.39** | **`+0.30`** | — | — |
| **CIFAR-100** | `prism_lora` | **86.15** / 91.05 / 4.46 | 86.04 / 91.00 / 4.73 | `-0.11` | `patch, 9, 10, 11` | 23.8 MB |
| **ImageNet-R** | `prism_lora` | 83.40 / 88.19 / 4.54 | **83.45** / 88.46 / 4.81 | `+0.05` | `patch, 9, 10, 11` | 32.1 MB |
| **CUB-200** | `prism_lora` | 83.76 / 88.46 / 6.14 | **84.61** / 89.17 / 5.53 | **`+0.85`** | `patch, 9, 10, 11` | 32.1 MB |
| **Cars** | `prism_lora` | **91.16** / 94.60 / 3.31 | 91.01 / 94.55 / 3.42 | `-0.15` | `9, 10, 11` *(SNR=0.38)* | 23.8 MB |
| **Food-101** | `prism_lora` | 86.83 / 91.47 / 4.21 | **86.99** / 91.64 / 4.44 | `+0.16` | `patch, 9, 10, 11` | 23.8 MB |
| **Aircraft** | `prism_lora` | 70.21 / 75.62 / 6.52 | **70.90** / 75.65 / 6.05 | **`+0.69`** | `patch, 9, 10, 11` | 23.8 MB |
| **Mean-6** | `prism_lora` | 83.58 / 88.23 | **83.83 / 88.41** | **`+0.25`** | — | — |

### 5.2. Đối chiếu với các phương pháp SOTA đã công bố (LAION-400M, `B0`, `A_avg / A_last` %)

Số liệu `SimpleCIL`, `ACIL`, `RanPAC`, `BOFA`, `VIS` trích từ Tables 18–20 của [VIS (arXiv:2609.37888)](https://arxiv.org/html/2609.37888); số liệu `SPA` trích từ Tables 19–21 của [SPA (arXiv:2605.13835v1)](https://arxiv.org/html/2605.13835v1). Định dạng mỗi ô: `A_avg / A_last`.

| Method | Aircraft | Cars | CUB | IN-R | CIFAR-100 | Food-101 | **Mean-6 (`A_avg / A_last`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| SimpleCIL (Zhou et al., 2025) | 59.24 / 48.09 | 92.04 / 86.85 | 83.81 / 77.52 | 81.06 / 74.48 | 84.15 / 76.63 | 87.89 / 81.65 | 81.37 / 74.20 |
| ACIL (Zhuang et al., 2022) | 64.99 / 56.68 | 92.91 / 87.48 | 84.18 / 78.75 | 82.60 / 77.45 | 89.41 / 83.73 | 90.97 / 86.03 | 84.18 / 78.35 |
| BOFA (Li et al., 2026) | 70.96 / 60.43 | 94.21 / 90.20 | 86.66 / 80.58 | 84.53 / 78.77 | 86.07 / 79.19 | 88.14 / 82.08 | 85.10 / 78.54 |
| RanPAC (McDonnell et al., 2023) | 69.77 / 60.28 | 93.67 / 89.98 | 86.81 / 80.49 | 85.19 / 79.78 | 89.30 / 83.18 | 90.56 / 85.37 | 85.88 / 79.85 |
| SPA (Sun et al., 2026) | 71.57 / 61.51 | 94.43 / 90.91 | 87.17 / 81.93 | 85.63 / 79.08 | 88.53 / 81.81 | 90.41 / 84.81 | 86.29 / 80.01 |
| VIS (Hu et al., 2026) | 75.21 / 66.46 | 94.47 / **91.43** | 87.59 / 82.02 | 86.05 / 80.58 | 90.64 / 85.26 | **92.06 / 87.52** | 87.67 / 82.21 |
| `PRISM (hybrid, frozen)` | 73.31 / 67.24 | 94.28 / 90.79 | 88.56 / 83.04 | 86.73 / 81.83 | 89.34 / 83.88 | 91.44 / 87.01 | 87.28 / 82.30 |
| `PRISM (hybrid, prism_lora)` | 75.62 / 70.21 | **94.60** / 91.16 | 88.46 / 83.76 | 88.19 / 83.40 | **91.05 / 86.15** | 91.47 / 86.83 | 88.23 / 83.58 |
| **`PRISM-SD` (`frozen`, no TTA)** | 73.09 / 67.66 | 94.27 / 90.86 | 89.05 / 84.39 | 86.83 / 81.67 | 89.45 / 83.89 | 91.63 / 87.12 | 87.39 / **82.60** (`+0.39` `A_last`) |
| **`PRISM-SD` (`prism_lora`, no TTA)** | **75.65 / 70.90** | 94.55 / 91.01 | **89.17 / 84.61** | **88.46 / 83.45** | 91.00 / 86.04 | 91.64 / 86.99 | **88.41 / 83.83** (`+0.74` / `+1.62`) |
