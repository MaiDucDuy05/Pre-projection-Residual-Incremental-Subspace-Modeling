# Đặc Tả Phương Pháp PRISM & PRISM-SD (Phase 1 + Phase 2): Pre-projection Residual Incremental Subspace Modeling

> **Phiên bản:** Thống nhất cho **PRISM** & **PRISM-SD** (`PRISMLoRA` Phase 1 + `PRISM` Phase 2 `spatial_depth` / `hybrid` / `preproj` + `clip_auto`, tùy chọn `FiveCrop` TTA)  
> **Mã nguồn cài đặt tương ứng trong gói:**
> - **Phase 1 (Session-0 PEFT):** [`src/prism/phase1.py`](../src/prism/phase1.py) (`PRISMLoRAConfig`, `PRISMLoRALinear`, `pc_kurtosis_loss`, `adapt_first_session`)
> - **Phase 2 (Unified Classifier — Spatial-Depth, Hybrid & Pre-Projection Exact):** [`src/prism/classifier.py`](../src/prism/classifier.py) (`PRISM`, `_select_layers_snr`, `_solve_spill_projection`, `_fit_text_ridge_stats`)
> - **Backbones & Feature Extractor:** [`src/prism/backbones.py`](../src/prism/backbones.py) (`extract_features`, `_cls_to_patch_attention`, `_ortho_fgbg_patch_pool`, `load_hf_openai_clip`, `load_open_clip_as_hf`)
> - **Prompt & Multi-View TTA (Zero-LLM):** [`src/prism/prompts.py`](../src/prism/prompts.py) (`get_clip_prompt_templates`, `CLIP80_PROMPT_TEMPLATES`, `CLIP_DOMAIN_PROMPT_TEMPLATES`) và [`src/prism/tta.py`](../src/prism/tta.py) (`make_tta_views`, `TTA_MODES`)

---

## 1. Tổng Quan Bài Toán & Kiến Trúc Toàn Hệ Thống

### 1.1. Thiết lập Học Tăng Cường Theo Lớp Không Lưu Mẫu (EFCIL)
Xét dòng dữ liệu gồm $T$ tác vụ tuần tự $\mathcal{T}_0, \mathcal{T}_1, \dots, \mathcal{T}_{T-1}$ với tập nhãn rời nhau $\mathcal{C}_0, \mathcal{C}_1, \dots, \mathcal{C}_{T-1}$. Tại bước học $t$:
- Mô hình chỉ được tiếp xúc với dữ liệu huấn luyện của tác vụ hiện tại $\{(I_i, y_i)\}_{i=1}^{N_t}$ với $y_i \in \mathcal{C}_t$, **không lưu bất kỳ ảnh mẫu cũ nào** từ $\mathcal{T}_{<t}$ (`exemplar-free`).
- Tổng số lớp đã thấy tích lũy là $\mathcal{C}_{\le t} = \bigcup_{s=0}^{t} \mathcal{C}_s$, kích thước $K = |\mathcal{C}_{\le t}|$, tổng số mẫu tích lũy là $N = \sum_{c \in \mathcal{C}_{\le t}} n_c$, mật độ mẫu trung bình mỗi lớp là $\bar{n} = N / K$.
- Mỗi lớp $c$ đi kèm một vector mô tả ngữ nghĩa chuẩn hóa $t_c \in \mathbb{R}^{d_{\text{txt}}}$ ($\|t_c\|_2 = 1$) sinh hoàn toàn từ tên lớp qua bộ khuôn mẫu chuẩn của CLIP (**không gọi LLM ngoài**).

Sau mỗi task $t$, mô hình được đánh giá độ chính xác Top-1 $A_t$ trên toàn bộ tập kiểm thử của $\mathcal{C}_{\le t}$, báo cáo độ chính xác cuối $A_{\text{last}} = A_{T-1}$, độ chính xác trung bình gia tăng $A_{\text{avg}} = \frac{1}{T}\sum_{t=0}^{T-1} A_t$, và tỷ lệ quên trung bình $AF$.

### 1.2. Luồng Xử Lý Hai Pha của PRISM

```text
Ảnh đầu vào I ──► [TTA tùy chọn (mặc định: none; tùy chọn: FiveCrop 5 góc)] ──► CLIP ViT-B/16 (đã gộp PRISMLoRA Phase 1)
                                                               │
         ┌─────────────────────────────────────────────────────┼─────────────────────────────────────────────────────┐
         ▼                                                     ▼                                                     ▼
   `preproj` (`~2 MB`)                                 `hybrid` (2304d)                                    **`PRISM-SD` (`spatial_depth`, 2560d)**
CLS L11 `post_LN` (768d)                   [L8..L10 (512d); L11 (768d)]                   [Ortho-FGBG49 Patch (768d); L9,L10 (512d); L11 (768d)]
         │                                                     │                                                     │
         ▼                                                     ▼                                                     ▼
Exact Scatter (768×768)                         Cổng Layer-SNR (Schur) + Chan Low-Rank SVD (k=16) + τ_c
         │                                                     │                                                     │
         └─────────────────────────────────────────────────────┴──────────────────────► PRISM ◄──────────────────────┘
                                                        ├─ Nhánh CCA điều chuẩn mật độ (ε_X bất biến chiều)
                                                        ├─ Nhánh trực giao sạch b_clean (rank ≤ K-1) + Spill Gate
                                                        ├─ QDA co rút + khoảng cách Mahalanobis (+ ridge 0.08)
                                                        └─ Trộn Logit Text cổng đóng joint (R²_loo × Angular Margin)
```

### 1.3. Các Tính Chất Đại Số Đảm Bảo
1. **0.00% Feature Drift sau Session 0:** Trọng số backbone được cập nhật duy nhất ở $\mathcal{T}_0$ rồi gộp đại số và đóng băng vĩnh viễn trước khi bước sang $t \ge 1$.
2. **Bất biến tuyệt đối theo thứ tự task (khi `frozen` ở chế độ `exact`) và trên $t \ge 1$ (khi bật Phase 1):** Bộ phân loại `PRISM` chỉ phụ thuộc các tổng cộng dồn hoán vị bất biến.
3. **Không rò rỉ dữ liệu kiểm thử / validation:** Mọi ngưỡng (chiều không gian con $r_{\text{cca}}, r_\perp$, tầng giữ lại trong Hybrid, hệ số tin cậy text $w_{\text{eff}}$) đều giải hoàn toàn bằng công thức dạng đóng từ thống kê tập train đã tích lũy.

---

## 2. Làm Giàu Đầu Vào Không Dùng LLM: Prompt Chuẩn & Multi-View TTA

### 2.1. Bộ Khuôn Mẫu Văn Bản CLIP Chuẩn (`clip_auto` / `clip80` / `clip18`)
Trong [`src/prism/prompts.py`](../src/prism/prompts.py), hàm `get_clip_prompt_templates(dataset_name, preset="clip_auto")` cung cấp ba cấu hình không LLM:
- **`clip_auto`** (mặc định): tự động chọn $4$ khuôn mẫu chuyên biệt theo tên miền chính thức của CLIP cho các bộ phân loại tinh (`CLIP_DOMAIN_PROMPT_TEMPLATES`: `aircraft_lamda`, `cub200_lamda`, `cars_lamda`, `food101_lamda`), và dùng toàn bộ $80$ mẫu OpenAI ImageNet chuẩn (`CLIP80_PROMPT_TEMPLATES`, Radford et al. 2021) cho `imagenet_r`, `imagenet_a`, `cifar100`.
- **`clip80`** và **`clip18`**: tùy chọn đối chứng chuẩn CLIP.

Prototype văn bản của mỗi lớp $c$ là trung bình cộng chuẩn hóa $\ell_2$ qua toàn bộ các khuôn mẫu $p \in \mathcal{P}$:
$$t_c = \operatorname{norm}\!\left(\frac{1}{|\mathcal{P}|}\sum_{p \in \mathcal{P}} \operatorname{norm}\big(E_{\text{txt}}(p(\text{name}_c))\big)\right) \in \mathbb{R}^{d_{\text{txt}}}.$$

### 2.2. Multi-View Test-Time Augmentation (`FiveCrop`)
Trong [`src/prism/tta.py`](../src/prism/tta.py), `make_tta_views(x, mode="none")` thao tác hoàn toàn xác định trên batch tensor chuẩn hóa $X \in \mathbb{R}^{B \times 3 \times H \times W}$ với $5$ chế độ: **`none` (mặc định, 1 góc nhìn)**, `flip`, `multiscale`, `fivecrop` (tùy chọn `--tta fivecrop`), và `tencrop`.

Với **`fivecrop`**, $5$ góc nhìn gồm ảnh gốc $X$ và $4$ góc (`top-left`, `top-right`, `bottom-left`, `bottom-right`) kích thước $\lfloor 0.875 H \rceil \times \lfloor 0.875 W \rceil$ được nội suy `bicubic` (`align_corners=False`) trở lại $(H, W)$. Khi trích đặc trưng qua [`extract_features`](../src/prism/backbones.py), từng góc nhìn $v \in \{1,\dots,V\}$ được mã hóa và chuẩn hóa $\ell_2$ độc lập cho mỗi tầng, lấy trung bình rồi chuẩn hóa $\ell_2$ lần cuối:
$$u(I) = \operatorname{norm}\!\left(\frac{1}{V}\sum_{v=1}^{V} \operatorname{norm}\big(\phi_{\text{vis}}(I^{(v)})\big)\right).$$

---

## 3. Phase 1: Tinh Chỉnh Bảo Toàn Hình Học Ở Session 0 (`PRISMLoRA`)

Phase 1 chỉ chạy một lần duy nhất trên dữ liệu của tác vụ đầu tiên $\mathcal{T}_0$ để hiệu chỉnh backbone CLIP ViT-B/16 theo miền dữ liệu đích mà không phá vỡ cấu trúc Gauss nội lớp hay làm méo không gian tiên nghiệm cho các lớp tương lai.

### 3.1. Bộ Điều Hợp LoRA Toàn Bộ 12 Tầng ViT
Cấu hình mặc định `PRISMLoRAConfig` trong [`src/prism/phase1.py`](../src/prism/phase1.py) gắn các khối `PRISMLoRALinear` có hạng $r = 4$, hệ số $\alpha = 8.0$ (tỷ lệ $\text{scaling} = \alpha / r = 2.0$) lên **tất cả $6$ lớp tuyến tính** trong mỗi block (`q_proj`, `k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2`) trên toàn bộ $L = 12$ block của `vision_model`:
$$W_{\text{eff}} = W_0 + s\, B A, \qquad s = \frac{\alpha}{r} = 2.0.$$

### 3.2. Hàm Mất Mát Bảo Toàn Hình Học (Gaussian Kurtosis + Frobenius Displacement)
Đầu phân loại tạm thời $H \in \mathbb{R}^{|\mathcal{C}_0| \times d}$ được khởi tạo trực tiếp từ vector text chuẩn hóa của $\mathcal{C}_0$ (`init_head="text"`). Hàm mất mát tối ưu trên $\mathcal{T}_0$ gồm:
$$\mathcal{L}_{\text{Phase1}} = \mathcal{L}_{\text{cos-CE}} + \lambda_{\text{kurt}}\,\mathcal{L}_{\text{kurt}} + \lambda_{\text{disp}}\,\mathcal{L}_{\text{disp}}, \qquad (\lambda_{\text{kurt}} = 0.05,\; \lambda_{\text{disp}} = 1.0).$$

1. **Cosine Cross-Entropy ($\mathcal{L}_{\text{cos-CE}}$):** tính trên đặc trưng chuẩn hóa $\ell_2$ và trọng số head chuẩn hóa $\ell_2$ với $\kappa = 20.0$: $\text{logits}_{i,c} = 20.0 \cdot \langle f_i,\; \operatorname{norm}(h_c) \rangle$.
2. **Phạt độ nhọn theo thành phần chính từ tâm EMA ($\mathcal{L}_{\text{kurt}}$):**
   Duy trì tâm EMA $\mu_c^{\text{EMA}}$ (động lượng $0.9$) trên đặc trưng đã tách gradient để tạo phần dư $r_i = f_i - \mu_{y_i}^{\text{EMA}}$, $R \in \mathbb{R}^{B \times d}$. Tìm $k \le \min(8, B-1, d)$ hướng chính $V_k$ từ phân rã trị riêng $R R^\top$ (dừng gradient, $\lambda_{\text{ev}} > 10^{-8}$), chiếu $P = R V_k$, chuẩn hóa $\hat{\sigma}_j = \sqrt{\frac{1}{B}\sum_i P_{ij}^2 + 10^{-5}}$, tính mô-men bậc 4 $m_{4,j} = \frac{1}{B}\sum_i (P_{ij}/\hat{\sigma}_j)^4$, và kéo về phân phối Gauss ($m_4 = 3.0$):
   $$\mathcal{L}_{\text{kurt}} = \frac{1}{k}\sum_{j=1}^{k} \operatorname{SmoothL1}\!\left(m_{4,j},\; 3.0;\; \beta = 2.0\right).$$
3. **Phạt dịch chuyển Frobenius tương đối ($\mathcal{L}_{\text{disp}}$):**
   Tính chính xác trong $O(r^2 d)$ qua đồng nhất thức vết:
   $$\mathcal{L}_{\text{disp}} = \frac{1}{|\mathcal{M}|}\sum_{m \in \mathcal{M}} \frac{\|\Delta W_m\|_F^2}{\|W_{0,m}\|_F^2} = \frac{1}{|\mathcal{M}|}\sum_{m \in \mathcal{M}} \frac{s^2 \sum \big((B_m^\top B_m) \odot (A_m A_m^\top)\big)}{\|W_{0,m}\|_F^2}.$$

Huấn luyện $10$ epoch bằng AdamW (`lr = 1e-4` cho LoRA, `head_lr = 5e-3`, `weight_decay = 0.0`, `batch_size = 64`) với `CosineAnnealingLR`. Kết thúc $\mathcal{T}_0$, mọi trọng số LoRA được gộp thẳng vào ma trận gốc ($W_m \leftarrow W_{0,m} + s B_m A_m$), hủy bỏ head tạm và đóng băng toàn bộ mô hình (`0` tham số phụ lúc suy luận, `0%` drift).

---

## 4. Phase 2: Biểu Diễn Không Gian–Chiều Sâu (`PRISM-SD`) / Hybrid / Pre-Projection & Bộ Phân Loại `PRISM`

### 4.1. Ba Chế Độ Biểu Diễn Trong Cùng Một Mô Hình
- **Pre-Projection đơn tầng (`mode="preproj"`, `768d`):** Đọc trực tiếp vector CLS sau `vision_model.post_layernorm` ($d = 768$) trước `visual_projection`, giữ lại toàn bộ $256$ chiều chi tiết thị giác bị `visual_projection` ($768 \to 512$) nén bỏ. Sử dụng hiệp phương sai đầy đủ chính xác (`cov_mode="exact"`, `~2 MB`).
- **Đa tầng lai bất đối xứng (`mode="hybrid"`, `2304d`):** Kết hợp các tầng trung gian $L_8, L_9, L_{10}$ sau `visual_projection` ($512\text{d}$ mỗi tầng) với tầng cuối $L_{11}$ pre-projection ($768\text{d}$). Mỗi khối tầng được chuẩn hóa $\ell_2$ riêng rồi ghép nối với hệ số $1/\sqrt{M}$ ($M = 4$):
  $$x_{\text{hyb}} = \frac{1}{\sqrt{M}}\Big[u^{(8)}_{512};\; u^{(9)}_{512};\; u^{(10)}_{512};\; u^{(11)}_{768}\Big] \in \mathbb{R}^{2304}.$$
- **Không gian–Chiều sâu khử nền — `PRISM-SD` (`mode="spatial_depth"`, `2560d`):** Trong **cùng một lần forward** của ViT, trích thêm đặc trưng không gian $768\text{d}$ từ $N$ patch tokens sau `post_layernorm` tại tầng cuối $L_{\text{last}}$ (`L11`, $N=196$) và loại bỏ `L8` (vốn luôn có $\widehat{\mathrm{SNR}} < 0.40$):
  1. Chuẩn hóa từng patch để chặn token ngoại lai/register: $u_i = \operatorname{norm}\big(\operatorname{LN}_{\text{post}}(h_{11}^{\text{patch}, i})\big) \in \mathbb{R}^{768}$.
  2. Tính xác suất attention trung bình qua $H$ head từ `[CLS]` tới $N$ patches ở $L_{11}$: $a \in \mathbb{R}^{N}$.
  3. Gom vùng nổi bật Top-$25\%$ ($k_{\text{fg}} = \lfloor N/4 \rfloor = 49$) theo trọng số attention $\tilde{a}_i$ và vùng nền Bottom-$50\%$ ($k_{\text{bg}} = \lfloor N/2 \rfloor = 98$) theo trung bình đều:
     $$u_{\text{fg}} = \operatorname{norm}\!\left(\sum_{i \in \text{Top-}k_{\text{fg}}(a)} \tilde{a}_i\, u_i\right), \qquad u_{\text{bg}} = \operatorname{norm}\!\left(\frac{1}{k_{\text{bg}}}\sum_{j \in \text{Bot-}k_{\text{bg}}(a)} u_j\right).$$
  4. Khử nền Gram-Schmidt một phía (chỉ loại thành phần dương trùng hướng nền, tránh bơm nhiễu vào tập fine-grained):
     $$p_{\text{sd}} = \operatorname{norm}\!\left(u_{\text{fg}} - \max\!\left(0,\, \langle u_{\text{fg}}, u_{\text{bg}} \rangle\right)\, u_{\text{bg}}\right) \in \mathbb{R}^{768}.$$
  5. Ghép $4$ khối ($M = 4$) đặt `L11_[CLS]` làm mỏ neo ở cuối:
     $$x_{\text{sd}} = \frac{1}{\sqrt{4}}\Big[p_{\text{sd}}\,(768);\; u^{(9)}_{512};\; u^{(10)}_{512};\; u^{(11)}_{768}\Big] \in \mathbb{R}^{2560}.$$

### 4.2. Cổng Chọn Khối Theo Schur Layer-SNR (`_select_layers_snr`)
Với $M > 1$, thuật toán đánh giá mức thông tin *không trùng lặp* của từng khối $\ell \in \{0,\dots,M-2\}$ (gồm cả khối không gian $p_{\text{sd}}$ trong `PRISM-SD` và các tầng trung gian) ngay trên các tổng cộng dồn $(G_{XX}, s_{1,c}, n_c)$ (không cần `VAL`):
$$W_\ell = \left(\Sigma_{\text{last,last}} + \frac{\epsilon_{\text{base}}}{M} I_{d_{\text{last}}}\right)^{-1} \Sigma_{\text{last},\ell},$$
$$\tilde{\mu}_c^{(\ell)} = (\mu_c^{(\ell)} - \bar{x}^{(\ell)}) - (\mu_c^{(\text{last})} - \bar{x}^{(\text{last})}) W_\ell, \qquad F_{\text{tr}}(\ell \mid L_{\text{last}}) = \frac{\operatorname{tr}\!\big(\Sigma_B^{\text{res}}(\ell)\big)}{\operatorname{tr}\!\big(\Sigma_W^{\text{res}}(\ell)\big)},$$
$$\widehat{\mathrm{SNR}}_{\ell \mid L_{\text{last}}} = \max\!\left(0,\; 1 - \frac{\overline{1/n_c}}{F_{\text{tr}}(\ell \mid L_{\text{last}})}\right), \qquad \overline{1/n_c} = \frac{1}{K}\sum_{c=1}^{K}\frac{1}{n_c}.$$
Chỉ các tầng đạt $\widehat{\mathrm{SNR}}_{\ell \mid L_{\text{last}}} \ge \tau_{\text{snr}}$ (mặc định `0.40`, hoặc mốc `0.50`) cùng tầng cuối $L_{\text{last}}$ được giữ lại; các thống kê tương ứng được cắt trực tiếp và nhân hệ số $\sqrt{M_{\text{total}} / M_{\text{kept}}}$.

### 4.3. Không Gian Con CCA Bất Biến Chiều & Nhánh Trực Giao Sạch (`b_clean` + Spill Gate)
Đặt hệ số điều chuẩn mật độ mẫu $\epsilon_{\text{base}}(\bar{n}) = \max(10^{-4},\, 1/\bar{n}^2)$, và co giãn bất biến chiều cho nhánh thị giác khi giữ nhiều tầng:
$$\epsilon_X = \epsilon_{\text{base}} \cdot \frac{\operatorname{tr}(\Sigma_{XX}^{\text{raw}}) / D_{\text{kept}}}{\operatorname{tr}(\Sigma_{\text{last}}^{\text{raw}}) / d_{\text{last}}}.$$
Làm trắng $W_X = (\Sigma_{XX}^{\text{raw}} + \epsilon_X I)^{-1/2}$, $W_T = (\Sigma_{TT}^{\text{raw}} + \epsilon_{\text{base}} I)^{-1/2}$, phân rã SVD $W_X \Sigma_{XT} W_T = V\operatorname{diag}(\rho)U^\top$ để chọn $r_{\text{cca}}$ đạt $99\%$ năng lượng: $G_{\text{cca}} = W_X V_{:, 1:r_{\text{cca}}}\operatorname{diag}(\rho_{1:r_{\text{cca}}})$.

Từ phân rã QR $G_{\text{cca}} = Q_{\text{can}} R$ và phép chiếu trực giao $P_\perp = I - Q_{\text{can}} Q_{\text{can}}^\top$, dựng ma trận phân tán liên lớp **sạch** (không cộng $10^{-4}\Sigma_W$ gây lọt hạng nhiễu):
$$\Sigma_B^{\text{clean}} = \frac{1}{\max(K - 1,\, 1)} \sum_{c=1}^{K} \frac{n_c}{\bar{n}} (\mu_c - \mu_{\text{global}})(\mu_c - \mu_{\text{global}})^\top.$$
Phân rã $P_\perp \Sigma_B^{\text{clean}} P_\perp$, chặt tối đa $\min(D_{\text{kept}} - r_{\text{cca}},\, K - 1)$ trục ($\lambda > 10^{-10}$), rồi lọc qua Spill Gate: giữ trục có $w_j = u_j^\top \Sigma_W u_j \ge v_{\text{can}} = \frac{1}{r_{\text{cca}}}\operatorname{tr}(Q_{\text{can}}^\top \Sigma_W Q_{\text{can}})$, chặn trần $r_\perp \le \min(300,\, N - K - r_{\text{cca}} - 1)$. Cân bằng thang đo và nhân suy giảm phổ ($\gamma = 0.35$):
$$c_{\text{scale}} = \sqrt{\frac{\overline{\rho_r^2}}{\overline{w_{\text{sel}}}}}, \qquad w_{\text{decay}, j} = \sqrt{\frac{w_{\text{raw}, j}}{\overline{w_{\text{raw}}}}}, \qquad G_{\text{full}} = \big[G_{\text{cca}},\; \gamma c_{\text{scale}} U_{\text{sel}} \operatorname{diag}(w_{\text{decay}})\big].$$

### 4.4. QDA Thống Nhất & Vận Chuyển Hiệp Phương Sai Bậc Thấp Kiểu Chan
Trong chế độ `hybrid` / `spatial_depth` (`cov_mode="lowrank"`), mỗi lớp lưu nhân tử bậc thấp $U_c \in \mathbb{R}^{D \times k_c}$ ($k_c \le 16$) gộp tuần tự theo cầu trung bình Chan (1983), trong khi toàn bộ $\Sigma_W$ và $\Sigma_{\text{pool}, z}$ dùng $G_{XX}$ chính xác; ở `preproj` (`cov_mode="exact"`), ma trận $S_{2,c}$ hoàn toàn chính xác. Hệ số co rút, Ridge, tâm cầu và điểm số QDA:
$$\alpha(\bar{n}) = \min\!\left(0.92,\; \max\!\left(0.65,\; 1.0 - 0.4\frac{\bar{n}}{\bar{n} + 100.0}\right)\right), \qquad \Sigma_c = (1 - \alpha) S_{c,z} + \alpha \Sigma_{\text{pool}, z} + 0.08 \frac{\operatorname{tr}(\cdot)}{r_{\text{tot}}} I,$$
$$\tilde{\mu}_c = \bar{\tau}\frac{\mu_c}{\|\mu_c\|_2}, \qquad s_{\text{vis}, c}(x) = -0.25 \log|\Sigma_c| - \frac{1}{2}(z(x) - \tilde{\mu}_{c,z})^\top \Sigma_c^{-1}(z(x) - \tilde{\mu}_{c,z}).$$

### 4.5. Trộn Logit Ngữ Nghĩa Với Cổng Liên Hợp (`text_logit_gate="joint"`)
Khớp ánh xạ Ridge từ tâm văn bản $T_c$ sang tâm thị giác $M_c$ với $\lambda_T = \frac{0.1}{K}\operatorname{tr}(G_T)$, ma trận mũ $H = G_T(G_T + \lambda_T I_K)^{-1}$, chiếu tâm dự đoán vào không gian canonical $\hat{p}_c = \operatorname{norm}((\hat{m}_c - \bar{x})G_{\text{cca}})$ và tính đồng thời hai cổng dạng đóng:
$$R^2_{\text{loo}} = \max\!\left(0,\; 1 - \frac{\|E_{\text{loo}}\|_F^2}{\|M_c\|_F^2}\right) \;\;(e_c^{\text{loo}} = \frac{m_c - \hat{m}_{c,\text{centered}}}{1 - H_{cc}}), \qquad m_{\text{ang}} = \operatorname{clip}\!\left(\frac{1 - \overline{\cos}_{\text{nn}}(\hat{P})}{1 - \overline{\cos}_{\text{all}}(\hat{P})},\; 0,\; 1\right).$$
Mặc định **`text_logit_gate="joint"`** nhân cả hai chỉ số điều kiện ($g = R^2_{\text{loo}} \cdot m_{\text{ang}}$; ngoài ra hỗ trợ `margin`, `loo`, `gmean`, `none`) để bảo vệ tối đa trên các tập fine-grained / OOD:
$$w_{\text{eff}} = 0.20 \cdot g \cdot \frac{100}{100 + \bar{n}}, \qquad \hat{s}(x) = \operatorname{znorm}\!\big(s_{\text{vis}}(x)\big) + w_{\text{eff}}\,\operatorname{znorm}\!\big(\operatorname{norm}(z_{\text{cca}}(x)) \hat{P}^\top\big).$$
