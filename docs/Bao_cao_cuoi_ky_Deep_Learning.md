# BÁO CÁO ĐỒ ÁN MÔN HỌC DEEP LEARNING (HỌC SÂU VÀ ỨNG DỤNG)

**Đề tài:** Nghiên cứu, Tối giản Kiến trúc và Cải tiến Mô hình Phân loại Rác Thải bằng Deep Learning (`EcoLite-MFFNet`) hướng tới Triển khai Thiết bị Biên  
**Tên tiếng Anh:** *EcoLite-MFFNet: Lightweight Multi-Scale Attention Network for Edge-Ready Waste Image Classification*  
**Nhóm thực hiện:** Nguyễn Xuân Duy Thắng (20235219) — Mai Quỳnh Hoa (20235082) — Phạm Thu Hà (20235070)  
**Giảng viên hướng dẫn:** PGS.TS. Phạm Văn Hải

---

## 1. Mô tả Bài toán

### 1.1. Bối cảnh thực tế
Tại các tòa nhà chung cư, khu dân cư và khuôn viên đô thị ở Việt Nam, việc phân loại rác tại nguồn giữa nhóm rác tái chế (chai nhựa, lon kim loại, giấy, bìa carton, thủy tinh) và rác thải sinh hoạt thông thường vẫn phụ thuộc chủ yếu vào ý thức người dân. Việc bỏ lẫn lộn nhiều loại rác làm tăng chi phí nhân công phân loại thủ công, gây mất vệ sinh môi trường và làm giảm tỷ lệ tái chế.

### 1.2. Phát biểu bài toán kỹ thuật
Nhằm hỗ trợ phân loại tự động qua camera đặt tại điểm thu gom rác chung cư hoặc thùng rác thông minh (Smart Bin), bài toán được phát biểu dưới dạng **Phân loại ảnh đa lớp (Multi-class Image Classification)** với 6 nhóm rác chuẩn:
- **Đầu vào (Input):** Một ảnh màu RGB chứa vật thể rác $\mathbf{I} \in \mathbb{R}^{H \times W \times 3}$, được chuẩn hóa về kích thước $224 \times 224 \times 3$ (cho bản triển khai chính) hoặc $96 \times 96 \times 3$ (cho thử nghiệm siêu nhẹ trên CPU).
- **Đầu ra (Output):** Nhãn dự đoán $\hat{y} \in \{\text{cardboard}, \text{glass}, \text{metal}, \text{paper}, \text{plastic}, \text{trash}\}$ kèm vector phân bố xác suất $\mathbf{p} \in [0, 1]^6$ và khuyến nghị thùng rác tương ứng.
- **Mục tiêu trọng tâm (theo định hướng của Giảng viên):** Không chỉ tối ưu độ chính xác (Accuracy), mà phải nghiên cứu sâu khía cạnh **tối giản mô hình (Model Efficiency / Edge AI)**: giảm số lượng tham số (Parameters), giảm dung lượng lưu trữ (MB) và tối ưu tốc độ suy luận trên CPU thường (Latency ms/ảnh) để mô hình chạy được trên phần cứng chi phí thấp không cần GPU rời.

### 1.3. Bộ dữ liệu sử dụng (`TrashNet`)
Nghiên cứu sử dụng bộ dữ liệu chuẩn quốc tế **TrashNet** (Gary Thung & Mindy Yang, Đại học Stanford, bản quyền MIT) gồm **2.527 ảnh** RGB thuộc 6 lớp:

| Lớp rác | Tiếng Việt | Số ảnh | Tỷ lệ (%) | Đặc điểm nhận diện & Thách thức |
| :--- | :--- | :---: | :---: | :--- |
| `paper` | Giấy | 594 | 23.51% | Có chữ in, độ phản xạ thấp |
| `glass` | Thủy tinh | 501 | 19.83% | Trong suốt, dễ phản xạ ánh sáng, dễ nhầm với nhựa |
| `plastic` | Nhựa | 482 | 19.07% | Chai/lọ trong suốt hoặc mờ, dễ nhầm với thủy tinh |
| `metal` | Kim loại | 410 | 16.22% | Vỏ lon có ánh kim phản chiếu mạnh |
| `cardboard` | Bìa carton | 403 | 15.95% | Kết cấu màu nâu và nếp gấp rõ ràng |
| `trash` | Rác hỗn hợp | 137 | 5.42% | **Lớp thiểu số**, ít hơn 4.3 lần so với `paper` (gây mất cân bằng lớp) |

Toàn bộ dữ liệu được chia theo phương pháp **phân tầng (Stratified Split)** giữ nguyên tỷ lệ các lớp (seed `42`): **70% Train (1.768 ảnh)** — **15% Validation (379 ảnh)** — **15% Test độc lập (380 ảnh)**.

---

## 2. Tổng quan Các Nghiên cứu Hiện nay (Related Works)

Nhóm đã khảo sát, đọc sâu và đối chứng trực tiếp với **3 công trình nghiên cứu tiêu biểu**:

1. **Nghiên cứu 1 — Chuẩn đối sánh Edge AI & Cross-Domain (IEEE Xplore):** *Sawsan M. Mahmoud & Mohammed A. M. Abdullah*, *"Evaluating Deep Learning Architectures for Waste Image Classification: From Cross-Domain Training to Edge Deployment"*.
   - **Đóng góp:** Đối sánh 3 kiến trúc phổ biến (`ResNet-50`, `MobileNetV2`, `EfficientNet-B0`) trên `TrashNet` (ảnh phòng lab nền trắng), `TACO` (ảnh ngoài đời thực) và tập kết hợp `Combined (T+A)`. Triển khai thực tế `EfficientNet-B0` dạng TensorFlow Lite (`15.92 MB`) lên mạch **Raspberry Pi 4 + Pi Camera** đạt `90.72%` Accuracy với độ trễ `304.7 ms/ảnh` (`~3.28 FPS`).
   - **Khoảng trống:** Chỉ dùng các backbone chuẩn chưa có khối trích xuất đặc trưng đa tỷ lệ (multi-scale) hay cơ chế chú ý chuyên biệt cho vật liệu trong suốt.

2. **Nghiên cứu 2 — Baseline mới nhất 2025–2026 về Tối giản & Đa tỷ lệ (CONF-SPML 2026 / ICAW 2025):** *Mingzhe Dai (Đại học Sơn Đông)*, *"MFF-MobileNetV2: Garbage Image Classification Based on Multi-scale Feature Fusion"*.
   - **Đóng góp:** Sử dụng `MobileNetV2` làm backbone (`1280` kênh), nén xuống `256` kênh bằng `1×1 Conv`, sau đó đưa qua **3 nhánh tích chập giãn nở chuẩn (`Standard 3×3 Dilated Conv`)** với tỷ lệ giãn $d \in \{1, 2, 3\}$ để bắt chi tiết cục bộ lẫn hình dáng tổng thể, ghép thành `768` kênh rồi lọc qua khối chú ý kênh **`SENet`**. Kết hợp tăng cường dữ liệu **`Random Erasing`** mô phỏng rác bị bẩn/che khuất.
   - **Hạn chế được nhóm phát hiện để cải tiến:**
     - *Bùng nổ tham số ở khối MFF:* Việc dùng 3 lớp tích chập giãn nở **tiêu chuẩn** $3\times 3$ (`256 -> 256`) tốn tới $3 \times (256 \times 256 \times 9) \approx 1.77\text{ triệu}$ tham số chỉ riêng ở 3 nhánh giãn nở, làm tổng kích thước mô hình phình lên `4.40M` tham số (`17.05 – 17.12 MB`).
     - *Hạn chế của `SENet`:* Chỉ dùng `Global Average Pooling` để nén không gian nên làm mờ các đốm phản xạ ánh sáng mạnh (specular highlights) — tín hiệu then chốt giúp tách biệt vật liệu trong suốt/ánh kim — và không có nhánh chú ý không gian để loại nhiễu nền.

3. **Nghiên cứu 3 — Phân tích lỗi vật liệu & Đa vật thể (Stanford University CS230):** *Hrushikesh N. Kulkarni & Nandini K. S. Raman*, *"Waste Object Detection and Classification"*.
   - **Đóng góp:** Chỉ ra hai lớp dễ nhận diện nhất là `cardboard` và `paper` (nhờ kết cấu màu nâu và chữ in), trong khi hai lớp hay bị nhầm lẫn nhất là **`plastic` và `glass`** do cùng tính chất trong suốt. Đồng thời đề xuất kỹ thuật ghép 4 ảnh đơn thành lưới 2×2 (**4-Quadrant Collage**) để kiểm thử nhận diện nhiều vật thể rác trong cùng khung hình.

---

## 3. Kiến trúc Hệ thống & Mô hình Đề xuất `EcoLite-MFFNet`

Để giải quyết trực tiếp 2 hạn chế của bài báo 2026 (`MFF-MobileNetV2`) và bài toán nhầm lẫn `plastic <-> glass` (Stanford CS230), nhóm đề xuất kiến trúc **`EcoLite-MFFNet`**.

### 3.1. Sơ đồ khối tổng thể (Từ dữ liệu đầu vào đến kết quả đầu ra)

```mermaid
flowchart LR
    A["1. Ảnh RGB đầu vào<br/>(Resize 224×224×3)"] --> B["2. Tiền xử lý & Tăng cường<br/>Normalize ImageNet<br/>Flip, Rotate 15°, ColorJitter<br/>Random Erasing & CutMix"]
    B --> C["3. Backbone MobileNetV2<br/>(Inverted Residuals + ReLU6)<br/>Output: 1280 × 7 × 7"]
    C --> D["4. Nén kênh 1×1 Conv<br/>+ BN + ReLU6<br/>Output: 256 × 7 × 7"]
    D --> E1["Nhánh d=1<br/>DW-Dilated 3×3"]
    D --> E2["Nhánh d=2<br/>DW-Dilated 3×3"]
    D --> E3["Nhánh d=3<br/>DW-Dilated 3×3"]
    E1 --> F["5. Concat (768×7×7)<br/>+ Pointwise 1×1 (256×7×7)"]
    E2 --> F
    E3 --> F
    F --> G["6. Dual-Pool Channel Attn<br/>(AvgPool + MaxPool -> MLP -> Sigmoid)<br/>+ Spatial Attn (7×7 Conv -> Sigmoid)"]
    D -.->|"Residual Skip (+)"| H["7. Cộng phần dư<br/>F_comp + Attn(MFF)"]
    G --> H
    H --> I["8. Classifier<br/>GAP (256) -> Dropout(0.3)<br/>Linear(256→6) -> Softmax"]
```

### 3.2. Chi tiết từng tầng xử lý, kích thước Tensor và Hàm kích hoạt

| Giai đoạn / Lớp | Chi tiết cấu trúc | Kích thước Đầu vào | Kích thước Đầu ra | Hàm kích hoạt (Activation) | Vai trò kỹ thuật |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Input & Preprocessing** | Resize `224×224`, chuẩn hóa `mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]` | `H × W × 3` | `3 × 224 × 224` | — | Đưa ảnh về cùng miền phân bố với trọng số Pretrained ImageNet |
| **Backbone (`MobileNetV2`)** | Stem `Conv2d(3→32, s=2)` + 17 khối `Inverted Residual` (Expand `1×1` → Depthwise `3×3` → Project `1×1`) | `3 × 224 × 224` | `1280 × 7 × 7` | **`ReLU6`** | Trích xuất đặc trưng cạnh, bề mặt và hình dáng với chi phí tính toán thấp |
| **Feature Compression** | `Conv2d(1280→256, k=1)` + `BatchNorm2d` | `1280 × 7 × 7` | `256 × 7 × 7` | **`ReLU6`** | Giảm chiều kênh 5 lần để giảm mạnh chi phí tính cho khối đa tỷ lệ |
| **DS-MFF (Cải tiến 1)** | 3 nhánh song song **Depthwise Dilated Conv** (`groups=256`, $k=3\times 3$, $d=1,2,3$) + `Concat` (`768`) + **Pointwise `1×1` (`768→256`)** | `256 × 7 × 7` | `256 × 7 × 7` | **`ReLU6`** | Mở rộng trường nhìn đa tỷ lệ ($3\times 3$, $5\times 5$, $7\times 7$) mà tiết kiệm tham số |
| **Dual-Pool Channel Attn (Cải tiến 2a)** | `AdaptiveAvgPool2d(1)` + `AdaptiveMaxPool2d(1)` → MLP dùng chung (`256→32→256`) | `256 × 7 × 7` | Trọng số kênh `256 × 1 × 1` | **`ReLU`** (ẩn) & **`Sigmoid`** (ra) | Kết hợp thông tin nền (`Avg`) và điểm phản xạ sáng trên nhựa/thủy tinh (`Max`) |
| **Spatial Attention (Cải tiến 2b)** | Ghép `Mean` & `Max` theo kênh (`2 × 7 × 7`) → `Conv2d(2→1, k=7, p=3)` | `256 × 7 × 7` | Bản đồ không gian `1 × 7 × 7` | **`Sigmoid`** | Khóa trọng tâm vào vùng có vật thể rác, làm mờ nền nhiễu |
| **Residual Skip Fusion** | Cộng trực tiếp đặc trưng nén trước MFF (`f + attn_out`) | `256 × 7 × 7` | `256 × 7 × 7` | — | Giữ nguyên đặc trưng gốc, ổn định lan truyền ngược |
| **Classification Head** | `AdaptiveAvgPool2d(1)` → `Flatten` → `Dropout(0.3)` → `Linear(256→6)` | `256 × 7 × 7` | `6` (logits → probs) | **`Softmax`** | Chuyển điểm số thành xác suất phân loại cho 6 lớp rác |

### 3.3. Quy trình Tiền xử lý, Augmentation & Huấn luyện (`Two-Phase Fine-Tuning`)
- **Tăng cường dữ liệu (chỉ áp dụng trên tập Train):** `RandomHorizontalFlip`, `RandomVerticalFlip (p=0.2)`, `RandomRotation (15°)`, `ColorJitter`, `RandomErasing (p=0.35)` (học từ Bài báo 2), và **`CutMix (p=0.3, α=0.4)`** (cắt ghép hai ảnh và trộn nhãn theo tỷ lệ diện tích).
- **Chiến lược huấn luyện 2 pha (18 Epochs trên Colab T4 GPU):**
  - *Pha 1 (3 Epochs đầu — Warm-up Head):* Đóng băng (`freeze`) toàn bộ trọng số `MobileNetV2` backbone, chỉ huấn luyện phần đầu `DS-MFF + Attention + Head` với `AdamW (lr=1e-3)` để tránh phá vỡ trọng số ImageNet ban đầu.
  - *Pha 2 (15 Epochs sau — Full Fine-Tuning):* Mở khóa toàn bộ mạng, tinh chỉnh đồng bộ với `AdamW (lr=3e-4, weight_decay=1e-4)` và lịch giảm tốc độ học **`CosineAnnealingLR`** (`eta_min=1e-6`).

---

## 4. Phương pháp Đánh giá, Công thức Toán học & Kết quả So sánh với Baseline 2026

### 4.1. Các công thức Toán học cốt lõi

1. **Hàm mất mát cân bằng lớp kết hợp làm mượt nhãn (Class-Weighted Cross-Entropy with Label Smoothing):**
   Để khắc phục tình trạng lớp `trash` chỉ chiếm `5.42%` dữ liệu và chống hiện tượng mô hình quá tự tin (overconfidence):
   $$w_c = \sqrt{\frac{N}{K \cdot N_c}}, \qquad \mathbf{w} = [1.02,\ 0.92,\ 1.01,\ 0.84,\ 0.94,\ 1.75]$$
   $$\mathcal{L} = -\sum_{c=1}^{K} w_c \cdot \tilde{y}_c \log(\hat{p}_c), \quad \text{với } \tilde{y}_c = (1 - \varepsilon) y_c + \frac{\varepsilon}{K},\ \varepsilon = 0.06$$
   trong đó $N = 1.768$ là số ảnh train, $K = 6$ là số lớp, $N_c$ là số ảnh thuộc lớp $c$, và $\hat{p}_c = \text{Softmax}(z_c) = \frac{e^{z_c}}{\sum_{j=1}^K e^{z_j}}$.

2. **Chứng minh toán học mức độ giảm tham số của `DS-MFF` (so với Bài báo 2026):**
   Với $C = 256$ kênh và kích thước nhân $k = 3$:
   - *Bài báo 2026 (3 nhánh Standard Dilated Conv `256 → 256`):*
     $$\text{Params}_{\text{MFF-2026}} = 3 \times (C \times C \times k^2) + \text{BN} = 3 \times (256 \times 256 \times 9) + 1{,}536 = \mathbf{1{,}771{,}008\text{ tham số}}$$
   - *Mô hình đề xuất `EcoLite-MFFNet` (3 nhánh Depthwise Dilated + `1×1` Pointwise Fusion `768 → 256`):*
     $$\text{Params}_{\text{DS-MFF}} = 3 \times (C \times k^2) + (3C \times C \times 1^2) + \text{BN} = 6{,}912 + 196{,}608 + 2{,}048 = \mathbf{205{,}568\text{ tham số}}$$
   $\Rightarrow$ Khối đa tỷ lệ giảm tới **8.6 lần số tham số** (riêng phần tích chập không gian giãn nở giảm **256 lần**), kéo tổng tham số toàn mạng từ `4.40M` xuống còn **`2.78M`**!

3. **Trường nhìn hiệu dụng (Effective Receptive Field) của Dilated Convolution:**
   $$RF_d = k + (k - 1)(d - 1)$$
   Với $k = 3$ và $d \in \{1, 2, 3\}$, ba nhánh song song thu nhận đồng thời vùng nhìn $3\times 3$, $5\times 5$, và $7\times 7$ trên bản đồ đặc trưng $7\times 7$.

4. **Các chỉ số đánh giá Chất lượng phân loại & Hiệu năng biên:**
   $$\text{Accuracy} = \frac{\sum_{c=1}^{K} TP_c}{\sum_{c=1}^{K} (TP_c + FN_c)}, \qquad \text{Precision}_c = \frac{TP_c}{TP_c + FP_c}, \qquad \text{Recall}_c = \frac{TP_c}{TP_c + FN_c}$$
   $$F_{1,c} = \frac{2 \cdot \text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}, \qquad \text{Macro-F1} = \frac{1}{K}\sum_{c=1}^{K} F_{1,c}$$
   Trong đó **Macro-F1** là chỉ số công bằng nhất khi dữ liệu mất cân bằng vì nó cho lớp ít mẫu (`trash`) trọng số ngang hàng với lớp nhiều mẫu (`paper`).

### 4.2. Bảng 1 — Kết quả đối sánh chính trên Google Colab T4 GPU (`224×224`, ImageNet Pretrained)

Tất cả 5 mô hình được huấn luyện và đánh giá trên **cùng một tập chia Stratified 70/15/15** (`Train: 1.768`, `Val: 379`, `Test: 380` ảnh độc lập):

| Mô hình | Tham số (M) | Dung lượng (MB) | Val Acc (%) | Test Acc (%) | Macro F1 | Plastic F1 | Glass F1 | Trash Recall | CPU Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Paper1_ResNet50` *(IEEE)* | 23.52M | 90.03 MB | **95.25%** | **95.00%** | **0.9530** | **0.9241** | **0.9517** | **100%** | 136.5 ms |
| `Paper1_MobileNetV2` *(IEEE)* | **2.23M** | **8.75 MB** | 93.93% | 92.37% | 0.9213 | 0.8993 | 0.9379 | 90% | 29.2 ms |
| `Paper1_EfficientNetB0` *(IEEE)* | 4.02M | 15.61 MB | 94.46% | 93.68% | 0.9333 | 0.9155 | 0.9459 | **95%** | 43.9 ms |
| **`Paper2_MFF_MobileNetV2`** *(Baseline 2026)* | 4.40M | 17.05 MB | 93.67% | 90.79% | 0.9103 | 0.8382 | 0.8875 | 85% | 27.9 ms |
| **`Proposed_EcoLite_MFFNet` (Nhóm)** | **2.78M** | **10.85 MB** *(Edge .pt: 11.23)* | **94.99%** | **92.89%** | **0.9288** | **0.9000** | **0.9342** | **95%** | **26.1 ms** |

![So sánh Confusion Matrix giữa Paper2 MFF-MobileNetV2 và Proposed EcoLite-MFFNet](figures/confusion_matrix_colab.png)

**Phân tích kết quả đối sánh:**
1. **Vượt trội hoàn toàn bài Baseline mới nhất 2026 (`Paper2_MFF_MobileNetV2`):**
   - **Gọn nhẹ hơn:** Giảm **36.8% tham số** (`2.78M` so với `4.40M`) và giảm **36.4% dung lượng** (`10.85 MB` so với `17.05 MB`).
   - **Chính xác cao hơn:** Val Acc tăng **`+1.32%`** (`94.99%` vs `93.67%`), Test Acc tăng **`+2.10%`** (`92.89%` vs `90.79%`), Macro F1 tăng **`+0.0185`** (`0.9288` vs `0.9103`).
   - **Giải quyết đúng điểm yếu `plastic` / `glass` / `trash`:** Như quan sát trên ma trận nhầm lẫn, F1 của `plastic` tăng vọt **`+6.18%`** (`0.8382` $\to$ **`0.9000`**), F1 của `glass` tăng **`+4.67%`** (`0.8875` $\to$ **`0.9342`**), và Recall của lớp ít mẫu `trash` tăng **`+10%`** (`85%` $\to$ **`95%`**).
   - **Tốc độ CPU nhanh nhất:** Chỉ **`26.1 ms/ảnh`** (`~38.3 FPS` trên CPU thường), nhanh hơn cả `Paper2_MFF_MobileNetV2` (`27.9 ms`), `MobileNetV2` (`29.2 ms`), `EfficientNet-B0` (`43.9 ms` — nhanh hơn **1.68 lần**), và nhanh gấp **5.23 lần** `ResNet-50` (`136.5 ms`).
2. **Đánh đổi so với mạng nặng `ResNet-50` và `EfficientNet-B0`:**
   - `ResNet-50` đạt Test Acc cao hơn `2.11%` (`95.00%`), nhưng nặng gấp **8.3 lần** (`90.03 MB`) và chậm gấp **5.23 lần** trên CPU (`136.5 ms`), không phù hợp với phần cứng camera biên.
   - `EcoLite-MFFNet` đạt Val Acc (`94.99%`) nhỉnh hơn `EfficientNet-B0` (`94.46%`), nhẹ hơn gần `5 MB` và nhanh hơn `1.68×` trên CPU, đổi lại Test Acc chỉ kém `0.79%`.

### 4.3. Bảng 2 — Thực nghiệm bổ trợ Ablation thuần CPU (`96×96`, Train từ đầu + Static INT8)

Để kiểm chứng hiệu quả kiến trúc thuần túy khi không phụ thuộc trọng số Pretrained ImageNet và đánh giá kỹ thuật nén lượng tử hóa **Post-Training Static INT8**, nhóm chạy thêm thực nghiệm trên CPU máy cá nhân (`22 Epochs`):

| Mô hình (`96×96` From Scratch) | Tham số | Dung lượng | Val Acc | Test Acc | Macro F1 | CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BaselineCNN` | 204,750 | 811.8 KB | 72.56% | 66.58% | 0.6425 | **2.15 ms** |
| `MobileNetV2Lite` (`width=0.5`) | **84,230** | **401.4 KB** | **73.61%** | 66.05% | 0.6495 | 3.72 ms |
| `PaperMFFMobileNetV2` (`width=0.5`) | 598,454 | 2,421.5 KB | 70.45% | 66.05% | 0.6429 | 4.71 ms |
| **`EcoLiteMFFNet` (Ours - FP32)** | **186,920** | **819.5 KB** | 71.50% | **66.84%** | **0.6527** | 5.26 ms |
| `EcoLite-MFFNet (Static INT8)` | 186,920 | **406.4 KB** | 68.34% | 65.00% | 0.6388 | 7.24 ms |

Kết quả cho thấy ngay cả khi train từ đầu ở độ phân giải nhỏ, `EcoLiteMFFNet` vẫn đạt Test Acc (`66.84%`) và Macro F1 (`0.6527`) cao nhất, giảm **27.3%** lỗi nhầm lẫn giữa `plastic` và `glass` so với `PaperMFFMobileNetV2` (`33` ca xuống `24` ca), và bản nén Static INT8 giảm tiếp 50.4% dung lượng xuống còn **`406.4 KB`**.

---


### Đánh giá bổ sung trên CPU với ResSeMoAdapted

Nhóm đối chiếu hai checkpoint trên cùng 380 ảnh test TrashNet 224×224, chia phân tầng với seed 42. [ResSeMo (2026)](https://pmc.ncbi.nlm.nih.gov/articles/PMC13172449/) báo cáo 91,3% theo quy trình riêng. Bản điều chỉnh của nhóm dùng MobileNetV3 Large chuẩn torchvision, SE sau stage thứ ba của ResNeXt và phép ghép 1.984 → 256 kênh.

| Mô hình | Đúng | Accuracy | Macro F1 | Plastic F1 | Glass F1 | Trash Recall | ms/ảnh |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResSeMoAdapted | 351/380 | 92.37% | 0.9267 | 0.8951 | 0.9189 | 90% | 89.48 |
| EcoLite TorchScript | 353/380 | 92.89% | 0.9288 | 0.9000 | 0.9342 | 95% | 24.21 |

ResSeMoAdapted có 12.048.822 tham số (46,40 MiB cho state_dict). Nhóm giữ cố định hai backbone ImageNet và huấn luyện 641.862 tham số của SE, lớp ghép và đầu phân loại trong 18 epoch bằng AdamW (lr 0,001, weight decay 0,0001), weighted cross entropy, không tăng cường ảnh. Epoch 17 đạt validation cao nhất (349/379). EcoLite dùng checkpoint đã tinh chỉnh toàn mạng. Chênh lệch hai ảnh đúng chưa đủ để kết luận kiến trúc nào tốt hơn.

Thời gian đo trên CPU cục bộ với 4 luồng, batch 1, đầu vào channels-last, 5 lượt làm nóng và 30 lượt đo, bỏ qua đọc và tiền xử lý ảnh. ResSeMo chạy PyTorch eager, EcoLite chạy TorchScript. Tốc độ phản ánh hai cách triển khai này và cần được đọc riêng với bảng Colab.

## 5. Case Study & Đóng gói Demo

### 5.1. Case Study 1 — Kiểm thử trên bộ dữ liệu mở TrashNet & Đa vật thể `4-Quadrant Collage`
Kế thừa ý tưởng của Bài báo 3 (Stanford CS230), nhóm thử nghiệm ghép ngẫu nhiên 4 mẫu rác khác nhau từ tập Test độc lập của TrashNet thành một khung hình `448×448` gồm 4 góc phần tư (`4-Quadrant Collage`) mô phỏng camera nhìn thấy nhiều rác cùng lúc. Kết quả suy luận thực tế trên `Proposed_EcoLite_MFFNet`:

![Kết quả suy luận 4-Quadrant Collage của EcoLite-MFFNet](figures/four_quadrant_collage_colab.png)

Mô hình nhận diện chính xác cả 4/4 vật thể trong 1 lượt quét (`paper` 97.6%, `glass` 99.6%, `metal` 99.7%, `glass` 98.4%).

### 5.2. Đóng gói tích hợp App Demo
Mô hình cuối cùng được xuất sang định dạng **TorchScript (`models/colab_gpu/Proposed_EcoLite_MFFNet_Edge.pt`, `11.23 MB`)** để chạy độc lập trên CPU bằng PyTorch thuần (không cần `torchvision`), cho phép module App Demo của nhóm nạp trực tiếp (`torch.jit.load`) và phân loại mỗi ảnh trong `~26.1 ms` (chi tiết tích hợp được mô tả trong `HANDOFF_APP_DEMO.md`).

---

## 6. Kết luận, Hạn chế & Hướng phát triển

- **Kết luận:** Nhóm đã thiết kế thành công kiến trúc **`EcoLite-MFFNet`**, giải quyết hiệu quả bài toán đánh đổi giữa độ chính xác và độ gọn nhẹ. Trên tập chuẩn TrashNet, mô hình vượt trội hoàn toàn bài báo nền tảng mới nhất **MFF-MobileNetV2 (CONF-SPML 2026)** trên cả độ chính xác (`92.89%` vs `90.79%` Test Acc), chất lượng phân biệt vật liệu trong suốt (`Plastic F1 +6.18%`, `Glass F1 +4.67%`), kích thước (`10.85 MB` vs `17.05 MB`) lẫn tốc độ suy luận CPU (`26.1 ms`).
- **Hạn chế:** Bộ dữ liệu huấn luyện `TrashNet` được chụp trên nền trắng trơn với 1 vật thể mỗi ảnh; khi triển khai ở môi trường chung cư thật (nền xi măng, ánh sáng yếu, nhiều rác chồng chéo), mô hình có thể bị ảnh hưởng bởi sự sai lệch miền dữ liệu (Domain Shift).
- **Hướng phát triển:** Thu thập 100–200 ảnh rác thực tế tại khu thu gom chung cư Việt Nam để huấn luyện liên miền **Cross-Domain (`TrashNet + Real-world`)** theo hướng dẫn của Bài báo 1 IEEE, và chuyển đổi toàn bộ sang **Full Static INT8 (`~2.8 MB`)** trên ONNX Runtime / TFLite để chạy trên thiết bị nhúng giá rẻ như Raspberry Pi hoặc ESP32-S3.

### Tài liệu tham khảo
1. M. Dai, *"MFF-MobileNetV2: Garbage Image Classification Based on Multi-scale Feature Fusion"*, Proceedings of CONF-SPML 2026 / Neural Computing and Applications Workshop, DOI: `10.54254/2755-2721/2026.TJ30292`.
2. S. M. Mahmoud & M. A. M. Abdullah, *"Evaluating Deep Learning Architectures for Waste Image Classification: From Cross-Domain Training to Edge Deployment"*, IEEE Xplore.
3. H. N. Kulkarni & N. K. S. Raman, *"Waste Object Detection and Classification"*, Stanford University CS230 Project Report.
4. G. Thung & M. Yang, *"TrashNet: Classification of Trash for Recyclability Status"*, Stanford University CS229, 2016.
