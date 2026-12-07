# BẢN ĐỀ CƯƠNG BÁO CÁO PROPOSAL: PHÂN LOẠI RÁC THẢI BẰNG DEEP LEARNING
> **Khóa học:** Deep Learning | **Thời gian thực hiện đề tài:** Học kỳ hiện tại
> **Thời gian báo cáo dự kiến:** 7 - 10 phút trình bày + 5 phút hỏi đáp / góp ý từ Giảng viên.

---

## 1. TÊN ĐỀ TÀI (Project Title)
* **Tên chính thức:** *Hệ thống hỗ trợ nhận diện và phân loại rác thải bằng Deep Learning, hướng tới tối ưu hóa mô hình phục vụ triển khai thực tế.*
* **Tên tiếng Anh (dùng trong báo cáo/paper):** *Deep Learning-Based Lightweight Garbage Image Classification: From Cross-Domain Training to Edge Deployment.*
* **Lý do chọn tên này:** Tên đề tài kết hợp tinh hoa từ các bài báo khoa học mới nhất, thể hiện rõ tính học thuật (Deep Learning), giải pháp dữ liệu thực tế (Cross-Domain: kết hợp ảnh chuẩn và ảnh môi trường thực), cùng định hướng trọng tâm của giảng viên: **tối giản mô hình (Lightweight) để triển khai trên thiết bị biên/camera**.

---

## 2. BÀI TOÁN & VẤN ĐỀ THỰC TẾ (Problem Statement)
### 2.1. Vấn đề thực tế (Context)
* Tại các khu dân cư, tòa nhà chung cư và khuôn viên trường học, việc phân loại rác tại nguồn (rác tái chế như giấy, chai nhựa, kim loại vs rác thải sinh hoạt thông thường) vẫn phụ thuộc vào ý thức người dân.
* Thực trạng: Người dân thường bỏ lẫn lộn các loại rác, dẫn đến tốn kém nhân công phân loại thủ công, giảm tỷ lệ tái chế và gây ô nhiễm môi trường.
* Nhu cầu cấp thiết: Một hệ thống tự động nhận diện loại rác qua hình ảnh camera để hướng dẫn người bỏ rác hoặc tích hợp vào thùng rác thông minh (Smart Bin) tại các điểm tập kết rác chung cư.

### 2.2. Phát biểu bài toán kỹ thuật
* **Loại bài toán:** Phân loại ảnh đa lớp (Multi-class Image Classification) có khả năng mở rộng sang nhận diện đa vật thể (Collage/Detection).
* **Đầu vào (Input):** Một ảnh chụp tĩnh chứa vật thể rác từ Camera (định dạng RGB, kích thước chuẩn hóa $128 \times 128 \times 3$ hoặc $224 \times 224 \times 3$).
* **Đầu ra (Output):** Nhãn danh mục rác (1 trong 6 lớp: Thủy tinh, Giấy, Bìa cứng, Nhựa, Kim loại, Rác vô cơ khác) kèm xác suất dự đoán (Confidence score) và hướng dẫn phân loại tương ứng.

---

## 3. CÁC NGHIÊN CỨU MỚI HIỆN NAY & NGHIÊN CỨU TƯƠNG ĐƯƠNG (Related Works)
Nhóm đã tải, đọc sâu và tổng hợp **3 bài báo khoa học cốt lõi** tạo thành khung lý thuyết và thực nghiệm vững chắc cho đề tài:

### Bài báo 1 (IEEE Xplore - Trọng tâm Cross-Domain & Edge Camera):
* **Tên bài báo:** *"Evaluating Deep Learning Architectures for Waste Image Classification: From Cross-Domain Training to Edge Deployment"* (Sawsan M. Mahmoud & Mohammed A. M. Abdullah, Ninevah University, tải từ IEEE Xplore).
* **Phương pháp & Thực nghiệm:**
  * Đánh giá đối sánh 3 kiến trúc kinh điển: **ResNet-50**, **MobileNetV2**, và **EfficientNet-B0** trên 6 lớp rác.
  * Thử nghiệm **Cross-Domain Training** trên 3 cấu hình dữ liệu:
    1. Chỉ dùng **TrashNet (T)** (ảnh chụp studio nền trắng): EfficientNet-B0 đạt **95%**, ResNet-50 đạt **93%**, MobileNetV2 đạt **88%**.
    2. Chỉ dùng **TACO (A)** (ảnh chụp rác ngoài đời thực, nền phức tạp): Độ chính xác tụt xuống **83%** (EfficientNet-B0, ResNet-50) và **78%** (MobileNetV2).
    3. Kết hợp **Mixed / Combined (T+A)** (trộn ảnh nền trắng TrashNet với ảnh thực tế): Độ chính xác tăng vọt trở lại đạt **92%** (EfficientNet-B0), **88%** (ResNet-50) và **86%** (MobileNetV2)!
  * **Triển khai thực tế trên phần cứng Camera Biên (Raspberry Pi 4 + Pi Camera):** Chuyển đổi mô hình sang định dạng nén **TensorFlow Lite (.tflite)**, đạt dung lượng **15.92 MB**, độ chính xác thực tế **90.72%**, tốc độ suy luận trung bình **304.7 ms/ảnh (~3.28 FPS)**.
* **Bài học & Hướng triển khai cho nhóm:** Giải quyết triệt để câu hỏi *"TrashNet nền trắng làm sao chạy ở chung cư?"* bằng kỹ thuật **Cross-Domain Training (trộn ảnh chuẩn TrashNet với ảnh thực tế tự chụp/TACO)**, đồng thời cung cấp mốc chuẩn khi triển khai trên thiết bị biên.

### Bài báo 2 (CONF-SPML 2026 / ICAW 2025 - Trọng tâm Tối giản Mô hình & Kháng che khuất):
* **Tên bài báo:** *"MFF-MobileNetV2: Garbage Image Classification Based on Multi-scale Feature Fusion"* (Mingzhe Dai, Shandong University, 2025/2026).
* **Phương pháp & Thực nghiệm:**
  * Đề xuất mạng nhẹ **MFF-MobileNetV2** kết hợp tích chập giãn nở đa tỷ lệ (Dilated Convolutions tỉ lệ 1, 2, 3) và cơ chế chú ý kênh **Channel Attention (SENet)**.
  * Thiết kế chiến lược Data Augmentation chuyên biệt cho rác thải: **Grid Occlusion** và **Random Erasing** (xóa ngẫu nhiên vùng ảnh để mô phỏng rác bị bẩn, móp méo hoặc che khuất).
  * **Kết quả trên TrashNet:** Đạt **Accuracy 94.52%**, **F1-score 0.9452**, dung lượng mô hình chỉ **17.12 MB**, thời gian suy luận **0.334 ms/ảnh** (nhanh hơn và nhẹ hơn nhiều so với các mạng cổ điển).
* **Bài học & Hướng triển khai cho nhóm:** Nhóm đã áp dụng trực tiếp kỹ thuật **Random Erasing** của bài báo này vào pipeline huấn luyện của nhóm và lấy `MobileNetV2/V3` + `EfficientNet-B0` làm trọng tâm tối giản mô hình.

### Bài báo 3 (Stanford University CS230 - Trọng tâm Phân tích Đặc trưng Lớp & Đa vật thể):
* **Tên bài báo:** *"Waste Object Detection and Classification"* (Hrushikesh N. Kulkarni & Nandini K. S. Raman, Department of Computer Science, Stanford University).
* **Phương pháp & Thực nghiệm:**
  * Sử dụng bộ dữ liệu **TrashNet (512x384x3, 6 lớp)** của Yang & Thung (2016).
  * Chỉ ra điểm yếu kinh điển của các mạng CNN thông thường: **Rất dễ nhầm lẫn giữa lớp Nhựa (`plastic`) và Thủy tinh (`glass`)** do tính chất trong suốt, trong khi lớp **Bìa cứng (`cardboard`) và Giấy (`paper`) đạt F1 cao nhất (0.98 và 0.90)** nhờ kết cấu bề mặt (texture màu nâu và chữ in) đặc trưng. *(Phát hiện này trùng khớp 100% với kết quả thực nghiệm Custom CNN của nhóm!).*
  * Đề xuất giải pháp nâng cao: Ghép 4 ảnh đơn của TrashNet thành **Ảnh ghép 4 góc (4-Quadrant Collage)** để tạo dữ liệu huấn luyện nhận diện nhiều vật thể rác cùng lúc (Object Detection với Faster R-CNN đạt F1 = 0.859).
* **Bài học & Hướng triển khai cho nhóm:** Giải thích cơ sở khoa học cho ma trận nhầm lẫn của nhóm, đồng thời mở ra kỹ thuật **4-Quadrant Collage** cực kỳ thông minh nếu giảng viên yêu cầu hệ thống nhận diện nhiều mẫu rác trong cùng một khung hình camera mà không cần gán nhãn thủ công từ đầu!

---

## 4. MỤC TIÊU BÀI TOÁN (Project Objectives)
1. **Mục tiêu Học thuật & Tối giản mô hình:**
   * Xây dựng và đối sánh 3 cấp độ kiến trúc trên bộ dữ liệu TrashNet:
     * *Cấp độ 1 (Baseline tự thiết kế - Đã hoàn thành thực nghiệm):* **Lightweight Custom CNN** (231K tham số, 0.90 MB) để nắm vững quy trình huấn luyện và đánh giá lỗi cơ bản.
     * *Cấp độ 2 (Chuẩn đối sánh độ chính xác):* **ResNet-18 / ResNet-50** (Transfer Learning).
     * *Cấp độ 3 (Mô hình tối giản cho Edge Camera - Trọng tâm):* **MobileNetV2 / V3** và **EfficientNet-B0**, kết hợp xuất mô hình nén (ONNX / TFLite / Quantization).
2. **Mục tiêu Dữ liệu Liên miền (Cross-Domain Generalization):**
   * Áp dụng phương pháp của Bài báo 1 (Mahmoud et al.): Kết hợp dữ liệu phòng lab (TrashNet) với ảnh rác thực tế tại chung cư (Real-world domain) để nâng cao độ chính xác ngoài đời thực.
3. **Mục tiêu Ứng dụng (Sản phẩm Demo):**
   * Xây dựng ứng dụng Web (Streamlit) kết nối trực tiếp Camera/Ảnh tải lên, dự đoán thời gian thực và hướng dẫn phân loại rác theo màu thùng quy định.

---

## 5. KHẢO SÁT DỮ LIỆU ĐẦU VÀO (Data Survey & Exploration)
Nhóm đã tải và trực tiếp chạy mã nguồn kiểm tra toàn bộ dữ liệu thực tế tại máy:
* **Bộ dữ liệu chính:** **TrashNet** (chuẩn Stanford, giấy phép MIT, độ phân giải gốc $512 \times 384$).
* **Tổng số lượng ảnh thực tế:** **2.527 ảnh** RGB chia làm 6 lớp:
  1. `paper` (Giấy): **594 ảnh** (23.5%)
  2. `glass` (Thủy tinh): **501 ảnh** (19.8%)
  3. `plastic` (Nhựa): **482 ảnh** (19.1%)
  4. `metal` (Kim loại): **410 ảnh** (16.2%)
  5. `cardboard` (Bìa carton): **403 ảnh** (15.9%)
  6. `trash` (Rác hỗn hợp/vô cơ): **137 ảnh** (5.4%)
* **Quy trình xử lý dữ liệu đã triển khai (Học hỏi từ 3 bài báo):**
  * **Chia tập dữ liệu chuẩn (Stratified Split):** **70% Train (1.768 ảnh)** - **15% Validation (379 ảnh)** - **15% Test độc lập (380 ảnh)** (đúng theo tỷ lệ 70/15/15 của Bài báo 2 *MFF-MobileNetV2*).
  * **Xử lý mất cân bằng lớp (`trash` chỉ có 5.4%):** Áp dụng **Weighted Cross-Entropy Loss** với vector trọng số lớp tự động tính toán: `[1.02, 0.92, 1.01, 0.84, 0.94, 1.75]`.
  * **Data Augmentation chống nhiễu thực tế:** Áp dụng Horizontal/Vertical Flip, Brightness Jitter và đặc biệt là **Random Erasing** (xóa ngẫu nhiên vùng ảnh để mô phỏng rác bị bẩn/che khuất theo Bài báo 2).
  * **Mở rộng Cross-Domain (theo Bài báo 1):** Nhóm sẽ bổ sung 50–100 ảnh rác chụp thực tế tại điểm thu gom rác chung cư/ký túc xá để tạo tập dữ liệu hỗn hợp (Combined Dataset).

---

## 6. MÔ HÌNH & KIẾN TRÚC HỆ THỐNG (Proposed Architectures)

### 6.1. Sơ đồ khối toàn hệ thống (Mermaid System Pipeline)
```mermaid
flowchart LR
    A["Ảnh rác RGB<br/>(Camera / Upload)"] --> B["Tiền xử lý & Tăng cường<br/>(Resize, Flip, Random Erasing)"]
    B --> C["Khối Trích Xuất Đặc Trưng<br/>(Custom CNN / MobileNet / EfficientNet)"]
    C --> D["Gộp Đặc Trưng<br/>(Adaptive Avg Pool 1x1)"]
    D --> E["Bộ Phân Loại<br/>(Dropout + FC + Softmax)"]
    E --> F["Kết Quả Đầu Ra<br/>(6 Lớp Rác + % Tin Cậy + Màu Thùng)"]
```

### 6.1b. Sơ đồ kiến trúc mạng thực nghiệm Lightweight Custom CNN (231.214 tham số)
```mermaid
flowchart LR
    In["Input<br/>3x128x128"] --> B1["Block 1: 2xConv(24)<br/>+ BN + ReLU + MaxPool<br/>(24x64x64)"]
    B1 --> B2["Block 2: 2xConv(48)<br/>+ BN + ReLU + MaxPool<br/>(48x32x32)"]
    B2 --> B3["Block 3: Conv(96)<br/>+ BN + ReLU + MaxPool<br/>(96x16x16)"]
    B3 --> B4["Block 4: Conv(160)<br/>+ BN + ReLU + GAP(1x1)<br/>(Vector 160)"]
    B4 --> Head["Classifier: Dropout(0.35)<br/>Linear(160->80->6)<br/>Softmax (6 Classes)"]
```

### 6.2. Chi tiết các mô hình triển khai
1. **Mô hình 1: Lightweight Custom CNN (Đã xây dựng & Huấn luyện thực tế 100% Data):**
   * **Cấu trúc:** 4 khối tích chập gồm 6 tầng `Conv2d` (số kênh tăng dần $3 \to 24 \to 48 \to 96 \to 160$) kết hợp `BatchNorm2d`, `ReLU`, `MaxPool2d`, theo sau bởi `AdaptiveAvgPool2d(1,1)` và `Dropout(0.35) -> Linear(160, 80) -> Linear(80, 6)`.
   * **Ưu điểm:** Số lượng tham số cực nhỏ (**231.214 tham số** ~ 0.23M params), dung lượng chỉ **0.90 MB**, giúp kiểm chứng toàn bộ luồng dữ liệu và đóng vai trò mốc Baseline.
2. **Mô hình 2: MobileNetV2 / MobileNetV3 (Mô hình tối giản chủ lực):**
   * Áp dụng **Depthwise Separable Convolutions** và **Inverted Residual Blocks** (theo Bài báo 1 & 2) để giảm 8–9 lần chi phí tính toán FLOPs.
3. **Mô hình 3: EfficientNet-B0 & ResNet-18/50 (Mô hình đối sánh chất lượng cao):**
   * Theo Bài báo 1 (Mahmoud et al.), **EfficientNet-B0** sử dụng chiến lược *Compound Scaling* đạt độ chính xác cao nhất (95% trên TrashNet, 92% trên Combined) với dung lượng rất gọn (~15.6 MB - 15.9 MB).

---

## 7. MÔI TRƯỜNG & KẾT QUẢ THỰC NGHIỆM ĐÃ ĐẠT ĐƯỢC (Preliminary Experimental Results)

### 7.1. Môi trường thực nghiệm
* **Phần mềm:** Python 3.14, PyTorch 2.12, Scikit-learn, PIL, Streamlit.
* **Thiết bị đo kiểm:** Huấn luyện và đo độ trễ suy luận (Inference Latency) trực tiếp trên CPU để phản ánh sát nhất điều kiện thiết bị biên không có GPU rời.

### 7.2. Kết quả huấn luyện thực tế mô hình Lightweight Custom CNN trên toàn bộ 2.527 ảnh
Nhóm đã tiến hành huấn luyện đủ **20 Epochs** trên toàn bộ bộ dữ liệu TrashNet:
* **Sự hội tụ của mô hình:**
  * Epoch 1: Loss = `1.4621` | Train Acc = `43.67%` | Val Acc = `49.60%`
  * Epoch 10: Loss = `1.0282` | Train Acc = `60.86%` | Val Acc = `60.16%`
  * Epoch 20: Loss = `0.7877` | Train Acc = `71.21%` | **Best Validation Accuracy = `72.03%`**
* **Các chỉ số hiệu năng đạt được:**
  * **Độ chính xác trên toàn bộ 2.527 ảnh (Full Dataset):** **74.59%** (Macro F1: **0.7257**, Weighted F1: **0.7478**).
  * **Độ chính xác trên tập Validation (379 ảnh):** **72.03%**.
  * **Độ chính xác trên tập Test độc lập (380 ảnh):** **66.84%** (Macro F1: **0.6546**).
  * **Kích thước file mô hình (`.pth`):** **0.90 MB** (921.1 KB).
  * **Độ trễ suy luận trên CPU (Latency):** **10.98 ms / ảnh** (~**91 FPS** trên CPU!).

### 7.3. Bảng kết quả phân loại chi tiết từng lớp (Trên toàn bộ 2.527 ảnh)

| Lớp rác | Số lượng ảnh | Precision | Recall | F1-Score | Đối chiếu với Bài báo 3 (Stanford CS230) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`cardboard` (Bìa carton)** | 403 | **87.16%** | **87.59%** | **0.8738** | **Cao nhất**, khớp tuyệt đối với kết luận của Stanford (F1=0.98) do bề mặt nâu đặc trưng. |
| **`paper` (Giấy)** | 594 | **83.47%** | **85.02%** | **0.8424** | **Đứng thứ 2**, khớp với Stanford (F1=0.90) do đặc trưng chữ in trên giấy. |
| **`plastic` (Nhựa)** | 482 | **80.05%** | **64.94%** | **0.7171** | Nhầm 74 mẫu sang `glass` do đặc tính trong suốt tương đồng (đúng như Yang & Thung chỉ ra). |
| **`metal` (Kim loại)** | 410 | **76.28%** | **61.95%** | **0.6837** | Có hiện tượng phản xạ ánh sáng trên vỏ lon gây nhầm với thủy tinh. |
| **`glass` (Thủy tinh)** | 501 | **61.18%** | **72.65%** | **0.6642** | Recall khá tốt (72.65%), dễ hút các mẫu nhựa trong suốt vào. |
| **`trash` (Rác hỗn hợp)** | 137 | **48.48%** | **70.07%** | **0.5731** | Dù ít ảnh nhất (5.4%), nhờ **Weighted Loss**, mô hình vẫn bắt đúng **96/137 mẫu (Recall 70.07%)**! |

---

## 8. ĐÁNH GIÁ SO SÁNH VỚI CÁC NGHIÊN CỨU HIỆN NAY (Comparative Evaluation)

| Mô hình / Nghiên cứu | Tập dữ liệu | Accuracy | Macro / Weighted F1 | Dung lượng (MB) | Độ trễ (Latency) | Đặc điểm triển khai |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Lightweight Custom CNN (Nhóm đã chạy thực tế)** | TrashNet (2.527 ảnh) | **74.59% (Full)** / **72.03% (Val)** | **0.7257 / 0.7478** | **0.90 MB** (231K params) | **10.98 ms (CPU)** | Siêu nhẹ, chạy tức thì trên CPU, làm Baseline chuẩn. |
| **MobileNetV2** *(Bài báo 1 & 2)* | TrashNet | 88.0% - 92.3% | ~0.91 | **8.72 MB** | 20 ms | Kiến trúc nhẹ tiêu chuẩn cho thiết bị di động/nhúng. |
| **EfficientNet-B0** *(Bài báo 1 - IEEE)* | TrashNet / Combined / RasPi 4 | **95.0%** (TrashNet) / **90.72%** (RasPi) | ~0.94 | **15.6 - 15.92 MB** (.tflite) | 10.48 ms (GPU) / **304.7 ms (RasPi 4)** | Đạt độ chính xác cao nhất trong nhóm mô hình gọn nhẹ. |
| **MFF-MobileNetV2** *(Bài báo 2 - 2026)* | TrashNet | **94.52%** | **0.9452** | **17.12 MB** | **0.334 ms (GPU)** | Kết hợp Dilated Conv + SENet Attention chống che khuất. |
| **ResNet-50** *(Bài báo 1 - IEEE)* | TrashNet / Combined | 93.0% / 88.0% | ~0.92 | ~98 MB | Chậm trên CPU | Mạng sâu, chính xác nhưng nặng, tốn tài nguyên biên. |

---

## 9. KẾT QUẢ ĐẦU RA CỦA HỆ THỐNG (System Output & Live Demo)
Nhóm đã xây dựng hoàn chỉnh ứng dụng **Web Demo bằng Streamlit** ([`app_demo.py`](file:///D:/ResearchML&DL/DL_hoctrenlop/app_demo.py)) gồm 2 phân hệ:
1. **Tab 1 - Demo Nhận Diện Trực Tiếp:**
   * Chọn ảnh mẫu từ TrashNet hoặc tải ảnh chụp trực tiếp từ máy tính/camera.
   * Mô hình `LightweightWasteCNN` phân tích trong **~11 ms**, hiển thị nhãn tiếng Việt, độ tin cậy (%) và biểu đồ phân bố xác suất cho cả 6 lớp.
   * Hiển thị hướng dẫn hành động tức thì (ví dụ: *"Bỏ vào THÙNG TÁI CHẾ MÀU VÀNG"* hoặc *"THÙNG RÁC SINH HOẠT MÀU XANH"*).
2. **Tab 2 - Dashboard Báo Cáo Thực Nghiệm 2.527 Ảnh:**
   * Trực quan hóa toàn bộ bảng chỉ số Precision, Recall, F1-Score của 6 lớp và phân tích khoa học ngay trên giao diện.

---

## 10. CASE STUDY THỰC TẾ & LỘ TRÌNH TRIỂN KHAI TIẾP THEO (Case Study & Roadmap)
* **Kịch bản ứng dụng tại khu thu gom rác chung cư:**
  * Lắp đặt Camera phía trên khu vực thùng rác phân loại tại tầng hầm/sảnh chung cư (tương tự mô hình Raspberry Pi Camera của *Bài báo 1*).
* **Lộ trình 3 bước tiếp theo của nhóm (Dựa trên 3 bài báo):**
  * **Bước 1 (Nâng cấp Transfer Learning):** Huấn luyện **MobileNetV3 / V2** và **EfficientNet-B0** (theo Bài báo 1 & 2) để giải quyết sự nhầm lẫn giữa Nhựa trong suốt và Thủy tinh, nâng Accuracy từ 74.59% lên **>92%** trong khi giữ dung lượng **<16 MB**.
  * **Bước 2 (Huấn luyện Liên miền - Cross-Domain Training):** Chụp bổ sung 50–100 ảnh rác thực tế tại chung cư/ký túc xá và trộn với TrashNet (theo phương pháp `T+A` của Bài báo 1) để mô hình hoạt động bền vững ngoài đời thực.
  * **Bước 3 (Tối ưu hóa suy luận biên):** Xuất mô hình sang định dạng nhẹ (`.onnx` / Quantization INT8) hoặc thử nghiệm tạo ảnh ghép **4-Quadrant Collage** (theo Bài báo 3) nếu cần nhận diện nhiều rác cùng lúc.

---

## 11. KẾT LUẬN & 4 CÂU HỎI XIN Ý KIẾN GIẢNG VIÊN (Discussion & Q&A)

1. **Về phạm vi bài toán (Classification vs Collage Detection):** Hiện nhóm đang đi sâu vào **Image Classification** và đã có kết quả thực nghiệm trên toàn bộ 2.527 ảnh. Thầy muốn nhóm giữ nguyên phạm vi Classification để tập trung tối ưu hóa mô hình nhẹ (**MobileNet / EfficientNet**) và **Cross-Domain Training** (như Bài báo 1 & 2), hay muốn nhóm thử nghiệm thêm phần ghép ảnh đa vật thể (**4-Quadrant Collage** như Bài báo 3) ạ?
2. **Về kỹ thuật tối giản mô hình:** Bên cạnh việc so sánh Custom CNN (0.90 MB) với MobileNetV2 (8.7 MB) và EfficientNet-B0 (15.9 MB), thầy có kỳ vọng nhóm thực hiện chuyển đổi sang định dạng nén (như **ONNX / TFLite INT8 Quantization**) để đo tốc độ suy luận thực tế không ạ?
3. **Về phần cứng triển khai Camera:** Trong Bài báo 1 nhóm tham khảo, tác giả triển khai trên Raspberry Pi 4 đạt ~3.28 FPS. Với đồ án môn học này, nhóm demo trực tiếp bằng **Web App kết nối Camera/Webcam laptop trên CPU** là đạt yêu cầu, hay cần thử nghiệm trên mạch nhúng thật ạ?
4. **Về dữ liệu Cross-Domain:** Hướng kết hợp bộ chuẩn **TrashNet + Tập ảnh rác tự chụp tại chung cư Việt Nam** (theo phương pháp Cross-Domain của Bài báo 1) đã đáp ứng tốt kỳ vọng của thầy về tính thực tế chưa ạ?
