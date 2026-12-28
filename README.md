# EcoLite-MFFNet: Lightweight Waste Image Classification

Đồ án môn **Học sâu và Ứng dụng (Deep Learning)** — Nghiên cứu, đối sánh các công trình mới (`IEEE Cross-Domain + Edge`, `MFF-MobileNetV2 2026`, `Stanford CS230`) và đề xuất kiến trúc cải tiến gọn nhẹ **`EcoLite-MFFNet`** phục vụ phân loại rác thải trên thiết bị biên.

---

## 1. Cấu trúc Repository

```text
├── app.py                                      # Giao diện demo Streamlit cho upload/camera
├── docs/
│   ├── Bao_cao_cuoi_ky_Deep_Learning.md       # Báo cáo cuối kỳ hoàn chỉnh (kiến trúc, công thức, thực nghiệm)
│   ├── De_cuong_chi_tiet_bao_cao_proposal_DL.md
│   ├── De_cuong_chi_tiet_bao_cao_proposal_DL.pdf
│   └── figures/                               # Biểu đồ Confusion Matrix & 4-Quadrant Collage từ Colab
├── models/
│   ├── colab_gpu/
│   │   └── Proposed_EcoLite_MFFNet_Edge.pt    # Model TorchScript Edge (11.23 MB, Test Acc 92.89%) cho App Demo
│   └── local_cpu/
│       └── waste_ablation_results.json        # Kết quả benchmark Ablation thuần CPU (96x96)
├── notebook/
│   ├── Colab_Full_Experiments_and_Proposed_Model.ipynb        # Notebook gốc chạy trên Google Colab T4 GPU
│   └── Colab_Full_Experiments_and_Proposed_Model_dachay.ipynb # Notebook đã chạy kèm log & biểu đồ thực nghiệm
├── slides/
│   └── Proposal_Deep_Learning_HUST_v3.pptx    # Slide báo cáo Đề cương HUST
├── src/
│   ├── run_ablation_and_comparison.py         # Script đối sánh 4 kiến trúc + Static INT8 trên CPU
│   └── taidata.py                             # Script tải & kiểm tra bộ dữ liệu TrashNet (2.527 ảnh)
├── requirements-demo.txt                      # Dependencies riêng cho ứng dụng demo
└── HANDOFF_APP_DEMO.md                        # Hướng dẫn tích hợp model Edge vào App Demo cho thành viên nhóm
```

---

## 2. Kết quả Thực nghiệm Nổi bật (`Google Colab T4 GPU`, `224×224` Pretrained, 70/15/15)

| Mô hình | Tham số | Dung lượng | Val Acc | Test Acc | Macro F1 | Plastic F1 | Glass F1 | Trash Recall | CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Paper1_ResNet50` *(IEEE)* | 23.52M | 90.03 MB | **95.25%** | **95.00%** | **0.9530** | **0.9241** | **0.9517** | **100%** | 136.5 ms |
| `Paper1_MobileNetV2` *(IEEE)* | **2.23M** | **8.75 MB** | 93.93% | 92.37% | 0.9213 | 0.8993 | 0.9379 | 90% | 29.2 ms |
| `Paper1_EfficientNetB0` *(IEEE)* | 4.02M | 15.61 MB | 94.46% | 93.68% | 0.9333 | 0.9155 | 0.9459 | 95% | 43.9 ms |
| `Paper2_MFF_MobileNetV2` *(Dai 2026)* | 4.40M | 17.05 MB | 93.67% | 90.79% | 0.9103 | 0.8382 | 0.8875 | 85% | 27.9 ms |
| **`Proposed_EcoLite_MFFNet` (Ours)** | **2.78M** | **10.85 MB** *(Edge .pt: 11.23)* | **94.99%** | **92.89%** | **0.9288** | **0.9000** | **0.9342** | **95%** | **26.1 ms** |

---

## 3. Hướng dẫn cho Thành viên Làm App Demo & Tái lập Thực nghiệm

- **Chạy App Demo:** Cài dependencies và khởi động giao diện Streamlit:
  ```bash
  python -m pip install -r requirements-demo.txt
  python -m streamlit run app.py
  ```
  App chạy trên CPU, hỗ trợ tải ảnh hoặc chụp ảnh bằng camera. Tiền xử lý, thứ tự lớp và model được giữ đúng theo [`HANDOFF_APP_DEMO.md`](HANDOFF_APP_DEMO.md); không cần `torchvision`. Màu thùng rác chỉ là gợi ý vì quy định có thể khác theo địa phương.
- **Tải bộ dữ liệu TrashNet (2.527 ảnh):**
  ```bash
  pip install huggingface_hub
  python src/taidata.py
  ```
- **Xem báo cáo chi tiết:** [`docs/Bao_cao_cuoi_ky_Deep_Learning.md`](docs/Bao_cao_cuoi_ky_Deep_Learning.md).

## 4. Đối sánh bổ sung với ResSeMo (2026)

[ResSeMo, Scientific Reports](https://pmc.ncbi.nlm.nih.gov/articles/PMC13172449/) công bố accuracy 91,3% trên TrashNet. Nhóm dùng tên **ResSeMoAdapted** cho [bản cài đặt](src/ressemo.py) có các lựa chọn sau.

- ResNeXt-50 32×4d lấy ba stage 3/4/6 block, đưa về 7×7 bằng average pooling, áp dụng SE với tỷ lệ nén 16.
- Nhánh song song MobileNetV3 Large giữ 15 inverted residual block và các activation mặc định của torchvision. Bài báo mô tả 16 block và h-swish đồng nhất.
- Ghép 1.024 và 960 kênh, dùng Conv 1×1 nén còn 256, sau đó GAP, Hardswish, Dropout 0,2 và Linear 6 lớp. Vị trí SE, cách nối hai nhánh và chiều rộng sau ghép là lựa chọn của nhóm.

**Colab** — Chạy notebook [Full Experiments](notebook/Colab_Full_Experiments_and_Proposed_Model.ipynb) đến hết mục 6 để huấn luyện cả sáu mô hình, xuất `benchmark_224.csv` và vẽ ba ma trận nhầm lẫn. ResSeMoAdapted dùng 3 epoch đóng băng trọng số backbone và 15 epoch tinh chỉnh toàn mạng. Notebook đã chạy lưu lần chạy cũ với năm mô hình.

**CPU** — Cần TrashNet đã giải nén và checkpoint EcoLite của app. Chạy `python src/evaluate_ressemo.py` trong môi trường Python 3.11 với torch 2.12.0, torchvision 0.27.0, Pillow và scikit-learn.

Lần đầu cần tải hai bộ trọng số ImageNet. Script lưu checkpoint và đặc trưng trong `models/local_cpu/`. Chỉ dùng `--reuse` nếu dữ liệu, thứ tự ảnh, tiền xử lý và backbone giữ nguyên. Với backbone cố định và không tăng cường ảnh, có thể lưu trung bình không gian từng kênh vì SE nhân cùng một hệ số trên mỗi kênh và Conv 1×1 tuyến tính giao hoán với phép lấy trung bình. Đo độ trễ vẫn chạy toàn bộ mạng.

### Đánh giá bổ sung trên CPU với ResSeMoAdapted

Nhóm đối chiếu hai checkpoint trên cùng 380 ảnh test TrashNet 224×224, chia phân tầng với seed 42. [ResSeMo (2026)](https://pmc.ncbi.nlm.nih.gov/articles/PMC13172449/) báo cáo 91,3% theo quy trình riêng. Bản điều chỉnh của nhóm dùng MobileNetV3 Large chuẩn torchvision, SE sau stage thứ ba của ResNeXt và phép ghép 1.984 → 256 kênh.

| Mô hình | Đúng | Accuracy | Macro F1 | Plastic F1 | Glass F1 | Trash Recall | ms/ảnh |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResSeMoAdapted | 351/380 | 92.37% | 0.9267 | 0.8951 | 0.9189 | 90% | 89.48 |
| EcoLite TorchScript | 353/380 | 92.89% | 0.9288 | 0.9000 | 0.9342 | 95% | 24.21 |

ResSeMoAdapted có 12.048.822 tham số (46,40 MiB cho state_dict). Nhóm giữ cố định hai backbone ImageNet và huấn luyện 641.862 tham số của SE, lớp ghép và đầu phân loại trong 18 epoch bằng AdamW (lr 0,001, weight decay 0,0001), weighted cross entropy, không tăng cường ảnh. Epoch 17 đạt validation cao nhất (349/379). EcoLite dùng checkpoint đã tinh chỉnh toàn mạng. Chênh lệch hai ảnh đúng chưa đủ để kết luận kiến trúc nào tốt hơn.

Thời gian đo trên CPU cục bộ với 4 luồng, batch 1, đầu vào channels-last, 5 lượt làm nóng và 30 lượt đo, bỏ qua đọc và tiền xử lý ảnh. ResSeMo chạy PyTorch eager, EcoLite chạy TorchScript. Tốc độ phản ánh hai cách triển khai này và cần được đọc riêng với bảng Colab.

[Xem kết quả chi tiết và ma trận nhầm lẫn](models/local_cpu/ressemo_frozen.json).
