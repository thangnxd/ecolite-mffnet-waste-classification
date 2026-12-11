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
