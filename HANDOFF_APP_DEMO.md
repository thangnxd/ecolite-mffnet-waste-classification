# Handoff Guide — Tích hợp Mô hình AI vào App Demo

Tài liệu này dành riêng cho **2 thành viên phụ trách App Demo**. Phần nghiên cứu, huấn luyện và tối giản mô hình Deep Learning đã hoàn tất và đóng gói gọn thành **1 file duy nhất**.

---

## 1. File Model cần dùng (Không cần train lại, không cần cài `torchvision`)

- **Đường dẫn trong repo:** `models/colab_gpu/Proposed_EcoLite_MFFNet_Edge.pt`
- **Kích thước:** `11.23 MB` (TorchScript — chứa cả kiến trúc mạng lẫn trọng số đã huấn luyện trên Colab T4 GPU).
- **Độ chính xác đã kiểm chứng trên TrashNet:**
  - Validation Accuracy: **94.99%**
  - Test Accuracy (380 ảnh độc lập): **92.89%** (`Macro F1 = 0.9288`)
  - Thời gian suy luận trung bình trên CPU laptop: **~26.1 ms/ảnh** (~38 FPS — chạy mượt mà với ảnh upload hoặc webcam real-time).

---

## 2. Môi trường Python tối thiểu cho App Demo

Chỉ cần cài:
```bash
pip install torch numpy pillow
```
*(cộng thêm framework giao diện nhóm chọn như `streamlit`, `gradio`, `fastapi`, hoặc `opencv-python` nếu làm camera).*

---

## 3. Đoạn code chuẩn để gọi Model dự đoán 1 ảnh bất kỳ

Copy nguyên hàm này vào code App Demo của bạn:

```python
import numpy as np
import torch
from PIL import Image

# Thứ tự 6 lớp bắt buộc giữ nguyên đúng như lúc huấn luyện
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

VN_LABELS = {
    "cardboard": "Bìa cứng / Carton",
    "glass": "Thủy tinh",
    "metal": "Kim loại",
    "paper": "Giấy",
    "plastic": "Nhựa tái chế",
    "trash": "Rác vô cơ / hỗn hợp",
}

BIN_GUIDE = {
    "cardboard": "Thùng tái chế (Màu vàng)",
    "glass": "Thùng thủy tinh / Tái chế",
    "metal": "Thùng tái chế (Màu vàng)",
    "paper": "Thùng tái chế (Màu trắng / vàng)",
    "plastic": "Thùng tái chế (Màu vàng)",
    "trash": "Thùng rác sinh hoạt / vô cơ (Màu xanh)",
}

# 1. Load model 1 lần khi khởi động App
MODEL_PATH = "models/colab_gpu/Proposed_EcoLite_MFFNet_Edge.pt"
model = torch.jit.load(MODEL_PATH, map_location="cpu")
model.eval()


def predict_waste(pil_image: Image.Image):
    """Nhận vào ảnh PIL RGB, trả về nhãn, độ tin cậy (%) và xác suất 6 lớp."""
    img = pil_image.convert("RGB").resize((224, 224), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)

    # Chuẩn hóa chuẩn ImageNet (BẮT BUỘC đúng thông số này)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    inp = ((tensor - mean) / std).unsqueeze(0)  # Shape: (1, 3, 224, 224)

    with torch.no_grad():
        logits = model(inp)
        probs = torch.softmax(logits, dim=1)[0].numpy()

    pred_idx = int(probs.argmax())
    pred_class = CLASSES[pred_idx]
    return {
        "class_en": pred_class,
        "class_vi": VN_LABELS[pred_class],
        "confidence": float(probs[pred_idx] * 100.0),
        "bin_guide": BIN_GUIDE[pred_class],
        "all_probs": {CLASSES[i]: float(probs[i] * 100.0) for i in range(len(CLASSES))},
    }
```

---

## 4. Cách lấy ảnh bộ dữ liệu TrashNet để test trên máy (Case study)

Vì thư mục `data/` không đẩy lên Git (nặng ~43 MB, 2.527 ảnh), các bạn chỉ cần chạy 1 lệnh sau tại thư mục gốc `project/` để tự tải và giải nén bộ dữ liệu về `data/trashnet/dataset-resized/`:

```bash
pip install huggingface_hub
python src/taidata.py
```
