import base64
from collections import deque
import html
import io
from pathlib import Path
import time

import numpy as np
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

try:
    import cv2
except ImportError:
    cv2 = None


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "colab_gpu" / "Proposed_EcoLite_MFFNet_Edge.pt"

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

VN_LABELS = {
    "cardboard": "Bìa cứng / Carton",
    "glass": "Thủy tinh",
    "metal": "Kim loại",
    "paper": "Giấy",
    "plastic": "Nhựa tái chế",
    "trash": "Rác vô cơ / hỗn hợp",
}

BIN_RECYCLE = "Thùng Tái chế (Màu vàng)"
BIN_OTHER = "Thùng Rác còn lại (Màu xám)"

BIN_GUIDE = {
    "cardboard": BIN_RECYCLE,
    "glass": BIN_RECYCLE,
    "metal": BIN_RECYCLE,
    "paper": BIN_RECYCLE,
    "plastic": BIN_RECYCLE,
    "trash": BIN_OTHER,
}

# Màu nhận diện từng nhóm (đã chọn đủ đậm để tương phản tốt với nền sáng và chữ trắng).
CLASS_COLORS = {
    "cardboard": "#8F5A17",
    "glass": "#0E7070",
    "metal": "#4A5D70",
    "paper": "#2F5FA8",
    "plastic": "#8A6A00",
    "trash": "#566259",
}

# Chuẩn 2 thùng theo Công văn 9368/BTNMT-KSONMT (nhóm rác thực phẩm không có trong TrashNet):
# - Vàng: chất thải tái sử dụng, tái chế (giấy, bìa cứng, nhựa, kim loại, thủy tinh)
# - Xám: chất thải rắn sinh hoạt còn lại / hỗn hợp (trash)
YELLOW = "#f5c400"
GRAY_BIN = "#5b6b73"
BIN_STYLE = {
    "cardboard": (YELLOW, "#2b2200"),
    "glass": (YELLOW, "#2b2200"),
    "metal": (YELLOW, "#2b2200"),
    "paper": (YELLOW, "#2b2200"),
    "plastic": (YELLOW, "#2b2200"),
    "trash": (GRAY_BIN, "#ffffff"),
}

LOW_CONFIDENCE = 60.0  # dưới ngưỡng này sẽ hiện cảnh báo


@st.cache_resource
def load_model():
    return torch.jit.load(str(MODEL_PATH), map_location="cpu").eval()


def predict_waste(pil_image: Image.Image, model):
    """Run the exact image preprocessing and class mapping specified in the handoff."""
    img = pil_image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    inp = ((tensor - mean) / std).unsqueeze(0)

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
        "all_probs": {
            CLASSES[i]: float(probs[i] * 100.0) for i in range(len(CLASSES))
        },
    }


# ----------------------------------------------------------------------------
# Giao diện
# ----------------------------------------------------------------------------


# Theme nằm ngay trong code (thay cho .streamlit/config.toml). Phần CSS bên dưới
# mới là thứ đảm bảo hiển thị; đoạn này chỉ là cấu hình bổ sung nếu Streamlit cho phép.
try:
    from streamlit import config as _st_config

    for _k, _v in {
        "theme.base": "light",
        "theme.primaryColor": "#0F7A3E",
        "theme.backgroundColor": "#F3FAF5",
        "theme.secondaryBackgroundColor": "#E1F2E6",
        "theme.textColor": "#0B2E1F",
    }.items():
        _st_config.set_option(_k, _v)
except Exception:
    pass

st.set_page_config(
    page_title="EcoLite | Phân loại rác",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');

:root {
    color-scheme: light;
    --ink: #0b2e1f;          /* chữ chính: xanh rêu rất đậm */
    --muted: #35503f;        /* chữ phụ vẫn đạt tương phản cao */
    --green: #0f7a3e;        /* màu nhấn chính */
    --green-deep: #0a5c2e;
    --green-dark: #0b3d26;   /* nền thẻ kết quả */
    --green-pale: #e1f2e6;
    --bg: #f3faf5;
    --panel: #ffffff;
    --line: #9cc4a8;
    --stripe: #56697c;       /* màu dự phòng; mỗi thẻ tự đặt màu nhóm riêng */
}

html, body, .stApp {
    font-family: 'Be Vietnam Pro', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.stApp { background: var(--bg); color: var(--ink); }

/* bỏ phần chrome mặc định của Streamlit */
header[data-testid="stHeader"], #MainMenu, footer { display: none !important; }

.block-container { max-width: 1280px; padding: 1.6rem 2rem 4rem; }
.block-container [data-testid="stVerticalBlock"] { gap: 1rem; }

/* ---------- thương hiệu + tiêu đề ---------- */
.brand {
    display: flex; align-items: center; gap: .85rem;
    font-weight: 800; font-size: 1.3rem; color: var(--green-deep);
}
.dots { display: grid; grid-template-columns: repeat(3, 14px); gap: 5px; }
.dots i { width: 14px; height: 14px; border-radius: 50%; display: block; }

.hero-title {
    font-size: clamp(1.9rem, 3.6vw, 2.7rem);
    font-weight: 800;
    line-height: 1.1;
    letter-spacing: -0.03em;
    margin: .5rem 0 .3rem;
    padding: 0;
    color: var(--ink);
}
.hero-copy {
    color: var(--muted);
    font-size: 1.2rem;
    line-height: 1.6;
    max-width: 46rem;
    margin: .5rem 0 1.4rem;
}

/* ---------- 2 nút chọn cách đưa ảnh vào ---------- */
.mode-title { font-size: 1.2rem; line-height: 1.5; font-weight: 800; color: var(--ink); margin: .4rem 0 .5rem; }
.st-key-modebar button {
    width: 100%; min-height: 3.4rem;
    border-radius: 14px !important;
    border: 3px solid var(--green) !important;
    opacity: 1 !important;
}
.st-key-modebar button p { font-size: 1.05rem !important; font-weight: 800 !important; white-space: nowrap !important; }
/* đang chọn: nền xanh đặc, chữ trắng */
.st-key-modebar button[data-testid="stBaseButton-primary"],
.st-key-modebar button[kind="primary"] { background: var(--green) !important; }
.st-key-modebar button[data-testid="stBaseButton-primary"] *,
.st-key-modebar button[kind="primary"] * { color: #ffffff !important; }
/* chưa chọn: nền trắng, viền + chữ xanh đậm */
.st-key-modebar button[data-testid="stBaseButton-secondary"],
.st-key-modebar button[kind="secondary"] { background: #ffffff !important; }
.st-key-modebar button[data-testid="stBaseButton-secondary"] *,
.st-key-modebar button[kind="secondary"] * { color: var(--green-deep) !important; }
.st-key-modebar button[data-testid="stBaseButton-secondary"]:hover,
.st-key-modebar button[kind="secondary"]:hover { background: var(--green-pale) !important; }

/* ---------- khung tải ảnh ---------- */
section[data-testid="stFileUploaderDropzone"] {
    background: var(--panel);
    border: 3px dashed var(--green);
    border-radius: 16px;
    padding: 1.2rem 1rem;
}
[data-testid="stFileUploaderDropzoneInstructions"] * { color: var(--ink) !important; font-size: 1.1rem !important; }
[data-testid="stFileUploaderDropzoneInstructions"] small { color: var(--muted) !important; font-size: .95rem !important; }
div[data-testid="stFileUploaderFile"] * { color: var(--ink) !important; font-size: 1rem; }

/* ---------- khung camera ---------- */
div[data-testid="stCameraInput"] {
    background: var(--panel);
    border: 3px solid var(--green);
    border-radius: 16px;
    padding: .7rem;
}
div[data-testid="stCameraInput"] video,
div[data-testid="stCameraInput"] img { border-radius: 12px; max-height: 40vh; object-fit: contain; }

/* nút Upload / Take Photo: chỉ chỉnh chính cái nút, KHÔNG đụng font-size của phần tử con
   (đụng vào làm chữ bị vẽ chồng lên nhau) */
section[data-testid="stFileUploaderDropzone"] button,
div[data-testid="stCameraInput"] button {
    background: var(--green) !important;
    color: #ffffff !important;
    border: 2px solid var(--green-deep) !important;
    border-radius: 12px !important;
    padding: .5rem 1.4rem !important;
    min-height: 3rem;
    font-size: 1.15rem;
    font-weight: 700;
    opacity: 1 !important;
}
section[data-testid="stFileUploaderDropzone"] button *,
div[data-testid="stCameraInput"] button * { color: #ffffff !important; }
section[data-testid="stFileUploaderDropzone"] button:hover,
div[data-testid="stCameraInput"] button:hover { background: var(--green-deep) !important; }

section[data-testid="stFileUploaderDropzone"] button {
    font-size: 0 !important;
    line-height: 0 !important;
    min-width: 11rem;
    padding: .7rem 1.6rem !important;
}
section[data-testid="stFileUploaderDropzone"] button > *,
section[data-testid="stFileUploaderDropzone"] button::before { display: none !important; }
section[data-testid="stFileUploaderDropzone"] button::after {
    content: "Chọn ảnh";
    display: block;
    font-size: 1.25rem;
    line-height: 1.4;
    font-weight: 800;
    color: #ffffff;
}

/* Khi đã có file: hàng gồm tên file + nút "Xóa ảnh" + nút "Chọn ảnh" */
section[data-testid="stFileUploaderDropzone"] button[aria-label^="Remove"],
section[data-testid="stFileUploaderDropzone"] button[aria-label^="Cancel upload"] {
    background: #ffffff !important;
    border: 3px solid #b3261e !important;
}
section[data-testid="stFileUploaderDropzone"] button[aria-label^="Remove"]:hover,
section[data-testid="stFileUploaderDropzone"] button[aria-label^="Cancel upload"]:hover {
    background: #fdecea !important;
}
section[data-testid="stFileUploaderDropzone"] button[aria-label^="Remove"]::after {
    content: "Xóa ảnh"; color: #b3261e;
}
section[data-testid="stFileUploaderDropzone"] button[aria-label^="Cancel upload"]::after {
    content: "Hủy"; color: #b3261e;
}

/* tên file và nút "Chọn ảnh" nằm chung một hàng */
section[data-testid="stFileUploaderDropzone"],
section[data-testid="stFileUploaderDropzone"] > div,
section[data-testid="stFileUploaderDropzone"] > div > div {
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    max-height: none !important;
    overflow: visible !important;
}
[data-testid="stFileChip"] { min-width: 0; flex: 1 1 auto; }
section[data-testid="stFileUploaderDropzone"] button { flex: 0 0 auto; white-space: nowrap; }

button:focus-visible, [tabindex]:focus-visible {
    outline: 4px solid #ffb300 !important; outline-offset: 2px !important;
}

div[data-testid="stImage"] img { border-radius: 14px; border: 3px solid var(--green-pale); width: auto !important; max-width: 100%; max-height: 30vh; object-fit: contain; }
div[data-testid="stAlert"] * { font-size: 1.15rem !important; }

.preview-card {
    margin-top: .65rem;
    background: var(--panel);
    border: 2px solid var(--line);
    border-radius: 16px;
    padding: .75rem;
    text-align: center;
}
.preview-card img {
    display: block;
    margin: 0 auto;
    max-width: 100%;
    max-height: 360px;
    width: auto;
    height: auto;
    object-fit: contain;
    border-radius: 10px;
    border: 2px solid var(--green-pale);
}
.preview-meta {
    margin-top: .5rem;
    font-size: .92rem;
    font-weight: 600;
    color: var(--muted);
    word-break: break-all;
}
.live-video-card {
    margin-top: .5rem;
    background: var(--panel);
    border: 3px solid var(--green);
    border-radius: 16px;
    padding: .5rem;
    text-align: center;
}
.live-video-card img {
    display: block;
    width: 100%;
    max-height: 430px;
    object-fit: contain;
    border-radius: 10px;
}
.live-status {
    margin-top: .4rem;
    font-size: .92rem;
    font-weight: 700;
    color: var(--green-deep);
}

.cam-hint { color: var(--muted); font-size: 1.05rem; line-height: 1.6; margin: .5rem 0 .6rem; }

/* ---------- minh hoa thung rac ---------- */
.bin-result { padding: .7rem .4rem 1rem; text-align: center; }
.bin-result-title {
    color: var(--green-deep);
    font-size: 1.1rem;
    font-weight: 800;
    letter-spacing: .07em;
}
.bin-stage {
    position: relative;
    display: grid;
    place-items: center;
    width: min(100%, 19rem);
    min-height: 17rem;
    margin: .7rem auto .5rem;
    border-radius: 50%;
    background: radial-gradient(circle, #e1f2e6 0, rgba(225,242,230,.58) 48%, transparent 72%);
}
.bin-svg {
    display: block;
    width: 100%;
    height: auto;
    max-height: 16.5rem;
    overflow: visible;
    filter: drop-shadow(0 9px 5px rgba(11,46,31,.16));
}
.bin-check {
    position: absolute;
    top: .7rem;
    right: 1.2rem;
    display: grid;
    place-items: center;
    width: 3.2rem;
    height: 3.2rem;
    border: 4px solid #fff;
    border-radius: 50%;
    background: #16834b;
    color: white;
    box-shadow: 0 4px 14px rgba(11,46,31,.2);
    font-size: 1.8rem;
    font-weight: 800;
}
.bin-result-name {
    color: var(--ink);
    font-size: clamp(1.45rem, 2.2vw, 2rem);
    font-weight: 800;
    line-height: 1.25;
}
.bin-result-guide {
    color: var(--muted);
    font-size: 1.12rem;
    font-weight: 600;
    margin-top: .35rem;
}
.bin-confidence {
    width: min(100%, 18rem);
    margin: 1rem auto 0;
    color: var(--muted);
    font-size: .98rem;
    font-weight: 600;
}
.bin-confidence-track {
    height: .65rem;
    margin-top: .4rem;
    overflow: hidden;
    border-radius: 99px;
    background: #d4e8da;
}
.bin-confidence-fill {
    height: 100%;
    border-radius: inherit;
    background: var(--green);
}

.notice {
    margin-top: .4rem;
    background: #fff3c4; border: 3px solid #b98900; color: #3d2d00;
    border-radius: 14px; padding: .6rem 1rem; font-size: 1.05rem; line-height: 1.4; font-weight: 600;
}

/* ---------- xác suất 6 nhóm ---------- */
.panel {
    background: var(--panel); border: 2px solid var(--line);
    border-radius: 18px; padding: 1.1rem 1.3rem; margin-top: .4rem;
}
.panel h4 { margin: 0 0 .7rem; padding: 0; font-size: 1.2rem; font-weight: 800; color: var(--ink); }
.prow {
    display: grid; grid-template-columns: 13rem 1fr 4.4rem;
    align-items: center; gap: .8rem; margin: .7rem 0; font-size: 1.1rem;
}
.prow .lbl { color: var(--muted); font-weight: 600; }
.prow.top .lbl, .prow.top .pct { color: var(--ink); font-weight: 800; }
.track { height: 13px; background: #d4e8da; border-radius: 99px; overflow: hidden; }
.fill { height: 100%; border-radius: 99px; background: var(--fill); }
.pct { text-align: right; font-variant-numeric: tabular-nums; color: var(--muted); font-weight: 700; }

/* ---------- trạng thái trống: 2 thùng chuẩn + bảng ánh xạ 6 loại rác ---------- */
.legend {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    align-items: start;
    gap: 1rem;
    margin-top: .5rem;
}
.legend-item {
    min-width: 0;
    padding: 1rem .9rem;
    text-align: center;
    background: var(--panel);
    border: 2px solid var(--line);
    border-radius: 16px;
}
.legend-item .bin-svg {
    width: min(100%, 7.4rem);
    max-height: 7.8rem;
    margin: 0 auto .45rem;
}
.legend-item b {
    display: block;
    color: var(--ink);
    font-size: 1.05rem;
    line-height: 1.3;
    font-weight: 800;
}
.legend-item span {
    display: block;
    color: var(--muted);
    font-size: .88rem;
    line-height: 1.4;
    margin-top: .25rem;
}
.map-list {
    margin-top: .9rem;
    background: var(--panel);
    border: 2px solid var(--line);
    border-radius: 14px;
    padding: .75rem 1rem;
}
.map-title {
    font-size: .92rem;
    font-weight: 800;
    color: var(--green-deep);
    letter-spacing: .04em;
    margin-bottom: .4rem;
}
.map-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: .6rem;
    padding: .28rem 0;
    font-size: .96rem;
    border-bottom: 1px solid #e7f2ea;
}
.map-row:last-child { border-bottom: none; }
.map-cls { font-weight: 700; color: var(--ink); }
.map-arrow { color: var(--muted); font-weight: 700; }
.map-bin {
    font-size: .88rem;
    font-weight: 700;
    padding: .16rem .65rem;
    border-radius: 999px;
}
.map-bin.recycle { background: #fff3b0; color: #5c4500; border: 1px solid #e0b400; }
.map-bin.other { background: #e5eaed; color: #263238; border: 1px solid #90a4ae; }

.tips { color: var(--muted); font-size: 1.1rem; line-height: 1.6; margin: 1rem 0 0; font-weight: 500; }
.fineprint { color: var(--muted); font-size: 1rem; line-height: 1.6; margin: 2.6rem 0 0; padding-top: 1rem; border-top: 2px solid var(--line); }

@media (max-width: 900px) {
    .block-container { padding: 1.2rem 1rem 2.5rem; }
    .prow { grid-template-columns: 8.5rem 1fr 3.6rem; gap: .6rem; font-size: 1.05rem; }
    .legend { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .bin-stage { min-height: 14rem; }
}
@media (max-width: 520px) {
    .legend-item b { font-size: .78rem; }
    .legend-item span { font-size: .68rem; }
    .bin-stage { min-height: 12rem; }
    .bin-svg { max-height: 12rem; }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def render_brand():
    dots = "".join(f'<i style="background:{CLASS_COLORS[c]}"></i>' for c in CLASSES)
    st.markdown(
        f'<div class="brand"><div class="dots">{dots}</div>EcoLite-MFFNet</div>',
        unsafe_allow_html=True,
    )


def render_bin_svg(cls, label):
    body_fill = BIN_STYLE[cls][0]
    return (
        f'<svg class="bin-svg" viewBox="0 0 180 190" role="img" aria-label="{label}">'
        '<ellipse cx="90" cy="177" rx="48" ry="7" fill="#17352b" opacity=".14"/>'
        '<path d="M47 48h86l-7 111a9 9 0 0 1-9 8H63a9 9 0 0 1-9-8z" '
        f'fill="{body_fill}" stroke="#17352b" stroke-opacity=".28" stroke-width="3"/>'
        '<path d="M54 52h18v108H58z" fill="#ffffff" opacity=".16"/>'
        '<path d="M39 39a5 5 0 0 1 5-5h92a5 5 0 0 1 5 5v8H39z" '
        'fill="#eaf3ec" stroke="#17352b" stroke-width="3"/>'
        '<path d="M69 30v-7a5 5 0 0 1 5-5h32a5 5 0 0 1 5 5v7" '
        'fill="none" stroke="#17352b" stroke-width="6" stroke-linecap="round"/>'
        '<path d="M72 68v70m18-70v70m18-70v70" stroke="#17352b" '
        'stroke-opacity=".28" stroke-width="4" stroke-linecap="round"/>'
        '<circle cx="66" cy="165" r="4" fill="#17352b" opacity=".55"/>'
        '<circle cx="114" cy="165" r="4" fill="#17352b" opacity=".55"/>'
        "</svg>"
    )


def image_to_data_uri(pil_image: Image.Image, max_side: int = 900, quality: int = 86) -> str:
    """Encode PIL image directly as inline base64 JPEG URI so Streamlit never breaks preview."""
    preview = pil_image.convert("RGB").copy()
    preview.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def render_image_preview(pil_image: Image.Image, filename: str = ""):
    uri = image_to_data_uri(pil_image)
    w, h = pil_image.size
    safe_name = html.escape(filename or "Ảnh tải lên")
    st.markdown(
        f'<div class="preview-card">'
        f'<img src="{uri}" alt="{safe_name}"/>'
        f'<div class="preview-meta">📎 {safe_name} · {w}×{h} px</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def build_verdict_html(result):
    waste_class = result["class_en"]
    confidence = result["confidence"]
    confidence_width = min(100, max(0, confidence))
    body = (
        '<div class="bin-result">'
        '<div class="bin-result-title">BỎ VÀO THÙNG NÀY</div>'
        '<div class="bin-stage">'
        f'{render_bin_svg(waste_class, result["bin_guide"])}'
        '<div class="bin-check" aria-label="Thùng được đề xuất">✓</div>'
        "</div>"
        f'<div class="bin-result-name">{result["bin_guide"]}</div>'
        f'<div class="bin-result-guide">{result["class_vi"]} → {result["bin_guide"]}</div>'
        '<div class="bin-confidence">'
        f'Độ tin cậy của mô hình: {confidence:.1f}%'
        '<div class="bin-confidence-track">'
        f'<div class="bin-confidence-fill" style="width:{confidence_width:.1f}%"></div>'
        "</div></div></div>"
    )
    if confidence < LOW_CONFIDENCE:
        body += (
            '<div class="notice">Mô hình chưa chắc chắn với ảnh này. '
            "Hãy thử chụp lại gần hơn, đủ sáng và chỉ có một vật thể trong khung hình.</div>"
        )
    return body


def render_verdict(result):
    st.markdown(build_verdict_html(result), unsafe_allow_html=True)


def build_probs_html(result):
    ordered = sorted(result["all_probs"].items(), key=lambda kv: kv[1], reverse=True)
    rows = []
    for i, (cls, p) in enumerate(ordered):
        top = " top" if i == 0 else ""
        rows.append(
            f'<div class="prow{top}" style="--fill:{CLASS_COLORS[cls]}">'
            f'<div class="lbl">{VN_LABELS[cls]}</div>'
            f'<div class="track"><div class="fill" style="width:{max(p, 0.5):.1f}%"></div></div>'
            f'<div class="pct">{p:.1f}%</div></div>'
        )
    return '<div class="panel"><h4>Xác suất của từng nhóm</h4>' + "".join(rows) + "</div>"


def render_probs(result):
    st.markdown(build_probs_html(result), unsafe_allow_html=True)


def render_empty_state():
    cards = (
        '<div class="legend-item">'
        f'{render_bin_svg("plastic", BIN_RECYCLE)}'
        f'<b>{BIN_RECYCLE}</b>'
        '<span>Giấy · Bìa cứng · Nhựa · Kim loại · Thủy tinh → Thùng Tái chế</span>'
        '</div>'
        '<div class="legend-item">'
        f'{render_bin_svg("trash", BIN_OTHER)}'
        f'<b>{BIN_OTHER}</b>'
        '<span>Rác vô cơ / hỗn hợp → Thùng Rác còn lại</span>'
        '</div>'
    )
    map_rows = "".join(
        '<div class="map-row">'
        f'<span class="map-cls">{VN_LABELS[c]}</span>'
        '<span class="map-arrow">→</span>'
        f'<span class="map-bin {"other" if c == "trash" else "recycle"}">{BIN_GUIDE[c]}</span>'
        '</div>'
        for c in CLASSES
    )
    st.markdown(
        f'<div class="legend">{cards}</div>'
        f'<div class="map-list"><div class="map-title">QUY ƯỚC 6 LOẠI RÁC → 2 THÙNG</div>{map_rows}</div>'
        '<p class="tips">Ảnh một vật thể, rõ nét và đủ sáng sẽ cho kết quả tốt nhất.</p>',
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# Trang
# ----------------------------------------------------------------------------

render_brand()
st.markdown('<h1 class="hero-title">Rác này bỏ vào thùng nào?</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-copy">Chụp hoặc tải ảnh một món đồ để biết đó là vật liệu gì và nên bỏ vào thùng nào.</p>',
    unsafe_allow_html=True,
)

if not MODEL_PATH.is_file():
    st.error(
        "Không tìm thấy model tại "
        f"`{MODEL_PATH.relative_to(ROOT_DIR)}`. Hãy kiểm tra file model theo hướng dẫn trong HANDOFF_APP_DEMO.md."
    )
    st.stop()

model = load_model()

left, right = st.columns([1.08, 1], gap="large")

if "mode" not in st.session_state:
    st.session_state["mode"] = "upload"


def set_mode(m):
    st.session_state["mode"] = m
    if m != "webcam":
        st.session_state["webcam_on"] = False


uploaded = None
captured = None
image = None
error = False
webcam_on = False
use_roi = True
video_slot = None
verdict_slot = None
probs_slot = None

with left:
    st.markdown('<p class="mode-title">Chọn cách đưa ảnh vào</p>', unsafe_allow_html=True)
    with st.container(key="modebar"):
        b1, b2, b3 = st.columns(3, gap="small")
        with b1:
            st.button(
                "Tải ảnh lên",
                key="btn_upload",
                on_click=set_mode,
                args=("upload",),
                type="primary" if st.session_state["mode"] == "upload" else "secondary",
                use_container_width=True,
            )
        with b2:
            st.button(
                "Chụp ảnh",
                key="btn_camera",
                on_click=set_mode,
                args=("camera",),
                type="primary" if st.session_state["mode"] == "camera" else "secondary",
                use_container_width=True,
            )
        with b3:
            st.button(
                "Webcam live",
                key="btn_webcam",
                on_click=set_mode,
                args=("webcam",),
                type="primary" if st.session_state["mode"] == "webcam" else "secondary",
                use_container_width=True,
            )

    st.write("")
    if st.session_state["mode"] == "upload":
        uploaded = st.file_uploader(
            "Chọn ảnh rác cần phân loại",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
        )
    elif st.session_state["mode"] == "camera":
        st.markdown(
            '<p class="cam-hint">Cho phép dùng camera, rồi bấm <b>Take Photo</b> dưới khung hình.</p>',
            unsafe_allow_html=True,
        )
        captured = st.camera_input(
            "Chụp vật thể cần phân loại",
            label_visibility="collapsed",
        )
    else:
        if cv2 is None:
            st.error("Chưa cài `opencv-python`. Chạy: `python -m pip install opencv-python` rồi thử lại.")
        else:
            st.markdown(
                '<p class="cam-hint">Đưa <b>1 vật thể rác</b> vào khung xanh (ưu tiên nền sáng/ít đồ rối) để nhận diện liên tục trên CPU.</p>',
                unsafe_allow_html=True,
            )
            wc1, wc2 = st.columns([1.2, 1])
            with wc1:
                webcam_on = st.toggle("Bật webcam trực tiếp", value=False, key="webcam_on")
            with wc2:
                use_roi = st.checkbox("Quét trong khung giữa (ROI)", value=True, key="webcam_roi")
            video_slot = st.empty()

    image_file = uploaded or captured
    if image_file is not None:
        try:
            image = Image.open(image_file)
            image.load()
        except (UnidentifiedImageError, OSError):
            error = True
        else:
            if uploaded is not None:
                render_image_preview(image, uploaded.name)

with right:
    if st.session_state["mode"] == "webcam":
        verdict_slot = st.empty()
        probs_slot = st.empty()
        if not webcam_on:
            verdict_slot.markdown(
                '<div class="notice">Bật nút <b>"Bật webcam trực tiếp"</b> bên trái để bắt đầu quét thời gian thực. '
                "Tắt nút hoặc đổi chế độ khi muốn dừng camera.</div>",
                unsafe_allow_html=True,
            )
            probs_slot.empty()
    elif error:
        st.error("Không thể đọc ảnh này. Hãy thử một ảnh JPG, PNG hoặc WebP khác.")
        render_empty_state()
    elif image is None:
        render_empty_state()
    else:
        with st.spinner("Đang phân tích ảnh..."):
            result = predict_waste(image, model)
        render_verdict(result)
        with st.expander("Xem xác suất của từng nhóm"):
            render_probs(result)

if st.session_state["mode"] == "webcam" and webcam_on and cv2 is not None:
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        video_slot.error("Không mở được webcam (index 0). Hãy đóng các ứng dụng khác đang dùng camera rồi thử lại.")
    else:
        prob_hist = deque(maxlen=5)
        try:
            while st.session_state.get("webcam_on", False):
                ok, frame_bgr = cap.read()
                if not ok:
                    video_slot.warning("Mất tín hiệu từ webcam.")
                    break
                frame_bgr = cv2.flip(frame_bgr, 1)
                fh, fw = frame_bgr.shape[:2]

                if use_roi:
                    box = int(min(fh, fw) * 0.62)
                    x1 = (fw - box) // 2
                    y1 = (fh - box) // 2
                    x2, y2 = x1 + box, y1 + box
                    crop_bgr = frame_bgr[y1:y2, x1:x2]
                else:
                    x1, y1, x2, y2 = 0, 0, fw, fh
                    crop_bgr = frame_bgr

                crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                pil_crop = Image.fromarray(crop_rgb)

                t0 = time.perf_counter()
                raw_res = predict_waste(pil_crop, model)
                infer_ms = (time.perf_counter() - t0) * 1000.0

                # Làm mượt xác suất trên 5 khung hình liên tiếp cho đỡ nhảy nhãn
                prob_vec = np.array([raw_res["all_probs"][c] for c in CLASSES], dtype=np.float32)
                prob_hist.append(prob_vec)
                avg_vec = np.mean(prob_hist, axis=0)
                pred_idx = int(avg_vec.argmax())
                pred_cls = CLASSES[pred_idx]
                smooth_res = {
                    "class_en": pred_cls,
                    "class_vi": VN_LABELS[pred_cls],
                    "confidence": float(avg_vec[pred_idx]),
                    "bin_guide": BIN_GUIDE[pred_cls],
                    "all_probs": {CLASSES[i]: float(avg_vec[i]) for i in range(len(CLASSES))},
                }

                # Vẽ khung ROI & nhãn gọn lên ảnh camera
                box_color = (62, 122, 15) if smooth_res["confidence"] >= LOW_CONFIDENCE else (0, 165, 255)
                if use_roi:
                    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), box_color, 3)
                overlay = f"{pred_cls.upper()} {smooth_res['confidence']:.1f}% | {infer_ms:.0f} ms"
                cv2.rectangle(frame_bgr, (x1, max(0, y1 - 34)), (min(fw, x1 + 360), max(34, y1)), box_color, -1)
                cv2.putText(
                    frame_bgr, overlay, (x1 + 8, max(23, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA
                )

                ok_jpg, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 78])
                if ok_jpg:
                    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                    video_slot.markdown(
                        f'<div class="live-video-card">'
                        f'<img src="data:image/jpeg;base64,{b64}" alt="Webcam live"/>'
                        f'<div class="live-status">● LIVE · {infer_ms:.0f} ms/frame (CPU) · Trung bình mượt 5 khung</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                verdict_slot.markdown(build_verdict_html(smooth_res), unsafe_allow_html=True)
                probs_slot.markdown(build_probs_html(smooth_res), unsafe_allow_html=True)
                time.sleep(0.03)
        finally:
            cap.release()

st.markdown(
    '<p class="fineprint">Quy ước gom nhóm theo Công văn 9368/BTNMT-KSONMT (Luật BVMT 2020): '
    "nhóm chất thải thực phẩm không nằm trong 6 lớp TrashNet nên demo dùng 2 thùng (Tái chế &amp; Rác còn lại). "
    "Màu sắc thùng mang tính gợi ý vì quy định có thể khác nhau theo từng địa phương.</p>",
    unsafe_allow_html=True,
)