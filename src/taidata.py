"""Tải TrashNet (dataset-resized.zip ~40.9 MB) qua huggingface_hub, giải nén và thống kê số liệu.

Chạy:
    python taidata.py
"""
import hashlib
import sys
import zipfile
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

# Đảm bảo in tiếng Việt không lỗi charmap trên Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_DIR = DATA_DIR / "trashnet"


def download_trashnet_zip() -> Path:
    print("[*] Đang kiểm tra / tải dataset-resized.zip (~40.9 MB) từ Hugging Face...")
    zip_path_str = hf_hub_download(
        repo_id="garythung/trashnet",
        filename="dataset-resized.zip",
        repo_type="dataset",
    )
    print(f"[+] File zip sẵn sàng tại: {zip_path_str}")
    return Path(zip_path_str)


def extract_zip(zip_path: Path, extract_to: Path):
    print(f"[*] Đang giải nén vào {extract_to.resolve()}...")
    extract_to.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_to)
    print("[+] Giải nén thành công!")


def analyze_dataset(dataset_dir: Path):
    if (dataset_dir / "dataset-resized").exists():
        target_dir = dataset_dir / "dataset-resized"
    else:
        target_dir = dataset_dir

    class_counts = Counter()
    hash_to_files = {}

    image_extensions = {".jpg", ".jpeg", ".png"}

    for class_folder in sorted(target_dir.iterdir()):
        if not class_folder.is_dir():
            continue
        cls_name = class_folder.name
        images = [f for f in class_folder.iterdir() if f.suffix.lower() in image_extensions]
        class_counts[cls_name] = len(images)

        for img_path in images:
            with open(img_path, "rb") as f:
                digest = hashlib.md5(f.read()).hexdigest()
            hash_to_files.setdefault(digest, []).append(img_path.name)

    total_images = sum(class_counts.values())
    print("\n" + "=" * 55)
    print("THỐNG KÊ CHI TIẾT BỘ DỮ LIỆU TRASHNET")
    print("=" * 55)
    print(f"Tổng số ảnh thực tế: {total_images}")
    print(f"{'Lớp (Class)':<15} {'Số lượng ảnh':>15} {'Tỉ lệ (%)':>15}")
    print("-" * 55)
    for cls_name, count in sorted(class_counts.items()):
        ratio = (count / total_images) * 100 if total_images > 0 else 0
        print(f"{cls_name:<15} {count:>15} {ratio:>14.1f}%")
    print("-" * 55)

    dups = {h: f for h, f in hash_to_files.items() if len(f) > 1}
    dup_count = sum(len(f) - 1 for f in dups.values())
    print(f"Số ảnh trùng lặp tuyệt đối (MD5 hash): {dup_count} ảnh")
    print("=" * 55 + "\n")


def main():
    # 1. Tải zip thông qua huggingface_hub (tự kiểm tra cache, không tải lại nếu đã có)
    zip_path = download_trashnet_zip()

    # 2. Giải nén
    extract_zip(zip_path, OUT_DIR)

    # 3. Phân tích thống kê thực tế
    analyze_dataset(OUT_DIR)


if __name__ == "__main__":
    main()