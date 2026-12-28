"""Ablation and Comparative Study on TrashNet (2,527 images).

Compares 4 architectures + INT8 quantized proposed model:
1. BaselineCNN: Lightweight Custom CNN (Proposal Baseline)
2. MobileNetV2Lite: MobileNetV2 width=0.5 backbone (Paper 1 & 2 Backbone)
3. PaperMFFMobileNetV2: Faithful MFF-MobileNetV2 (Dai, CONF-SPML 2026) with
   standard 3x3 parallel dilated convs (d=1,2,3) and SENet attention
4. EcoLiteMFFNet (Proposed): MobileNetV2 backbone + Depthwise Separable
   Dilated MFF (DS-MFF) + Dual-Pooling Channel & Spatial Attention +
   Residual Fusion + Label Smoothing & CutMix regularization
5. EcoLiteMFFNet-INT8: Post-Training Static INT8 Quantized proposed model
"""

import copy
import glob
import json
import argparse
import os
import random
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

torch.set_num_threads(8)
torch.backends.quantized.engine = "onednn"

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMG_SIZE = 96
FEAT_HW = 6  # 96 / 16 = 6 after 4 stride-2 stages
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "local_cpu")


def get_checkpoint_path(filename, for_write=False):
    """Prefer project/models/local_cpu, falling back to %TEMP% if read-only."""
    preferred = os.path.join(LOCAL_MODEL_DIR, filename)
    if not for_write:
        if os.path.exists(preferred):
            return preferred
        return os.path.join(tempfile.gettempdir(), filename)
    try:
        os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)
        probe = os.path.join(LOCAL_MODEL_DIR, ".write_probe")
        with open(probe, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(probe)
        return preferred
    except OSError:
        return os.path.join(tempfile.gettempdir(), filename)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class FastRAMTrashDataset(Dataset):
    """In-memory TrashNet dataset with trash-specific augmentations."""

    def __init__(self, tensors, labels, is_train=True):
        self.tensors = tensors
        self.labels = labels
        self.is_train = is_train
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.tensors)

    def __getitem__(self, idx):
        x = self.tensors[idx].clone()
        if self.is_train:
            if random.random() > 0.5:
                x = torch.flip(x, dims=[2])
            if random.random() > 0.75:
                x = torch.flip(x, dims=[1])
            if random.random() > 0.5:
                k = random.randint(1, 3)
                x = torch.rot90(x, k, dims=[1, 2])
            if random.random() > 0.5:
                factor = random.uniform(0.85, 1.15)
                x = torch.clamp(x * factor, 0.0, 1.0)
            # Random Erasing (from Paper 2: MFF-MobileNetV2)
            if random.random() > 0.65:
                _, h, w = x.shape
                eh = random.randint(8, 20)
                ew = random.randint(8, 20)
                top = random.randint(0, h - eh)
                left = random.randint(0, w - ew)
                x[:, top : top + eh, left : left + ew] = random.uniform(0.25, 0.75)

        x = (x - self.mean) / self.std
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


# ==============================================================================
# SHARED BUILDING BLOCKS & 4 ARCHITECTURES
# ==============================================================================
class InvertedResidual(nn.Module):
    """MobileNetV2 Inverted Residual block compatible with INT8 quantization."""

    def __init__(self, inp, oup, stride, expand_ratio):
        super().__init__()
        self.use_res = stride == 1 and inp == oup
        hid = int(round(inp * expand_ratio))
        layers = []
        if expand_ratio != 1:
            layers += [
                nn.Conv2d(inp, hid, 1, bias=False),
                nn.BatchNorm2d(hid),
                nn.ReLU6(inplace=False),
            ]
        layers += [
            nn.Conv2d(hid, hid, 3, stride, 1, groups=hid, bias=False),
            nn.BatchNorm2d(hid),
            nn.ReLU6(inplace=False),
            nn.Conv2d(hid, oup, 1, bias=False),
            nn.BatchNorm2d(oup),
        ]
        self.conv = nn.Sequential(*layers)
        self.skip_add = torch.ao.nn.quantized.FloatFunctional()

    def forward(self, x):
        if self.use_res:
            return self.skip_add.add(x, self.conv(x))
        return self.conv(x)


def build_mobilenetv2_backbone(width=0.5):
    """Shared MobileNetV2 feature extractor ending at stride-16 (6x6 for 96x96)."""
    c = lambda ch: max(8, int(round(ch * width)))
    layers = [
        nn.Conv2d(3, c(32), 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(c(32)),
        nn.ReLU6(inplace=False),
    ]
    cfgs = [
        (1, 16, 1, 1),
        (4, 24, 2, 2),
        (4, 32, 2, 2),
        (4, 64, 2, 2),
        (4, 96, 1, 1),
        (4, 160, 1, 1),
    ]
    inp = c(32)
    for t, ch, n, s in cfgs:
        oup = c(ch)
        for i in range(n):
            layers.append(InvertedResidual(inp, oup, s if i == 0 else 1, t))
            inp = oup
    last_c = c(512)
    layers += [
        nn.Conv2d(inp, last_c, 1, bias=False),
        nn.BatchNorm2d(last_c),
        nn.ReLU6(inplace=False),
    ]
    return nn.Sequential(*layers), last_c


class BaselineCNN(nn.Module):
    """Model 1: Proposal Baseline Lightweight Custom CNN."""

    def __init__(self, num_classes=6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(48, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(96, 160, 3, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(160, 80),
            nn.ReLU(inplace=True),
            nn.Linear(80, num_classes),
        )

    def forward(self, x):
        x = torch.flatten(self.features(x), 1)
        return self.classifier(x)


class MobileNetV2Lite(nn.Module):
    """Model 2: MobileNetV2 Baseline (Backbone of Paper 1 & Paper 2)."""

    def __init__(self, num_classes=6, width=0.5):
        super().__init__()
        self.backbone, out_c = build_mobilenetv2_backbone(width)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(out_c, num_classes),
        )

    def forward(self, x):
        x = torch.flatten(self.pool(self.backbone(x)), 1)
        return self.classifier(x)


class PaperMFFMobileNetV2(nn.Module):
    """Model 3: Paper 2 (Dai, CONF-SPML 2026) MFF-MobileNetV2.

    Standard 1x1 compression + 3 parallel standard 3x3 dilated convs (d=1,2,3)
    + SENet channel attention.
    """

    def __init__(self, num_classes=6, width=0.5, mid_c=128):
        super().__init__()
        self.backbone, out_c = build_mobilenetv2_backbone(width)
        self.compress = nn.Sequential(
            nn.Conv2d(out_c, mid_c, 1, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.ReLU6(inplace=True),
        )
        self.b1 = nn.Sequential(
            nn.Conv2d(mid_c, mid_c, 3, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.ReLU6(inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(mid_c, mid_c, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.ReLU6(inplace=True),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(mid_c, mid_c, 3, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.ReLU6(inplace=True),
        )
        fused_c = mid_c * 3
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(fused_c, fused_c // 8),
            nn.ReLU(inplace=True),
            nn.Linear(fused_c // 8, fused_c),
            nn.Sigmoid(),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(fused_c, num_classes),
        )

    def forward(self, x):
        f = self.compress(self.backbone(x))
        cat = torch.cat([self.b1(f), self.b2(f), self.b3(f)], dim=1)
        w = self.se(cat).unsqueeze(-1).unsqueeze(-1)
        out = torch.flatten(self.pool(cat * w), 1)
        return self.classifier(out)


class EcoLiteMFFNet(nn.Module):
    """Model 4 (Proposed): Lightweight Depthwise MFF + Dual-Pool Spatial-Channel Attention.

    Improvements over Paper MFF-MobileNetV2:
    1. Depthwise Separable Dilated MFF (DS-MFF) replaces heavy standard 3x3 dilated convs.
    2. Residual skip fusion preserves clean compressed features.
    3. Dual-Pooling Channel Attention (Avg + Max) retains specular highlights on
       plastic/glass/metal, paired with 7x7 Spatial Attention to suppress background.
    4. QuantStub/DeQuantStub + FloatFunctional for Post-Training Static INT8 deployment.
    """

    def __init__(self, num_classes=6, width=0.5, mid_c=128, feat_hw=FEAT_HW):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.backbone, out_c = build_mobilenetv2_backbone(width)
        self.compress = nn.Sequential(
            nn.Conv2d(out_c, mid_c, 1, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.ReLU6(inplace=False),
        )
        self.dw1 = nn.Sequential(
            nn.Conv2d(mid_c, mid_c, 3, padding=1, dilation=1, groups=mid_c, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.ReLU6(inplace=False),
        )
        self.dw2 = nn.Sequential(
            nn.Conv2d(mid_c, mid_c, 3, padding=2, dilation=2, groups=mid_c, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.ReLU6(inplace=False),
        )
        self.dw3 = nn.Sequential(
            nn.Conv2d(mid_c, mid_c, 3, padding=3, dilation=3, groups=mid_c, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.ReLU6(inplace=False),
        )
        self.ff_cat = torch.ao.nn.quantized.FloatFunctional()
        self.pw_fuse = nn.Sequential(
            nn.Conv2d(mid_c * 3, mid_c, 1, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.ReLU6(inplace=False),
        )
        self.ff_res = torch.ao.nn.quantized.FloatFunctional()

        # Dual-Pooling Channel Attention (separate MLPs keep static INT8 calibration clean)
        self.avgp = nn.AdaptiveAvgPool2d((1, 1))
        self.maxp = nn.MaxPool2d(feat_hw)
        self.ca_avg = nn.Sequential(
            nn.Linear(mid_c, mid_c // 4),
            nn.ReLU(inplace=False),
            nn.Linear(mid_c // 4, mid_c),
        )
        self.ca_max = nn.Sequential(
            nn.Linear(mid_c, mid_c // 4),
            nn.ReLU(inplace=False),
            nn.Linear(mid_c // 4, mid_c),
        )
        self.ff_ca = torch.ao.nn.quantized.FloatFunctional()
        self.sig_ca = nn.Sigmoid()
        self.ff_mul_ca = torch.ao.nn.quantized.FloatFunctional()

        # Spatial Attention + Classifier in FP32 (tiny 98-param spatial conv)
        self.dequant_sp = torch.ao.quantization.DeQuantStub()
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid(),
        )
        self.dropout = nn.Dropout(0.3)
        self.head = nn.Linear(mid_c, num_classes)

    def forward(self, x):
        xq = self.quant(x)
        f = self.compress(self.backbone(xq))
        cat = self.ff_cat.cat([self.dw1(f), self.dw2(f), self.dw3(f)], dim=1)
        m = self.pw_fuse(cat)
        out = self.ff_res.add(f, m)

        a = torch.flatten(self.avgp(out), 1)
        mx = torch.flatten(self.maxp(out), 1)
        ca = self.sig_ca(self.ff_ca.add(self.ca_avg(a), self.ca_max(mx))).unsqueeze(-1).unsqueeze(-1)
        out = self.ff_mul_ca.mul(out, ca)

        out_f = self.dequant_sp(out)
        avg_s = torch.mean(out_f, dim=1, keepdim=True)
        max_s, _ = torch.max(out_f, dim=1, keepdim=True)
        sa = self.spatial(torch.cat([avg_s, max_s], dim=1))
        out_f = out_f * sa

        pooled = torch.flatten(self.avgp(out_f), 1)
        return self.head(self.dropout(pooled))


# ==============================================================================
# TRAINING & EVALUATION ENGINE
# ==============================================================================
def apply_cutmix(x, y, alpha=0.4):
    """Apply CutMix batch augmentation returning mixed images and targets."""
    lam = np.random.beta(alpha, alpha)
    rand_index = torch.randperm(x.size(0))
    y_a, y_b = y, y[rand_index]
    _, _, h, w = x.shape
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(w * cut_rat)
    cut_h = int(h * cut_rat)
    cx = np.random.randint(w)
    cy = np.random.randint(h)
    bbx1 = np.clip(cx - cut_w // 2, 0, w)
    bby1 = np.clip(cy - cut_h // 2, 0, h)
    bbx2 = np.clip(cx + cut_w // 2, 0, w)
    bby2 = np.clip(cy + cut_h // 2, 0, h)
    x_mix = x.clone()
    x_mix[:, :, bby1:bby2, bbx1:bbx2] = x[rand_index, :, bby1:bby2, bbx1:bbx2]
    lam_adj = 1.0 - ((bbx2 - bbx1) * (bby2 - bby1) / (w * h))
    return x_mix, y_a, y_b, lam_adj


def evaluate_loader(model, loader):
    """Evaluate model accuracy, macro F1, and per-class report on a DataLoader."""
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            preds = torch.argmax(out, dim=1)
            y_true.extend(y.numpy().tolist())
            y_pred.extend(preds.numpy().tolist())
    acc = accuracy_score(y_true, y_pred) * 100.0
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")
    report = classification_report(
        y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "acc": round(acc, 2),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "report": report,
        "cm": cm,
    }


def benchmark_single_image_latency(model, runs=150):
    """Measure average single-image inference latency (ms) and FPS on CPU."""
    model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        for _ in range(15):
            _ = model(dummy)
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(dummy)
        dt = time.perf_counter() - t0
    latency_ms = (dt / runs) * 1000.0
    fps = 1000.0 / latency_ms
    return round(latency_ms, 2), round(fps, 1)


def train_and_evaluate(
    name,
    model,
    train_loader,
    val_loader,
    test_loader,
    full_loader,
    class_weights,
    epochs=22,
    use_cutmix=False,
    label_smoothing=0.0,
    weight_filename="model.pth",
):
    """Train one model with OneCycleLR and evaluate all metrics cleanly."""
    print(f"\n{'='*70}")
    print(f"HUAN LUYEN MO HINH: {name}")
    print(f"{'='*70}")

    existing_path = get_checkpoint_path(weight_filename, for_write=False)
    save_path = get_checkpoint_path(weight_filename, for_write=True)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if os.path.exists(existing_path):
        print(f"  [RESUME] Da tim thay checkpoint: {existing_path} -> Bo qua train, nap lai weights!", flush=True)
        model.load_state_dict(torch.load(existing_path, map_location="cpu"))
        file_size_kb = round(os.path.getsize(existing_path) / 1024.0, 1)
        file_size_mb = round(file_size_kb / 1024.0, 2)
        val_res = evaluate_loader(model, val_loader)
        test_res = evaluate_loader(model, test_loader)
        full_res = evaluate_loader(model, full_loader)
        latency_ms, fps = benchmark_single_image_latency(model)
        print(
            f"--> {name} (RESUMED): Params={params:,} | Size={file_size_mb:.2f}MB ({file_size_kb}KB) | "
            f"Val={val_res['acc']:.2f}% | Test={test_res['acc']:.2f}% (F1={test_res['macro_f1']:.4f}) | "
            f"Full={full_res['acc']:.2f}% | Latency={latency_ms}ms ({fps} FPS)",
            flush=True,
        )
        return {
            "name": name,
            "params": params,
            "file_size_kb": file_size_kb,
            "file_size_mb": file_size_mb,
            "train_time_s": 0.0,
            "best_val_acc": val_res["acc"],
            "test": test_res,
            "full": full_res,
            "latency_ms": latency_ms,
            "fps": fps,
            "weight_path": existing_path,
            "history": [],
        }, model

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.004,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.2,
    )

    best_val_acc = -1.0
    best_state = None
    history = []
    t_train_start = time.time()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            optimizer.zero_grad()
            if use_cutmix and random.random() < 0.25:
                x_mix, y_a, y_b, lam = apply_cutmix(x, y, alpha=0.4)
                out = model(x_mix)
                loss = lam * criterion(out, y_a) + (1.0 - lam) * criterion(out, y_b)
            else:
                out = model(x)
                loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            scheduler.step()

            running_loss += loss.item() * x.size(0)
            preds = torch.argmax(out, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

        val_res = evaluate_loader(model, val_loader)
        tr_acc = (correct / total) * 100.0
        va_acc = val_res["acc"]
        mark = ""
        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            best_state = copy.deepcopy(model.state_dict())
            mark = " [*Best*]"
        history.append(
            {
                "epoch": epoch,
                "loss": round(running_loss / total, 4),
                "train_acc": round(tr_acc, 2),
                "val_acc": round(va_acc, 2),
            }
        )
        if epoch in [1, 5, 10, 15, 20, epochs] or mark:
            print(
                f"  Epoch [{epoch:02d}/{epochs:02d}] Loss: {running_loss/total:.4f} | "
                f"Train: {tr_acc:.2f}% | Val: {va_acc:.2f}% | {time.time()-ep_t0:.1f}s{mark}",
                flush=True,
            )

    train_time_s = round(time.time() - t_train_start, 1)
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), save_path)
    file_size_kb = round(os.path.getsize(save_path) / 1024.0, 1)
    file_size_mb = round(file_size_kb / 1024.0, 2)

    test_res = evaluate_loader(model, test_loader)
    full_res = evaluate_loader(model, full_loader)
    latency_ms, fps = benchmark_single_image_latency(model)

    print(
        f"--> {name} HOAN TAT ({train_time_s}s): "
        f"Params={params:,} | Size={file_size_mb:.2f}MB ({file_size_kb}KB) | "
        f"Val={best_val_acc:.2f}% | Test={test_res['acc']:.2f}% (F1={test_res['macro_f1']:.4f}) | "
        f"Full={full_res['acc']:.2f}% | Latency={latency_ms}ms ({fps} FPS)"
    )

    return {
        "name": name,
        "params": params,
        "file_size_kb": file_size_kb,
        "file_size_mb": file_size_mb,
        "train_time_s": train_time_s,
        "best_val_acc": best_val_acc,
        "test": test_res,
        "full": full_res,
        "latency_ms": latency_ms,
        "fps": fps,
        "weight_path": save_path,
        "history": history,
    }, model


def quantize_ecolite_static_int8(fp32_model, train_loader, val_loader, test_loader, full_loader):
    """Apply Post-Training Static INT8 Quantization to EcoLiteMFFNet."""
    print(f"\n{'='*70}")
    print("NEN MO HINH DE XUAT BANG POST-TRAINING STATIC INT8 QUANTIZATION")
    print(f"{'='*70}")
    q_model = copy.deepcopy(fp32_model).eval()
    q_model.qconfig = torch.ao.quantization.get_default_qconfig("x86")
    # Keep tiny 98-param spatial conv and 6-class linear head in FP32
    q_model.spatial.qconfig = None
    q_model.head.qconfig = None

    prepared = torch.ao.quantization.prepare(q_model)
    with torch.no_grad():
        for i, (x, _) in enumerate(train_loader):
            _ = prepared(x)
            if i >= 10:
                break
    quantized = torch.ao.quantization.convert(prepared)

    save_path = get_checkpoint_path("waste_ecolite_int8.pth", for_write=True)
    torch.save(quantized.state_dict(), save_path)
    file_size_kb = round(os.path.getsize(save_path) / 1024.0, 1)
    file_size_mb = round(file_size_kb / 1024.0, 2)

    val_res = evaluate_loader(quantized, val_loader)
    test_res = evaluate_loader(quantized, test_loader)
    full_res = evaluate_loader(quantized, full_loader)
    latency_ms, fps = benchmark_single_image_latency(quantized)

    print(
        f"--> EcoLite-MFFNet (INT8): Size={file_size_mb:.2f}MB ({file_size_kb}KB) | "
        f"Val={val_res['acc']:.2f}% | Test={test_res['acc']:.2f}% (F1={test_res['macro_f1']:.4f}) | "
        f"Full={full_res['acc']:.2f}% | Latency={latency_ms}ms ({fps} FPS)"
    )

    return {
        "name": "EcoLite-MFFNet (Static INT8)",
        "params": sum(p.numel() for p in fp32_model.parameters()),
        "file_size_kb": file_size_kb,
        "file_size_mb": file_size_mb,
        "train_time_s": 0.0,
        "best_val_acc": val_res["acc"],
        "test": test_res,
        "full": full_res,
        "latency_ms": latency_ms,
        "fps": fps,
        "weight_path": save_path,
        "history": [],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-ressemo", action="store_true",
                        help="Add ResSeMoAdapted trained from scratch at 96x96")
    args = parser.parse_args()
    set_seed(42)
    data_dir = os.path.join(PROJECT_ROOT, "data", "trashnet", "dataset-resized")
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}

    t0 = time.time()
    all_tensors, all_labels = [], []
    for c in CLASSES:
        for f in sorted(glob.glob(os.path.join(data_dir, c, "*.*"))):
            img = Image.open(f).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            all_tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
            all_labels.append(class_to_idx[c])
    print(f"Loaded {len(all_tensors)} images ({IMG_SIZE}x{IMG_SIZE}) into RAM in {time.time()-t0:.2f}s")

    indices = np.arange(len(all_tensors))
    train_idx, temp_idx, y_train, y_temp = train_test_split(
        indices, all_labels, test_size=0.30, random_state=42, stratify=all_labels
    )
    val_idx, test_idx, y_val, y_test = train_test_split(
        temp_idx, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    train_loader = DataLoader(
        FastRAMTrashDataset([all_tensors[i] for i in train_idx], y_train, is_train=True),
        batch_size=32,
        shuffle=True,
    )
    val_loader = DataLoader(
        FastRAMTrashDataset([all_tensors[i] for i in val_idx], y_val, is_train=False),
        batch_size=64,
        shuffle=False,
    )
    test_loader = DataLoader(
        FastRAMTrashDataset([all_tensors[i] for i in test_idx], y_test, is_train=False),
        batch_size=64,
        shuffle=False,
    )
    full_loader = DataLoader(
        FastRAMTrashDataset(all_tensors, all_labels, is_train=False),
        batch_size=64,
        shuffle=False,
    )

    counts = np.bincount(y_train)
    class_weights = torch.sqrt(
        torch.tensor([len(y_train) / (len(CLASSES) * cnt) for cnt in counts], dtype=torch.float32)
    )

    results = []

    res1, _ = train_and_evaluate(
        "1. Baseline Custom CNN",
        BaselineCNN(num_classes=6),
        train_loader, val_loader, test_loader, full_loader, class_weights,
        epochs=22, use_cutmix=False, label_smoothing=0.0,
        weight_filename="waste_baseline_cnn.pth",
    )
    results.append(res1)

    res2, _ = train_and_evaluate(
        "2. MobileNetV2-Lite (Paper 1 & 2 Backbone)",
        MobileNetV2Lite(num_classes=6, width=0.5),
        train_loader, val_loader, test_loader, full_loader, class_weights,
        epochs=22, use_cutmix=False, label_smoothing=0.0,
        weight_filename="waste_mobilenetv2_lite.pth",
    )
    results.append(res2)

    res3, _ = train_and_evaluate(
        "3. Paper MFF-MobileNetV2 (Dai 2026)",
        PaperMFFMobileNetV2(num_classes=6, width=0.5, mid_c=128),
        train_loader, val_loader, test_loader, full_loader, class_weights,
        epochs=22, use_cutmix=False, label_smoothing=0.0,
        weight_filename="waste_paper_mff.pth",
    )
    results.append(res3)

    res4, eco_model = train_and_evaluate(
        "4. Proposed EcoLite-MFFNet (Ours)",
        EcoLiteMFFNet(num_classes=6, width=0.5, mid_c=128, feat_hw=FEAT_HW),
        train_loader, val_loader, test_loader, full_loader, class_weights,
        epochs=22, use_cutmix=True, label_smoothing=0.06,
        weight_filename="waste_ecolite_fp32.pth",
    )
    results.append(res4)

    res5 = quantize_ecolite_static_int8(
        eco_model, train_loader, val_loader, test_loader, full_loader
    )
    results.append(res5)

    filename = "waste_ablation_results.json"
    if args.with_ressemo:
        from ressemo import ResSeMoAdapted
        set_seed(42)
        res, _ = train_and_evaluate(
            "ResSeMoAdapted (96x96, scratch)",
            ResSeMoAdapted(pretrained=False, feature_size=IMG_SIZE // 32),
            train_loader, val_loader, test_loader, full_loader, class_weights,
            epochs=22, use_cutmix=False, label_smoothing=0.0,
            weight_filename="waste_ressemo_96.pth",
        )
        results.append(res)
        filename = "waste_ablation_with_ressemo.json"
    out_json = get_checkpoint_path(filename, for_write=True)
    payload = {
        "img_size": IMG_SIZE,
        "feat_hw": FEAT_HW,
        "classes": CLASSES,
        "split": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx), "total": len(all_tensors)},
        "results": results,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n" + "=" * 88)
    print(f"{'Model':<42} | {'Params':>9} | {'Size':>8} | {'Val%':>6} | {'Test%':>6} | {'Full%':>6} | {'MacroF1':>7} | {'CPU ms':>7}")
    print("-" * 88)
    for r in results:
        print(
            f"{r['name']:<42} | {r['params']:>9,} | {r['file_size_kb']:>6.1f}KB | "
            f"{r['best_val_acc']:>5.2f}% | {r['test']['acc']:>5.2f}% | {r['full']['acc']:>5.2f}% | "
            f"{r['test']['macro_f1']:>7.4f} | {r['latency_ms']:>6.2f}"
        )
    print("=" * 88)
    print(f"Saved complete ablation JSON to: {out_json}")


if __name__ == "__main__":
    main()
