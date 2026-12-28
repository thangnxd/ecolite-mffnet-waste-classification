"""ResSeMo adaptation, DOI 10.1038/s41598-026-45814-5."""
import torch
from torch import nn
from torchvision import models


class ResSeMoAdapted(nn.Module):
    def __init__(self, pretrained=True, feature_size=7):
        super().__init__()
        weights = 'DEFAULT' if pretrained else None
        rx = models.resnext50_32x4d(weights=weights)
        mobile = models.mobilenet_v3_large(weights=weights)
        self.backbone = nn.ModuleList([
            nn.Sequential(*list(rx.children())[:7], nn.AdaptiveAvgPool2d(feature_size)),
            mobile.features,
        ])
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(1024, 64, 1),
                                nn.ReLU(), nn.Conv2d(64, 1024, 1), nn.Sigmoid())
        self.fuse = nn.Conv2d(1024 + 960, 256, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Hardswish(), nn.Dropout(0.2),
                                  nn.Linear(256, 6))

    def classify(self, texture, semantic):
        features = torch.cat([texture * self.se(texture), semantic], dim=1)
        return self.head(self.pool(self.fuse(features)))

    def forward(self, x):
        return self.classify(self.backbone[0](x), self.backbone[1](x))
