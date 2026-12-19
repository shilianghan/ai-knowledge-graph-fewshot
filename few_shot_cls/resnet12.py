"""
resnet12.py —— 小样本领域标准轻量 ResNet-12 主干网络

职责：
  复现 few-shot 领域常用的 ResNet-12 结构，输入 84×84×3 图像，
  输出特征向量（不做最终分类），特征维度默认 640，交给 model.py 的
  均值-方差校准与原型模块使用。

说明：
  - 参考 SimpleShot / TADAM 等小样本工作的 ResNet-12 变体；
  - 每个 ResBlock 内 3 个 3×3 卷积 + 残差连接，通道数 64/128/256/512；
  - 输出层用全局平均池化 + flatten，得到 [B, 640] 特征。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURE_DIM = 640


class ResidualBlock(nn.Module):
    """ResNet-12 的基础残差块：3 个 3×3 卷积 + BN + LeakyReLU + 残差连接。"""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class ResNet12(nn.Module):
    """ResNet-12 主干：输出 640 维特征向量（不做分类头）。"""

    def __init__(self, in_channels: int = 3, feat_dim: int = FEATURE_DIM):
        super().__init__()
        self.in_channels = in_channels
        self.feat_dim = feat_dim

        # 第一层：3×3 卷积 + BN + ReLU（下采样到 42×42）
        self.layer0 = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),
        )

        # 四组残差块，通道 64/128/256/512
        self.layer1 = self._make_layer(64, 64, 1)
        self.layer2 = self._make_layer(64, 128, 1)
        self.layer3 = self._make_layer(128, 256, 1)
        self.layer4 = self._make_layer(256, 512, 1)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, feat_dim)

        self._init_weights()

    def _make_layer(self, in_ch: int, out_ch: int, blocks: int) -> nn.Sequential:
        layers = [ResidualBlock(in_ch, out_ch, stride=1)]
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="leaky_relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.layer0(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.pool(out)
        out = out.view(out.size(0), -1)
        return self.fc(out)


def build_resnet12(**kwargs) -> ResNet12:
    """工厂函数：构建 ResNet-12 主干。"""
    return ResNet12(**kwargs)


if __name__ == "__main__":
    model = ResNet12()
    x = torch.randn(8, 3, 84, 84)
    y = model(x)
    print(f"[ResNet12] 输入 {tuple(x.shape)} -> 特征 {tuple(y.shape)}")
    total = sum(p.numel() for p in model.parameters())
    print(f"[ResNet12] 参数量 {total / 1e6:.2f}M")
