"""
model.py —— 改进小样本分类模型：特征均值-方差校准 + 原型自适应更新

职责：
  1. 输入 ResNet12 输出的图像特征；
  2. 特征均值-方差校准单元：对支撑集特征做均值/方差统计与分布校准，
     缓解 CNN 在小样本下特征分布漂移（feature shift）；
  3. 原型自适应更新：不再用支撑特征简单平均得到原型，而是用可学习权重
     动态更新每类原型，降低少量样本导致的原型估计偏差；
  4. 损失：分类交叉熵 + 分布对齐正则项（约束校准后特征分布不过度偏移）；
  5. 对外接口：输入支撑集/查询集特征，输出查询样本的分类预测（logits/预测类别）。

消融开关（供 train_main.py 使用）：
  - use_calibration：是否启用特征均值-方差校准；
  - use_adaptive_proto：是否启用原型自适应更新；
  两个开关都关时退化为朴素原型网络（Baseline 的一部分）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FewShotModel(nn.Module):
    """主干 + 校准 + 原型分类头的组合模块。

    Args:
        backbone: 特征提取网络（如 ResNet12），输出 [B, D] 特征。
        feat_dim: 特征维度。
        use_calibration: 是否启用特征均值-方差校准。
        use_adaptive_proto: 是否启用原型自适应更新。
        dist_align_lambda: 分布对齐正则项系数。
    """

    def __init__(self, backbone: nn.Module, feat_dim: int = 640,
                 use_calibration: bool = True, use_adaptive_proto: bool = True,
                 dist_align_lambda: float = 0.1):
        super().__init__()
        self.backbone = backbone
        self.feat_dim = feat_dim
        self.use_calibration = use_calibration
        self.use_adaptive_proto = use_adaptive_proto
        self.lam = dist_align_lambda

        # 校准单元的缩放/平移参数（可学习，初始化为恒等变换）
        self.cal_scale = nn.Parameter(torch.ones(1, feat_dim))
        self.cal_shift = nn.Parameter(torch.zeros(1, feat_dim))

        # 原型自适应更新的可学习权重：对每个支撑样本赋予动态权重
        self.proto_weight_net = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 2),
            nn.ReLU(),
            nn.Linear(feat_dim // 2, 1),
        )

    def extract(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def calibrate(self, support_feat: torch.Tensor, query_feat: torch.Tensor):
        """特征均值-方差校准。

        以支撑集特征的均值/标准差为锚，对查询特征做标准化后再映射回原分布尺度，
        对齐支撑与查询的特征分布，缓解分布漂移。
        """
        if not self.use_calibration:
            return support_feat, query_feat
        # 支撑集统计量
        mu = support_feat.mean(dim=0, keepdim=True)
        sigma = support_feat.std(dim=0, keepdim=True) + 1e-6
        # 对查询特征标准化（用支撑统计量）
        q_norm = (query_feat - mu) / sigma
        # 可学习缩放/平移，映射回合理尺度
        q_cal = q_norm * self.cal_scale + self.cal_shift
        # 支撑特征同样归一（保持对称性）
        s_norm = (support_feat - mu) / sigma
        s_cal = s_norm * self.cal_scale + self.cal_shift
        return s_cal, q_cal

    def compute_prototypes(self, support_feat: torch.Tensor, support_labels: torch.Tensor,
                           n_way: int):
        """计算每类原型。

        - 关闭自适应：直接对同类支撑特征求平均（朴素原型）；
        - 开启自适应：用可学习权重对每个支撑样本加权求和，动态更新原型。

        用 one-hot 矩阵乘法向量化按类聚合，避免逐类 for 循环，
        在 GPU / 大数据量下显著减少 Python 开销，数值结果与原实现等价。
        """
        labels = support_labels.long()
        # one-hot: [N, n_way]，同类行和为 1 用于平均；加权原型则乘权重
        one_hot = F.one_hot(labels, num_classes=n_way).to(support_feat.dtype)  # [N, n_way]

        if not self.use_adaptive_proto:
            # 朴素原型：one-hot 归一化后左乘特征，一次性得到 [n_way, D]
            counts = one_hot.sum(dim=0, keepdim=True).clamp(min=1.0)  # [1, n_way]
            normed = one_hot / counts  # 每列和为 1
            return (normed.t() @ support_feat)  # [n_way, D]

        # 可学习权重：对每个支撑样本算一个标量权重，同类内部 softmax 归一后加权
        weights = self.proto_weight_net(support_feat).squeeze(-1)  # [N]
        # 在 one-hot 掩码下做 softmax，实现「同类内部归一」：
        # 对非本类位置置 -inf，softmax 后同类和为 1、异类为 0
        masked = weights.unsqueeze(1) * one_hot + (one_hot - 1) * 1e9
        w_norm = torch.softmax(masked, dim=0)  # [N, n_way]，每列和为 1
        return (w_norm.t() @ support_feat)  # [n_way, D]

    def forward(self, support_x, support_y, query_x, n_way: int):
        """输入图像张量，输出查询样本对各类的 logits。

        返回 (logits, aux)：
          logits: [n_way*q_query, n_way]
          aux: dict，含 dist_align_loss（分布对齐正则项，用于训练损失）
        """
        s_feat = self.extract(support_x)
        q_feat = self.extract(query_x)

        s_feat_cal, q_feat_cal = self.calibrate(s_feat, q_feat)

        protos = self.compute_prototypes(s_feat_cal, support_y, n_way)

        # 查询特征与原型做余弦/欧氏距离打分
        # 使用归一化后的余弦相似度作为 logits（稳定、尺度无关）
        q_norm = F.normalize(q_feat_cal, dim=-1)
        p_norm = F.normalize(protos, dim=-1)
        logits = q_norm @ p_norm.t()  # [q, n_way]

        # 分布对齐正则：约束校准后的支撑特征分布与原始分布不过度偏移
        dist_align_loss = torch.zeros((), device=s_feat.device, dtype=s_feat.dtype)
        if self.use_calibration:
            dist_align_loss = F.mse_loss(s_feat_cal, F.normalize(s_feat, dim=-1))

        return logits, {"dist_align_loss": dist_align_loss, "prototypes": protos}


def classification_loss(logits: torch.Tensor, query_labels: torch.Tensor,
                        dist_align_loss: torch.Tensor, lam: float):
    """组合损失：交叉熵 + λ·分布对齐正则。"""
    ce = F.cross_entropy(logits, query_labels)
    return ce + lam * dist_align_loss


def predict(logits: torch.Tensor) -> torch.Tensor:
    """logits -> 预测类别索引。"""
    return logits.argmax(dim=-1)


if __name__ == "__main__":
    # 自检：构造随机特征，验证前向与损失
    from resnet12 import ResNet12

    backbone = ResNet12()
    model = FewShotModel(backbone, use_calibration=True, use_adaptive_proto=True)

    n_way, k_shot, q_query = 5, 1, 3
    sx = torch.randn(n_way * k_shot, 3, 84, 84)
    sy = torch.arange(n_way).repeat_interleave(k_shot)
    qx = torch.randn(n_way * q_query, 3, 84, 84)
    qy = torch.arange(n_way).repeat_interleave(q_query)

    logits, aux = model(sx, sy, qx, n_way)
    loss = classification_loss(logits, qy, aux["dist_align_loss"], 0.1)
    pred = predict(logits)
    print(f"[model] logits {tuple(logits.shape)} -> 预测 {pred.tolist()}")
    print(f"[model] 真实 {qy.tolist()}")
    print(f"[model] 损失 {loss.item():.4f}  分布对齐 {aux['dist_align_loss'].item():.4f}")
