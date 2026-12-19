"""
train_maml.py —— MAML 元学习基线训练脚本

职责：
  1. 基于 ResNet12 搭建 MAML（Model-Agnostic Meta-Learning）元学习基线；
  2. 实现内层快速适配循环（inner-loop）与外层元更新循环（outer-loop）；
  3. 使用自建口红小样本数据集训练 MAML，作为主实验的对比基线；
  4. 保存训练完成的 MAML 权重（.pth），供后续对比与推理使用。

约定：
  - 数据集用 dataset.py 的 EpisodeSampler 做 episode 训练；
  - MAML 用一阶近似（first-order approximation），省略二阶梯度以降低计算/内存开销；
  - 输出目录默认 few_shot_cls/checkpoints。
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import (LipstickDataset, EpisodeSampler, CachedEpisodeSampler,
                     list_classes, split_classes, label_to_cn)
from resnet12 import ResNet12

CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"


def _remap_episode_labels(sy, qy):
    """把 episode 内的全局类别索引映射为 0~n_way-1 的局部标签。

    采样器返回的是数据集里的全局类别下标（0..len(classes)-1），而分类头只有
    n_way 个输出。不重映射时，一旦抽到下标 >= n_way 的类别，交叉熵就会报
    IndexError: Target 5 is out of bounds（训练类别 6 个、n_way=5 时必现）。
    """
    uniq = torch.unique(sy)
    mapping = {int(u): i for i, u in enumerate(uniq)}
    sy_local = torch.tensor([mapping[int(y)] for y in sy.tolist()], dtype=torch.long, device=sy.device)
    qy_local = torch.tensor([mapping[int(y)] for y in qy.tolist()], dtype=torch.long, device=qy.device)
    return sy_local, qy_local


class MAMLModel(nn.Module):
    """MAML 基线：ResNet12 主干 + 线性分类头，内层在支撑集上快速适应。"""

    def __init__(self, feat_dim: int = 640, n_way: int = 5):
        super().__init__()
        self.backbone = ResNet12()
        self.classifier = nn.Linear(feat_dim, n_way)

    def forward(self, x):
        return self.classifier(self.backbone(x))

    def inner_adapt(self, support_x, support_y, inner_steps=1, inner_lr=0.01):
        """内层快速适配：在支撑集上做少量梯度步，返回适配后的权重（一阶近似）。

        用 torch.func.functional_call 以 fast_weights 做前向，使 autograd 能对
        fast_weights 求梯度；内层循环结束后 detach，避免二阶梯度（一阶 MAML）。
        """
        fast_weights = {k: p.clone() for k, p in self.named_parameters()}
        for _ in range(inner_steps):
            logits = self._functional_forward(support_x, fast_weights)
            loss = F.cross_entropy(logits, support_y)
            grads = torch.autograd.grad(loss, list(fast_weights.values()), create_graph=False)
            fast_weights = {
                k: w - inner_lr * g
                for k, w, g in zip(fast_weights.keys(), fast_weights.values(), grads)
            }
        return fast_weights

    def _functional_forward(self, x, params_dict):
        """用 params_dict 作为参数做前向（不修改模块自身参数）。"""
        from torch.func import functional_call
        return functional_call(self, params_dict, (x,))

    def _forward_with_weights(self, x, fast_weights):
        """用 fast_weights（dict 或 list）做前向。"""
        if isinstance(fast_weights, dict):
            return self._functional_forward(x, fast_weights)
        # list 形式：临时替换参数 data 做前向（仅评估用，不追踪梯度）
        orig = [p.data.clone() for p in self.parameters()]
        for p, w in zip(self.parameters(), fast_weights):
            p.data = w.data
        out = self.forward(x)
        for p, o in zip(self.parameters(), orig):
            p.data = o
        return out


def train_maml(train_classes, val_classes, n_way=5, k_shot=1, q_query=5,
               epochs=5, episodes_per_epoch=50, inner_steps=1, inner_lr=0.01,
               outer_lr=1e-3, seed=42, device="cpu"):
    """训练 MAML 基线，返回最终模型。"""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    root = Path(__file__).resolve().parent / "lip_fewshot"
    train_ds = LipstickDataset(root, classes=train_classes)
    # 用缓存采样器：图片只预处理一次，避免每个 episode 重复解码
    train_sampler = CachedEpisodeSampler(train_ds, n_way=n_way, k_shot=k_shot,
                                         q_query=q_query, seed=seed)

    model = MAMLModel(feat_dim=640, n_way=n_way).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=outer_lr)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss, total_acc = 0.0, 0.0
        for _ in range(episodes_per_epoch):
            sx, sy, qx, qy = train_sampler.sample()
            sx = sx.to(device) if isinstance(sx, torch.Tensor) else torch.from_numpy(sx).to(device)
            sy = sy.to(device) if isinstance(sy, torch.Tensor) else torch.from_numpy(sy).to(device)
            qx = qx.to(device) if isinstance(qx, torch.Tensor) else torch.from_numpy(qx).to(device)
            qy = qy.to(device) if isinstance(qy, torch.Tensor) else torch.from_numpy(qy).to(device)

            # 修复：全局类别索引 -> episode 局部标签 0~n_way-1（原来直接用全局索引，会越界）
            sy, qy = _remap_episode_labels(sy, qy)

            fast_weights = model.inner_adapt(sx, sy, inner_steps, inner_lr)
            # 用 fast_weights 评估查询集（一阶近似：直接对副本算 loss，梯度回传到原始参数）
            # 简化：用当前参数 + 一次内层更新后的参数近似
            logits = model._forward_with_weights(qx, fast_weights)
            loss = F.cross_entropy(logits, qy)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_acc += (logits.argmax(-1) == qy).float().mean().item()

        avg_loss = total_loss / episodes_per_epoch
        avg_acc = total_acc / episodes_per_epoch
        if epoch == 1:
            print(f"[MAML] 每 episode：{n_way}-way {k_shot}-shot，"
                  f"支撑 {n_way * k_shot} 张 / 查询 {n_way * q_query} 张")
        print(f"[MAML] epoch {epoch}/{epochs}  loss={avg_loss:.4f}  "
              f"query_acc={avg_acc:.4f}")

    return model


def main():
    ap = argparse.ArgumentParser(description="MAML 元学习基线训练")
    ap.add_argument("--n-way", type=int, default=5)
    ap.add_argument("--k-shot", type=int, default=1)
    ap.add_argument("--q-query", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--inner-steps", type=int, default=1)
    ap.add_argument("--inner-lr", type=float, default=0.01)
    ap.add_argument("--outer-lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent / "lip_fewshot"
    classes = list_classes(root)
    # 小样本类别划分：与主实验保持一致
    train, val, test = split_classes(root, seed=args.seed)
    print(f"[MAML] 类别划分 train={train} val={val} test={test}")

    model = train_maml(
        train, val, n_way=args.n_way, k_shot=args.k_shot, q_query=args.q_query,
        epochs=args.epochs, episodes_per_epoch=args.episodes,
        inner_steps=args.inner_steps, inner_lr=args.inner_lr,
        outer_lr=args.outer_lr, seed=args.seed, device=args.device,
    )

    CKPT_DIR.mkdir(exist_ok=True)
    ckpt = CKPT_DIR / "maml_baseline.pth"
    torch.save({
        "model_state": model.state_dict(),
        "n_way": args.n_way,
        "config": vars(args),
    }, ckpt)
    print(f"[MAML] 权重已保存：{ckpt}")


if __name__ == "__main__":
    main()
