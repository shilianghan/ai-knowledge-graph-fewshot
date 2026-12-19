"""
train_main.py —— 主训练 & 消融实验入口（核心实验）
职责：
  1. 按小样本范式划分 meta-train / meta-val / meta-test 类别；
  2. 统一超参、统一 episode 采样，依次训练 5 组实验：
      ① Baseline     普通 ResNet12（仅交叉熵，朴素原型）
      ② MAML         元学习基线（调用 train_maml.py）
      ③ 仅特征均值-方差校准（无自适应原型）
      ④ 仅原型自适应更新（无特征校准）
      ⑤ 完整方案     特征校准 + 原型自适应（交叉熵 + 分布对齐正则）
  3. 每组在 meta-val 上验证选最优权重，在 meta-test（全新未见过类别）上测准确率；
  4. 记录每组小样本分类准确率，输出实验表格，供报告分析。
约定：
  - 数据集在 dataset.py 的 lip_fewshot；
  - 权重与结果默认输出到 few_shot_cls/checkpoints 与 few_shot_cls/results；
  - 模型为 prototypical 风格：训练用 N-way K-shot episode，测试直接用支撑集算原型分类。
"""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataset import (LipstickDataset, EpisodeSampler, CachedEpisodeSampler,
                     list_classes, split_classes,
                     label_to_cn, train_transform, eval_transform)
from resnet12 import ResNet12
from model import FewShotModel, classification_loss
BASE_DIR = Path(__file__).resolve().parent
CKPT_DIR = BASE_DIR / "checkpoints"
RESULT_DIR = BASE_DIR / "results"
EXPERIMENTS = [
    {"name": "baseline", "label": "Baseline 朴素ResNet12",
     "use_calibration": False, "use_adaptive_proto": False},
    {"name": "calib_only", "label": "仅特征均值-方差校准",
     "use_calibration": True, "use_adaptive_proto": False},
    {"name": "proto_only", "label": "仅原型自适应更新",
     "use_calibration": False, "use_adaptive_proto": True},
    {"name": "full", "label": "完整方案(校准+自适应原型)",
     "use_calibration": True, "use_adaptive_proto": True},
]

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def evaluate_prototypical(model: FewShotModel, support_x, support_y, query_x, query_y, n_way, device):
    """在给定 episode 上做原型分类，返回查询准确率。"""
    model.eval()
    with torch.no_grad():
        sx = support_x.to(device) if isinstance(support_x, torch.Tensor) else torch.from_numpy(support_x).to(device)
        sy = support_y.to(device) if isinstance(support_y, torch.Tensor) else torch.from_numpy(support_y).to(device)
        qx = query_x.to(device) if isinstance(query_x, torch.Tensor) else torch.from_numpy(query_x).to(device)
        qy = query_y.to(device) if isinstance(query_y, torch.Tensor) else torch.from_numpy(query_y).to(device)

        # ========== 新增：全局标签映射为 episode 局部标签 0~n_way-1 ==========
        unique_labels = torch.unique(sy)
        label_map = {int(u.item()): idx for idx, u in enumerate(unique_labels)}
        sy_local = torch.tensor([label_map[int(y.item())] for y in sy], dtype=sy.dtype, device=sy.device)
        qy_local = torch.tensor([label_map[int(y.item())] for y in qy], dtype=qy.dtype, device=qy.device)
        # =================================================================
        logits, _ = model(sx, sy_local, qx, n_way)
        acc = (logits.argmax(-1) == qy_local).float().mean().item()
    return acc

def _to_tensor(x, device):
    """numpy 或 tensor -> 指定设备上的 tensor（统一训练/评估输入转换）。"""
    return x.to(device) if isinstance(x, torch.Tensor) else torch.from_numpy(x).to(device)

def train_episodic(model: FewShotModel, sampler, n_way: int,
                   episodes: int, optimizer, lam: float, device: str) -> float:
    """在若干 episode 上训练，返回平均 loss。"""
    model.train()
    total_loss = 0.0
    for _ in range(episodes):
        sx, sy, qx, qy = sampler.sample()
        sx = _to_tensor(sx, device)
        sy = _to_tensor(sy, device)
        qx = _to_tensor(qx, device)
        qy = _to_tensor(qy, device)

        # ========== 新增：全局标签映射为 episode 局部标签 0~n_way-1 ==========
        unique_labels = torch.unique(sy)
        label_map = {int(u.item()): idx for idx, u in enumerate(unique_labels)}
        sy_local = torch.tensor([label_map[int(y.item())] for y in sy], dtype=sy.dtype, device=sy.device)
        qy_local = torch.tensor([label_map[int(y.item())] for y in qy], dtype=qy.dtype, device=qy.device)
        # =================================================================

        logits, aux = model(sx, sy_local, qx, n_way)
        loss = classification_loss(logits, qy_local, aux["dist_align_loss"], lam)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / episodes

def train_one_group(name: str, label: str, use_calibration: bool, use_adaptive_proto: bool,
                    train_classes, val_classes, test_classes, args, device) -> dict:
    """训练一组消融实验，返回该组指标。"""
    root = BASE_DIR / "lip_fewshot"
    train_ds = LipstickDataset(root, classes=train_classes, transform=train_transform())
    val_ds = LipstickDataset(root, classes=val_classes, transform=eval_transform())
    test_ds = LipstickDataset(root, classes=test_classes, transform=eval_transform())
    # 使用带缓存的采样器：图片只预处理一次，后续 episode 仅索引抽取，大幅提速
    train_sampler = CachedEpisodeSampler(train_ds, n_way=args.n_way, k_shot=args.k_shot,
                                          q_query=args.q_query, seed=args.seed)
    val_sampler = CachedEpisodeSampler(val_ds, n_way=args.n_way, k_shot=args.k_shot,
                                        q_query=args.q_query, seed=args.seed + 1)
    test_sampler = CachedEpisodeSampler(test_ds, n_way=args.n_way, k_shot=args.k_shot,
                                        q_query=args.q_query, seed=args.seed + 2)
    backbone = ResNet12()
    model = FewShotModel(backbone, feat_dim=640,
                         use_calibration=use_calibration,
                         use_adaptive_proto=use_adaptive_proto,
                         dist_align_lambda=args.dist_lambda).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_val_acc = -1.0
    best_state = None
    print(f"\n===== 训练组：{label} =====")
    for epoch in range(1, args.epochs + 1):
        loss = train_episodic(model, train_sampler, args.n_way,
                              args.episodes, optimizer, args.dist_lambda, device)
        # meta-val 验证（若干 episode 平均）
        val_accs = [evaluate_prototypical(model, *val_sampler.sample(), args.n_way, device)
                    for _ in range(args.val_episodes)]
        val_acc = float(np.mean(val_accs))
        print(f"  epoch {epoch}/{args.epochs}  loss={loss:.4f}  val_acc={val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    # 加载最优权重，在 meta-test 上测试
    model.load_state_dict(best_state)
    test_accs = [evaluate_prototypical(model, *test_sampler.sample(), args.n_way, device)
                 for _ in range(args.test_episodes)]
    test_acc = float(np.mean(test_accs))
    # 保存权重
    CKPT_DIR.mkdir(exist_ok=True)
    ckpt_path = CKPT_DIR / f"{name}.pth"
    torch.save({
        "model_state": best_state,
        "use_calibration": use_calibration,
        "use_adaptive_proto": use_adaptive_proto,
        "n_way": args.n_way,
        "test_accuracy": test_acc,
        "class_to_idx": {c: i for i, c in enumerate(test_classes)},
        "color_labels": [label_to_cn(c) for c in test_classes],
    }, ckpt_path)
    return {
        "name": name, "label": label,
        "use_calibration": use_calibration,
        "use_adaptive_proto": use_adaptive_proto,
        "best_val_acc": round(best_val_acc, 4),
        "test_acc": round(test_acc, 4),
        "ckpt": str(ckpt_path),
    }

def train_maml_group(train_classes, val_classes, test_classes, args, device) -> dict:
    """训练 MAML 基线并评估（调用 train_maml 训练，复用其评估逻辑的简化版）。"""
    from train_maml import MAMLModel, train_maml
    print(f"\n===== 训练组：MAML 元学习基线 =====")
    model = train_maml(
        train_classes, val_classes, n_way=args.n_way, k_shot=args.k_shot,
        q_query=args.q_query, epochs=args.epochs, episodes_per_epoch=args.episodes,
        inner_steps=args.inner_steps, inner_lr=args.inner_lr,
        outer_lr=args.lr, seed=args.seed, device=device,
    )
    # 在 meta-test 上评估 MAML（内层适配后分类）
    root = BASE_DIR / "lip_fewshot"
    test_ds = LipstickDataset(root, classes=test_classes, transform=eval_transform())
    test_sampler = CachedEpisodeSampler(test_ds, n_way=args.n_way, k_shot=args.k_shot,
                                        q_query=args.q_query, seed=args.seed + 2)
    model.eval()
    accs = []
    for _ in range(args.test_episodes):
        sx, sy, qx, qy = test_sampler.sample()
        sx = _to_tensor(sx, device)
        sy = _to_tensor(sy, device)
        qx = _to_tensor(qx, device)
        qy = _to_tensor(qy, device)
        # 修复：与训练侧一致，把全局类别索引重映射为 0~n_way-1
        from train_maml import _remap_episode_labels
        sy, qy = _remap_episode_labels(sy, qy)
        # inner_adapt 内部需要求梯度，故不放在 no_grad 下；
        # 评估仅需分类结果，最终 detach 即可（一阶 MAML，评估不反向）。
        fast_weights = model.inner_adapt(sx, sy, args.inner_steps, args.inner_lr)
        with torch.no_grad():
            logits = model._forward_with_weights(qx, fast_weights)
            accs.append((logits.detach().argmax(-1) == qy).float().mean().item())
    test_acc = float(np.mean(accs))
    CKPT_DIR.mkdir(exist_ok=True)
    ckpt_path = CKPT_DIR / "maml.pth"
    torch.save({"model_state": model.state_dict(), "n_way": args.n_way,
                "test_accuracy": test_acc}, ckpt_path)
    return {
        "name": "maml", "label": "MAML 元学习基线",
        "use_calibration": None, "use_adaptive_proto": None,
        "best_val_acc": None, "test_acc": round(test_acc, 4), "ckpt": str(ckpt_path),
    }

def main():
    ap = argparse.ArgumentParser(description="口红小样本分类主训练与消融实验")
    ap.add_argument("--n-way", type=int, default=5)
    ap.add_argument("--k-shot", type=int, default=1)
    ap.add_argument("--q-query", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--val-episodes", type=int, default=10)
    ap.add_argument("--test-episodes", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dist-lambda", type=float, default=0.1)
    ap.add_argument("--inner-steps", type=int, default=1)
    ap.add_argument("--inner-lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--skip-maml", action="store_true", help="跳过 MAML 基线（默认训练）")
    ap.add_argument("--only", type=str, default="",
                    help="只跑指定组，逗号分隔：baseline,calib_only,proto_only,full,maml；"
                         "空=全部。配合结果增量合并，可只补跑崩掉的那一组")
    args = ap.parse_args()
    device = args.device
    if device == "cpu" and torch.cuda.is_available():
        device = "cuda"
        print("[设备] 检测到 CUDA，自动切换到 GPU")
    set_seed(args.seed)
    # 类别划分
    root = BASE_DIR / "lip_fewshot"
    classes = list_classes(root)
    train_c, val_c, test_c = split_classes(root, seed=args.seed)
    print(f"[数据] 全部类别 {len(classes)} 个：{classes}")
    print(f"[划分] train={train_c}")
    print(f"[划分] val={val_c}")
    print(f"[划分] test={test_c}")
    print(f"[配置] {args.n_way}-way {args.k_shot}-shot，epochs={args.epochs}")
    only = [s.strip() for s in args.only.split(",") if s.strip()]
    want = lambda name: (not only) or (name in only)

    RESULT_DIR.mkdir(exist_ok=True)
    result_path = RESULT_DIR / "ablation_results.json"
    order = [e["name"] for e in EXPERIMENTS] + ["maml"]

    def save_rows(rows_now):
        """增量落盘：按组名与已有 json 合并，避免中途崩溃丢掉前面几小时的结果。"""
        merged = {}
        if result_path.exists():
            try:
                old = json.loads(result_path.read_text(encoding="utf-8"))
                for r in old.get("results", []):
                    merged[r.get("name")] = r
            except Exception:
                pass
        for r in rows_now:
            merged[r["name"]] = r
        rows_out = [merged[n] for n in order if n in merged]
        summary = {
            "config": vars(args),
            "train_classes": train_c, "val_classes": val_c, "test_classes": test_c,
            "results": rows_out,
        }
        result_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return rows_out

    rows = []
    for exp in EXPERIMENTS:
        if not want(exp["name"]):
            print(f"[跳过] {exp['label']}（不在 --only 列表内）")
            continue
        row = train_one_group(
            exp["name"], exp["label"], exp["use_calibration"], exp["use_adaptive_proto"],
            train_c, val_c, test_c, args, device,
        )
        rows.append(row)
        save_rows(rows)          # 每组结束立即写盘，崩了也不白跑
        print(f"[进度] 已保存 {exp['name']} -> {result_path}")
    if not args.skip_maml and want("maml"):
        rows.append(train_maml_group(train_c, val_c, test_c, args, device))
        save_rows(rows)
    # 输出实验表格
    rows = save_rows(rows)
    print("\n" + "=" * 64)
    print(f"{'实验组':<30}{'meta-test 准确率':>18}")
    print("-" * 64)
    for r in rows:
        print(f"{r['label']:<30}{r['test_acc']:>18.4f}")
    print("=" * 64)
    print(f"[结果] 已保存：{result_path}")

if __name__ == "__main__":
    main()
