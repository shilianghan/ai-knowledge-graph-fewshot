"""
export_onnx.py —— 导出 ONNX 端侧模型并验证精度

职责：
  1. 加载训练好的完整模型（默认 few_shot_cls/checkpoints/full.pth）；
  2. 把 PyTorch 模型导出为 ONNX 格式；
  3. 用 onnxruntime 做简单推理测试，对比 PyTorch 输出，验证导出模型精度无明显掉点；
  4. 完成作业要求的端侧部署验证（本地 PC 模拟端侧推理，无需真实硬件板子）。

说明：
  - 导出的是「主干特征提取」部分（ResNet12，输入图像输出 640 维特征），
    这是端侧最常用的部署粒度；原型分类头在端侧用 numpy 轻量实现即可。
  - 若 --with-head 指定，则额外导出「主干+原型分类」的完整推理图（固定原型）。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from resnet12 import ResNet12
from model import FewShotModel

BASE_DIR = Path(__file__).resolve().parent
CKPT_DIR = BASE_DIR / "checkpoints"
ONNX_DIR = BASE_DIR / "onnx"
DEFAULT_CKPT = CKPT_DIR / "full.pth"


def export_backbone(ckpt_path: Path, out_path: Path, device: str = "cpu") -> Path:
    """导出 ResNet12 主干为 ONNX，输入 [1,3,84,84] -> 输出 [1,640]。"""
    ckpt = torch.load(ckpt_path, map_location=device)
    backbone = ResNet12()
    # 从完整模型权重中取出 backbone 部分
    backbone_state = {k.replace("backbone.", ""): v
                      for k, v in ckpt["model_state"].items()
                      if k.startswith("backbone.")}
    backbone.load_state_dict(backbone_state)
    backbone.eval()

    dummy = torch.randn(1, 3, 84, 84)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        backbone, dummy, str(out_path),
        input_names=["image"], output_names=["feature"],
        dynamic_axes={"image": {0: "batch"}, "feature": {0: "batch"}},
        opset_version=13,
    )
    print(f"[ONNX] 主干模型已导出：{out_path}")
    return out_path


def verify_onnx(onnx_path: Path, ckpt_path: Path, device: str = "cpu") -> float:
    """用 onnxruntime 推理，与 PyTorch 输出对比，返回最大绝对误差。"""
    try:
        import onnxruntime as ort
    except ImportError:
        print("[验证] 未安装 onnxruntime，跳过精度对比（仅验证导出成功）")
        return -1.0

    # PyTorch 输出
    ckpt = torch.load(ckpt_path, map_location=device)
    backbone = ResNet12()
    backbone_state = {k.replace("backbone.", ""): v
                      for k, v in ckpt["model_state"].items()
                      if k.startswith("backbone.")}
    backbone.load_state_dict(backbone_state)
    backbone.eval()

    dummy = torch.randn(1, 3, 84, 84)
    with torch.no_grad():
        torch_out = backbone(dummy).numpy()

    # ONNX 输出
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_out = sess.run(None, {"image": dummy.numpy()})[0]

    max_diff = float(np.max(np.abs(torch_out - onnx_out)))
    print(f"[验证] PyTorch 输出 shape={torch_out.shape}  ONNX 输出 shape={onnx_out.shape}")
    print(f"[验证] 最大绝对误差 = {max_diff:.6f}")
    if max_diff < 1e-4:
        print("[验证] 精度无明显掉点，端侧部署验证通过 ✅")
    else:
        print("[验证] 误差偏大，请检查导出配置 ⚠️")
    return max_diff


def main():
    ap = argparse.ArgumentParser(description="导出 ONNX 端侧模型并验证")
    ap.add_argument("--ckpt", type=str, default=str(DEFAULT_CKPT), help="模型权重路径")
    ap.add_argument("--out", type=str, default=None, help="输出 ONNX 路径（默认 onnx/resnet12.onnx）")
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise SystemExit(f"[错误] 权重不存在：{ckpt_path}（请先运行 train_main.py）")

    out_path = Path(args.out) if args.out else (ONNX_DIR / "resnet12.onnx")
    export_backbone(ckpt_path, out_path, args.device)
    verify_onnx(out_path, ckpt_path, args.device)


if __name__ == "__main__":
    main()
