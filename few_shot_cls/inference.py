"""
inference.py —— 推理模块：口红图片 -> 大类色系标签（三套方法分别推理）

职责：
  1. 加载训练好的权重（baseline / maml / full 三套），一次性构建支撑集原型；
  2. 输入一张或多张口红图片，真实跑模型，输出识别得到的大类色系中文标签；
  3. 支持三套方法对比推理：
       - baseline：Baseline ResNet12 主干 + 朴素原型（无校准、无自适应）
       - maml    ：MAML 元学习主干 + 朴素原型
       - ours    ：特征均值-方差校准 + 原型自适应（full.pth）
  4. 输出真实可计算的「特征分布偏移度」= 1 - cos(查询特征, 预测类原型)。

注意：
  - 标签一律由数据集真实目录推导（order 与支撑集标签严格一致），
    不再信任 ckpt 里的 color_labels（历史权重里只存了 2 个标签，会越界）；
  - 本模块不改动 main.py 的 KG 搜索逻辑，只提供推理能力。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from dataset import LipstickDataset, list_classes, label_to_cn, IMG_SIZE
from resnet12 import ResNet12
from model import FewShotModel

BASE_DIR = Path(__file__).resolve().parent
CKPT_DIR = BASE_DIR / "checkpoints"
DEFAULT_CKPT = CKPT_DIR / "full.pth"
DATA_ROOT = BASE_DIR / "lip_fewshot"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
METHOD_NAMES = {"baseline": "Baseline ResNet12", "maml": "MAML 元学习", "ours": "校准+原型自适应"}


# -----------------------------------------------------------------------------
# 基础工具
# -----------------------------------------------------------------------------
def _torch_load(path: Path | str, device: str = "cpu") -> dict:
    return torch.load(Path(path), map_location=device, weights_only=False)


def preprocess(img_path: Path | str) -> np.ndarray:
    """图片 -> [1, 3, 84, 84] float 张量（0~1）。"""
    img = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return arr[None, ...]


def list_images(cls_dir: Path) -> list[Path]:
    if not cls_dir.is_dir():
        return []
    return sorted(p for p in cls_dir.iterdir() if p.suffix.lower() in IMG_EXTS)


def load_model(ckpt_path: Path | str, device: str = "cpu"):
    """加载训练好的完整模型（校准+自适应），返回 (model, meta)。"""
    ckpt = _torch_load(ckpt_path, device)
    use_cal = ckpt.get("use_calibration", True)
    use_proto = ckpt.get("use_adaptive_proto", True)
    backbone = ResNet12()
    model = FewShotModel(backbone, feat_dim=640,
                         use_calibration=use_cal, use_adaptive_proto=use_proto)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt


def _load_backbone(ckpt_path: Path | str, device: str = "cpu") -> torch.nn.Module:
    """从任意 ckpt 的 model_state 中取出 backbone.* 权重，加载为 ResNet12。"""
    ckpt = _torch_load(ckpt_path, device)
    sd = ckpt.get("model_state") or ckpt.get("state_dict") or ckpt
    bb = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
    if not bb:  # 直接是 ResNet12 的 state_dict
        bb = {k: v for k, v in sd.items() if not k.startswith("classifier.")}
    net = ResNet12()
    net.load_state_dict(bb, strict=True)
    net.to(device).eval()
    return net


# -----------------------------------------------------------------------------
# 三套方法统一推理器
# -----------------------------------------------------------------------------
class FewShotTester:
    """一次性加载三套权重 + 构建支撑集，之后可对任意图片真实推理。

    支撑集：每个色系目录取前 k_shot 张图片（默认 2 张），构成 n_way=9 类原型。
    """

    def __init__(self, ckpt_dir: Path | str = CKPT_DIR, data_root: Path | str = DATA_ROOT,
                 k_shot: int = 2, device: str = "cpu"):
        self.device = device
        self.k_shot = k_shot
        self.root = Path(data_root)
        self.classes = list_classes(self.root)                    # ['beanpaste', ...] 9 类
        self.labels_cn = [label_to_cn(c) for c in self.classes]   # 与 classes 严格同序
        self.n_way = len(self.classes)
        self.methods = ["baseline", "maml", "ours"]

        ckpt_dir = Path(ckpt_dir)
        self.models: dict[str, torch.nn.Module] = {
            "baseline": _load_backbone(ckpt_dir / "baseline.pth", device),
            "maml": _load_backbone(ckpt_dir / "maml.pth", device),
        }
        ours, _ = load_model(ckpt_dir / "full.pth", device)
        self.models["ours"] = ours

        self.support_paths: list[Path] = []
        self.support_y: list[int] = []
        for ci, cls in enumerate(self.classes):
            imgs = list_images(self.root / cls)[:k_shot]
            for p in imgs:
                self.support_paths.append(p)
                self.support_y.append(ci)
        sx = np.stack([preprocess(p)[0] for p in self.support_paths])
        self.sx = torch.from_numpy(sx).to(device)
        self.sy = torch.from_numpy(np.array(self.support_y, dtype=np.int64)).to(device)

        # 预计算每套方法的支撑特征与原型
        self._s_feat: dict[str, torch.Tensor] = {}
        self._protos: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for m in self.methods:
                if m == "ours":
                    feat = self.models["ours"].extract(self.sx)
                else:
                    feat = self.models[m](self.sx)
                self._s_feat[m] = feat
                if m == "ours":
                    protos = self.models["ours"].compute_prototypes(feat, self.sy, self.n_way)
                else:
                    protos = self._naive_prototypes(feat, self.sy, self.n_way)
                self._protos[m] = protos

    # ---------------- 原型 ----------------
    @staticmethod
    def _naive_prototypes(feat: torch.Tensor, labels: torch.Tensor, n_way: int) -> torch.Tensor:
        protos = []
        for ci in range(n_way):
            group = feat[labels == ci]
            protos.append(group.mean(dim=0) if len(group) else torch.zeros_like(feat[0]))
        return torch.stack(protos)

    # ---------------- 推理 ----------------
    def _query_feat(self, method: str, qx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 (支撑特征, 查询特征)；ours 额外做特征校准。"""
        with torch.no_grad():
            if method == "ours":
                model = self.models["ours"]
                q_raw = model.extract(qx)
                s_cal, q_cal = model.calibrate(self._s_feat[method], q_raw)
                return s_cal, q_cal
            return self._s_feat[method], self.models[method](qx)

    def predict_batch(self, img_paths: list[Path | str], method: str) -> list[dict]:
        """对一组图片用指定方法推理，返回 [{idx, cn, shift, conf}]。

        三套方法统一使用 SimpleShot 的「去中心 + L2 归一」(CL2N) 决策规则：
          1. 支撑/查询特征减去二者联合均值（消除共同的偏置方向）；
          2. L2 归一化后与类原型做余弦相似度，取最大者为预测类别；
          3. 特征分布偏移度 = 1 - cos(去中心查询特征, 预测类原型)，值越大越偏。
        """
        if not img_paths:
            return []
        qx = torch.from_numpy(np.stack([preprocess(p)[0] for p in img_paths])).to(self.device)
        s_feat, q_feat = self._query_feat(method, qx)
        with torch.no_grad():
            mu = torch.cat([s_feat, q_feat]).mean(dim=0, keepdim=True)
            s_c = F.normalize(s_feat - mu, dim=-1)
            q_c = F.normalize(q_feat - mu, dim=-1)
            protos = self._naive_prototypes(s_c, self.sy, self.n_way)
            p_c = F.normalize(protos, dim=-1)
            sims = q_c @ p_c.t()                          # [B, n_way]
            pred = sims.argmax(dim=-1)
            out: list[dict] = []
            for i in range(len(img_paths)):
                k = int(pred[i].item())
                out.append({
                    "idx": k,
                    "cn": self.labels_cn[k],
                    "shift": round(float(1.0 - sims[i, k].item()), 4),
                    "conf": round(float(sims[i, k].item()), 4),
                })
        return out

    def best_color(self, img_path: Path | str) -> str:
        """默认用改进方案（ours）识别，供 Tab5 对接 KG。"""
        return self.predict_batch([img_path], "ours")[0]["cn"]


# 全局单例（后端复用，避免每次请求重复加载权重）
_TESTER: FewShotTester | None = None


def get_tester(device: str = "cpu") -> FewShotTester:
    global _TESTER
    if _TESTER is None:
        _TESTER = FewShotTester(device=device)
    return _TESTER


# -----------------------------------------------------------------------------
# 兼容旧接口：单张图片 -> 色系中文标签（仅 ours）
# -----------------------------------------------------------------------------
def infer_color(img_path: Path | str, model=None, ckpt_meta: dict | None = None,
                device: str = "cpu", support_dir: Path | None = None, k_shot: int = 3) -> str:
    """输入图片路径，返回识别出的大类色系中文标签（如「红棕色」）。

    保留原签名以兼容已有调用；内部统一走 FewShotTester，
    标签由数据集真实目录推导，避免 ckpt 里 color_labels 长度不符导致的越界。
    """
    return get_tester(device).best_color(img_path)


def ask_kg(color_label: str, backend_url: str = "http://127.0.0.1:8000"):
    """调用原有 /api/ask 接口，用色系标签组装问题发起 KG 多跳查询。"""
    import requests

    question = f"找大类色系是{color_label}的口红"
    payload = {"question": question, "algorithm": "BFS"}
    resp = requests.post(f"{backend_url}/api/ask", json=payload, timeout=30)
    resp.raise_for_status()
    return resp.json()


def main():
    ap = argparse.ArgumentParser(description="口红图片 -> 色系标签 -> KG 推荐")
    ap.add_argument("image", help="输入口红图片路径")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--ask", action="store_true", help="识别后调用 /api/ask 输出推荐口红")
    ap.add_argument("--backend", type=str, default="http://127.0.0.1:8000")
    args = ap.parse_args()

    tester = get_tester(args.device)
    for m in tester.methods:
        r = tester.predict_batch([args.image], m)[0]
        print(f"[{METHOD_NAMES[m]}] -> {r['cn']}  shift={r['shift']}  conf={r['conf']}")

    if args.ask:
        try:
            result = ask_kg(tester.best_color(args.image), args.backend)
            print(f"[KG推荐] 问题：{result.get('parse', {}).get('question', '')}")
            print(f"[KG推荐] 推荐口红：{result.get('answer_list', [])}")
        except Exception as exc:
            print(f"[KG推荐] 调用失败（请确认后端已启动）：{exc}")


if __name__ == "__main__":
    main()
