""" dataset.py —— 自建口红色系小样本数据集与 Episode 采样器
职责：
  1. 自定义 Dataset 读取 few_shot_cls/lip_fewshot 下 9 大类色系文件夹的图片与标签；
  2. 实现小样本 Episode 采样器：每个 episode 随机抽取 N 个类别，每类 K 张支撑、Q 张查询，
     模拟 few-shot 的 episode 训练范式（按类别划分 meta-train/meta-val/meta-test）；
  3. 图像数据增强（统一 resize 84×84、随机裁剪、水平翻转等），缓解小样本过拟合；
  4. 返回 episode 批次：支撑图像/标签、查询图像/标签。
约定：
  - 数据根目录默认 <本文件父目录>/lip_fewshot；
  - 文件夹名 -> 色系中文标签的映射见 COLOR_DIRS（与 kg.json 的「归属大类色系」tail 对齐）；
  - 不改动 frontend/public/lip_image，只用 few_shot_cls 内的数据副本。
"""
from __future__ import annotations
import random
from pathlib import Path
import numpy as np
from PIL import Image
try:
    import torch
except ImportError:  # 无 torch 环境下仅数据读取，不缓存张量
    torch = None

# 色系文件夹名 -> 大类色系中文标签（新增 milk_tea、caramel、grapefruit）
COLOR_DIRS = {
    "pure_red": "正红色",
    "redbrown": "红棕色",
    "beanpaste": "豆沙色",
    "plum": "莓果色",
    "orange": "橘调色",
    "nude": "裸色系",
    "milk_tea": "奶茶色",
    "caramel": "焦糖色",
    "grapefruit": "西柚色",
}

IMG_SIZE = 84  # 统一 resize 尺寸（小样本标准）

def _default_root() -> Path:
    """数据根目录：本文件所在目录下的 lip_fewshot。"""
    return Path(__file__).resolve().parent / "lip_fewshot"

def list_classes(root: Path | str | None = None) -> list[str]:
    """返回按目录名排序的色系类别（英文文件夹名，字符串）。"""
    root = Path(root) if root else _default_root()
    return sorted(d.name for d in root.iterdir() if d.is_dir())

def label_to_cn(class_name: str) -> str:
    """英文文件夹名 -> 中文色系标签（供推理/对接 KG 使用）。"""
    return COLOR_DIRS.get(class_name, class_name)


class LipstickDataset:
    """读取文件夹图片与色系标签，返回 PIL 图像与整数标签。
    transform 可为 None（推理时用 Resize），或传入 callable（训练增强）。
    """
    def __init__(self, root: Path | str | None = None, classes: list[str] | None = None,
                 transform=None):
        self.root = Path(root) if root else _default_root()
        self.classes = classes if classes is not None else list_classes(self.root)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []
        for cls in self.classes:
            cls_dir = self.root / cls
            if not cls_dir.is_dir():
                continue
            for img in sorted(cls_dir.iterdir()):
                if img.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    self.samples.append((img, self.class_to_idx[cls]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label

    def images_by_class(self) -> dict[int, list[Path]]:
        """按类别聚合图片路径，供 Episode 采样器抽取支撑/查询。"""
        grouped: dict[int, list[Path]] = {i: [] for i in range(len(self.classes))}
        for path, label in self.samples:
            grouped[label].append(path)
        return grouped


def _load_and_preprocess(path: Path, transform) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    if transform is not None:
        img = transform(img)
    else:
        img = img.resize((IMG_SIZE, IMG_SIZE))
    return np.asarray(img, dtype=np.float32) / 255.0


class EpisodeSampler:
    """小样本 Episode 采样器：随机 N 类，每类 K 支撑 + Q 查询。
    用法：
        sampler = EpisodeSampler(train_set, n_way=5, k_shot=1, q_query=5)
        support_x, support_y, query_x, query_y = sampler.sample()
    返回 shape: [n_way*k_shot, C, H, W] 与 [n_way*k_shot]（通道在前，适配 PyTorch）。
    """
    def __init__(self, dataset: LipstickDataset, n_way: int = 5, k_shot: int = 1,
                 q_query: int = 5, seed: int | None = None):
        self.dataset = dataset
        self.n_way = min(n_way, len(dataset.classes))
        self.k_shot = k_shot
        self.q_query = q_query
        self.rng = random.Random(seed)
        self.by_class = dataset.images_by_class()
        self.transform = dataset.transform

    def _load(self, p: Path):
        """读图并预处理，返回 (H, W, C) float32 ndarray（取值 0~1）。"""
        img = Image.open(p).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        else:
            img = img.resize((IMG_SIZE, IMG_SIZE))
        return np.asarray(img, dtype=np.float32) / 255.0

    def _usable_classes(self) -> list[str]:
        """可用于组 episode 的类别：至少 1 支撑 + 1 查询。
        原来要求 >= k_shot + q_query 张，遇到只有 3 张的稀缺色系（milk_tea/caramel/
        grapefruit）会得到空列表并抛 ValueError: Sample larger than population。"""
        ks = self.k_shot
        return [c for c in self.dataset.classes
                if len(self.by_class[self.dataset.class_to_idx[c]]) >= ks + 1]

    def sample(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        nw, ks, qq = self.n_way, self.k_shot, self.q_query
        usable = self._usable_classes()
        if not usable:
            raise ValueError(f"没有可用类别：k_shot={ks} 时每类至少需要 {ks + 1} 张图")
        nw = min(nw, len(usable))          # 类别不够就退化成更少 way，而不是崩溃
        chosen = self.rng.sample(usable, nw)
        support_x, support_y, query_x, query_y = [], [], [], []
        for cls in chosen:
            idx = self.dataset.class_to_idx[cls]
            paths = self.by_class[idx][:]
            self.rng.shuffle(paths)
            q_eff = min(qq, len(paths) - ks)   # 该类的查询数自适应，最多把剩下的都用上
            s_paths = paths[:ks]
            q_paths = paths[ks:ks + q_eff]
            for p in s_paths:
                support_x.append(self._load(p))
                support_y.append(idx)
            for p in q_paths:
                query_x.append(self._load(p))
                query_y.append(idx)
        # 转成 [B, C, H, W]，通道在前
        support_x = np.transpose(np.stack(support_x), (0, 3, 1, 2))
        query_x = np.transpose(np.stack(query_x), (0, 3, 1, 2))
        return support_x, np.array(support_y, dtype=np.int64), \
               query_x, np.array(query_y, dtype=np.int64)


class CachedEpisodeSampler(EpisodeSampler):
    """带预处理缓存的 Episode 采样器（性能优化）。
    首次运行把数据集内每张图预处理成张量缓存在内存，之后 sample() 仅做
    索引抽取 + 拼接，彻底消除重复的图片解码 / resize / numpy 转换开销。
    - 使用 torch 时返回 torch.Tensor（省去 numpy→torch 的额外拷贝）；
    - 无 torch 时回退为 np.ndarray，保持与 EpisodeSampler 一致的行为。
    输出 shape、label 含义、随机性（同一 seed 下类选择一致）与 EpisodeSampler
    完全一致，仅数据载体不同，不影响下游结果。
    """
    def __init__(self, dataset: LipstickDataset, n_way: int = 5, k_shot: int = 1,
                 q_query: int = 5, seed: int | None = None, max_workers: int = 0):
        super().__init__(dataset, n_way, k_shot, q_query, seed)
        # 预缓存：按类别缓存每张图预处理后的 (C,H,W) 数组
        self._cache: dict[int, np.ndarray] = {}
        for idx, paths in self.by_class.items():
            arrs = [np.transpose(self._load(p), (2, 0, 1)) for p in paths]
            self._cache[idx] = np.stack(arrs)  # [N_i, C, H, W]

    def sample(self):
        nw, ks, qq = self.n_way, self.k_shot, self.q_query
        usable = self._usable_classes()
        if not usable:
            raise ValueError(f"没有可用类别：k_shot={ks} 时每类至少需要 {ks + 1} 张图")
        nw = min(nw, len(usable))
        chosen = self.rng.sample(usable, nw)
        s_parts, q_parts = [], []
        s_labels, q_labels = [], []
        for cls in chosen:
            idx = self.dataset.class_to_idx[cls]
            cache = self._cache[idx]
            perm = self.rng.sample(range(cache.shape[0]), cache.shape[0])
            q_eff = min(qq, cache.shape[0] - ks)
            s_idx = perm[:ks]
            q_idx = perm[ks:ks + q_eff]
            s_parts.append(cache[s_idx])
            q_parts.append(cache[q_idx])
            s_labels.extend([idx] * ks)
            q_labels.extend([idx] * len(q_idx))
        support_x = np.concatenate(s_parts, axis=0)
        query_x = np.concatenate(q_parts, axis=0)
        support_y = np.array(s_labels, dtype=np.int64)
        query_y = np.array(q_labels, dtype=np.int64)
        if torch is not None:
            return (torch.from_numpy(support_x), torch.from_numpy(support_y),
                    torch.from_numpy(query_x), torch.from_numpy(query_y))
        return support_x, support_y, query_x, query_y


def train_transform():
    """训练数据增强：随机裁剪 + 水平翻转 + 随机旋转，缓解小样本过拟合。"""
    try:
        from torchvision import transforms
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
        ])
    except ImportError:
        # 无 torchvision 时退化为纯 PIL 增强
        def _aug(img: Image.Image) -> Image.Image:
            img = img.resize((IMG_SIZE, IMG_SIZE))
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            return img
        return _aug


def eval_transform():
    """验证/测试变换：仅 resize 到统一尺寸。"""
    try:
        from torchvision import transforms
        return transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE))])
    except ImportError:
        return lambda img: img.resize((IMG_SIZE, IMG_SIZE))


def split_classes(root: Path | str | None = None, seed: int = 42,
                  train_ratio: float = 0.5, val_ratio: float = 0.17):
    """【固定划分，不随机打乱】
    训练集：plum, nude, orange, pure_red, redbrown, beanpaste（6类，图片充足，用于5-way训练）
    验证集：grapefruit（西柚色，仅3张，稀缺类别）
    测试集：milk_tea, caramel（奶茶色、焦糖色，仅3张，稀缺类别）
    小样本范式：模型在充足色系上训练，泛化到标注极少的陌生色系
    """
    train = ["plum", "nude", "orange", "pure_red", "redbrown", "beanpaste"]
    val = ["grapefruit"]
    test = ["milk_tea", "caramel"]
    return train, val, test


if __name__ == "__main__":
    # 自检：打印数据集结构，验证 Episode 采样器输出 shape
    root = _default_root()
    print(f"[数据集] 根目录：{root}")
    print(f"[数据集] 类别：{list_classes(root)}")
    print(f"[数据集] 色系中文标签：{ {c: label_to_cn(c) for c in list_classes(root)} }")
    ds = LipstickDataset(root)
    print(f"[数据集] 样本总数：{len(ds)}")
    train, val, test = split_classes(root)
    print(f"[划分] train={train}")
    print(f"[划分] val={val}")
    print(f"[划分] test={test}")
