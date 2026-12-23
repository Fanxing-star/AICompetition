"""数据管线：大小写不敏感路径解析 + JPEG draft 解码 + 基础增强。"""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import IMAGENET_MEAN, IMAGENET_STD
from .fov import crop_to_square

AUG_MODES = ("basic", "geo", "zoom")
INPUT_MODES = ("rgb", "green", "gray")
FOV_DECODE = 1024
ZOOM_DECODE = 1024


def _index_images(image_dir: Path) -> dict[str, str]:
    """磁盘文件名全部大写 .JPG，CSV 是小写 .jpg，这里建立大小写不敏感映射。"""
    index: dict[str, str] = {}
    for path in image_dir.iterdir():
        if path.is_file():
            index[path.name.lower()] = path.name
    return index


def _worker_init_fn(worker_id: int) -> None:
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


class GlaucomaDataset(Dataset):
    def __init__(
        self,
        csv_path: str | Path,
        image_dir: str | Path,
        image_size: int = 512,
        train: bool = False,
        check_files: bool = True,
        limit: int = 0,
        aug: str = "basic",
        fov_crop: bool = False,
        input_mode: str = "rgb",
    ) -> None:
        self.csv_path = Path(csv_path)
        self.image_dir = Path(image_dir)
        self.image_size = int(image_size)
        self.train = bool(train)
        self.fov_crop = bool(fov_crop)
        if input_mode not in INPUT_MODES:
            raise ValueError(f"未知 input_mode: {input_mode}（可选: {INPUT_MODES}）")
        self.input_mode = input_mode
        if aug not in AUG_MODES:
            raise ValueError(f"未知 aug 模式: {aug}（可选: {AUG_MODES}）")
        self.aug = aug

        df = pd.read_csv(self.csv_path)
        if "Image_name" not in df.columns:
            raise ValueError(f"{self.csv_path} 缺少 Image_name 列")

        self.names = df["Image_name"].astype(str).tolist()
        self.has_label = "True_Label" in df.columns
        if self.has_label:
            self.labels = df["True_Label"].astype(int).tolist()
        else:
            self.labels = [-1] * len(self.names)

        if limit and limit > 0:
            self.names = self.names[:limit]
            self.labels = self.labels[:limit]

        index = _index_images(self.image_dir)
        missing = [name for name in self.names if name.lower() not in index]
        if check_files and missing:
            raise FileNotFoundError(
                f"{self.image_dir} 缺少 {len(missing)} 个文件，示例: {missing[:3]}"
            )
        self.paths = [str(self.image_dir / index[name.lower()]) for name in self.names]

        if self.train:
            if self.aug == "geo":
                ops = [
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.RandomAffine(
                        degrees=10, translate=(0.02, 0.02), scale=(0.95, 1.05), fill=0
                    ),
                ]
            elif self.aug == "zoom":
                ops = [
                    transforms.RandomResizedCrop(
                        image_size, scale=(0.45, 1.0), ratio=(0.85, 1.15),
                        interpolation=transforms.InterpolationMode.BILINEAR,
                    ),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.RandomAffine(
                        degrees=10, translate=(0.02, 0.02), scale=(0.98, 1.02), fill=0
                    ),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2),
                ]
            else:
                ops = [transforms.RandomHorizontalFlip(p=0.5)]
            self.transform = transforms.Compose(
                ops
                + [
                    transforms.ToTensor(),
                    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                ]
            )

    def __len__(self) -> int:
        return len(self.names)

    def _load_image(self, path: str) -> Image.Image:
        zoom = self.train and self.aug == "zoom"
        with Image.open(path) as im:
            # draft 让 JPEG 以 1/2、1/4 或 1/8 分辨率解码，显著降低读图开销；
            # FOV 裁剪 / zoom 裁剪时用更高解码分辨率，避免裁剪后放大导致模糊
            if self.fov_crop:
                target = FOV_DECODE
            elif zoom:
                target = ZOOM_DECODE
            else:
                target = self.image_size
            im.draft("RGB", (target, target))
            im = im.convert("RGB")
            if self.input_mode == "green":
                im = im.getchannel("G").convert("RGB")
            elif self.input_mode == "gray":
                im = im.convert("L").convert("RGB")
            if self.fov_crop:
                im = crop_to_square(im)
            side = ZOOM_DECODE if zoom else self.image_size
            im = im.resize((side, side), Image.Resampling.BILINEAR)
        return im

    def __getitem__(self, idx: int):
        image = self.transform(self._load_image(self.paths[idx]))
        return image, int(self.labels[idx]), self.names[idx]

    def label_counts(self) -> dict[int, int]:
        if not self.has_label:
            return {}
        values, counts = np.unique(np.asarray(self.labels), return_counts=True)
        return {int(v): int(c) for v, c in zip(values, counts)}


class BoundedPosBatchSampler:
    """每个 batch 固定 pos_per_batch 个正类 + 其余负类，用于 ranking loss。

    - 只在需要时重复正类（重复次数 = 总 batch 数 × pos_per_batch / 正类数），
      负类每 epoch 遍历一次；因此 batch 内正类先验被抬到 pos_per_batch / batch_size。
    - 每个 epoch 重新洗牌，重复取用的正类也按新顺序抽取，避免固定配对。
    """

    def __init__(
        self, labels: list[int], batch_size: int, pos_per_batch: int, seed: int = 42
    ) -> None:
        self.pos = [i for i, y in enumerate(labels) if int(y) == 1]
        self.neg = [i for i, y in enumerate(labels) if int(y) == 0]
        if not self.pos or not self.neg:
            raise ValueError("BoundedPosBatchSampler 需要同时存在正负样本")
        if pos_per_batch >= batch_size:
            raise ValueError("pos_per_batch 必须小于 batch_size")
        self.batch_size = int(batch_size)
        self.pos_per_batch = int(pos_per_batch)
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self) -> int:
        n_neg_per = self.batch_size - self.pos_per_batch
        return max(
            math.ceil(len(self.pos) / self.pos_per_batch),
            math.ceil(len(self.neg) / n_neg_per),
        )

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        n_neg_per = self.batch_size - self.pos_per_batch
        pos_pool: list[int] = []
        neg_pool: list[int] = []
        neg_order = rng.permutation(len(self.neg))

        def take(pool: list[int], ids: list[int], k: int, order: np.ndarray) -> list[int]:
            while len(pool) < k:
                pool.extend(ids[i] for i in order)
            out = pool[:k]
            del pool[:k]
            return out

        pos_order = rng.permutation(len(self.pos))
        for _ in range(len(self)):
            pos_idx = take(pos_pool, self.pos, self.pos_per_batch, pos_order)
            neg_idx = take(neg_pool, self.neg, n_neg_per, neg_order)
            batch = pos_idx + neg_idx
            batch = [batch[i] for i in rng.permutation(len(batch))]
            yield batch


def build_loader(
    csv_path: str | Path,
    image_dir: str | Path,
    image_size: int,
    batch_size: int,
    train: bool,
    num_workers: int = 8,
    seed: int = 42,
    limit: int = 0,
    aug: str = "basic",
    fov_crop: bool = False,
    input_mode: str = "rgb",
    pos_per_batch: int = 0,
):
    dataset = GlaucomaDataset(
        csv_path, image_dir, image_size=image_size, train=train, limit=limit, aug=aug,
        fov_crop=fov_crop, input_mode=input_mode,
    )
    if train and pos_per_batch > 0:
        sampler = BoundedPosBatchSampler(
            dataset.labels, batch_size=batch_size, pos_per_batch=pos_per_batch, seed=seed
        )
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
            worker_init_fn=_worker_init_fn,
        )
        return dataset, loader

    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=train,
        persistent_workers=num_workers > 0,
        worker_init_fn=_worker_init_fn,
        generator=generator if train else None,
    )
    return dataset, loader
