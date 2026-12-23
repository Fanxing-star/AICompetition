"""数据管线：大小写不敏感路径解析 + JPEG draft 解码 + 基础增强。"""

from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config import IMAGENET_MEAN, IMAGENET_STD
from fov import crop_to_square

AUG_MODES = ("basic", "geo", "geocj", "zoom", "zoomlite", "geobright", "zoomrobust", "zoomrobust_rot")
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


# --------------------------------------------------------------------------- #
# PIL 级 CLAHE + 亮度标准化（与 scripts/norm_probe.py 口径完全一致）
# --------------------------------------------------------------------------- #
def _fov_box(gray: np.ndarray, thr: int = 5, min_ratio: float = 0.01) -> tuple:
    """返回 FOV 外接矩形 (x0, y0, x1, y1)；全部为 0 像素时返回整张图。"""
    mask = gray > thr
    row_ok = mask.mean(axis=1) >= min_ratio
    col_ok = mask.mean(axis=0) >= min_ratio
    if not row_ok.any() or not col_ok.any():
        return 0, 0, gray.shape[1], gray.shape[0]
    rows, cols = np.flatnonzero(row_ok), np.flatnonzero(col_ok)
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


class PILNormalize:
    """CLAHE(LAB-L, clipLimit, grid) + FOV 内中位亮度标准化。

    所有参数与 scripts/norm_probe.py 保持一致，保证口径统一。
    黑色 padding（原图像素 ≤ 5）保持为 0，不被 CLAHE/增益放大。
    """

    def __init__(
        self,
        clip_limit: float = 2.0,
        grid: int = 8,
        brightness_target: float = 75.5,
        gain_min: float = 0.4,
        gain_max: float = 2.5,
    ) -> None:
        self.clip_limit = float(clip_limit)
        self.grid = int(grid)
        self.brightness_target = float(brightness_target)
        self.gain_min = float(gain_min)
        self.gain_max = float(gain_max)

    def __call__(self, im: Image.Image) -> Image.Image:
        rgb = np.asarray(im, dtype=np.uint8)
        gray = np.asarray(im.convert("L"), dtype=np.float32)
        x0, y0, x1, y1 = _fov_box(gray)

        # CLAHE on LAB-L channel
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=(self.grid, self.grid))
        l_clahe = clahe.apply(l_chan)
        l_clahe[gray <= 5] = 0  # padding 保持为 0
        clahe_rgb = cv2.cvtColor(cv2.merge([l_clahe, a_chan, b_chan]), cv2.COLOR_LAB2RGB)

        # 亮度标准化：FOV 内中位亮度 → brightness_target
        roi_l = l_clahe[y0:y1, x0:x1].astype(np.float32)
        med = float(np.median(roi_l))
        gain = 1.0 if med <= 1e-3 else float(np.clip(self.brightness_target / med,
                                                       self.gain_min, self.gain_max))
        norm = np.clip(clahe_rgb.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        norm[gray <= 5] = 0  # padding 保持为 0
        return Image.fromarray(norm)


class _Brightness:
    """PIL 亮度缩放（等价于 arr * factor 后 clamp）；0 值 padding 保持为 0。

    用于推理侧「多亮度 TTA」：检验模型对原始亮度分布的依赖程度。
    """

    def __init__(self, factor: float) -> None:
        self.factor = float(factor)

    def __call__(self, im: Image.Image) -> Image.Image:
        from PIL import ImageEnhance

        return ImageEnhance.Brightness(im).enhance(self.factor)


class _RandomBrightnessUp:
    """随机单向提亮：factor ~ U(1.0, 1+max_delta)。

    只提亮不变暗，专门针对 BRIGHT-01 发现的「提亮方向脆弱」问题。
    padding（0 值）在乘法下保持为 0。
    """

    def __init__(self, max_delta: float = 0.4) -> None:
        self.max_delta = float(max_delta)

    def __call__(self, im: Image.Image) -> Image.Image:
        from PIL import ImageEnhance

        return ImageEnhance.Brightness(im).enhance(1.0 + random.uniform(0.0, self.max_delta))


class _RandomZoomOut:
    """随机缩小后居中黑边填充，模拟视盘占比更小 / FOV 直径不同的拍摄设备。

    zoomlite 的 RandomResizedCrop 只能「裁小再放大」，即只会让视盘变大；本算子补反方向。
    必须放在 RandomResizedCrop 之后：否则缩小产生的黑边会被随后的裁剪吃掉，扰动失效。
    padding 填 0，与 FOV 黑边口径一致。
    """

    def __init__(self, scale: tuple = (0.8, 1.0), p: float = 0.3) -> None:
        self.scale = (float(scale[0]), float(scale[1]))
        self.p = float(p)

    def __call__(self, im: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return im
        s = random.uniform(*self.scale)
        w, h = im.size
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        small = im.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas = Image.new(im.mode, (w, h), 0)
        canvas.paste(small, ((w - nw) // 2, (h - nh) // 2))
        return canvas


class _Unsharp:
    """USM 锐化：只增强高频，不改变亮度与直方图均值（区别于 CLAHE 的提亮）。"""

    def __init__(self, radius: float = 2.0, percent: int = 150, threshold: int = 3) -> None:
        self.kw = {"radius": float(radius), "percent": int(percent), "threshold": int(threshold)}

    def __call__(self, im: Image.Image) -> Image.Image:
        from PIL import ImageFilter

        return im.filter(ImageFilter.UnsharpMask(**self.kw))


class _CLAHEKeepMean:
    """CLAHE 局部对比度增强，但把 L 通道整体缩回原中位数（不改变亮度）。

    用于区分 NORM-01 的伤害来自「提亮」还是「直方图重塑」。
    """

    def __init__(self, clip_limit: float = 2.0, grid: int = 8) -> None:
        self.clip_limit = float(clip_limit)
        self.grid = int(grid)

    def __call__(self, im: Image.Image) -> Image.Image:
        rgb = np.asarray(im, dtype=np.uint8)
        gray = np.asarray(im.convert("L"), dtype=np.float32)
        x0, y0, x1, y1 = _fov_box(gray)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=(self.grid, self.grid))
        l2 = clahe.apply(l_chan)
        # 把增强后的 L 缩回原 FOV 中位数，去掉提亮效应
        roi_g = gray[y0:y1, x0:x1]
        roi_n = l2[y0:y1, x0:x1].astype(np.float32)
        m_g = float(np.median(roi_g[roi_g > 5])) if (roi_g > 5).any() else 1.0
        m_n = float(np.median(roi_n[roi_n > 5])) if (roi_n > 5).any() else 1.0
        gain = 1.0 if m_n <= 1e-3 else float(np.clip(m_g / m_n, 0.5, 2.0))
        l3 = np.clip(l2.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        l3[gray <= 5] = 0
        out = cv2.cvtColor(cv2.merge([l3, a_chan, b_chan]), cv2.COLOR_LAB2RGB)
        out[gray <= 5] = 0
        return Image.fromarray(out)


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
        normalize_pil: bool = False,
        norm_clip_limit: float = 2.0,
        norm_grid: int = 8,
        norm_brightness_target: float = 75.5,
        norm_gain_min: float = 0.4,
        norm_gain_max: float = 2.5,
        brightness_scale: float = 1.0,
        preproc: str = "none",
    ) -> None:
        self.csv_path = Path(csv_path)
        self.image_dir = Path(image_dir)
        self.image_size = int(image_size)
        self.train = bool(train)
        self.fov_crop = bool(fov_crop)
        self.normalize_pil = bool(normalize_pil)
        if input_mode not in INPUT_MODES:
            raise ValueError(f"未知 input_mode: {input_mode}（可选: {INPUT_MODES}）")
        self.input_mode = input_mode
        if aug not in AUG_MODES:
            raise ValueError(f"未知 aug 模式: {aug}（可选: {AUG_MODES}）")
        self.aug = aug
        self.norm_kwargs = {
            "clip_limit": norm_clip_limit,
            "grid": norm_grid,
            "brightness_target": norm_brightness_target,
            "gain_min": norm_gain_min,
            "gain_max": norm_gain_max,
        }
        self.brightness_scale = float(brightness_scale)
        if preproc not in ("none", "unsharp", "unsharp_strong", "clahe_keepmean"):
            raise ValueError(f"未知 preproc: {preproc}")
        self.preproc = preproc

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
            elif self.aug == "geobright":
                # geo + 单向提亮（BRIGHT-01 / EXP-33）：几何部分与 geo 完全一致，
                # 唯一差异是在 PIL 阶段叠加 U(1.0, 1.4) 的随机提亮
                ops = [
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.RandomAffine(
                        degrees=10, translate=(0.02, 0.02), scale=(0.95, 1.05), fill=0
                    ),
                ]
            elif self.aug == "geocj":
                # geo + 轻颜色扰动（EXP-30）：几何部分与 geo 完全一致，只额外加 ColorJitter
                ops = [
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.RandomAffine(
                        degrees=10, translate=(0.02, 0.02), scale=(0.95, 1.05), fill=0
                    ),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2),
                ]
            elif self.aug == "zoomlite":
                # 温和局部裁剪 + 轻颜色扰动（EXP-28）：比 zoom 更保守，避免裁掉视盘
                ops = [
                    transforms.RandomResizedCrop(
                        image_size, scale=(0.65, 1.0), ratio=(0.9, 1.1),
                        interpolation=transforms.InterpolationMode.BILINEAR,
                    ),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.RandomAffine(
                        degrees=10, translate=(0.02, 0.02), scale=(0.95, 1.05), fill=0
                    ),
                    transforms.ColorJitter(brightness=0.1, contrast=0.1),
                ]
            elif self.aug == "zoomrobust":
                # zoomlite + 随机缩小回填（EXP-38）：几何与光度部分与 zoomlite 完全一致，
                # 唯一差异是 RandomResizedCrop 之后叠加 p=0.3 的 _RandomZoomOut，
                # 补上「视盘变小」这一 zoomlite 结构上覆盖不到的方向
                ops = [
                    transforms.RandomResizedCrop(
                        image_size, scale=(0.65, 1.0), ratio=(0.9, 1.1),
                        interpolation=transforms.InterpolationMode.BILINEAR,
                    ),
                    _RandomZoomOut(scale=(0.8, 1.0), p=0.3),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.RandomAffine(
                        degrees=10, translate=(0.02, 0.02), scale=(0.95, 1.05), fill=0
                    ),
                    transforms.ColorJitter(brightness=0.1, contrast=0.1),
                ]
            elif self.aug == "zoomrobust_rot":
                # zoomrobust + 更大旋转（EXP-48）：唯一差异是旋转从 ±10° 放大到 ±30°。
                # 旋转放在 RandomResizedCrop 之后，保证黑边填充不被裁掉、实际可见角度等于设定值。
                # 不使用弹性/网格变形：眼底为球面成像，非刚体形变属于不存在的成像模式。
                ops = [
                    transforms.RandomResizedCrop(
                        image_size, scale=(0.65, 1.0), ratio=(0.9, 1.1),
                        interpolation=transforms.InterpolationMode.BILINEAR,
                    ),
                    _RandomZoomOut(scale=(0.8, 1.0), p=0.3),
                    transforms.RandomRotation(degrees=30, fill=0),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.RandomAffine(
                        degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1), fill=0
                    ),
                    transforms.ColorJitter(brightness=0.1, contrast=0.1),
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
            pre_ops = [PILNormalize(**self.norm_kwargs)] if self.normalize_pil else []
            if self.aug == "geobright":
                pre_ops.append(_RandomBrightnessUp(0.4))
            if self.brightness_scale != 1.0:
                pre_ops.append(_Brightness(self.brightness_scale))
            self.transform = transforms.Compose(
                pre_ops
                + ops
                + [
                    transforms.ToTensor(),
                    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                ]
            )
        else:
            pre_ops = [PILNormalize(**self.norm_kwargs)] if self.normalize_pil else []
            if self.brightness_scale != 1.0:
                pre_ops.append(_Brightness(self.brightness_scale))
            self.transform = transforms.Compose(
                pre_ops
                + [
                    transforms.ToTensor(),
                    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                ]
            )

    def __len__(self) -> int:
        return len(self.names)

    def _load_image(self, path: str) -> Image.Image:
        zoom = self.train and self.aug in ("zoom", "zoomlite", "zoomrobust", "zoomrobust_rot")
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
        if self.preproc == "unsharp":
            im = _Unsharp(2.0, 150, 3)(im)
        elif self.preproc == "unsharp_strong":
            im = _Unsharp(1.2, 250, 2)(im)
        elif self.preproc == "clahe_keepmean":
            im = _CLAHEKeepMean(2.0, 8)(im)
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
    normalize_pil: bool = False,
    norm_clip_limit: float = 2.0,
    norm_grid: int = 8,
    norm_brightness_target: float = 75.5,
    norm_gain_min: float = 0.4,
    norm_gain_max: float = 2.5,
    brightness_scale: float = 1.0,
    preproc: str = "none",
):
    dataset = GlaucomaDataset(
        csv_path, image_dir, image_size=image_size, train=train, limit=limit, aug=aug,
        fov_crop=fov_crop, input_mode=input_mode, normalize_pil=normalize_pil,
        norm_clip_limit=norm_clip_limit, norm_grid=norm_grid,
        norm_brightness_target=norm_brightness_target,
        norm_gain_min=norm_gain_min, norm_gain_max=norm_gain_max,
        brightness_scale=brightness_scale, preproc=preproc,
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
