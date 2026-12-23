"""测试集纯推理 + submission.csv 生成（支持多模型集成、none/hv TTA）。

约束：
- 只读取 test.csv / test 目录做前向，不做任何训练、阈值搜索、温度缩放或统计拟合；
- 多模型按 logit 平均（各模型先对 TTA 视图取概率平均，再取 logit 均值）；
- 输出行序与 test.csv 完全一致，列顺序固定 Image_name, Probability, Pred_Label；
- Pred_Label 以 0.5 为阈值（1=青光眼阳性）；
- 本文件的 load_models / load_image_tensor / predict_prob 同时被 cost.py 导入，
  保证耗时脚本与提交流程使用完全相同的推理实现（规则第 7 条）。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config import IMAGENET_MEAN, IMAGENET_STD, TEST_CSV, TEST_DIR
from dataset import _index_images
from fov import crop_to_square
from model import build_model

_TO_TENSOR = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
)


def load_image_tensor(
    path: str | Path, size: int, fov_crop: bool = False, input_mode: str = "rgb"
) -> torch.Tensor:
    """读图 → draft 解码 → 可选输入表征转换 → 可选 FOV 裁剪 → 双线性缩放 → ToTensor + 归一化。

    cost.py 逐张计时与本文件批量推理都走这里，保证预处理实现唯一。
    """
    with Image.open(path) as im:
        target = 1024 if fov_crop else size
        im.draft("RGB", (target, target))
        im = im.convert("RGB")
        if input_mode == "green":
            im = im.getchannel("G").convert("RGB")
        elif input_mode == "gray":
            im = im.convert("L").convert("RGB")
        if fov_crop:
            im = crop_to_square(im)
        im = im.resize((size, size), Image.Resampling.BILINEAR)
        return _TO_TENSOR(im)


class ImagePathDataset(Dataset):
    def __init__(
        self, paths: list[Path], names: list[str], size: int, fov_crop: bool,
        input_mode: str = "rgb",
    ) -> None:
        self.paths = paths
        self.names = names
        self.size = size
        self.fov_crop = fov_crop
        self.input_mode = input_mode

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        return load_image_tensor(
            self.paths[idx], self.size, self.fov_crop, self.input_mode
        ), self.names[idx]


def load_models(ckpt_paths: list[str], fp16: bool = False) -> tuple[list[nn.Module], dict]:
    """加载 1~N 个 checkpoint（同一输入尺寸与归一化），全部切到 eval。"""
    if not ckpt_paths:
        raise SystemExit("至少需要一个 --ckpt")
    device = torch.device("cuda")
    models: list[nn.Module] = []
    infos: list[dict] = []
    for raw in ckpt_paths:
        path = Path(raw)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        inf = ckpt["inference_config"]
        mean = tuple(float(v) for v in inf["mean"])
        std = tuple(float(v) for v in inf["std"])
        if len(mean) != 3 or not np.allclose(mean, IMAGENET_MEAN, atol=1e-5):
            raise SystemExit(f"{path} mean={mean} 与 dataset.py 的归一化不一致")
        if len(std) != 3 or not np.allclose(std, IMAGENET_STD, atol=1e-5):
            raise SystemExit(f"{path} std={std} 与 dataset.py 的归一化不一致")
        model = build_model(
            num_classes=int(inf["num_classes"]),
            pretrained=False,
            arch=str(inf.get("arch", "resnet50")),
            image_size=int(inf["image_size"]),
        ).to(device)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()
        if fp16:
            model.half()
        models.append(model)
        infos.append(inf)
    key = lambda i: (
        int(i["image_size"]), bool(i.get("fov_crop", False)),
        str(i.get("input_mode", "rgb")), int(i["num_classes"]),
    )
    first = key(infos[0])
    for path, inf in zip(ckpt_paths, infos):
        if key(inf) != first:
            raise SystemExit(f"{path} 的输入配置 {key(inf)} 与第一个模型 {first} 不一致，不能同批推理")
    return models, infos[0]


TTA_STRATEGIES = ("none", "hflip", "hv")
FUSIONS = ("logit", "prob")


def _views(x: torch.Tensor, tta: str) -> tuple[torch.Tensor, ...]:
    if tta == "none":
        return (x,)
    if tta == "hflip":
        return (x, TF.hflip(x))
    if tta == "hv":
        hf = TF.hflip(x)
        return (x, hf, TF.vflip(x), TF.vflip(hf))
    raise ValueError(f"未知 TTA 策略: {tta}")


def parse_tta(tta: str, n_models: int) -> list[str]:
    """把 --tta 解析为逐模型策略：单值广播，逗号列表则按 --ckpt 顺序一一对应。"""
    parts = [p.strip() for p in str(tta).split(",") if p.strip()]
    if not parts:
        raise SystemExit("--tta 不能为空")
    for p in parts:
        if p not in TTA_STRATEGIES:
            raise SystemExit(f"未知 TTA 策略: {p}（可选 {TTA_STRATEGIES}）")
    if len(parts) == 1:
        return parts * n_models
    if len(parts) != n_models:
        raise SystemExit(f"--tta 给了 {len(parts)} 项，但 --ckpt 有 {n_models} 个模型，数量必须一致")
    return parts


def predict_prob(
    models: list[nn.Module], x: torch.Tensor, tta: str = "none", fusion: str = "logit"
) -> torch.Tensor:
    """返回 batch 内每张图为阳性的概率。

    fusion=logit：各模型先对视图 softmax 概率平均 → logit → 跨模型等权平均（ENS-09）；
    fusion=prob ：各模型先对视图 softmax 概率平均 → 跨模型概率等权平均（ENS-12 prob）。
    """
    if fusion not in FUSIONS:
        raise SystemExit(f"未知 fusion: {fusion}（可选 {FUSIONS}）")
    strategies = parse_tta(tta, len(models))
    model_probs = []
    for model, strategy in zip(models, strategies):
        views = _views(x, strategy)
        dtype = next(model.parameters()).dtype
        acc = torch.zeros(x.size(0), device=x.device)
        for v in views:
            logits = model(v.to(dtype=dtype))
            acc += torch.softmax(logits.float(), dim=1)[:, 1]
        model_probs.append(acc / len(views))
    if fusion == "prob":
        return torch.stack(model_probs).mean(dim=0)
    model_logits = [torch.logit(p.clamp(1e-6, 1 - 1e-6)) for p in model_probs]
    return torch.sigmoid(torch.stack(model_logits).mean(dim=0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True, help="单个或多个 checkpoint，逗号分隔")
    parser.add_argument("--out", type=str, default=r"E:\AICompetition\submission.csv")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--tta", type=str, default="none",
                        help="none|hflip|hv（单值广播到所有模型），或按 --ckpt 顺序的逗号列表，如 hv,hflip")
    parser.add_argument("--fusion", type=str, default="logit", choices=["logit", "prob"],
                        help="跨模型聚合：logit=等权 logit 平均（ENS-09 默认）；prob=概率平均（ENS-12 prob）")
    parser.add_argument("--fp16", action="store_true", help="半精度推理（需在提交材料注明）")
    args = parser.parse_args()

    ckpt_paths = [p.strip() for p in args.ckpt.split(",") if p.strip()]
    models, inf = load_models(ckpt_paths, fp16=args.fp16)
    size = int(inf["image_size"])
    fov_crop = bool(inf.get("fov_crop", False))
    input_mode = str(inf.get("input_mode", "rgb"))
    torch.backends.cudnn.benchmark = True

    names = pd.read_csv(TEST_CSV)["Image_name"].astype(str).tolist()
    index = _index_images(TEST_DIR)
    missing = [n for n in names if n.lower() not in index]
    if missing:
        raise SystemExit(f"test 目录缺少 {len(missing)} 个文件，示例: {missing[:3]}")
    paths = [TEST_DIR / index[n.lower()] for n in names]

    dataset = ImagePathDataset(paths, names, size, fov_crop, input_mode)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=True, persistent_workers=args.workers > 0,
    )

    print("=" * 96)
    print(f"ckpt   : {len(ckpt_paths)} models")
    for p in ckpt_paths:
        print(f"         - {p}")
    print(f"size   : {size} | fov_crop={fov_crop} | input={input_mode} | tta={args.tta} | fusion={args.fusion} | "
          f"views={sum(len(_views(torch.zeros(1, 3, 8, 8), s)) for s in parse_tta(args.tta, len(models)))}")
    print(f"precision: {'fp16' if args.fp16 else 'fp32'}")
    print(f"test   : {len(dataset)} images | workers={args.workers} | bs={args.batch_size}")
    print(f"weights: {sum(Path(p).stat().st_size for p in ckpt_paths) / 1e6:.1f} MB")

    probs: list[np.ndarray] = []
    out_names: list[str] = []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for x, name in loader:
            x = x.to("cuda", non_blocking=True)
            probs.append(predict_prob(models, x, args.tta, args.fusion).cpu().numpy())
            out_names.extend(name)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    prob = np.concatenate(probs)
    peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_rsv = torch.cuda.max_memory_reserved() / (1024 ** 3)

    if len(out_names) != len(names) or len(prob) != len(names):
        raise SystemExit(f"数量不一致: names={len(out_names)} prob={len(prob)} expected={len(names)}")

    frame = pd.DataFrame(
        {
            "Image_name": out_names,
            "Probability": np.round(prob, 9),
            "Pred_Label": (prob >= args.threshold).astype(np.int64),
        }
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False, encoding="utf-8", float_format="%.9f", lineterminator="\n")

    back = pd.read_csv(out)
    ref = pd.read_csv(TEST_CSV)
    order_ok = bool((back["Image_name"].astype(str).values == ref["Image_name"].astype(str).values).all())
    print("-" * 96)
    print(f"positive : {int(frame['Pred_Label'].sum())} / {len(frame)} ({frame['Pred_Label'].mean():.4%})")
    print(f"prob     : mean={prob.mean():.4f} min={prob.min():.4f} max={prob.max():.4f}")
    print(f"elapsed  : {elapsed:.2f}s | {elapsed / len(names) * 1000:.2f} ms/img (批量含读图与预处理)")
    print(f"peak mem : alloc {peak_alloc:.2f} GiB / reserved {peak_rsv:.2f} GiB")
    print(f"columns  : {list(back.columns)}")
    print(f"rows     : {len(back)} | order_match_test_csv={order_ok}")
    print(f"out      : {out}")
    print("=" * 96)

    if list(back.columns) != ["Image_name", "Probability", "Pred_Label"]:
        raise SystemExit("提交列顺序不正确")
    if not order_ok:
        raise SystemExit("提交行序与 test.csv 不一致")


if __name__ == "__main__":
    main()
