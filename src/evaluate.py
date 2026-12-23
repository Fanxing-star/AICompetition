"""独立评估：加载 checkpoint，在官方 valid 上计算指标、bootstrap 置信区间与 TTA 对比。

只读取 valid.csv / valid 目录；不触碰 test。
用法：
  python src/evaluate.py --ckpt runs/EXP-01_20261030_222629/best_auroc.pt
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from sklearn.metrics import (
    average_precision_score,
    auc,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)

from config import IMAGENET_MEAN, IMAGENET_STD, VALID_CSV, VALID_DIR
from dataset import build_loader
from model import build_model

STRATEGIES = ("none", "hflip", "hv", "hvrot")


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    order = np.argsort(recall)
    auprc_trap = float(auc(recall[order], precision[order]))
    prob_clip = np.clip(y_prob, 1e-7, 1 - 1e-7)
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "ap": float(average_precision_score(y_true, y_prob)),
        "auprc_trap": auprc_trap,
        "logloss": float(log_loss(y_true, prob_clip, labels=[0, 1])),
        "acc": float(((y_prob >= 0.5).astype(np.int64) == y_true).mean()),
    }


def bootstrap_ci(
    y_true: np.ndarray, y_prob: np.ndarray, n_boot: int, seed: int
):
    """分层 bootstrap（正负类分别重采样），避免样本偶发缺少某一类。"""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y_true == 1)
    neg = np.flatnonzero(y_true == 0)
    aurocs, aps = [], []
    for _ in range(n_boot):
        idx = np.concatenate(
            [rng.choice(pos, pos.size, replace=True), rng.choice(neg, neg.size, replace=True)]
        )
        yt, yp = y_true[idx], y_prob[idx]
        aurocs.append(roc_auc_score(yt, yp))
        aps.append(average_precision_score(yt, yp))
    return (
        np.percentile(aurocs, [2.5, 97.5]).round(4).tolist(),
        np.percentile(aps, [2.5, 97.5]).round(4).tolist(),
    )


def make_views(x: torch.Tensor, strategy: str, fill: tuple[float, ...]):
    if strategy == "none":
        return (x,)
    if strategy == "hflip":
        return (x, TF.hflip(x))
    if strategy == "hv":
        hf = TF.hflip(x)
        return (x, hf, TF.vflip(x), TF.vflip(hf))
    if strategy == "hvrot":
        hf = TF.hflip(x)
        views = []
        for v in (x, hf):
            for angle in (-10.0, 0.0, 10.0):
                views.append(v if angle == 0.0 else TF.rotate(v, angle, fill=list(fill)))
        return tuple(views)
    raise ValueError(f"未知 TTA 策略: {strategy}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="调试用：只用前 N 张 valid")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--strategies", type=str, default=",".join(STRATEGIES))
    parser.add_argument("--normalize-pil", action="store_true",
                        help="在 PIL 阶段做 CLAHE+FOV 亮度标准化（ToTensor 之前）")
    parser.add_argument("--norm-clip-limit", type=float, default=2.0)
    parser.add_argument("--norm-grid", type=int, default=8)
    parser.add_argument("--norm-brightness-target", type=float, default=75.5)
    parser.add_argument("--norm-gain-min", type=float, default=0.4)
    parser.add_argument("--norm-gain-max", type=float, default=2.5)
    parser.add_argument("--brightness-scale", type=float, default=1.0,
                        help="PIL 亮度缩放因子（1.0=不变；用于多亮度 TTA 探针）")
    parser.add_argument("--preproc", type=str, default="none",
                        choices=["none", "unsharp", "unsharp_strong", "clahe_keepmean"],
                        help="推理前的图像预处理探针（锐化 / 保亮度局部对比度）")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    inf = ckpt["inference_config"]
    size = int(inf["image_size"])
    num_classes = int(inf["num_classes"])
    arch = str(inf.get("arch", "resnet50"))
    fov_crop = bool(inf.get("fov_crop", False))
    input_mode = str(inf.get("input_mode", "rgb"))
    mean = tuple(float(v) for v in inf["mean"])
    std = tuple(float(v) for v in inf["std"])

    # dataset.py 的归一化是全局常量，若 checkpoint 记录不一致必须停下，避免静默错配
    if len(mean) != 3 or not np.allclose(mean, IMAGENET_MEAN, atol=1e-5):
        raise SystemExit(f"checkpoint mean={mean} 与 dataset.py 的 {IMAGENET_MEAN} 不一致")
    if len(std) != 3 or not np.allclose(std, IMAGENET_STD, atol=1e-5):
        raise SystemExit(f"checkpoint std={std} 与 dataset.py 的 {IMAGENET_STD} 不一致")

    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    valid_ds, valid_loader = build_loader(
        VALID_CSV,
        VALID_DIR,
        size,
        args.batch_size,
        False,
        args.workers,
        args.seed,
        limit=args.limit,
        fov_crop=fov_crop,
        input_mode=input_mode,
        normalize_pil=args.normalize_pil,
        norm_clip_limit=args.norm_clip_limit,
        norm_grid=args.norm_grid,
        norm_brightness_target=args.norm_brightness_target,
        norm_gain_min=args.norm_gain_min,
        norm_gain_max=args.norm_gain_max,
        brightness_scale=args.brightness_scale,
        preproc=args.preproc,
    )

    model = build_model(num_classes=num_classes, pretrained=False, arch=arch, image_size=size).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    print("=" * 96)
    print(f"ckpt      : {ckpt_path}")
    print(f"exp_id    : {ckpt.get('exp_id')} | epoch={ckpt.get('epoch')} | size={size} | arch={arch} | fov_crop={fov_crop}")
    print(f"train_metrics(ckpt) : {ckpt.get('metrics')}")
    print(f"valid     : {len(valid_ds)} {valid_ds.label_counts()}")
    print(f"tta       : {strategies} | bootstrap={args.bootstrap}")

    probs: dict[str, list[np.ndarray]] = {s: [] for s in strategies}
    elapsed = {s: 0.0 for s in strategies}
    labels: list[np.ndarray] = []
    names: list[str] = []
    n_images = 0

    # 归一化后的黑色 = -mean/std，旋转填充用它，避免角部出现灰块
    fill = tuple(-m / s for m, s in zip(mean, std))

    with torch.inference_mode():
        for x, y, name in valid_loader:
            x = x.to(device, non_blocking=True)
            labels.append(y.numpy())
            names.extend(name)
            n_images += x.size(0)
            for s in strategies:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                acc = torch.zeros(x.size(0), device=device)
                views = make_views(x, s, fill)
                for v in views:
                    acc += torch.softmax(model(v), dim=1)[:, 1]
                acc /= len(views)
                torch.cuda.synchronize()
                elapsed[s] += time.perf_counter() - t0
                probs[s].append(acc.cpu().numpy())

    y_true = np.concatenate(labels).astype(np.int64)
    results: dict[str, dict] = {}

    print("-" * 96)
    print(f"{'tta':7s} {'auroc':>7s} {'auroc 95%CI':>20s} {'ap':>7s} {'ap 95%CI':>20s} "
          f"{'logloss':>8s} {'acc':>6s} {'gpu_ms/img':>10s}")
    for s in strategies:
        p = np.concatenate(probs[s])
        m = compute_metrics(y_true, p)
        ci_au, ci_ap = bootstrap_ci(y_true, p, args.bootstrap, args.seed)
        gpu_ms = elapsed[s] / max(n_images, 1) * 1000
        results[s] = {
            "metrics": m,
            "auroc_ci95": ci_au,
            "ap_ci95": ci_ap,
            "gpu_ms_per_image": round(gpu_ms, 3),
            "views_per_image": len(make_views(torch.zeros(1, 3, 8, 8, device=device), s, fill)),
        }
        print(
            f"{s:7s} {m['auroc']:7.4f} [{ci_au[0]:7.4f},{ci_au[1]:7.4f}] "
            f"{m['ap']:7.4f} [{ci_ap[0]:7.4f},{ci_ap[1]:7.4f}] "
            f"{m['logloss']:8.4f} {m['acc']:6.4f} {gpu_ms:10.2f}"
        )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ckpt_path.parent / f"eval_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": stamp,
        "ckpt": str(ckpt_path),
        "exp_id": ckpt.get("exp_id"),
        "epoch": ckpt.get("epoch"),
        "valid_images": int(n_images),
        "positive_rate": float(y_true.mean()),
        "bootstrap": args.bootstrap,
        "results": results,
    }
    (out_dir / "eval.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    frame = pd.DataFrame(
        {
            "Image_name": names,
            "label": y_true,
            **{f"prob_{s}": np.concatenate(probs[s]) for s in strategies},
        }
    )
    frame.to_csv(out_dir / "valid_probs.csv", index=False)

    print("-" * 96)
    print(f"out_dir   : {out_dir}")
    print("=" * 96)


if __name__ == "__main__":
    main()
