"""EXP-01 基线训练：ResNet-50 / 512 / CE / AdamW / cosine / 8 epochs。"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import ConcatDataset, DataLoader, Subset
from sklearn.metrics import (
    average_precision_score,
    auc,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)

from config import (
    BATCH_SIZE,
    CLASS_NAMES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_WORKERS,
    RUNS_DIR,
    SEED,
    TRAIN_CSV,
    TRAIN_DIR,
    VALID_CSV,
    VALID_DIR,
)
from dataset import BoundedPosBatchSampler, GlaucomaDataset, _worker_init_fn, build_loader
from model import ARCHS, build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FocalLoss(nn.Module):
    """Focal Loss：对已正确分类的简单样本降权，把梯度集中在难样本上。

    FL(p_t) = -(1-p_t)^gamma * log(p_t)；gamma=2 为原论文默认。
    直接针对「191 个阳性中有 17 个模型几乎不响应」的问题。
    """

    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target, reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


def hn_forward(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """hard negative 分支前向：BN 临时置 eval（不改 running stats），返回后恢复 train。

    必须把 BN 切换放在被 checkpoint 包裹的函数内部：反向重算时会再次进入本函数，
    保证"前向"和"重算"两次都处在 BN eval 状态，否则 BN 在 eval 下保存的零尺寸
    saved tensors 与 train 下重算的 [C] 张量形状不一致，会触发 CheckpointError。
    """
    bn_mods = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    for m in bn_mods:
        m.eval()
    out = model(x)
    for m in bn_mods:
        m.train(True)
    return out


def save_checkpoint(obj: dict, path: Path) -> None:
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, str(path))


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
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


@torch.inference_mode()
def evaluate(model: nn.Module, loader, device: torch.device):
    model.eval()
    probs, labels, names = [], [], []
    for x, y, name in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu())
        labels.append(y)
        names.extend(name)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy(), names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-id", type=str, default="EXP-01")
    parser.add_argument("--run-dir", type=str, default="")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--warmup-epochs", type=int, default=0, help="线性 warmup 的 epoch 数（0=关闭）")
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--limit", type=int, default=0, help="调试用：每个 split 只取前 N 张")
    parser.add_argument(
        "--extra-csv", type=str, default="",
        help="额外训练数据 CSV（需含 Image_name/True_Label），用于最终全量重训（如 valid）",
    )
    parser.add_argument("--extra-dir", type=str, default="", help="额外训练数据图片目录")
    parser.add_argument(
        "--skip-valid", action="store_true",
        help="跳过 valid 评估与按 valid 选模型（valid 已并入训练时使用，仅保存 last.pt）",
    )
    parser.add_argument("--aug", type=str, default="basic", choices=["basic", "geo", "geocj", "zoom", "zoomlite", "geobright", "zoomrobust", "zoomrobust_rot"])
    parser.add_argument("--train-csv", type=str, default="", help="训练 CSV（默认官方 train.csv；K 折训练用）")
    parser.add_argument("--train-dir", type=str, default="", help="训练图片目录（默认官方 train 目录）")
    parser.add_argument("--arch", type=str, default="resnet50", choices=list(ARCHS))
    parser.add_argument("--fov-crop", action="store_true", help="启用 FOV bbox 正方形裁剪（+padding）")
    parser.add_argument(
        "--input-mode", type=str, default="rgb", choices=["rgb", "green", "gray"],
        help="输入表征：rgb=原始三通道；green=绿色通道复制为三通道；gray=灰度复制为三通道",
    )
    parser.add_argument(
        "--init-ckpt",
        type=str,
        default="",
        help="从已有 checkpoint 初始化模型权重（只加载 model，不恢复 optimizer/epoch）",
    )
    parser.add_argument(
        "--loss", type=str, default="ce", choices=["ce", "ce_auc", "ce_hnrank", "focal"],
        help="ce=交叉熵；ce_auc=CE+λ·batch 内 pairwise；ce_hnrank=CE+λ·正类 vs Hard Negative；focal=Focal Loss",
    )
    parser.add_argument("--focal-gamma", type=float, default=2.0, help="focal loss 的 gamma")
    parser.add_argument("--auc-lambda", type=float, default=0.5, help="ce_auc 的 pairwise 项权重")
    parser.add_argument(
        "--hard-neg-csv", type=str, default="",
        help="Hard Negative Pool CSV（需含 Image_name 列，均取自 train 且 True_Label=0）",
    )
    parser.add_argument("--hard-neg-n", type=int, default=16, help="每个 step 抽取的 hard negative 数量")
    parser.add_argument("--rank-lambda", type=float, default=0.1, help="ce_hnrank 的 pairwise 项权重")
    parser.add_argument(
        "--pos-per-batch", type=int, default=0,
        help="每个训练 batch 固定包含的正类数量（0=随机采样；用于 ranking loss）",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")

    train_csv = Path(args.train_csv) if args.train_csv else TRAIN_CSV
    train_dir = Path(args.train_dir) if args.train_dir else TRAIN_DIR

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.run_dir) if args.run_dir else RUNS_DIR / f"{args.exp_id}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    args.run_dir = str(run_dir)

    log_file = open(run_dir / "train.log", "w", encoding="utf-8")

    def log(message: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
        print(line)
        log_file.write(line + "\n")
        log_file.flush()

    log("=" * 72)
    log(f"run_dir : {run_dir}")
    log(f"device  : {torch.cuda.get_device_name(0)}")
    log(
        f"config  : arch={args.arch} size={args.size} bs={args.batch_size} "
        f"fov_crop={args.fov_crop} epochs={args.epochs} lr={args.lr} "
        f"wd={args.weight_decay} workers={args.workers} seed={args.seed} "
        f"init_ckpt={args.init_ckpt or 'none'} loss={args.loss} "
        f"auc_lambda={args.auc_lambda} pos_per_batch={args.pos_per_batch} "
        f"hard_neg={args.hard_neg_csv or 'none'} hard_neg_n={args.hard_neg_n} "
        f"rank_lambda={args.rank_lambda}"
    )

    train_ds, train_loader = build_loader(
        train_csv,
        train_dir,
        args.size,
        args.batch_size,
        True,
        args.workers,
        args.seed,
        limit=args.limit,
        aug=args.aug,
        fov_crop=args.fov_crop,
        input_mode=args.input_mode,
        pos_per_batch=args.pos_per_batch,
    )
    valid_ds, valid_loader = build_loader(
        VALID_CSV,
        VALID_DIR,
        args.size,
        args.batch_size,
        False,
        args.workers,
        args.seed,
        limit=args.limit,
        fov_crop=args.fov_crop,
        input_mode=args.input_mode,
    )
    if args.extra_csv:
        if not args.extra_dir:
            raise SystemExit("--extra-csv 需要同时提供 --extra-dir")
        extra_ds = GlaucomaDataset(
            args.extra_csv, args.extra_dir, image_size=args.size, train=True,
            aug=args.aug, fov_crop=args.fov_crop, input_mode=args.input_mode,
            limit=args.limit,
        )
        train_ds = ConcatDataset([train_ds, extra_ds])
        if args.pos_per_batch > 0:
            # 合并后再按标签重采样：等价于在"train+extra"整体上固定 batch 内正类先验
            labels_concat = list(train_ds.datasets[0].labels) + list(extra_ds.labels)
            sampler = BoundedPosBatchSampler(
                labels_concat, batch_size=args.batch_size,
                pos_per_batch=args.pos_per_batch, seed=args.seed,
            )
            train_loader = DataLoader(
                train_ds, batch_sampler=sampler, num_workers=args.workers,
                pin_memory=True, persistent_workers=args.workers > 0,
                worker_init_fn=_worker_init_fn,
            )
        else:
            train_loader = DataLoader(
                train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                num_workers=args.workers, pin_memory=True,
                persistent_workers=args.workers > 0, worker_init_fn=_worker_init_fn,
            )
        log(f"extra   : {len(extra_ds)} {extra_ds.label_counts()} from {args.extra_csv}")

    parts = train_ds.datasets if isinstance(train_ds, ConcatDataset) else [train_ds]
    labels_all = np.concatenate([np.asarray(p.labels) for p in parts])
    uniq, cnt = np.unique(labels_all, return_counts=True)
    log(f"train   : {len(train_ds)} {dict(zip(uniq.tolist(), cnt.tolist()))} | batches={len(train_loader)}")
    log(f"valid   : {len(valid_ds)} {valid_ds.label_counts()} | batches={len(valid_loader)}")

    hn_iter = None
    hn_pool_size = 0
    if args.loss == "ce_hnrank":
        if not args.hard_neg_csv:
            raise SystemExit("--loss ce_hnrank 需要 --hard-neg-csv")
        hn_names = pd.read_csv(args.hard_neg_csv)["Image_name"].astype(str).tolist()
        hn_ds = GlaucomaDataset(
            TRAIN_CSV, TRAIN_DIR, image_size=args.size, train=True,
            aug=args.aug, fov_crop=args.fov_crop, input_mode=args.input_mode,
        )
        name_to_idx = {n: i for i, n in enumerate(hn_ds.names)}
        missing = [n for n in hn_names if n not in name_to_idx]
        if missing:
            raise SystemExit(f"hard negative 不在 train 列表: {missing[:3]}")
        hn_idx = [name_to_idx[n] for n in hn_names]
        hn_labels = [hn_ds.labels[i] for i in hn_idx]
        if any(l != 0 for l in hn_labels):
            raise SystemExit("hard negative pool 含有正类标签，拒绝训练")
        hn_loader = DataLoader(
            Subset(hn_ds, hn_idx), batch_size=args.hard_neg_n, shuffle=True, drop_last=True,
            num_workers=max(2, args.workers // 2), pin_memory=True, persistent_workers=True,
        )
        hn_iter = iter(())
        hn_pool_size = len(hn_idx)
        log(f"hard_neg: {hn_pool_size} images | n/step={args.hard_neg_n} "
            f"| batches/cycle={len(hn_loader)} | lambda={args.rank_lambda}")

    config = {
        **vars(args),
        "model": f"{args.arch}_imagenet1k_v1",
        "num_classes": 2,
        "loss": "cross_entropy"
        if args.loss == "ce"
        else (
            f"cross_entropy+{args.auc_lambda}*pairwise_logistic"
            if args.loss == "ce_auc"
            else (
                f"focal_loss(gamma={args.focal_gamma})"
                if args.loss == "focal"
                else f"cross_entropy+{args.rank_lambda}*hard_negative_pairwise_logistic"
            )
        ),
        "optimizer": "adamw",
        "scheduler": "cosine" if args.warmup_epochs == 0 else f"warmup{args.warmup_epochs}+cosine",
        "warmup_epochs": int(args.warmup_epochs),
        "class_weights": "none",
        "augmentation": {
            "basic": "hflip",
            "geo": "hflip+vflip+affine(deg10,trans0.02,scale0.95-1.05)",
            "geocj": "hflip+vflip+affine(deg10,trans0.02,scale0.95-1.05)+jitter(b0.2,c0.2)",
            "zoom": "RandomResizedCrop(scale0.45-1.0,ratio0.85-1.15)+hflip+vflip+affine(deg10,scale0.98-1.02)+jitter(b0.2,c0.2)",
            "zoomlite": "RandomResizedCrop(scale0.65-1.0,ratio0.9-1.1)+hflip+vflip+affine(deg10,scale0.95-1.05)+jitter(b0.1,c0.1)",
            "geobright": "hflip+vflip+affine(deg10,trans0.02,scale0.95-1.05)+brightness_up(1.0-1.4)",
            "zoomrobust": "RandomResizedCrop(scale0.65-1.0,ratio0.9-1.1)+zoomout(scale0.8-1.0,p0.3)+hflip+vflip+affine(deg10,scale0.95-1.05)+jitter(b0.1,c0.1)",
            "zoomrobust_rot": "RandomResizedCrop(scale0.65-1.0,ratio0.9-1.1)+zoomout(scale0.8-1.0,p0.3)+rotate(deg30)+hflip+vflip+affine(trans0.05,scale0.9-1.1)+jitter(b0.1,c0.1)",
        }[args.aug],
        "normalization": "imagenet",
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "class_names": list(CLASS_NAMES),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0),
    }
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    model = build_model(
        num_classes=2, pretrained=not args.init_ckpt, arch=args.arch, image_size=args.size
    ).to(device)
    if args.init_ckpt:
        init_ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(init_ckpt["model"], strict=True)
        log(
            f"init    : {args.init_ckpt} | exp_id={init_ckpt.get('exp_id')} "
            f"epoch={init_ckpt.get('epoch')} metrics={init_ckpt.get('metrics')}"
        )
    criterion = FocalLoss(args.focal_gamma) if args.loss == "focal" else nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    if args.warmup_epochs > 0:
        import math

        w, T = int(args.warmup_epochs), int(args.epochs)
        floor = float(args.min_lr) / float(args.lr)

        def lr_lambda(e: int) -> float:
            if e < w:
                return (e + 1) / w
            p = (e - w) / max(1, T - w)
            return max(floor, 0.5 * (1.0 + math.cos(math.pi * min(1.0, p))))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.min_lr
        )

    inference_config = {
        "arch": args.arch,
        "fov_crop": args.fov_crop,
        "input_mode": args.input_mode,
        "num_classes": 2,
        "image_size": args.size,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "class_names": list(CLASS_NAMES),
    }

    metrics_path = run_dir / "metrics.csv"
    metrics_file = open(metrics_path, "w", newline="", encoding="utf-8")
    metrics_writer = csv.DictWriter(
        metrics_file,
        fieldnames=[
            "epoch",
            "train_loss",
            "train_acc",
            "valid_loss",
            "valid_auroc",
            "valid_ap",
            "valid_auprc_trap",
            "valid_acc",
            "lr",
            "epoch_sec",
        ],
    )
    metrics_writer.writeheader()
    metrics_file.flush()

    best_auroc = -1.0
    best_auroc_epoch = 0
    best_ap = -1.0
    best_ap_epoch = 0
    bad_epochs = 0
    pred_rows: list[dict] = []

    torch.cuda.reset_peak_memory_stats()
    train_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        lr = optimizer.param_groups[0]["lr"]
        log(f"epoch {epoch}/{args.epochs} start lr={lr:.6f}")

        running_loss = 0.0
        running_correct = 0
        running_count = 0
        pair_total = 0
        pair_steps = 0
        ce_total = 0.0
        rank_total = 0.0
        hn_steps = 0
        hn_pairs = 0
        hn_prob_total = 0.0
        hn_prob_count = 0
        for step, (x, y, _) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            ce_value = loss.item()
            if args.loss == "ce_auc":
                scores = logits[:, 1] - logits[:, 0]
                pos_scores = scores[y == 1]
                neg_scores = scores[y == 0]
                if pos_scores.numel() and neg_scores.numel():
                    rank_loss = F.softplus(
                        -(pos_scores[:, None] - neg_scores[None, :])
                    ).mean()
                    loss = loss + args.auc_lambda * rank_loss
                    pair_total += int(pos_scores.numel() * neg_scores.numel())
                    pair_steps += 1
                    rank_total += float(rank_loss.item())
            if args.loss == "ce_hnrank":
                try:
                    x_hn = next(hn_iter)[0]
                except StopIteration:
                    hn_iter = iter(hn_loader)
                    x_hn = next(hn_iter)[0]
                x_hn = x_hn.to(device, non_blocking=True)
                pos_scores = (logits[:, 1] - logits[:, 0])[y == 1]
                if pos_scores.numel() and x_hn.size(0):
                    # hard negative 分支：BN 置 eval（不更新 running stats），
                    # 全模型 checkpoint 以复用激活、避免 16 GiB 显存溢出
                    logits_hn = checkpoint(hn_forward, model, x_hn, use_reentrant=False)
                    scores_hn = logits_hn[:, 1] - logits_hn[:, 0]
                    rank_loss = F.softplus(
                        -(pos_scores[:, None] - scores_hn[None, :])
                    ).mean()
                    loss = loss + args.rank_lambda * rank_loss
                    hn_steps += 1
                    hn_pairs += int(pos_scores.numel() * scores_hn.numel())
                    rank_total += float(rank_loss.item())
                    hn_prob_total += float(torch.sigmoid(scores_hn).mean().item()) * x_hn.size(0)
                    hn_prob_count += int(x_hn.size(0))
            if not torch.isfinite(loss):
                log(f"ERROR: non-finite loss at epoch={epoch} step={step}")
                raise SystemExit(1)
            loss.backward()
            optimizer.step()

            batch_size = x.size(0)
            running_loss += loss.item() * batch_size
            running_correct += (logits.argmax(dim=1) == y).sum().item()
            running_count += batch_size
            ce_total += ce_value * batch_size

            if step % args.log_every == 0:
                log(
                    f"  step {step}/{len(train_loader)} "
                    f"loss={loss.item():.4f} "
                    f"acc={(logits.argmax(dim=1) == y).float().mean().item():.4f}"
                )

        train_loss = running_loss / running_count
        train_acc = running_correct / running_count

        if args.skip_valid:
            metrics = None
            epoch_sec = time.perf_counter() - epoch_start
        else:
            valid_prob, valid_label, valid_names = evaluate(model, valid_loader, device)
            metrics = compute_metrics(valid_label, valid_prob)
            epoch_sec = time.perf_counter() - epoch_start

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "valid_loss": "" if metrics is None else round(metrics["logloss"], 6),
            "valid_auroc": "" if metrics is None else round(metrics["auroc"], 6),
            "valid_ap": "" if metrics is None else round(metrics["ap"], 6),
            "valid_auprc_trap": "" if metrics is None else round(metrics["auprc_trap"], 6),
            "valid_acc": "" if metrics is None else round(metrics["acc"], 6),
            "lr": lr,
            "epoch_sec": round(epoch_sec, 2),
        }
        metrics_writer.writerow(row)
        metrics_file.flush()

        if metrics is None:
            log(
                f"epoch {epoch} done  train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
                f"[skip-valid: valid 已并入训练，无无偏指标]  time={epoch_sec / 60:.1f}min"
            )
        else:
            log(
                f"epoch {epoch} done  train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
                f"valid_loss={metrics['logloss']:.4f} auroc={metrics['auroc']:.4f} "
                f"ap={metrics['ap']:.4f} auprc_trap={metrics['auprc_trap']:.4f} "
                f"acc={metrics['acc']:.4f}  time={epoch_sec / 60:.1f}min"
            )
        if args.loss == "ce_auc":
            log(
                f"  ranking: pair_steps={pair_steps}/{len(train_loader)} "
                f"pairs={pair_total} pairs/step={pair_total / max(pair_steps, 1):.1f} "
                f"ce={ce_total / running_count:.4f} rank={rank_total / max(pair_steps, 1):.4f}"
            )
        if args.loss == "ce_hnrank":
            log(
                f"  hnrank: steps={hn_steps}/{len(train_loader)} pairs={hn_pairs} "
                f"pairs/step={hn_pairs / max(hn_steps, 1):.1f} "
                f"ce={ce_total / running_count:.4f} rank={rank_total / max(hn_steps, 1):.4f} "
                f"hn_mean_prob={hn_prob_total / max(hn_prob_count, 1):.4f}"
            )

        if metrics is not None:
            for name, label, prob in zip(valid_names, valid_label, valid_prob):
                pred_rows.append(
                    {
                        "epoch": epoch,
                        "Image_name": name,
                        "label": int(label),
                        "prob": float(prob),
                    }
                )

            improved = metrics["auroc"] > best_auroc
            if improved:
                best_auroc = metrics["auroc"]
                best_auroc_epoch = epoch
                bad_epochs = 0
                save_checkpoint(
                    {
                        "model": model.state_dict(),
                        "epoch": epoch,
                        "metrics": metrics,
                        "inference_config": inference_config,
                        "exp_id": args.exp_id,
                    },
                    run_dir / "best_auroc.pt",
                )
                log(f"  new best AUROC={best_auroc:.4f} (epoch {epoch}) -> best_auroc.pt")
            else:
                bad_epochs += 1

            if metrics["ap"] > best_ap:
                best_ap = metrics["ap"]
                best_ap_epoch = epoch
                save_checkpoint(
                    {
                        "model": model.state_dict(),
                        "epoch": epoch,
                        "metrics": metrics,
                        "inference_config": inference_config,
                        "exp_id": args.exp_id,
                    },
                    run_dir / "best_ap.pt",
                )
                log(f"  new best AP={best_ap:.4f} (epoch {epoch}) -> best_ap.pt")

        save_checkpoint(
            {
                "model": model.state_dict(),
                "epoch": epoch,
                "metrics": metrics,
                "inference_config": inference_config,
                "exp_id": args.exp_id,
            },
            run_dir / "last.pt",
        )

        scheduler.step()

        if metrics is not None and bad_epochs >= args.patience:
            log(f"early stop: {bad_epochs} epochs without AUROC improvement")
            break

    pd.DataFrame(pred_rows).to_csv(run_dir / "valid_preds.csv", index=False)
    metrics_file.close()

    total_min = (time.perf_counter() - train_start) / 60
    log("=" * 72)
    if args.skip_valid:
        log("skip-valid: 无无偏指标，最终权重为 last.pt（固定 epoch 数，不做 valid 选择）")
    else:
        log(f"best AUROC: epoch={best_auroc_epoch} value={best_auroc:.4f} -> best_auroc.pt")
        log(f"best AP   : epoch={best_ap_epoch} value={best_ap:.4f} -> best_ap.pt")
    log(f"total time: {total_min:.1f}min")
    log(f"peak alloc: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    log(f"peak rsv  : {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")
    log(f"run dir   : {run_dir}")
    log("=" * 72)
    log_file.close()


if __name__ == "__main__":
    main()
