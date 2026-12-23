"""单 batch 冒烟测试：验证数据读取、增强、显存、前向/反向，不做正式训练。"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn

from config import (
    BATCH_SIZE,
    IMAGE_SIZE,
    NUM_WORKERS,
    SEED,
    TRAIN_CSV,
    TRAIN_DIR,
    VALID_CSV,
    VALID_DIR,
)
from dataset import build_loader
from model import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = torch.device("cuda")

    print("=" * 72)
    print(f"device   : {torch.cuda.get_device_name(0)}")
    print(f"config   : size={args.size} bs={args.batch_size} workers={args.workers} steps={args.steps}")
    print(f"torch    : {torch.__version__}")

    t0 = time.perf_counter()
    train_ds, train_loader = build_loader(
        TRAIN_CSV, TRAIN_DIR, args.size, args.batch_size, True, args.workers, SEED
    )
    valid_ds, valid_loader = build_loader(
        VALID_CSV, VALID_DIR, args.size, args.batch_size, False, args.workers, SEED
    )
    print(
        f"datasets : train={len(train_ds)} {train_ds.label_counts()} | "
        f"valid={len(valid_ds)} {valid_ds.label_counts()} | init={time.perf_counter() - t0:.2f}s"
    )

    vx, vy, _ = next(iter(valid_loader))
    print(f"valid    : x={tuple(vx.shape)} labels={torch.bincount(vy, minlength=2).tolist()}")

    model = build_model(num_classes=2, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    it = iter(train_loader)

    # 预热：包含 worker 启动、cuDNN 算法选择与优化器状态分配，不计入统计
    warm_x, warm_y, _ = next(it)
    warm_x = warm_x.to(device, non_blocking=True)
    warm_y = warm_y.to(device, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    warm_logits = model(warm_x)
    warm_loss = criterion(warm_logits, warm_y)
    warm_loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    print(f"warmup   : done  loss={warm_loss.item():.4f}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    data_times, step_times = [], []
    x = logits = None
    for step in range(args.steps):
        t_start = time.perf_counter()
        x, y, _ = next(it)
        t_data = time.perf_counter()

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        t_step = time.perf_counter()

        data_ms = (t_data - t_start) * 1000
        step_ms = (t_step - t_data) * 1000
        data_times.append(data_ms)
        step_times.append(step_ms)
        print(
            f"step {step}  : data={data_ms:7.1f}ms  step={step_ms:7.1f}ms  "
            f"loss={loss.item():.4f}  pos={int(y.sum())}"
        )

    print("-" * 72)
    print(f"pixel mean: {[round(v, 4) for v in x.mean(dim=(0, 2, 3)).tolist()]}")
    print(f"pixel std : {[round(v, 4) for v in x.std(dim=(0, 2, 3)).tolist()]}")
    print(f"logits    : shape={tuple(logits.shape)} finite={torch.isfinite(logits).all().item()}")
    print(f"avg data  : {sum(data_times) / len(data_times):.1f}ms")
    print(f"avg step  : {sum(step_times) / len(step_times):.1f}ms")
    print(f"peak alloc: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print(f"peak rsv  : {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")
    print("=" * 72)


if __name__ == "__main__":
    main()
