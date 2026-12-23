"""端到端单图耗时测量（规则第 7 条口径）：读文件 → 解码 → 预处理 → H2D → 前向 → 概率。

必须与 predict.py 使用同一套实现：本脚本直接导入 predict.load_models / load_image_tensor /
predict_prob，不另写模型或前向逻辑。

只读取 test 目录用于计时与一致性核对，不产生任何用于训练/调参的统计量。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# 提交包中 cost.py 位于根目录、代码在 code/ 下；本地运行时两者同目录
_CODE_DIR = Path(__file__).resolve().parent / "code"
if _CODE_DIR.is_dir() and str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from config import TEST_CSV, TEST_DIR
from dataset import _index_images
from predict import load_image_tensor, load_models, predict_prob


def resolve_path(value: str) -> str:
    """相对路径优先按 cost.py 所在目录解析，其次按其上一级（兼容本地 src/ 布局）。"""
    p = Path(value)
    if p.is_absolute():
        return str(p)
    base = Path(__file__).resolve().parent
    for cand in (base / p, base.parent / p):
        if cand.exists():
            return str(cand)
    return str(base / p)


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values), q))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="", help="单个或多个 checkpoint，逗号分隔；省略则读 src/cost_config.json")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tta", type=str, default="none",
                        help="none|hflip|hv（单值广播到所有模型），或按 --ckpt 顺序的逗号列表，如 hv,hflip")
    parser.add_argument("--fusion", type=str, default="logit", choices=["logit", "prob"],
                        help="跨模型聚合：logit=等权 logit 平均（ENS-09 默认）；prob=概率平均（ENS-12 prob）")
    parser.add_argument("--verify-csv", type=str, default="", help="可选：与提交 CSV 逐样本核对")
    parser.add_argument("--fp16", action="store_true", help="半精度推理（需在提交材料注明）")
    parser.add_argument(
        "--images-dir", type=str, default="",
        help="可选：官方耗时样例目录（如 cost_data_test/pictures_100）；给定后直接扫描该目录，不再读 test.csv",
    )
    parser.add_argument(
        "--warmup-dir", type=str, default="",
        help="可选：热身图目录（如 cost_data_test/pictures_5）；不给则从 --images-dir 剩余图中取",
    )
    parser.add_argument(
        "positional", nargs="*",
        help="官方命令格式：cost.py <submission.csv> <pictures_100> <pictures_5>",
    )
    args = parser.parse_args()

    # 规则第 7 条给出的执行命令是位置参数形式，这里兼容两种写法
    if args.positional:
        if len(args.positional) != 3:
            raise SystemExit("位置参数格式：cost.py <submission.csv> <pictures_100> <pictures_5>")
        args.verify_csv, args.images_dir, args.warmup_dir = args.positional
    if not args.ckpt:
        cfg_path = Path(__file__).with_name("cost_config.json")
        if not cfg_path.exists():
            raise SystemExit("未指定 --ckpt，且 src/cost_config.json 不存在")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        args.ckpt = ",".join(cfg["ckpt"])
        tta_cfg = cfg.get("tta", args.tta)
        args.tta = ",".join(tta_cfg) if isinstance(tta_cfg, list) else str(tta_cfg)
        args.fusion = str(cfg.get("fusion", args.fusion))

    ckpt_paths = [resolve_path(p.strip()) for p in args.ckpt.split(",") if p.strip()]
    t_load0 = time.perf_counter()
    models, inf = load_models(ckpt_paths, fp16=args.fp16)
    torch.cuda.synchronize()
    t_load = time.perf_counter() - t_load0
    size = int(inf["image_size"])
    fov_crop = bool(inf.get("fov_crop", False))
    input_mode = str(inf.get("input_mode", "rgb"))
    torch.backends.cudnn.benchmark = True

    if args.images_dir:
        # 官方耗时样例：目录内直接扫描图片，文件名即样本名（pictures_5 作为热身集）
        def scan_dir(d: str) -> list[tuple[str, Path]]:
            root = Path(d)
            files = sorted(
                p for p in root.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            return [(p.name, p) for p in files]

        measure = scan_dir(args.images_dir)
        if not measure:
            raise SystemExit(f"--images-dir 下没有图片: {args.images_dir}")
        if len(measure) < args.n:
            print(f"[warn] 目录只有 {len(measure)} 张，少于 --n={args.n}，按全部图计时")
        measure = measure[: args.n]
        warm = scan_dir(args.warmup_dir)[: args.warmup] if args.warmup_dir else []
    else:
        index = _index_images(TEST_DIR)
        names = pd.read_csv(TEST_CSV)["Image_name"].astype(str).tolist()
        items = [(n, TEST_DIR / index[n.lower()]) for n in names]
        rng = random.Random(args.seed)
        rng.shuffle(items)
        measure = items[: args.n]
        warm = items[args.n : args.n + args.warmup]

    def run_once(path: Path) -> dict[str, float]:
        t0 = time.perf_counter()
        x = load_image_tensor(path, size, fov_crop, input_mode)
        t1 = time.perf_counter()
        x = x.unsqueeze(0).to("cuda", non_blocking=False)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        with torch.inference_mode():
            prob = float(predict_prob(models, x, args.tta, args.fusion)[0])
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        return {
            "preprocess": (t1 - t0) * 1000,
            "h2d": (t2 - t1) * 1000,
            "forward": (t3 - t2) * 1000,
            "total": (t3 - t0) * 1000,
            "prob": prob,
        }

    for name, path in warm:
        run_once(path)

    rows: list[dict[str, float]] = []
    for _ in range(args.rounds):
        rows.extend(run_once(path) for _, path in measure)
    frame = pd.DataFrame(rows)

    # 规则口径：先按每张图跨轮次取均值，再对 N 张取平均
    times = np.asarray([r["total"] for r in rows], dtype=float).reshape(args.rounds, len(measure))
    per_image = times.mean(axis=0)
    total_mean = float(per_image.mean())
    total_p95 = percentile(per_image.tolist(), 95)

    print("=" * 96)
    print(f"ckpt     : {len(ckpt_paths)} models")
    for p in ckpt_paths:
        print(f"           - {p}")
    print(f"size     : {size} | fov_crop={fov_crop} | tta={args.tta} | fusion={args.fusion} | precision={'fp16' if args.fp16 else 'fp32'}")
    print(f"weights  : {sum(Path(p).stat().st_size for p in ckpt_paths) / 1e6:.1f} MB "
          f"vs 500MB -> {'PASS' if sum(Path(p).stat().st_size for p in ckpt_paths) < 500e6 else 'FAIL'}")
    print(f"model    : load+to(cuda) {t_load * 1000:.1f} ms | params total="
          f"{sum(p.numel() for m in models for p in m.parameters()) / 1e6:.1f}M")
    print(f"samples  : {len(measure)} images x {args.rounds} rounds (warmup {len(warm)})")
    print("-" * 96)
    print(f"{'stage':12s} {'mean':>9s} {'p50':>9s} {'p95':>9s} {'max':>9s}")
    for stage in ("preprocess", "h2d", "forward", "total"):
        v = frame[stage].tolist()
        print(
            f"{stage:12s} {np.mean(v):9.2f} {percentile(v, 50):9.2f} "
            f"{percentile(v, 95):9.2f} {max(v):9.2f}"
        )
    print("-" * 96)
    print(f"verdict  : mean={total_mean:.1f}ms / p95={total_p95:.1f}ms vs 100ms -> "
          f"{'PASS' if total_mean <= 100 else 'FAIL'}")

    if args.verify_csv:
        sub = pd.read_csv(args.verify_csv)
        # 目录扫描得到的文件名可能是 test_00016.JPG，提交 CSV 是 test_00016.jpg；按去后缀主名匹配
        sub_idx = {Path(str(n)).stem.lower(): i for i, n in enumerate(sub["Image_name"])}
        names_order = [n for n, _ in measure]
        try:
            pos = [sub_idx[Path(n).stem.lower()] for n in names_order]
        except KeyError as exc:
            raise SystemExit(f"--verify-csv 中找不到样本: {exc}")
        ref = sub.iloc[pos]
        probs = np.asarray([r["prob"] for r in rows], dtype=float).reshape(args.rounds, len(measure)).mean(axis=0)
        dp = np.abs(probs - ref["Probability"].to_numpy(float))
        label_flip = int(((probs >= 0.5).astype(int) != ref["Pred_Label"].to_numpy(int)).sum())
        print(f"verify   : n={len(probs)} max|dp|={dp.max():.6f} label_flip={label_flip} -> "
              f"{'PASS' if dp.max() <= 1e-3 and label_flip == 0 else 'FAIL'}")
    print("=" * 96)


if __name__ == "__main__":
    main()
