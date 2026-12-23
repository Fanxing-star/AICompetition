"""EXP-10 第一阶段：用 EXP-02 对 train 纯推理 → Hard Negative Pool + 审计。

约束：
- 只读取主办方提供的 train.csv / train 目录；完全不接触 test；
- 纯推理（无增强、不训练、不改标签、不做任何拟合）；
- 输出概率、Top1/5/10% Pool、分数分布、图片异常统计、年龄分布对比、Top20 拼图。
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
from PIL import Image, ImageDraw
from scipy.stats import ks_2samp
from torch.utils.data import DataLoader

from config import IMAGENET_MEAN, IMAGENET_STD, TRAIN_CSV, TRAIN_DIR
from dataset import GlaucomaDataset
from model import build_model

OUT_DIR = Path(r"E:\AICompetition\logs\hard_negative")


def make_views(x: torch.Tensor, strategy: str):
    if strategy == "none":
        return (x,)
    if strategy == "hv":
        hf = TF.hflip(x)
        return (x, hf, TF.vflip(x), TF.vflip(hf))
    raise ValueError(f"未知 TTA 策略: {strategy}")


@torch.inference_mode()
def infer(ckpt_path: Path, tta: str, batch_size: int, workers: int, limit: int):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    inf = ckpt["inference_config"]
    size = int(inf["image_size"])
    arch = str(inf.get("arch", "resnet50"))
    fov_crop = bool(inf.get("fov_crop", False))

    dataset = GlaucomaDataset(
        TRAIN_CSV, TRAIN_DIR, image_size=size, train=False, limit=limit, fov_crop=fov_crop
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
        pin_memory=True, persistent_workers=workers > 0,
    )

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    model = build_model(num_classes=2, pretrained=False, arch=arch).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    probs: list[np.ndarray] = []
    names: list[str] = []
    print(f"ckpt  : {ckpt_path} | exp={ckpt.get('exp_id')} epoch={ckpt.get('epoch')} "
          f"| size={size} arch={arch} fov_crop={fov_crop} | tta={tta}")
    print(f"train : {len(dataset)} images | bs={batch_size} workers={workers}")

    t0 = time.perf_counter()
    for x, _, name in loader:
        x = x.to(device, non_blocking=True)
        acc = torch.zeros(x.size(0), device=device)
        views = make_views(x, tta)
        for v in views:
            acc += torch.softmax(model(v), dim=1)[:, 1]
        probs.append((acc / len(views)).cpu().numpy())
        names.extend(name)
    elapsed = time.perf_counter() - t0
    prob = np.concatenate(probs)
    print(f"done  : {elapsed:.1f}s | {elapsed / len(dataset) * 1000:.2f} ms/img")
    return names, prob, ckpt.get("exp_id"), size, tta


def image_stats(paths: list[Path]) -> list[dict]:
    out = []
    for p in paths:
        with Image.open(p) as im:
            w, h = im.size
            g = im.convert("L")
            g.thumbnail((128, 128))
            arr = np.asarray(g, dtype=np.float32)
        out.append(
            {
                "name": p.name,
                "width": w,
                "height": h,
                "aspect": round(w / h, 4),
                "brightness": round(float(arr.mean()), 2),
                "contrast": round(float(arr.std()), 2),
                "black_ratio": round(float((arr < 15).mean()), 4),
            }
        )
    return out


def aspect_bucket(a: float) -> str:
    for ref, tag in ((1.0, "1:1"), (4 / 3, "4:3"), (3 / 2, "3:2"), (16 / 9, "16:9")):
        if abs(a - ref) < 0.04:
            return tag
    return f"other({a:.2f})"


def montage(rows: pd.DataFrame, index: dict[str, str], out_path: Path, cols: int = 5, cell: int = 220):
    n = len(rows)
    rows_per = (n + cols - 1) // cols
    pad, head = 6, 26
    canvas = Image.new("RGB", (cols * cell + pad * (cols + 1), rows_per * (cell + head) + pad), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (_, r) in enumerate(rows.iterrows()):
        cx, cy = i % cols, i // cols
        x0 = pad + cx * (cell + pad)
        y0 = pad + cy * (cell + head + pad)
        with Image.open(Path(TRAIN_DIR) / index[str(r["Image_name"]).lower()]) as im:
            thumb = im.convert("RGB")
            thumb.thumbnail((cell, cell))
            canvas.paste(thumb, (x0 + (cell - thumb.width) // 2, y0 + head))
        draw.rectangle([x0, y0, x0 + cell, y0 + cell + head], outline="gray")
        draw.text((x0 + 3, y0 + 4), f"#{int(r['rank'])} p={r['prob']:.3f} age={r['Age']:.0f}", fill="red")
        draw.text((x0 + 3, y0 + 14), str(r["Image_name"]), fill="black")
    canvas.save(out_path)
    print(f"montage: {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=r"runs\EXP-02_20261031_004913\best_auroc.pt")
    ap.add_argument("--tta", type=str, default="hv", choices=["none", "hv"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pool-frac", type=float, default=0.05, help="主 Hard Negative Pool 比例")
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    names, prob, exp_id, size, tta = infer(
        Path(args.ckpt), args.tta, args.batch_size, args.workers, args.limit
    )
    meta = pd.read_csv(TRAIN_CSV)
    prob_df = pd.DataFrame({"Image_name": names, "prob": np.round(prob, 6)})
    prob_df = prob_df.merge(meta, on="Image_name", how="left")
    prob_df["rank_all"] = np.argsort(-prob_df["prob"].values) + 1
    prob_csv = out_dir / f"train_probs_{stamp}.csv"
    prob_df[["Image_name", "True_Label", "Age", "prob", "rank_all"]].to_csv(prob_csv, index=False)

    neg = prob_df[prob_df["True_Label"] == 0].copy()
    pos = prob_df[prob_df["True_Label"] == 1].copy()
    neg["rank_neg"] = np.argsort(-neg["prob"].values) + 1
    neg = neg.sort_values("prob", ascending=False).reset_index(drop=True)

    n_neg = len(neg)
    summary: dict = {
        "exp_id": exp_id,
        "ckpt": str(Path(args.ckpt)),
        "tta": tta,
        "image_size": size,
        "n_train": int(len(prob_df)),
        "n_pos": int(len(pos)),
        "n_neg": int(n_neg),
        "prob_csv": str(prob_csv),
        "neg_ge_0.5": int((neg["prob"] >= 0.5).sum()),
        "neg_ge_0.9": int((neg["prob"] >= 0.9).sum()),
        "neg_max": float(neg["prob"].max()),
        "neg_median": float(neg["prob"].median()),
        "pos_median": float(pos["prob"].median()),
        "pos_min": float(pos["prob"].min()),
        "pos_ge_0.5": int((pos["prob"] >= 0.5).sum()),
    }
    for pct in (1, 5, 10):
        k = max(1, int(round(n_neg * pct / 100)))
        seg = neg.iloc[:k]
        summary[f"top{pct}_count"] = int(k)
        summary[f"top{pct}_prob_min"] = float(seg["prob"].min())
        summary[f"top{pct}_prob_max"] = float(seg["prob"].max())
        summary[f"top{pct}_prob_mean"] = float(seg["prob"].mean())
        summary[f"top{pct}_ge_0.5"] = int((seg["prob"] >= 0.5).sum())

    pool_k = int(round(n_neg * args.pool_frac))
    pool = neg.iloc[:pool_k].copy()
    rest = neg.iloc[pool_k:].copy()
    pool_csv = out_dir / "hard_negatives_exp02.csv"
    pool[["Image_name", "True_Label", "Age", "prob", "rank_neg"]].to_csv(pool_csv, index=False)
    summary["pool_frac"] = args.pool_frac
    summary["pool_count"] = int(len(pool))
    summary["pool_prob_min"] = float(pool["prob"].min())
    summary["pool_csv"] = str(pool_csv)

    # 年龄分布审计
    def age_stats(frame: pd.DataFrame) -> dict:
        a = frame["Age"].dropna().values
        return {
            "n": int(a.size),
            "mean": float(a.mean()),
            "median": float(np.median(a)),
            "p10": float(np.percentile(a, 10)),
            "p90": float(np.percentile(a, 90)),
        }

    ks_pool = ks_2samp(pool["Age"].dropna().values, rest["Age"].dropna().values)
    ks_pos = ks_2samp(pool["Age"].dropna().values, pos["Age"].dropna().values)
    summary["age"] = {
        "hard_pool": age_stats(pool),
        "other_negatives": age_stats(rest),
        "positives": age_stats(pos),
        "ks_hardpool_vs_other_neg": {"stat": float(ks_pool.statistic), "p": float(ks_pool.pvalue)},
        "ks_hardpool_vs_pos": {"stat": float(ks_pos.statistic), "p": float(ks_pos.pvalue)},
    }

    # 图片异常审计：Top20 困难负样本 + 200 张随机普通负样本（亮度/黑边/比例）
    index = {p.name.lower(): p.name for p in Path(TRAIN_DIR).iterdir() if p.is_file()}
    rng = np.random.default_rng(7)
    ctrl = rest.iloc[rng.choice(len(rest), min(200, len(rest)), replace=False)]
    stats_hard = image_stats([Path(TRAIN_DIR) / index[str(n).lower()] for n in pool.head(20)["Image_name"]])
    stats_ctrl = image_stats([Path(TRAIN_DIR) / index[str(n).lower()] for n in ctrl["Image_name"]])

    # 尺寸/比例：只读文件头，覆盖整个 pool 与等量随机普通负样本
    pool_sizes = [Image.open(Path(TRAIN_DIR) / index[str(n).lower()]).size for n in pool["Image_name"]]
    ctrl_sizes = [Image.open(Path(TRAIN_DIR) / index[str(n).lower()]).size
                  for n in rest.iloc[rng.choice(len(rest), min(len(pool), len(rest)), replace=False)]["Image_name"]]

    def aspect_hist(sizes: list[tuple[int, int]]) -> dict[str, int]:
        tags = [aspect_bucket(w / h) for w, h in sizes]
        vals, cnts = np.unique(tags, return_counts=True)
        return {str(v): int(c) for v, c in zip(vals, cnts)}

    summary["image_audit"] = {
        "top20_hard": stats_hard,
        "random_neg": stats_ctrl,
        "hard_black_ratio_mean": float(np.mean([s["black_ratio"] for s in stats_hard])),
        "ctrl_black_ratio_mean": float(np.mean([s["black_ratio"] for s in stats_ctrl])),
        "hard_brightness_mean": float(np.mean([s["brightness"] for s in stats_hard])),
        "ctrl_brightness_mean": float(np.mean([s["brightness"] for s in stats_ctrl])),
        "hard_contrast_mean": float(np.mean([s["contrast"] for s in stats_hard])),
        "ctrl_contrast_mean": float(np.mean([s["contrast"] for s in stats_ctrl])),
        "aspect_hist_pool": aspect_hist(pool_sizes),
        "aspect_hist_ctrl": aspect_hist(ctrl_sizes),
        "hard_all_black": [s["name"] for s in stats_hard if s["black_ratio"] > 0.80],
    }

    head_n = min(20, len(pool))
    montage(
        pool.head(head_n).assign(rank=range(1, head_n + 1)),
        index,
        out_dir / f"hard_neg_top20_{stamp}.png",
    )

    summary_path = out_dir / "hard_negative_summary.json"
    summary["stamp"] = stamp
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("-" * 96)
    print(f"neg={n_neg} pos={len(pos)} | neg>=0.5={summary['neg_ge_0.5']} neg>=0.9={summary['neg_ge_0.9']} "
          f"| neg_max={summary['neg_max']:.4f} neg_median={summary['neg_median']:.6f}")
    for pct in (1, 5, 10):
        print(f"top{pct}%: n={summary[f'top{pct}_count']} "
              f"prob=[{summary[f'top{pct}_prob_min']:.4f},{summary[f'top{pct}_prob_max']:.4f}] "
              f"mean={summary[f'top{pct}_prob_mean']:.4f} ge0.5={summary[f'top{pct}_ge_0.5']}")
    a = summary["age"]
    print(f"age hard_pool mean={a['hard_pool']['mean']:.1f} med={a['hard_pool']['median']:.0f} | "
          f"other_neg mean={a['other_negatives']['mean']:.1f} | pos mean={a['positives']['mean']:.1f} | "
          f"KS(hard,other) stat={a['ks_hardpool_vs_other_neg']['stat']:.3f} p={a['ks_hardpool_vs_other_neg']['p']:.2e} "
          f"| KS(hard,pos) stat={a['ks_hardpool_vs_pos']['stat']:.3f} p={a['ks_hardpool_vs_pos']['p']:.2e}")
    print(f"image: hard black={summary['image_audit']['hard_black_ratio_mean']:.4f} "
          f"ctrl black={summary['image_audit']['ctrl_black_ratio_mean']:.4f} | "
          f"hard bright={summary['image_audit']['hard_brightness_mean']:.1f} "
          f"ctrl bright={summary['image_audit']['ctrl_brightness_mean']:.1f} | "
          f"hard contrast={summary['image_audit']['hard_contrast_mean']:.1f} "
          f"ctrl contrast={summary['image_audit']['ctrl_contrast_mean']:.1f} | "
          f"all_black={summary['image_audit']['hard_all_black']}")
    print(f"aspect pool={summary['image_audit']['aspect_hist_pool']} | ctrl={summary['image_audit']['aspect_hist_ctrl']}")
    print(f"pool : {pool_csv} | probs: {prob_csv} | summary: {summary_path}")


if __name__ == "__main__":
    main()
