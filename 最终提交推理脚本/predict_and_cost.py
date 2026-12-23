#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
predict_and_cost.py —— 决赛官方优化模板（大数据·决赛）
选手实现区：load_model / preprocess / predict_batch。

接口约定（与评测流水线 final_pipeline.py 完全兼容）:
    python code/predict_and_cost.py \
        --data_root ./test_second \
        --meta      ./test_second.csv \
        --out_dir   ./output \
        [--num_workers 4] [--batch_size 32]

产出（流水线依赖，勿改文件名/字段名）:
    output/submission.csv  列: Image_name, Probability, Pred_Label
    output/cost.json       字段: avg_cost（毫秒, 流水线据此判 >100ms 报错）

模型：EXP-48 best_ap（ResNet-50，zoomrobust 增强 + ±30° 随机旋转 + CE/pairwise 排序损失，hv 4 视图）
    + EXP-43 full（EfficientNetV2-S，zoomlite 增强，hflip 2 视图）。
EXP-48 在 train（51,396 张）上训练，best_ap 由 valid AP 选出（第 8 epoch，0.849106）；
EXP-43 为并入 valid 后的全量重训权重（train+valid 57,245 张，固定 8 epoch 取最后一轮）。
聚合：单模型视图 softmax 平均 -> logit -> 除以该模型的 logit 尺度常数（z-score）
      -> 两模型等权平均 -> sigmoid。尺度常数取自官方数据上的 logit 标准差，为固定常量。
"""

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from queue import Queue
from threading import Thread

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from model import build_model
from utils.config import IMAGENET_MEAN, IMAGENET_STD

# ======================================================================
# 固定配置（写死, 不从命令行传入; 需要调整时直接改这里）
# ======================================================================
USE_FP16 = True          # CUDA 上启用 fp16 混合精度; CPU 自动退化为 fp32
PRED_THRESHOLD = 0.5     # Probability >= 该阈值判为阳性(1), 写入 Pred_Label
COST_IMAGES = 100        # 阶段一正式计时张数
COST_WARMUP = 5          # 阶段一预热张数（不计时）
COST_SEED = 2026         # 阶段一抽样随机种子

MODEL_DIR = _CODE_DIR.parent / "model"
MODELS = (
    ("EXP-48_best_ap.pt", "hv"),
    ("EXP-43_full.pt", "hflip"),
)

# 各成员在官方数据上的 logit 标准差（固定常量, 用于 z-score 等权融合）
LOGIT_STD = {
    "EXP-48_best_ap.pt": 3.551,
    "EXP-43_full.pt": 3.002,
}
# 融合后再乘回的温度常数，使输出概率保持与单模相近的尺度（单调变换, 不改变排序）
Z_OUT = 3.30


# ======================================================================
# 选手代码区
# ======================================================================

class EnsembleNet(nn.Module):
    """两模型容器；真正的多视图聚合在 predict_batch 内完成。"""

    def __init__(self, models: list[nn.Module]) -> None:
        super().__init__()
        for i, m in enumerate(models):
            self.add_module(f"model_{i}", m)


def _check_norm(inf: dict, name: str) -> None:
    mean = tuple(float(v) for v in inf["mean"])
    std = tuple(float(v) for v in inf["std"])
    if not np.allclose(mean, IMAGENET_MEAN, atol=1e-5) or not np.allclose(std, IMAGENET_STD, atol=1e-5):
        raise SystemExit(f"{name} 的归一化与 utils/config.py 不一致")


def load_model(device):
    """加载两个 checkpoint；整个脚本只调用一次，cost 与全量预测共用。"""
    models: list[nn.Module] = []
    infos: list[dict] = []
    for name, _ in MODELS:
        path = MODEL_DIR / name
        if not path.is_file():
            raise SystemExit(f"缺少权重文件: {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        inf = ckpt["inference_config"]
        _check_norm(inf, name)
        model = build_model(
            num_classes=int(inf["num_classes"]),
            pretrained=False,
            arch=str(inf.get("arch", "resnet50")),
            image_size=int(inf["image_size"]),
        )
        model.load_state_dict(ckpt["model"], strict=True)
        model = model.to(device).to(memory_format=torch.channels_last)
        model.eval()
        models.append(model)
        infos.append(inf)
    key0 = (int(infos[0]["image_size"]), bool(infos[0].get("fov_crop", False)),
            str(infos[0].get("input_mode", "rgb")), int(infos[0]["num_classes"]))
    for inf in infos[1:]:
        key = (int(inf["image_size"]), bool(inf.get("fov_crop", False)),
               str(inf.get("input_mode", "rgb")), int(inf["num_classes"]))
        if key != key0:
            raise SystemExit(f"权重输入配置不一致: {key} vs {key0}")
    return EnsembleNet(models)


def preprocess(img_bgr):
    """BGR ndarray -> (3, 512, 512) float32（RGB、ImageNet 归一化）。

    正常推理路径走 read_one（PIL draft，与训练完全一致）；本函数供接口直接调用时使用，
    按同样的降采样倍率（1/2/4/8）先缩小再双线性到 512。
    """
    h, w = img_bgr.shape[:2]
    factor = 1
    while min(h, w) // (factor * 2) >= 512:
        factor *= 2
    if factor > 1:
        img_bgr = cv2.resize(img_bgr, (w // factor, h // factor), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(img).resize((512, 512), Image.Resampling.BILINEAR)
    return _normalize(np.asarray(im))


def _normalize(img_rgb: np.ndarray) -> np.ndarray:
    arr = img_rgb.astype(np.float32) / 255.0
    arr = (arr - np.asarray(IMAGENET_MEAN, dtype=np.float32)) / np.asarray(IMAGENET_STD, dtype=np.float32)
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def _views(x: torch.Tensor, strategy: str) -> tuple[torch.Tensor, ...]:
    if strategy == "none":
        return (x,)
    if strategy == "hflip":
        return (x, torch.flip(x, dims=[3]))
    if strategy == "hv":
        hf = torch.flip(x, dims=[3])
        return (x, hf, torch.flip(x, dims=[2]), torch.flip(hf, dims=[2]))
    raise ValueError(f"未知 TTA 策略: {strategy}")


def predict_batch(model, batch, device, use_fp16, meta_rows=None):
    """对 (B,3,512,512) float32 CPU 张量推理，返回 (B,) 阳性概率。"""
    x = batch.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
    model_logits = []
    with torch.inference_mode():
        for sub, (name, strategy) in zip(model.children(), MODELS):
            views = _views(x, strategy)
            merged = torch.cat(views, dim=0).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                logits = sub(merged)
            prob = torch.softmax(logits.float(), dim=1)[:, 1].view(len(views), x.size(0)).mean(dim=0)
            z = torch.logit(prob.clamp(1e-6, 1 - 1e-6)) / LOGIT_STD[name]
            model_logits.append(z)
        prob = torch.sigmoid(torch.stack(model_logits).mean(dim=0) * Z_OUT)
    return prob.float().cpu().numpy()


# ======================================================================
# 以下为官方框架代码, 选手一般无需修改
# ======================================================================

STOP = None  # 任务队列结束哨兵


_WARNED = set()


def _warn_once(key, msg):
    """同一类问题只提示一次, 避免上万张图刷屏。"""
    if key not in _WARNED:
        _WARNED.add(key)
        print(msg, flush=True)


def build_file_index(data_root):
    """数据集文件名索引：容忍 meta 名与实际文件名的扩展名大小写/前后缀差异。
    返回 (精确文件名集合, {主干小写: 实际文件名}, {尾部数字编号: [实际文件名, ...]})。"""
    exact = set()
    by_stem = {}
    by_num = {}
    for f in os.listdir(data_root):
        exact.add(f)
        p = Path(f)
        by_stem.setdefault(p.stem.lower(), f)
        m = re.search(r"(\d+)$", p.stem)
        if m:
            by_num.setdefault(int(m.group(1)), []).append(f)
    return exact, by_stem, by_num


def resolve_image(name, data_root, index):
    """把 meta 里的 Image_name 解析成实际图片路径。
    依次尝试: 精确名 -> 文件名主干(大小写无关) -> 尾部数字编号(仅唯一命中时)。"""
    exact, by_stem, by_num = index
    if name in exact:
        return data_root / name
    stem = Path(name).stem.lower()
    f = by_stem.get(stem)
    if f:
        return data_root / f
    m = re.search(r"(\d+)", stem)
    if m:
        cands = by_num.get(int(m.group(1)), [])
        if len(cands) == 1:
            _warn_once(
                ("num_fallback", name, cands[0]),
                f"[warn] meta 名 {name!r} 未直接匹配, 按尾部编号回退为 {cands[0]!r}",
            )
            return data_root / cands[0]
        if len(cands) > 1:
            _warn_once(
                ("num_ambiguous", name, tuple(cands[:5])),
                f"[warn] meta 名 {name!r} 未直接匹配, 尾部编号 {m.group(1)} "
                f"命中多张图 {cands[:5]}..., 拒绝回退",
            )
            return data_root / name
    return data_root / name


def read_one(path):
    """读 + 预处理单张图; 失败返回 None。

    用 PIL draft 降采样解码（与训练完全同源），比 cv2.imread 全分辨率解码更快；
    JPEG 文件按 1/2/4/8 解码，非 JPEG 自动退化为全分辨率，行为仍然正确。
    """
    try:
        with Image.open(path) as im:
            im.draft("RGB", (512, 512))
            im = im.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
            return _normalize(np.asarray(im))
    except Exception:
        return None


def run_cost(model, meta, data_root, device, use_fp16,
             n_samples=100, warmup=5, seed=2026):
    """cost 基准: 从 meta 随机抽 n_samples + warmup 张,
    前 warmup 张预热(不计时), 后 n_samples 张逐个端到端计时
    （读图+预处理+推理+后处理, batch=1）, 返回 cost.json 内容。"""
    names = meta["Image_name"].dropna().astype(str).tolist()
    meta_rows = meta.loc[meta["Image_name"].notna()].to_dict("records")  # 与 names 逐行对齐
    row_by_name = {}
    for name, row in zip(names, meta_rows):
        row_by_name.setdefault(name, row)
    rng = random.Random(seed)
    rng.shuffle(names)
    index = build_file_index(data_root)
    total = warmup + n_samples
    picked = []
    for name in names:                       # 顺序补抽, 跳过数据集里不存在的图
        if len(picked) >= total:
            break
        if resolve_image(name, data_root, index).is_file():
            picked.append(name)
    warm_names = picked[:warmup]             # 前 warmup 张: 只预热, 不计时
    timed_names = picked[warmup:warmup + n_samples]  # 后 n_samples 张: 正式计时

    def once(name):
        arr = read_one(resolve_image(name, data_root, index))
        if arr is None:
            return None
        x = torch.from_numpy(arr[None])      # (1, 3, H, W)
        return predict_batch(model, x, device, use_fp16,
                             meta_rows=[row_by_name[name]])[0]

    for name in warm_names:                  # warmup 不计时（首帧含 CUDA 初始化）
        try:
            once(name)
        except Exception:
            pass

    times, infer_times, n_fail = [], [], 0
    for name in timed_names:                 # 端到端: 读图+预处理 → 推理+后处理
        t0 = time.perf_counter()
        try:
            x = read_one(resolve_image(name, data_root, index))
            if x is None:
                n_fail += 1
                continue
            xi = torch.from_numpy(x[None])
            t1 = time.perf_counter()
            predict_batch(model, xi, device, use_fp16,
                          meta_rows=[row_by_name[name]])
        except Exception:
            n_fail += 1
            continue
        t2 = time.perf_counter()
        times.append((t2 - t0) * 1000.0)
        infer_times.append((t2 - t1) * 1000.0)

    if not times:
        raise RuntimeError("cost 基准全部失败: 无一成样本可用")
    return {
        "avg_cost": round(float(np.mean(times)), 3),          # 流水线只认这个字段
        "avg_cost_infer": round(float(np.mean(infer_times)), 3),  # t1→t2: H2D+前向+后处理+D2H
        "n_samples": len(times),
        "n_fail": n_fail,
        "warmup": warmup,
        "seed": seed,
        "metric": "ms, 单张端到端(读图+预处理+推理+后处理), batch=1",
    }


def run_prediction(model, meta, data_root, out_dir, device,
                   num_workers, batch_size, use_fp16, pred_threshold=0.5,
                   progress_every=2000):
    """全量预测: 读图/预处理线程流水线 + 主线程动态攒 batch（推理含后处理）,
    输出 submission.csv（Image_name / Probability / Pred_Label, 按 meta 行序）。"""
    names = meta["Image_name"].dropna().astype(str).tolist()
    meta_rows = meta.loc[meta["Image_name"].notna()].to_dict("records")  # 与 names 逐行对齐
    n = len(names)
    results = np.full(n, np.nan, dtype=np.float32)           # 按索引回填, 天然保序
    index = build_file_index(data_root)
    task_q = Queue(maxsize=num_workers * 4)                  # 待读任务（有界）
    data_q = Queue(maxsize=batch_size * 2)                   # 已预处理数据（有界, 防止内存爆）

    def reader_worker():
        while True:
            item = task_q.get()
            try:
                if item is STOP:
                    return
                idx, name = item
                try:
                    data_q.put((idx, read_one(Path(name))))
                except Exception:
                    data_q.put((idx, None))
            finally:
                task_q.task_done()

    def feeder():
        for idx, name in enumerate(names):
            task_q.put((idx, str(resolve_image(name, data_root, index))))
        for _ in range(num_workers):
            task_q.put(STOP)

    readers = [Thread(target=reader_worker, daemon=True) for _ in range(num_workers)]
    for t in readers:
        t.start()
    Thread(target=feeder, daemon=True).start()

    batch_idx, batch_arr = [], []
    n_missing, done = 0, 0
    t_start = time.perf_counter()

    def flush():
        """把当前攒好的 batch 送入 predict_batch（推理+后处理）, 按原索引回填结果。"""
        nonlocal batch_idx, batch_arr
        if not batch_arr:
            return
        x = torch.from_numpy(np.stack(batch_arr))
        probs = predict_batch(model, x, device, use_fp16,
                              meta_rows=[meta_rows[i] for i in batch_idx])
        for i, p in zip(batch_idx, probs):
            results[i] = p
        batch_idx, batch_arr = [], []

    while done < n:
        idx, arr = data_q.get()
        done += 1
        if arr is None:
            n_missing += 1
        else:
            batch_idx.append(idx)
            batch_arr.append(arr)
            if len(batch_arr) >= batch_size:
                flush()
        if done % progress_every == 0 or done == n:
            speed = done / max(time.perf_counter() - t_start, 1e-6)
            print(f"[predict] {done}/{n} ({speed:.1f} 张/s)", flush=True)

    flush()  # 收尾: 刷出不足一个 batch 的尾部数据

    n_nan = int(np.isnan(results).sum())
    if n_nan:
        results = np.where(np.isnan(results), 0.5, results)  # 兜底: 个别图不可读时给中性概率
        print(f"[predict] {n_nan} 张不可读, 已按 0.5 中性概率兜底", flush=True)

    labels = (results >= pred_threshold).astype(np.int64)   # 0/1 硬标签, 与 Probability 同口径
    sub = pd.DataFrame({"Image_name": names, "Probability": results,
                        "Pred_Label": labels})
    sub_path = out_dir / "submission.csv"
    sub.to_csv(sub_path, index=False)
    print(f"[predict] 完成: 覆盖 {len(sub)}/{n}, 读图失败 {n_missing}, 输出 {sub_path}", flush=True)
    return len(sub)


def main():
    ap = argparse.ArgumentParser(description="决赛预测+耗时评测（官方优化模板）")
    ap.add_argument("--data_root", required=True, help="图片目录")
    ap.add_argument("--meta", required=True, help="元数据 csv（含 Image_name 列, 可含 Age 等附加列）")
    ap.add_argument("--out_dir", required=True, help="输出目录")
    ap.add_argument("--num_workers", type=int, default=4,
                    help="读图线程数（默认 4, 不建议修改）")
    ap.add_argument("--batch_size", type=int, default=32,
                    help="推理(含后处理) batch 大小（默认 32, 不建议修改）")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = USE_FP16 and device.type == "cuda"
    torch.backends.cudnn.benchmark = True
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # utf-8-sig 兼容 Excel 导出的 BOM; dtype=str 防止纯数字 ID 被推断成 int 丢前导零
    meta = pd.read_csv(args.meta, encoding="utf-8-sig", dtype=str)
    if "Image_name" not in meta.columns:
        raise SystemExit(f"meta 缺少 Image_name 列, 实际列: {list(meta.columns)}")
    print(f"[init] device={device} fp16={use_fp16} num_workers={args.num_workers} "
          f"batch_size={args.batch_size} 样本数={len(meta)}", flush=True)

    t0 = time.perf_counter()
    model = load_model(device)
    model.eval()
    print(f"[init] 模型加载完成, 耗时 {time.perf_counter() - t0:.1f}s", flush=True)

    # 阶段一: cost 基准（与全量预测共用模型）
    cost = run_cost(model, meta, data_root, device, use_fp16,
                    n_samples=COST_IMAGES, warmup=COST_WARMUP, seed=COST_SEED)
    (out_dir / "cost.json").write_text(
        json.dumps(cost, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[cost] avg_cost={cost['avg_cost']}ms "
          f"(其中推理+后处理 {cost['avg_cost_infer']}ms, n={cost['n_samples']}, 失败 {cost['n_fail']})", flush=True)

    # 阶段二: 全量预测
    run_prediction(model, meta, data_root, out_dir, device,
                   num_workers=args.num_workers, batch_size=args.batch_size,
                   use_fp16=use_fp16, pred_threshold=PRED_THRESHOLD)

    print("[done] output/submission.csv 与 output/cost.json 已生成", flush=True)


if __name__ == "__main__":
    main()
