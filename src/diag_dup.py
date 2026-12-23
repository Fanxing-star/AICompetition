"""DIAG-01：train↔valid 近似重复图检测（去黑边 + 256 位 dHash/pHash）。

目的：判断 valid 是否与 train 存在同一患者/同一张图/同一采集的近似副本，
并统计"高相似组 vs 低相似组"的模型表现差异。

只读 train/valid 图像与 CSV；不读 test、不训练模型、不修改 submission。

用法：
  python src/diag_dup.py
  python src/diag_dup.py --limit 400 --workers 8     # 调试用
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dct

from config import LOGS_DIR, TRAIN_CSV, TRAIN_DIR, VALID_CSV, VALID_DIR
from dataset import _index_images
from ensemble import fast_ap, fast_auc

M1 = np.uint64(0x5555555555555555)
M2 = np.uint64(0x3333333333333333)
M4 = np.uint64(0x0F0F0F0F0F0F0F0F)
H01 = np.uint64(0x0101010101010101)

N_BITS = 256
N_WORDS = N_BITS // 64


def popcount64(x: np.ndarray) -> np.ndarray:
    """向量化 64 位 popcount（Hamming 距离）。"""
    x = np.asarray(x, dtype=np.uint64)
    x = x - ((x >> np.uint64(1)) & M1)
    x = (x & M2) + ((x >> np.uint64(2)) & M2)
    x = (x + (x >> np.uint64(4))) & M4
    return ((x * H01) >> np.uint64(56)).astype(np.uint8)


def pack256(bits: np.ndarray) -> np.ndarray:
    """把 256 个 0/1 位打包成 4 个 uint64。"""
    w = bits.reshape(N_WORDS, 64).astype(np.uint64)
    shifts = np.arange(63, -1, -1, dtype=np.uint64)
    return np.bitwise_or.reduce(w << shifts, axis=1)


def crop_fov(gray: np.ndarray, thr: int = 12, min_ratio: float = 0.01) -> np.ndarray:
    """去掉四周黑边：按亮像素行/列比例确定非黑区域；失败时退回原图。"""
    mask = gray > thr
    row_ok = mask.mean(axis=1) >= min_ratio
    col_ok = mask.mean(axis=0) >= min_ratio
    if not row_ok.any() or not col_ok.any():
        return gray
    r = np.flatnonzero(row_ok)
    c = np.flatnonzero(col_ok)
    return gray[r[0] : r[-1] + 1, c[0] : c[-1] + 1]


def compute_hash(path: str) -> tuple[np.ndarray, np.ndarray]:
    """返回 (dHash 256 位, pHash 256 位)，每个为 4 个 uint64。

    先在中等分辨率下裁掉黑边，再做哈希：
    - dHash：17×16 水平差分 → 16×16=256 位
    - pHash：64×64 灰度 DCT 取 16×16 低频 → 256 位
    """
    with Image.open(path) as im:
        im.draft("RGB", (256, 256))
        gray = np.asarray(im.convert("L"), dtype=np.uint8)
    gray = crop_fov(gray)
    img = Image.fromarray(gray)

    g17 = np.asarray(img.resize((17, 16), Image.Resampling.BILINEAR), dtype=np.float32)
    d_bits = (g17[:, 1:] > g17[:, :-1]).ravel()

    g64 = np.asarray(img.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
    coef = dct(dct(g64, axis=0, norm="ortho"), axis=1, norm="ortho")[:16, :16].ravel()
    med = np.median(coef[1:])
    p_bits = np.concatenate([[coef[0] > med], coef[1:] > med])

    return pack256(d_bits[:N_BITS]), pack256(p_bits[:N_BITS])


def _hash_job(payload: tuple[int, str]) -> tuple[int, np.ndarray | None]:
    idx, path = payload
    try:
        d, p = compute_hash(path)
        return idx, np.concatenate([d, p])
    except Exception:
        return idx, None


def build_hashes(split: str, images_dir: Path, names: list[str], workers: int
                 ) -> tuple[np.ndarray, np.ndarray]:
    """返回 ((n, 8) uint64 哈希, (n,) bool 成功标记)；带 npz 缓存。"""
    cache = LOGS_DIR / "diag" / f"hash256v2_{split}_{len(names)}.npz"
    if cache.exists():
        z = np.load(cache)
        if int(z["count"]) == len(names):
            print(f"hash[{split}] : 命中缓存 {cache}")
            return z["hashes"], z["ok"]

    index = _index_images(images_dir)
    paths = [(i, str(images_dir / index[n.lower()])) for i, n in enumerate(names)]
    out = np.zeros((len(paths), 2 * N_WORDS), dtype=np.uint64)
    ok = np.zeros(len(paths), dtype=bool)
    failed = 0
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, (idx, h) in enumerate(pool.map(_hash_job, paths, chunksize=32), 1):
            if h is None:
                failed += 1
            else:
                out[idx] = h
                ok[idx] = True
            if done % 5000 == 0:
                print(f"hash[{split}] : {done}/{len(paths)}  {time.perf_counter() - t0:.1f}s")
    print(f"hash[{split}] : done {len(paths)} 张，失败 {failed}，{time.perf_counter() - t0:.1f}s")

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, hashes=out, ok=ok, count=len(names))
    return out, ok


def nn_scan(query: np.ndarray, ref: np.ndarray, chunk: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """逐块计算 Hamming 距离（多字求和），返回每个 query 的最近距离与下标。"""
    dist = np.empty(query.shape[0], dtype=np.uint16)
    idx = np.empty(query.shape[0], dtype=np.int32)
    for s in range(0, query.shape[0], chunk):
        e = min(s + chunk, query.shape[0])
        acc = np.zeros((e - s, ref.shape[0]), dtype=np.uint16)
        for w in range(query.shape[1]):
            x = np.bitwise_xor(query[s:e, w, None], ref[None, :, w])
            acc += popcount64(x).astype(np.uint16)
        j = acc.argmin(axis=1)
        dist[s:e] = acc[np.arange(e - s), j]
        idx[s:e] = j
    return dist, idx


def group_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    n_pos = int(y.sum())
    out = {"n": int(y.size), "n_pos": n_pos, "mean_prob": float(p.mean()),
           "acc": float(((p >= 0.5).astype(np.int64) == y).mean())}
    out["auroc"] = fast_auc(y, p) if n_pos and (y.size - n_pos) else float("nan")
    out["ap"] = fast_ap(y, p) if n_pos else float("nan")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="调试用：每个 split 只取前 N 张")
    parser.add_argument("--probs", type=str,
                        default=r"runs\EXP-02_20261031_004913\eval_20261031_065715\valid_probs.csv",
                        help="用于分组诊断的 valid 概率文件（默认 EXP-02 单模 none）")
    args = parser.parse_args()

    train_df = pd.read_csv(TRAIN_CSV)
    valid_df = pd.read_csv(VALID_CSV)
    if args.limit:
        train_df = train_df.head(args.limit)
        valid_df = valid_df.head(args.limit)
    train_names = train_df["Image_name"].astype(str).tolist()
    valid_names = valid_df["Image_name"].astype(str).tolist()
    train_age = train_df["Age"].astype(float).values
    train_label = train_df["True_Label"].astype(int).values

    print("=" * 100)
    print(f"train : {len(train_names)} | valid : {len(valid_names)} | workers={args.workers}"
          f" | hash=256bit(去黑边)")

    train_h, train_ok = build_hashes("train", TRAIN_DIR, train_names, args.workers)
    valid_h, valid_ok = build_hashes("valid", VALID_DIR, valid_names, args.workers)
    if not train_ok.all():
        print(f"WARN  : train 有 {int((~train_ok).sum())} 张哈希失败，已从参考集剔除")
    if not valid_ok.all():
        print(f"WARN  : valid 有 {int((~valid_ok).sum())} 张哈希失败，这些行不参与最近邻统计")
    t_names = [n for n, o in zip(train_names, train_ok) if o]
    t_age = train_age[train_ok]
    t_label = train_label[train_ok]
    ref_h = train_h[train_ok]
    q_idx = np.flatnonzero(valid_ok)

    df = pd.DataFrame({"Image_name": valid_names,
                       "age_valid": valid_df["Age"].astype(float).values,
                       "label_valid": valid_df["True_Label"].astype(int).values})
    for name, sl in (("dHash", slice(0, N_WORDS)), ("pHash", slice(N_WORDS, 2 * N_WORDS))):
        df[f"nn_{name}"] = "NA"
        df[f"dist_{name}"] = 9999
        df[f"same_age_{name}"] = False
        df[f"label_train_{name}"] = -1
        d, j = nn_scan(valid_h[valid_ok][:, sl], ref_h[:, sl])
        df.loc[q_idx, f"nn_{name}"] = [t_names[i] for i in j]
        df.loc[q_idx, f"dist_{name}"] = d
        df.loc[q_idx, f"same_age_{name}"] = df.loc[q_idx, "age_valid"].values == t_age[j]
        df.loc[q_idx, f"label_train_{name}"] = t_label[j]

    # 随机基线：valid 与随机 train 图年龄相同的概率
    va = valid_df["Age"].dropna().astype(float)
    ta = train_df["Age"].dropna().astype(float)
    common = va.unique()
    p_v = va.value_counts(normalize=True)
    p_t = ta.value_counts(normalize=True).reindex(common, fill_value=0)
    rand_same_age = float((p_v * p_t).sum())
    # 随机基线：两张无关图标签一致的概率
    p_pos_t = train_label.mean()
    p_pos_v = df["label_valid"].mean()
    rand_label_agree = float(p_pos_t * p_pos_v + (1 - p_pos_t) * (1 - p_pos_v))

    probs_path = Path(args.probs)
    prob = np.full(len(valid_names), np.nan)
    if probs_path.exists():
        pf = pd.read_csv(probs_path)
        mapping = dict(zip(pf["Image_name"].astype(str), pf["prob_none"].astype(float)))
        prob = np.array([mapping.get(n, np.nan) for n in valid_names])
    else:
        print(f"WARN  : 找不到 {probs_path}，跳过分组指标")
    has_prob = np.isfinite(prob)

    print("-" * 100)
    print(f"{'hash':6s} {'min':>4s} {'p1':>5s} {'p5':>5s} {'p50':>5s} {'p95':>5s} "
          f"{'<=8':>6s} {'<=16':>6s} {'<=24':>6s} {'<=32':>6s} {'same_age':>9s} "
          f"{'rand_age':>9s} {'label_agr':>10s} {'rand_agr':>9s}")
    for name in ("dHash", "pHash"):
        d = df[f"dist_{name}"].values
        q = np.percentile(d, [1, 5, 50, 95])
        counts = [int((d <= t).sum()) for t in (8, 16, 24, 32)]
        same = float(df[f"same_age_{name}"].mean())
        agree = float((df[f"label_train_{name}"].values == df["label_valid"].values).mean())
        print(f"{name:6s} {d.min():4d} " + " ".join(f"{v:5.0f}" for v in q) +
              " " + " ".join(f"{c:6d}" for c in counts) +
              f" {same:9.3f} {rand_same_age:9.3f} {agree:10.3f} {rand_label_agree:9.3f}")

    bins = [(0, 8), (9, 16), (17, 24), (25, 32), (33, 48), (49, 64), (65, 128), (129, 256)]
    print("-" * 100)
    print("dHash(256bit) 距离分箱 × EXP-02(none) 表现（分组指标仅用于诊断）")
    print(f"{'dist':>9s} {'n':>6s} {'n_pos':>6s} {'pos%':>6s} {'auroc':>7s} {'ap':>7s} "
          f"{'acc':>6s} {'mean_p':>7s} {'same_age':>9s}")
    groups = []
    for lo, hi in bins:
        sel = (df["dist_dHash"].values >= lo) & (df["dist_dHash"].values <= hi) & has_prob
        if sel.sum() == 0:
            print(f"{f'{lo}-{hi}':>9s} {0:6d}")
            continue
        m = group_metrics(df["label_valid"].values[sel], prob[sel])
        same = float(df.loc[sel, "same_age_dHash"].mean())
        g = {"dist": f"{lo}-{hi}", **m, "same_age": same}
        groups.append(g)
        print(f"{g['dist']:>9s} {m['n']:6d} {m['n_pos']:6d} {m['n_pos']/m['n']*100:6.2f} "
              f"{m['auroc']:7.4f} {m['ap']:7.4f} {m['acc']:6.4f} {m['mean_prob']:7.4f} "
              f"{same:9.3f}")

    print("-" * 100)
    print("最小 dHash 距离的 12 对（valid → train）")
    pos_of = {n: i for i, n in enumerate(valid_names)}
    age_of = {n: a for n, a in zip(train_names, train_age)}
    lab_of = {n: l for n, l in zip(train_names, train_label)}
    for _, r in df.nsmallest(12, "dist_dHash").iterrows():
        i = pos_of[r["Image_name"]]
        p = prob[i] if has_prob.any() else float("nan")
        print(f"  d={int(r['dist_dHash']):3d}  {r['Image_name']} (age={r['age_valid']:.1f}, "
              f"y={int(r['label_valid'])}, p={p:.4f})  ->  {r['nn_dHash']} "
              f"(age={age_of[r['nn_dHash']]:.1f}, y={int(lab_of[r['nn_dHash']])})")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = LOGS_DIR / "diag" / f"dup_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "valid_nn.csv", index=False)
    payload = {
        "timestamp": stamp, "train": len(train_names), "valid": len(valid_names),
        "hash_bits": N_BITS, "probs": str(probs_path) if probs_path.exists() else None,
        "random_same_age": rand_same_age, "random_label_agree": rand_label_agree,
        "hash_stats": {c: {"min": int(df[f"dist_{c}"].min()),
                           "p50": float(df[f"dist_{c}"].median()),
                           **{f"le{t}": int((df[f"dist_{c}"] <= t).sum()) for t in (8, 16, 24, 32)},
                           "same_age_rate": float(df[f"same_age_{c}"].mean())}
                       for c in ("dHash", "pHash")},
        "dhash_bins": groups,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    print(f"out     : {out_dir}")
    print("=" * 100)


if __name__ == "__main__":
    main()
