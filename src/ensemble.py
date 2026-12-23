"""离线集成分析：读取多个 eval 目录的 valid_probs.csv，比较单模型与集成的配对增益。

只读 valid 概率文件，不加载模型、不触碰 test、不做任何拟合。

用法：
  python src/ensemble.py --files runs/EXP-02_.../eval_.../valid_probs.csv runs/EXP-01_.../eval_.../valid_probs.csv
"""

from __future__ import annotations

import argparse
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from config import LOGS_DIR


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    """带并列处理的快速 AUROC（Mann-Whitney U / 平均秩）。"""
    n_pos = int(y.sum())
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ys = y[order]
    ss = s[order]
    ranks = np.empty(y.size, dtype=np.float64)
    i = 0
    while i < y.size:
        j = i
        while j + 1 < y.size and ss[j + 1] == ss[i]:
            j += 1
        ranks[i : j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[ys == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fast_ap(y: np.ndarray, s: np.ndarray) -> float:
    """快速 AP（sklearn average_precision 的并列分组等价实现）。"""
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    ss = s[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    idx = np.flatnonzero(np.r_[ss[1:] != ss[:-1], True])
    tp_g = tp[idx].astype(np.float64)
    fp_g = fp[idx].astype(np.float64)
    prec = tp_g / np.maximum(tp_g + fp_g, 1.0)
    rec = tp_g / n_pos
    prev = np.r_[0.0, rec[:-1]]
    return float(np.sum(prec * (rec - prev)))


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    return {
        "auroc": fast_auc(y, p),
        "ap": fast_ap(y, p),
        "logloss": float(log_loss(y, pc, labels=[0, 1]),),
        "acc": float(((p >= 0.5).astype(np.int64) == y).mean()),
    }


def paired_bootstrap(
    y: np.ndarray, p_ref: np.ndarray, p_new: np.ndarray, n_boot: int, seed: int
) -> dict[str, object]:
    """分层配对 bootstrap：同一批重采样索引下比较两个概率向量的差值。"""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    d_au, d_ap = [], []
    for _ in range(n_boot):
        idx = np.concatenate(
            [rng.choice(pos, pos.size, replace=True), rng.choice(neg, neg.size, replace=True)]
        )
        yt = y[idx]
        a_ref, a_new = fast_auc(yt, p_ref[idx]), fast_auc(yt, p_new[idx])
        ap_ref, ap_new = fast_ap(yt, p_ref[idx]), fast_ap(yt, p_new[idx])
        d_au.append(a_new - a_ref)
        d_ap.append(ap_new - ap_ref)
    d_au = np.asarray(d_au)
    d_ap = np.asarray(d_ap)
    return {
        "d_auroc": float(d_au.mean()),
        "d_auroc_ci95": np.percentile(d_au, [2.5, 97.5]).round(5).tolist(),
        "p_auroc_gt0": float((d_au > 0).mean()),
        "d_ap": float(d_ap.mean()),
        "d_ap_ci95": np.percentile(d_ap, [2.5, 97.5]).round(5).tolist(),
        "p_ap_gt0": float((d_ap > 0).mean()),
    }


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def resolve_index(spec: str, tags: list[str]) -> int:
    """把 --ref 的取值解析成模型下标：支持 0-based 索引或唯一的 tag 子串。"""
    spec = spec.strip()
    if spec.isdigit():
        k = int(spec)
        if not 0 <= k < len(tags):
            raise SystemExit(f"--ref 索引 {k} 超出范围 0..{len(tags) - 1}")
        return k
    hits = [k for k, t in enumerate(tags) if spec.lower() in t.lower()]
    if len(hits) != 1:
        raise SystemExit(f"--ref '{spec}' 匹配到 {len(hits)} 个模型，请改用索引或更具体的子串")
    return hits[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--files", nargs="+", required=True, help="valid_probs.csv 路径列表")
    parser.add_argument("--col", type=str, default="prob_none")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--ref", type=str, default="",
                        help="参考模型：0-based 索引或 tag 子串；默认取单模 AUROC 最高")
    parser.add_argument("--primary", type=str, default="",
                        help="主比较成员索引，逗号分隔（如 0,1）；默认全部模型")
    args = parser.parse_args()

    frames = [pd.read_csv(path) for path in args.files]
    if not frames:
        raise SystemExit("至少需要一个 valid_probs.csv")

    # 对齐校验：文件名与标签必须逐行一致，否则行序错配会让所有对比失效
    base = frames[0]
    if args.col not in base.columns:
        raise SystemExit(f"{args.files[0]} 缺少列 {args.col}，现有列: {list(base.columns)}")
    for path, df in zip(args.files[1:], frames[1:]):
        if args.col not in df.columns:
            raise SystemExit(f"{path} 缺少列 {args.col}")
        if len(df) != len(base):
            raise SystemExit(f"{path} 行数 {len(df)} != {len(base)}")
        if not np.array_equal(df["Image_name"].astype(str).values,
                              base["Image_name"].astype(str).values):
            raise SystemExit(f"{path} 的 Image_name 顺序与首个文件不一致")
        if not np.array_equal(df["label"].astype(int).values, base["label"].astype(int).values):
            raise SystemExit(f"{path} 的 label 与首个文件不一致")

    y = base["label"].astype(int).values
    probs = np.stack([df[args.col].astype(float).values for df in frames], axis=1)
    tags = [Path(str(p)).parent.parent.name for p in args.files]

    print("=" * 104)
    print(f"valid : {y.size} 张 | 正类 {int(y.sum())} ({y.mean():.4f}) | 列 {args.col}")
    print(f"models: {tags}")
    print("-" * 104)
    print(f"{'tag':34s} {'auroc':>7s} {'ap':>7s} {'logloss':>9s} {'acc':>6s}")
    singles = []
    for k, tag in enumerate(tags):
        m = metrics(y, probs[:, k])
        singles.append(m)
        print(f"{tag:34s} {m['auroc']:7.4f} {m['ap']:7.4f} {m['logloss']:9.4f} {m['acc']:6.4f}")

    if args.ref:
        ref_k = resolve_index(args.ref, tags)
        print(f"\nref   : {tags[ref_k]}（由 --ref 指定，作为配对比较基准）")
    else:
        ref_k = int(np.argmax([s["auroc"] for s in singles]))
        print(f"\nref   : {tags[ref_k]}（单模型 AUROC 最高，作为配对比较基准）")

    if len(tags) < 2:
        print("只有 1 个模型，无法做集成对比。")
        return

    subsets = [c for n in range(2, len(tags) + 1)
               for c in itertools.combinations(range(len(tags)), n)]
    print("-" * 104)
    print(f"{'fusion':6s} {'members':38s} {'auroc':>7s} {'ap':>7s} {'logloss':>9s} {'acc':>6s}")
    ranked = {}
    for fusion in ("prob", "logit"):
        for c in subsets:
            sub = probs[:, list(c)]
            p = sub.mean(axis=1) if fusion == "prob" else sigmoid(logit(sub).mean(axis=1))
            m = metrics(y, p)
            name = "+".join(tags[i].replace("_", "-") for i in c)
            ranked[(fusion, c)] = (p, m, name)
            print(f"{fusion:6s} {name:38s} {m['auroc']:7.4f} {m['ap']:7.4f} "
                  f"{m['logloss']:9.4f} {m['acc']:6.4f}")

    if args.primary:
        primary = tuple(sorted(int(x) for x in args.primary.split(",") if x.strip()))
    else:
        primary = tuple(range(len(tags)))
    if len(primary) < 2 or any(i < 0 or i >= len(tags) for i in primary):
        raise SystemExit(f"--primary 非法: {args.primary}（需 >=2 个合法索引）")

    # 配对 bootstrap：成员含 ref 的组合 + 指定的 primary；prob 为主口径，logit 为探索
    print("-" * 104)
    print(f"配对 bootstrap vs ref={tags[ref_k]}（同一重采样索引）")
    print(f"{'fusion':6s} {'members':38s} {'dAUROC':>8s} {'dAUROC 95%CI':>22s} {'P>0':>7s} "
          f"{'dAP':>8s} {'dAP 95%CI':>22s} {'P>0':>7s}")
    boots = {}
    todo = [c for c in subsets if ref_k in c]
    if primary not in todo:
        todo.append(primary)
    for fusion in ("prob", "logit"):
        for c in todo:
            p, m, name = ranked[(fusion, c)]
            r = paired_bootstrap(y, probs[:, ref_k], p, args.bootstrap, args.seed)
            boots[(fusion, name)] = r
            au = r["d_auroc_ci95"]
            ap = r["d_ap_ci95"]
            print(f"{fusion:6s} {name:38s} {r['d_auroc']:8.4f} [{au[0]:7.4f},{au[1]:7.4f}] "
                  f"{r['p_auroc_gt0']*100:6.1f}% {r['d_ap']:8.4f} [{ap[0]:7.4f},{ap[1]:7.4f}] "
                  f"{r['p_ap_gt0']*100:6.1f}%")

    # 采纳标准：dAUROC 的 95% CI 整体 > 0，且 dAP 的 CI 下限 >= -0.005
    primary_name = "+".join(tags[i].replace("_", "-") for i in primary)
    print("-" * 104)
    verdicts = {}
    for fusion in ("prob", "logit"):
        r = boots[(fusion, primary_name)]
        au_lo = r["d_auroc_ci95"][0]
        ap_lo = r["d_ap_ci95"][0]
        ok = au_lo > 0 and ap_lo >= -0.005
        role = "primary" if fusion == "prob" else "exploratory"
        verdicts[fusion] = {"adopt": bool(ok), "auroc_ci_low": au_lo, "ap_ci_low": ap_lo}
        print(f"verdict[{role} {fusion}] : {'ADOPT' if ok else 'REJECT'} | {primary_name} vs "
              f"{tags[ref_k]} | dAUROC CI low={au_lo:.4f} (>0 ? {au_lo > 0}) | "
              f"dAP CI low={ap_lo:.4f} (>= -0.005 ? {ap_lo >= -0.005})")
    print("note    : 探索性子集存在选择偏差；采纳与否只看 primary（prob 平均）的预注册判据")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = LOGS_DIR / "ensemble"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": stamp,
        "files": [str(p) for p in args.files],
        "col": args.col,
        "tags": tags,
        "ref": tags[ref_k],
        "primary": primary_name,
        "singles": {t: s for t, s in zip(tags, singles)},
        "subsets": {f"{fus}|{name}": m for (fus, _), (_, m, name) in ranked.items()},
        "paired_vs_ref": {f"{fus}|{name}": r for (fus, name), r in boots.items()},
        "verdict": verdicts,
    }
    out = out_dir / f"ens_{stamp}.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"out     : {out}")
    print("=" * 104)


if __name__ == "__main__":
    main()
