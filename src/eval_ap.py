"""T1 统一 AP 评测脚本（决赛 AUPRC 主指标口径）。

功能：
- AP_step：average_precision_score；
- AP_trap：precision_recall_curve 后按 recall 升序重排再 auc(recall, precision)；
- 分层配对 bootstrap：同一组重采样索引上比较 base 与 cand，输出 dAP 点估计、95% CI、P(dAP>0)；
- jackknife：按 base 概率剔除贡献最大的 top1 / top5 / top10 正类后重算 dAP；
- AUROC 仅作参考输出；
- 三条采纳门槛自动判定（CI 下限 > 0、两口径方向一致、剔除 top5 后不翻负）。

只读取 valid 概率缓存，不训练、不写提交文件、不改现有脚本。

用法：
  python src/eval_ap.py --base "09ap:hv,12a:hflip"
  python src/eval_ap.py --base "09ap:hv,12a:hflip" --cand "09ap:hv,12p:hv"
  python src/eval_ap.py --base "09ap:hv,12a:hflip" --cand "09ap:hv,12a:hv" --mode prob
  python src/eval_ap.py --base "09ap:hv,12a:hflip" --cand "09ap:hv,12a:hflip" --mode logit --cand-mode prob
  python src/eval_ap.py --base "09ap:hv,12a:hflip" --cand "09ap:hv,12a:hflip" --base-weights 0.5,0.5 --cand-weights 0.6,0.4
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
CLIP = 1e-6

# 干净模型（valid 未参与训练）的逐策略概率缓存
REGISTRY: dict[str, Path] = {
    "09a": RUNS / "EXP-09_20261101_083315/eval_20261101_163135/valid_probs.csv",
    "09ap": RUNS / "EXP-09_20261101_083315/eval_20261113_203733/valid_probs.csv",
    "12a": RUNS / "EXP-12_20261102_144458/eval_20261102_165831/valid_probs.csv",
    "12p": RUNS / "EXP-12_20261102_144458/eval_20261113_203200/valid_probs.csv",
    "01": RUNS / "EXP-01_20261030_222629/eval_20261031_003721/valid_probs.csv",
    "02": RUNS / "EXP-02_20261031_004913/eval_20261031_065715/valid_probs.csv",
    "03": RUNS / "EXP-03_20261031_070436/eval_20261031_123324/valid_probs.csv",
    "04": RUNS / "EXP-04_20261031_095631/eval_20261031_123510/valid_probs.csv",
    "05": RUNS / "EXP-05_20261031_182806/eval_20261031_203838/valid_probs.csv",
    "06": RUNS / "EXP-06_20261031_133252/eval_20261102_134146/valid_probs.csv",
    "07": RUNS / "EXP-07_20261031_221547/eval_20261101_001043/valid_probs.csv",
    "08": RUNS / "EXP-08_20261101_002850/eval_20261101_073330/valid_probs.csv",
    "10": RUNS / "EXP-10_20261101_201016/eval_20261101_213545/valid_probs.csv",
    "10CTRL": RUNS / "EXP-10CTRL_20261101_191654/eval_20261101_214325/valid_probs.csv",
    "14": RUNS / "EXP-14_20261102_183541/eval_20261102_223520/valid_probs.csv",
    "18": RUNS / "EXP-18_20261103_134339/eval_20261103_175230/valid_probs.csv",
    "26": RUNS / "EXP-26_20261106_100242/eval_20261106_122054/valid_probs.csv",
    "27": RUNS / "EXP-27_20261113_223235/eval_20261114_081355/valid_probs.csv",
    "28": RUNS / "EXP-28_20261117_153806/eval_20261117_175524/valid_probs.csv",
    "29": RUNS / "EXP-29_20261117_175546/eval_20261117_211118/valid_probs.csv",
    "30": RUNS / "EXP-30_20261117_211908/eval_20261118_091906/valid_probs.csv",
}

_CACHE: dict[str, dict[str, np.ndarray]] = {}
_Y: np.ndarray | None = None


def load_registry() -> None:
    """把 registry 内所有逐策略概率读入内存，并校验行序/标签一致。"""
    global _Y
    for tag, path in REGISTRY.items():
        if not path.is_file():
            continue
        df = pd.read_csv(path)
        if _Y is None:
            _Y = df["label"].to_numpy()
        else:
            if len(df) != len(_Y) or not np.array_equal(df["label"].to_numpy(), _Y):
                raise SystemExit(f"{tag} 的 valid 标签与首个模型不一致")
        _CACHE[tag] = {c.split("_", 1)[1]: df[c].to_numpy()
                       for c in df.columns if c.startswith("prob_")}


def parse_members(spec: str) -> list[tuple[str, str]]:
    members = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise SystemExit(f"成员格式应为 tag:strategy，收到 {item!r}")
        tag, strat = item.split(":", 1)
        if tag not in _CACHE:
            raise SystemExit(f"未知模型标签 {tag}（可选 {sorted(_CACHE)}）")
        if strat not in _CACHE[tag]:
            raise SystemExit(f"{tag} 没有策略 {strat}（可选 {sorted(_CACHE[tag])}）")
        members.append((tag, strat))
    if not members:
        raise SystemExit("成员列表为空")
    return members


def parse_weights(spec: str, n: int) -> np.ndarray | None:
    if not spec:
        return None
    vals = [float(v) for v in spec.split(",") if v.strip()]
    if len(vals) != n:
        raise SystemExit(f"权重数量 {len(vals)} 与成员数 {n} 不一致")
    if any(v < 0 for v in vals) or sum(vals) <= 0:
        raise SystemExit("权重需非负且和为正")
    return np.asarray(vals, dtype=float)


def fuse(members: list[tuple[str, str]], mode: str, weights: np.ndarray | None = None) -> np.ndarray:
    probs = [np.clip(_CACHE[t][s], CLIP, 1 - CLIP) for t, s in members]
    if mode == "prob":
        return np.average(probs, axis=0, weights=weights)
    logits = [np.log(p / (1 - p)) for p in probs]
    return 1 / (1 + np.exp(-np.average(logits, axis=0, weights=weights)))


def ap_trap(y: np.ndarray, p: np.ndarray) -> float:
    precision, recall, _ = precision_recall_curve(y, p)
    order = np.argsort(recall, kind="mergesort")
    return float(auc(recall[order], precision[order]))


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "ap_step": float(average_precision_score(y, p)),
        "ap_trap": ap_trap(y, p),
        "auroc": float(roc_auc_score(y, p)),
    }


def bootstrap_delta(y, base, cand, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    d_step, d_trap = [], []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, pos.size, replace=True),
                              rng.choice(neg, neg.size, replace=True)])
        yy = y[idx]
        pb, pc = base[idx], cand[idx]
        d_step.append(average_precision_score(yy, pc) - average_precision_score(yy, pb))
        d_trap.append(ap_trap(yy, pc) - ap_trap(yy, pb))
    d_step, d_trap = np.asarray(d_step), np.asarray(d_trap)
    return {
        "n_boot": n_boot,
        "seed": seed,
        "d_ap_step": float(d_step.mean()),
        "ci95_step": [float(np.percentile(d_step, 2.5)), float(np.percentile(d_step, 97.5))],
        "p_gt0_step": float(np.mean(d_step > 0)),
        "d_ap_trap": float(d_trap.mean()),
        "ci95_trap": [float(np.percentile(d_trap, 2.5)), float(np.percentile(d_trap, 97.5))],
        "p_gt0_trap": float(np.mean(d_trap > 0)),
    }


def jackknife(y, base, cand, topk: tuple[int, ...] = (1, 5, 10)) -> dict:
    """按 base 概率剔除贡献最大的 topk 正类后的 dAP（候选 − 基线）。"""
    pos_sorted = np.flatnonzero(y == 1)[np.argsort(-base[y == 1])]
    out = {}
    for k in topk:
        drop = pos_sorted[:k]
        keep = np.ones(len(y), dtype=bool)
        keep[drop] = False
        out[f"drop_top{k}"] = float(
            average_precision_score(y[keep], cand[keep]) - average_precision_score(y[keep], base[keep])
        )
    return out


def fmt(v: float) -> str:
    return f"{v:+.6f}" if v < 0 or math.copysign(1, v) < 0 else f"{v:.6f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=str, required=True, help="基线成员，如 09ap:hv,12a:hflip")
    parser.add_argument("--cand", type=str, default="", help="候选成员；省略则只评估 base")
    parser.add_argument("--mode", type=str, default="logit", choices=["logit", "prob"],
                        help="base 聚合方式")
    parser.add_argument("--cand-mode", type=str, default="", choices=["", "logit", "prob"],
                        help="候选聚合方式；留空则沿用 --mode")
    parser.add_argument("--base-weights", type=str, default="", help="base 成员权重（逗号分隔），留空等权")
    parser.add_argument("--cand-weights", type=str, default="", help="候选成员权重（逗号分隔），留空等权")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--expect-ap", type=float, default=None,
                        help="自检：base 的 AP_step 与期望值偏差需 ≤ 1e-4")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    load_registry()
    y = _Y
    assert y is not None
    members_b = parse_members(args.base)
    w_base = parse_weights(args.base_weights, len(members_b))
    p_base = fuse(members_b, args.mode, w_base)
    m_base = metrics(y, p_base)

    report = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "mode": args.mode,
        "base_weights": None if w_base is None else w_base.tolist(),
        "n": int(len(y)),
        "n_pos": int((y == 1).sum()),
        "prevalence": float((y == 1).mean()),
        "base": {"members": members_b, **m_base},
    }

    print("=" * 92)
    print(f"mode={args.mode}  n={len(y)}  pos={int((y == 1).sum())}  prevalence={(y == 1).mean():.4%}")
    print(f"base  {' + '.join(f'{t}:{s}' for t, s in members_b)}")
    if w_base is not None:
        print(f"      weights={w_base.tolist()}")
    print(f"      AP_step={m_base['ap_step']:.6f}  AP_trap={m_base['ap_trap']:.6f}  AUROC={m_base['auroc']:.6f}")
    if args.expect_ap is not None:
        diff = abs(m_base["ap_step"] - args.expect_ap)
        status = "PASS" if diff <= 1e-4 else "FAIL"
        print(f"      自检 AP_step 期望 {args.expect_ap:.6f} |实际-期望|={diff:.2e} -> {status}")
        report["self_check"] = {"expect": args.expect_ap, "diff": diff, "pass": diff <= 1e-4}

    if args.cand:
        members_c = parse_members(args.cand)
        cand_mode = args.cand_mode or args.mode
        w_cand = parse_weights(args.cand_weights, len(members_c))
        p_cand = fuse(members_c, cand_mode, w_cand)
        m_cand = metrics(y, p_cand)
        boot = bootstrap_delta(y, p_base, p_cand, args.bootstrap, args.seed)
        jack = jackknife(y, p_base, p_cand)

        gate1 = boot["ci95_step"][0] > 0
        gate2 = (m_cand["ap_step"] - m_base["ap_step"]) * (m_cand["ap_trap"] - m_base["ap_trap"]) > 0
        gate3 = jack["drop_top5"] > 0

        print()
        print(f"cand [{cand_mode}]  {' + '.join(f'{t}:{s}' for t, s in members_c)}")
        if w_cand is not None:
            print(f"      weights={w_cand.tolist()}")
        print(f"      AP_step={m_cand['ap_step']:.6f}  AP_trap={m_cand['ap_trap']:.6f}  AUROC={m_cand['auroc']:.6f}")
        print(f"      dAP_step={boot['d_ap_step']:+.6f}  CI95=[{boot['ci95_step'][0]:+.6f},{boot['ci95_step'][1]:+.6f}] "
              f"P>0={boot['p_gt0_step']:.3f}")
        print(f"      dAP_trap={boot['d_ap_trap']:+.6f}  CI95=[{boot['ci95_trap'][0]:+.6f},{boot['ci95_trap'][1]:+.6f}] "
              f"P>0={boot['p_gt0_trap']:.3f}")
        print(f"      jackknife: top1={jack['drop_top1']:+.6f}  top5={jack['drop_top5']:+.6f}  "
              f"top10={jack['drop_top10']:+.6f}")
        print(f"      门槛①CI下界>0: {'PASS' if gate1 else 'FAIL'}   "
              f"门槛②双口径同向: {'PASS' if gate2 else 'FAIL'}   "
              f"门槛③top5不翻负: {'PASS' if gate3 else 'FAIL'}")
        print(f"      结论: {'ADOPT' if (gate1 and gate2 and gate3) else 'REJECT'}")
        report.update({
            "cand_mode": cand_mode,
            "cand_weights": None if w_cand is None else w_cand.tolist(),
            "cand": {"members": members_c, **m_cand},
            "bootstrap": boot,
            "jackknife": jack,
            "gates": {"ci_lower_gt0": bool(gate1), "same_direction": bool(gate2),
                      "top5_not_negative": bool(gate3)},
            "verdict": "ADOPT" if (gate1 and gate2 and gate3) else "REJECT",
        })

    out = Path(args.out) if args.out else ROOT / "logs/ensemble" / f"eval_ap_{report['timestamp']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\njson: {out}")


if __name__ == "__main__":
    main()
