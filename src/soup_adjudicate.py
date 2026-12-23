"""M1（model soup）裁决：固定 ENS-09 融合口径，只替换成员权重。

base   = EXP-09(hv)    + EXP-12(hflip)
A      = EXP-09(hv)    + soup1218(hflip)
B      = soup0902(hv)  + EXP-12(hflip)
C(探索) = soup0902(hv)  + soup1218(hflip)

用法：python src/soup_adjudicate.py
输出：logs/soup/soup_adjudicate.json
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ensemble import fast_auc, logit, metrics, paired_bootstrap, sigmoid

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "soup" / "soup_adjudicate.json"

PATHS = {
    "02": str(ROOT / "runs/EXP-02_20261031_004913/eval_20261031_065715/valid_probs.csv"),
    "09": str(ROOT / "runs/EXP-09_20261101_083315/eval_20261101_163135/valid_probs.csv"),
    "12": str(ROOT / "runs/EXP-12_20261102_144458/eval_20261102_165831/valid_probs.csv"),
    "18": str(ROOT / "runs/EXP-18_20261103_134339/eval_20261103_175230/valid_probs.csv"),
}


def latest_eval(soup: str) -> str:
    hits = []
    for js in sorted(glob.glob(str(ROOT / "logs" / "soup" / "eval_*" / "eval.json"))):
        meta = json.loads(Path(js).read_text(encoding="utf-8"))
        if Path(meta["ckpt"]).stem == soup:
            hits.append(str(Path(js).parent / "valid_probs.csv"))
    if not hits:
        raise SystemExit(f"{soup} 还没有评估输出")
    return hits[-1]


def zmean(columns: list[np.ndarray]) -> np.ndarray:
    return sigmoid(np.mean([logit(c) for c in columns], axis=0))


def drop_top_pos(y: np.ndarray, p: np.ndarray, k: int) -> float:
    pos = np.flatnonzero(y == 1)
    drop = pos[np.argsort(-p[pos])[:k]]
    keep = np.setdiff1d(np.arange(len(y)), drop)
    return float(fast_auc(y[keep], p[keep]))


def half_split_gain(y, p_ref, p_new, repeats: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    gains = []
    for _ in range(repeats):
        hp = rng.choice(pos, size=len(pos) // 2, replace=False)
        hn = rng.choice(neg, size=len(neg) // 2, replace=False)
        idx = np.concatenate([hp, hn])
        gains.append(fast_auc(y[idx], p_new[idx]) - fast_auc(y[idx], p_ref[idx]))
    gains = np.asarray(gains)
    return {
        "mean": float(gains.mean()),
        "p_gt0": float((gains > 0).mean()),
        "ci95": np.percentile(gains, [2.5, 97.5]).round(5).tolist(),
    }


def main() -> None:
    frames = {k: pd.read_csv(v) for k, v in PATHS.items()}
    frames["s1218"] = pd.read_csv(latest_eval("soup1218"))
    frames["s0902"] = pd.read_csv(latest_eval("soup0902"))

    ref_names = frames["09"]["Image_name"].astype(str).tolist()
    for k, df in frames.items():
        if df["Image_name"].astype(str).tolist() != ref_names:
            raise SystemExit(f"{k} 的 valid 行序与 EXP-09 不一致")
    y = frames["09"]["label"].to_numpy(np.int64)

    z = {
        "09hv": frames["09"]["prob_hv"].to_numpy(float),
        "09hf": frames["09"]["prob_hflip"].to_numpy(float),
        "12hf": frames["12"]["prob_hflip"].to_numpy(float),
        "18hf": frames["18"]["prob_hflip"].to_numpy(float),
        "02hv": frames["02"]["prob_hv"].to_numpy(float),
        "s1218hf": frames["s1218"]["prob_hflip"].to_numpy(float),
        "s0902hv": frames["s0902"]["prob_hv"].to_numpy(float),
    }

    cands = {
        "base": zmean([z["09hv"], z["12hf"]]),
        "A_09hv_s1218hf": zmean([z["09hv"], z["s1218hf"]]),
        "B_s0902hv_12hf": zmean([z["s0902hv"], z["12hf"]]),
        "C_s0902hv_s1218hf_explore": zmean([z["s0902hv"], z["s1218hf"]]),
    }

    payload: dict[str, object] = {
        "valid": int(len(y)),
        "positives": int(y.sum()),
        "members": {
            "soup1218_hflip": metrics(y, z["s1218hf"]),
            "soup0902_hv": metrics(y, z["s0902hv"]),
            "exp12_hflip": metrics(y, z["12hf"]),
            "exp09_hv": metrics(y, z["09hv"]),
        },
        "candidates": {},
    }

    base = cands["base"]
    payload["base_metrics"] = metrics(y, base)
    for name, p in cands.items():
        m = metrics(y, p)
        row = {
            "metrics": m,
            "d_vs_base": {
                "dAUROC": m["auroc"] - payload["base_metrics"]["auroc"],
                "dAP": m["ap"] - payload["base_metrics"]["ap"],
            },
        }
        if name != "base":
            row["bootstrap"] = paired_bootstrap(y, base, p, 2000, 1234)
            row["drop_top5"] = {
                "base_auroc": drop_top_pos(y, base, 5),
                "cand_auroc": drop_top_pos(y, p, 5),
            }
            row["drop_top5"]["delta"] = row["drop_top5"]["cand_auroc"] - row["drop_top5"]["base_auroc"]
            row["drop_top10"] = {
                "base_auroc": drop_top_pos(y, base, 10),
                "cand_auroc": drop_top_pos(y, p, 10),
            }
            row["drop_top10"]["delta"] = row["drop_top10"]["cand_auroc"] - row["drop_top10"]["base_auroc"]
            row["half_split_30"] = half_split_gain(y, base, p, 30, 1234)
        payload["candidates"][name] = row

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"base AUROC={payload['base_metrics']['auroc']:.5f} AP={payload['base_metrics']['ap']:.5f}")
    for name, row in payload["candidates"].items():
        if name == "base":
            continue
        b = row["bootstrap"]
        print(
            f"{name:28s} AUROC={row['metrics']['auroc']:.5f} dAUROC={b['d_auroc']:+.5f} "
            f"CI=[{b['d_auroc_ci95'][0]:+.5f},{b['d_auroc_ci95'][1]:+.5f}] P>0={b['p_auroc_gt0']:.3f} "
            f"top5Δ={row['drop_top5']['delta']:+.5f} top10Δ={row['drop_top10']['delta']:+.5f} "
            f"half={row['half_split_30']['mean']:+.5f}/{row['half_split_30']['p_gt0']:.2f}"
        )
    print(f"json -> {OUT}")


if __name__ == "__main__":
    main()
