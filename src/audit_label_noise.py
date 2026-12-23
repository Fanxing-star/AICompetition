"""基于 5 折 OOF 概率与 256 位图像哈希的标签冲突审计。

只读 train.csv / oof_probs.csv / 已有哈希缓存，不训练、不触碰 valid 与 test。
用法：
  python src/audit_label_noise.py
输出：
  logs/soup/label_audit.json        汇总统计
  logs/soup/flagged.csv             可疑样本及其训练集最近邻
  logs/soup/audit_sheet_*.png       人工抽检联系表
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from config import LOGS_DIR, TRAIN_CSV, TRAIN_DIR

OUT_DIR = LOGS_DIR / "soup"
HASH_PATH = LOGS_DIR / "diag" / "hash256v2_train_51396.npz"
OOF_PATH = LOGS_DIR / "kfold" / "oof_probs.csv"

POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (8,) uint64, b: (N,8) uint64 -> (N,) 汉明距离。"""
    x = np.bitwise_xor(b, a[None, :])
    return POP[x.view(np.uint8).reshape(len(b), -1)].sum(axis=1)


def nearest(h: np.ndarray, names: list[str], labels: np.ndarray, row: int, k: int = 1):
    d = hamming(h[row], h)
    d[row] = 9999
    idx = np.argsort(d)[:k]
    return [(names[i], int(labels[i]), int(d[i])) for i in idx]


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for p in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def make_sheet(rows: list[dict], out_path: Path, cols: int = 4, tile: int = 320) -> None:
    idx = {p.name.lower(): p for p in TRAIN_DIR.iterdir() if p.is_file()}
    rows_n = int(np.ceil(len(rows) / cols))
    sheet = Image.new("RGB", (cols * tile, rows_n * (tile + 46)), "black")
    draw = ImageDraw.Draw(sheet)
    font = load_font(14)
    for i, r in enumerate(rows):
        c, rr = i % cols, i // cols
        path = idx.get(r["Image_name"].lower())
        x0, y0 = c * tile, rr * (tile + 46)
        if path is None:
            draw.text((x0 + 6, y0 + 6), f"MISSING {r['Image_name']}", fill="red", font=font)
            continue
        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            s = tile / max(w, h)
            im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
            sheet.paste(im, (x0 + (tile - im.width) // 2, y0 + (tile - im.height) // 2))
        txt = (
            f"{r['Image_name']}  y={r['label']} p={r['prob']:.4g} age={r['Age']:.0f}\n"
            f"NN={r['nn_name']} y={r['nn_label']} d={r['nn_dist']} p={r['nn_prob']:.4g}"
        )
        draw.multiline_text((x0 + 4, y0 + tile + 3), txt, fill="white", font=font, spacing=2)
    sheet.save(out_path)
    print(f"sheet -> {out_path} ({len(rows)} tiles)")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(TRAIN_CSV)
    oof = pd.read_csv(OOF_PATH)
    probs = dict(zip(oof["Image_name"], oof["prob"].astype(float)))
    train["prob"] = train["Image_name"].map(probs)
    if train["prob"].isna().any():
        raise SystemExit(f"OOF 缺少 {int(train['prob'].isna().sum())} 张训练图")

    z = np.load(HASH_PATH)
    ok = z["ok"]
    hashes = z["hashes"][ok]
    h_names = [n for n, o in zip(train["Image_name"], ok) if o]
    h_labels = train.loc[ok, "True_Label"].to_numpy(np.int64)
    h_ages = train.loc[ok, "Age"].to_numpy(float)
    h_probs = train.loc[ok, "prob"].to_numpy(float)

    label = train["True_Label"].to_numpy(np.int64)
    prob = train["prob"].to_numpy(float)
    age = train["Age"].to_numpy(float)

    stats = {
        "n_train": int(len(train)),
        "n_pos": int((label == 1).sum()),
        "n_neg": int((label == 0).sum()),
        "n_hash_ok": int(ok.sum()),
        "label0_prob_gt": {str(t): int(((label == 0) & (prob > t)).sum()) for t in (0.8, 0.9, 0.95, 0.99)},
        "label1_prob_lt": {str(t): int(((label == 1) & (prob < t)).sum()) for t in (0.2, 0.1, 0.05, 0.01)},
    }
    # 年龄分布：真阳性 vs 低分阳性 vs 高负分阴性
    pos_mask = label == 1
    low_pos = pos_mask & (prob < 0.01)
    high_neg = (label == 0) & (prob > 0.95)
    stats["age"] = {
        "pos_all_median": float(np.median(age[pos_mask])),
        "pos_low_median": float(np.median(age[low_pos])) if low_pos.any() else None,
        "pos_rest_median": float(np.median(age[pos_mask & ~low_pos])) if (pos_mask & ~low_pos).any() else None,
        "neg_high_median": float(np.median(age[high_neg])) if high_neg.any() else None,
    }

    # 最近邻距离基线：随机 300 张
    rng = np.random.default_rng(1234)
    rand_rows = rng.choice(len(hashes), size=min(300, len(hashes)), replace=False)
    nn_dist_rand = []
    for r in rand_rows:
        nn_dist_rand.append(nearest(hashes, h_names, h_labels, int(r), k=1)[0][2])
    stats["nn_dist_random_pct"] = {
        "p1": float(np.percentile(nn_dist_rand, 1)),
        "p5": float(np.percentile(nn_dist_rand, 5)),
        "median": float(np.median(nn_dist_rand)),
    }

    flagged = []
    for i in np.flatnonzero(low_pos | high_neg):
        name = train.at[i, "Image_name"]
        if name not in set(h_names):
            continue
        row = h_names.index(name)
        nn = nearest(hashes, h_names, h_labels, row, k=1)[0]
        flagged.append(
            {
                "Image_name": name,
                "label": int(label[i]),
                "prob": float(prob[i]),
                "Age": float(age[i]),
                "fold": int(oof.loc[oof["Image_name"] == name, "fold"].iloc[0]),
                "nn_name": nn[0],
                "nn_label": nn[1],
                "nn_dist": nn[2],
                "nn_prob": float(probs.get(nn[0], np.nan)),
            }
        )
    df = pd.DataFrame(flagged).sort_values("nn_dist")
    df.to_csv(OUT_DIR / "flagged.csv", index=False, encoding="utf-8")
    stats["flagged"] = {
        "n": int(len(df)),
        "label_conflict_nn_lt20": int(((df["nn_dist"] < 20) & (df["nn_label"] != df["label"])).sum()),
        "neg_high": int((df["label"] == 0).sum()),
        "pos_low": int((df["label"] == 1).sum()),
        "nn_dist_le_p1_random": int((df["nn_dist"] <= stats["nn_dist_random_pct"]["p1"]).sum()),
    }
    (OUT_DIR / "label_audit.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    neg_high_rows = df[df["label"] == 0].to_dict("records")
    pos_low_rows = df[df["label"] == 1].sort_values("prob").to_dict("records")
    if neg_high_rows:
        make_sheet(neg_high_rows, OUT_DIR / "audit_sheet_neg_high.png", cols=4, tile=320)
    if pos_low_rows:
        make_sheet(pos_low_rows[:32], OUT_DIR / "audit_sheet_pos_low_1.png", cols=4, tile=320)
        if len(pos_low_rows) > 32:
            make_sheet(pos_low_rows[32:64], OUT_DIR / "audit_sheet_pos_low_2.png", cols=4, tile=320)
    print(f"out -> {OUT_DIR}")


if __name__ == "__main__":
    main()
