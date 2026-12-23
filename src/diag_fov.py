"""Step 1（修订版）：FOV 预处理设计 + 可视化审计。不训练。

新设计：
  1) 检测有效眼底 FOV bbox（thr=12, min_ratio=0.01）；
  2) 以 bbox 中心为中心，边长 = max(bbox_w, bbox_h) 构造正方形；
  3) 正方形越界时用黑色 padding 补齐（不裁掉任何有效眼底内容）；
  4) 最后 Resize 到 512×512（始终为正方形，无拉伸）。

输出：
  - 全量 train/valid 的尺寸+FOV 检测扫描（缓存 npz），用于组别统计与极值抽样；
  - square/4:3/3:2 各 split 至少 20 张三联图（原图 / 原图+红 bbox+黄方形 / 最终 crop）；
  - 最小 FOV 面积 top20、bbox 距边界最近 top20、各比例代表样本；
  - audit.html + summary.json。

只读 train/valid；不读 test、不训练、不改 submission。
"""

from __future__ import annotations

import argparse
import html
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from config import LOGS_DIR, TRAIN_CSV, TRAIN_DIR, VALID_CSV, VALID_DIR
from dataset import _index_images

SCAN_LONG_SIDE = 320
RENDER_LONG_SIDE = 768
GROUPS = ("square(1:1)", "4:3", "3:2", "other")
THR = 5
MIN_RATIO = 0.01
PER_GROUP = 20


def detect_box(gray: np.ndarray, thr: int = THR, min_ratio: float = MIN_RATIO
               ) -> tuple[int, int, int, int] | None:
    mask = gray > thr
    row_ok = mask.mean(axis=1) >= min_ratio
    col_ok = mask.mean(axis=0) >= min_ratio
    if not row_ok.any() or not col_ok.any():
        return None
    rows = np.flatnonzero(row_ok)
    cols = np.flatnonzero(col_ok)
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def aspect_group(w: int, h: int) -> str:
    r = max(w, h) / min(w, h)
    if 0.98 <= r <= 1.02:
        return "square(1:1)"
    if 1.28 <= r <= 1.38:
        return "4:3"
    if 1.45 <= r <= 1.55:
        return "3:2"
    return "other"


def load_jpeg(path: Path, long_side: int) -> Image.Image:
    with Image.open(path) as im:
        im.draft("RGB", (long_side, long_side))
        return im.convert("RGB")


def square_params(w: int, h: int, box: tuple[int, int, int, int] | None) -> dict:
    """给定 bbox，构造以 bbox 中心为心、边长为 max(bw,bh) 的正方形（可能越界，需要 padding）。"""
    if box is None:
        box = (0, 0, w, h)
        fallback = True
    else:
        fallback = False
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    side = int(max(bw, bh))
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    sx0 = int(round(cx - side / 2.0))
    sy0 = int(round(cy - side / 2.0))
    ix0, iy0 = max(0, sx0), max(0, sy0)
    ix1, iy1 = min(w, sx0 + side), min(h, sy0 + side)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    pad_ratio = 1.0 - inter / float(side * side) if side > 0 else 0.0
    margins = {
        "left": x0,
        "top": y0,
        "right": w - x1,
        "bottom": h - y1,
    }
    min_margin = min(margins.values())
    edge_touch = min_margin <= 1
    return {
        "box": [int(x0), int(y0), int(x1), int(y1)],
        "bbox_w": int(bw),
        "bbox_h": int(bh),
        "bbox_area_ratio": round(float(bw * bh) / float(w * h), 4),
        "side": side,
        "sx0": sx0,
        "sy0": sy0,
        "crop_area_ratio": round(side * side / float(w * h), 4),
        "final_aspect": 1.0,
        "pad_ratio": round(float(pad_ratio), 4),
        "margins": margins,
        "min_margin": int(min_margin),
        "edge_touch": bool(edge_touch),
        "fallback": bool(fallback),
        "pad_left": int(max(0, -sx0)),
        "pad_top": int(max(0, -sy0)),
        "pad_right": int(max(0, sx0 + side - w)),
        "pad_bottom": int(max(0, sy0 + side - h)),
    }


def _scan_job(payload: tuple[int, str]) -> tuple[int, int, int, int, int, int, int, bool]:
    idx, path = payload
    try:
        with Image.open(path) as im:
            im.draft("RGB", (SCAN_LONG_SIDE, SCAN_LONG_SIDE))
            w, h = im.size
            gray = np.asarray(im.convert("L"), dtype=np.uint8)
        box = detect_box(gray)
        if box is None:
            return idx, w, h, 0, 0, w, h, True
        return idx, w, h, box[0], box[1], box[2], box[3], False
    except Exception:
        return idx, -1, -1, 0, 0, 0, 0, True


def scan_split(split: str, csv_path: Path, image_dir: Path, names: list[str],
               workers: int) -> dict[str, np.ndarray]:
    cache = LOGS_DIR / "diag" / f"fov_scan_{split}_{len(names)}_t{THR}.npz"
    if cache.exists():
        z = np.load(cache)
        if int(z["count"]) == len(names):
            print(f"scan[{split}] : 命中缓存 {cache}")
            out = {k: z[k] for k in ("w", "h", "x0", "y0", "x1", "y1")}
            out["fail"] = z["fail"] if "fail" in z else np.zeros(len(names), dtype=bool)
            return out

    index = _index_images(image_dir)
    payloads = [(i, str(image_dir / index[n.lower()])) for i, n in enumerate(names)]
    w = np.zeros(len(names), dtype=np.int32)
    h = np.zeros(len(names), dtype=np.int32)
    x0 = np.zeros(len(names), dtype=np.int32)
    y0 = np.zeros(len(names), dtype=np.int32)
    x1 = np.zeros(len(names), dtype=np.int32)
    y1 = np.zeros(len(names), dtype=np.int32)
    fail = np.zeros(len(names), dtype=bool)
    fcount = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (idx, wi, hi, a, b, c, d, f) in enumerate(pool.map(_scan_job, payloads, chunksize=64), 1):
            w[idx], h[idx] = wi, hi
            x0[idx], y0[idx], x1[idx], y1[idx] = a, b, c, d
            fail[idx] = f or wi < 0
            fcount += int(fail[idx])
            if i % 10000 == 0:
                print(f"scan[{split}] : {i}/{len(names)}  fail={fcount}")
    print(f"scan[{split}] : done {len(names)}  fail={fcount}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, w=w, h=h, x0=x0, y0=y0, x1=x1, y1=y1, fail=fail,
                        count=len(names))
    return {"w": w, "h": h, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "fail": fail}


def render_triplet(img: Image.Image, params: dict, out_dir: Path, stem: str) -> dict[str, str]:
    w, h = img.size
    view = img.copy()
    view.thumbnail((640, 640), Image.Resampling.BILINEAR)
    sx, sy = view.size[0] / w, view.size[1] / h

    overlay = view.copy()
    draw = ImageDraw.Draw(overlay)
    x0, y0, x1, y1 = params["box"]
    draw.rectangle([x0 * sx, y0 * sy, max(x1 * sx - 1, 1), max(y1 * sy - 1, 1)],
                   outline=(255, 40, 40), width=2)
    sq0x, sq0y = params["sx0"] * sx, params["sy0"] * sy
    sq1x = min((params["sx0"] + params["side"]) * sx, view.size[0])
    sq1y = min((params["sy0"] + params["side"]) * sy, view.size[1])
    draw.rectangle([max(sq0x, 0), max(sq0y, 0), min(sq1x, view.size[0] - 1), min(sq1y, view.size[1] - 1)],
                   outline=(255, 210, 0), width=2)

    side = params["side"]
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    ix0, iy0 = max(0, params["sx0"]), max(0, params["sy0"])
    ix1 = min(w, params["sx0"] + side)
    iy1 = min(h, params["sy0"] + side)
    canvas.paste(img.crop((ix0, iy0, ix1, iy1)),
                 (ix0 - params["sx0"], iy0 - params["sy0"]))
    final = canvas.resize((512, 512), Image.Resampling.BILINEAR)

    paths = {}
    for tag, im in (("orig", view), ("bbox", overlay), ("crop", final)):
        p = out_dir / f"{stem}_{tag}.jpg"
        im.save(p, quality=88)
        paths[tag] = p.name
    return paths


def stats_from_scan(split: str, names: list[str], arr: dict[str, np.ndarray]) -> dict:
    w, h = arr["w"], arr["h"]
    groups = np.array([aspect_group(int(wi), int(hi)) for wi, hi in zip(w, h)])
    rows = []
    for i in range(len(names)):
        p = square_params(int(w[i]), int(h[i]),
                          None if arr["fail"][i] else (int(arr["x0"][i]), int(arr["y0"][i]),
                                                       int(arr["x1"][i]), int(arr["y1"][i])))
        rows.append(p)
    bbox_area = np.array([r["bbox_area_ratio"] for r in rows])
    pad = np.array([r["pad_ratio"] for r in rows])
    edge = np.array([r["edge_touch"] for r in rows])
    out = {
        "split": split,
        "n": len(names),
        "detect_fail": int(arr["fail"].sum()),
        "fallback": int(arr["fail"].sum()),
        "edge_touch": int(edge.sum()),
        "needs_padding": int((pad > 0).sum()),
        "pad_ratio_p50_p95": [round(float(v), 4) for v in np.percentile(pad, [50, 95])],
        "bbox_area_p5_p50_p95": [round(float(v), 4) for v in np.percentile(bbox_area, [5, 50, 95])],
        "groups": {},
    }
    for tag in GROUPS:
        sel = groups == tag
        if sel.sum() == 0:
            out["groups"][tag] = {"n": 0}
            continue
        out["groups"][tag] = {
            "n": int(sel.sum()),
            "detect_fail": int(arr["fail"][sel].sum()),
            "needs_padding": int((pad[sel] > 0).sum()),
            "mean_bbox_area": round(float(bbox_area[sel].mean()), 4),
            "mean_pad_ratio": round(float(pad[sel].mean()), 4),
            "pad_ratio_p95": round(float(np.percentile(pad[sel], 95)), 4),
        }
    return out


def select_indices(split: str, arr: dict[str, np.ndarray], seed: int) -> dict[str, list[int]]:
    w, h = arr["w"], arr["h"]
    groups = np.array([aspect_group(int(wi), int(hi)) for wi, hi in zip(w, h)])
    rng = np.random.default_rng(seed)
    picked: dict[str, list[int]] = {}
    for tag in GROUPS:
        idx = np.flatnonzero(groups == tag)
        picked[tag] = sorted(int(v) for v in rng.choice(idx, min(PER_GROUP, idx.size),
                                                        replace=False)) if idx.size else []
    return picked


def pick_extremes(arrs: dict[str, dict[str, np.ndarray]]) -> dict[str, list[tuple[str, int]]]:
    all_rows = []
    for split, arr in arrs.items():
        w, h = arr["w"], arr["h"]
        for i in range(len(w)):
            box = None if arr["fail"][i] else (int(arr["x0"][i]), int(arr["y0"][i]),
                                               int(arr["x1"][i]), int(arr["y1"][i]))
            p = square_params(int(w[i]), int(h[i]), box)
            all_rows.append((split, i, p))
    smallest = sorted(all_rows, key=lambda t: (t[2]["bbox_area_ratio"], t[2]["min_margin"]))[:20]
    closest = sorted(all_rows, key=lambda t: (t[2]["min_margin"], t[2]["bbox_area_ratio"]))[:20]
    return {
        "smallest_bbox_area": [(s, i) for s, i, _ in smallest],
        "closest_to_border": [(s, i) for s, i, _ in closest],
    }


def pick_representatives(arrs: dict[str, dict[str, np.ndarray]]) -> list[tuple[str, int, str]]:
    out = []
    for split, arr in arrs.items():
        w, h = arr["w"], arr["h"]
        groups = np.array([aspect_group(int(wi), int(hi)) for wi, hi in zip(w, h)])
        for tag in ("square(1:1)", "4:3", "3:2"):
            idx = np.flatnonzero(groups == tag)
            if idx.size == 0:
                continue
            areas = []
            for i in idx:
                box = None if arr["fail"][i] else (int(arr["x0"][i]), int(arr["y0"][i]),
                                                   int(arr["x1"][i]), int(arr["y1"][i]))
                areas.append(square_params(int(w[i]), int(h[i]), box)["bbox_area_ratio"])
            areas = np.asarray(areas)
            k = idx[int(np.argsort(areas)[areas.size // 2])]
            out.append((split, int(k), tag))
    return out


def write_html(rows: list[dict], sections: dict, meta: dict, stats: list[dict], out_root: Path) -> Path:
    def cell(row: dict, tag: str) -> str:
        p = html.escape(f"{row['dir']}/{row['images'][tag]}")
        return f'<a href="{p}" target="_blank"><img src="{p}" loading="lazy"></a>'

    def table(rows_sel: list[dict]) -> list[str]:
        parts = ["<table><tr><th>#</th><th>文件</th><th>原尺寸/比例</th><th>bbox</th>"
                 "<th>bbox面积</th><th>方形边长</th><th>crop/原图</th><th>padding</th>"
                 "<th>标记</th><th>原图</th><th>bbox+方形</th><th>最终 crop→512</th></tr>"]
        for k, r in enumerate(rows_sel, 1):
            flags = " ".join(r["flags"]) if r["flags"] else "-"
            parts.append(
                "<tr>"
                f"<td>{k}</td>"
                f"<td>{html.escape(r['Image_name'])}<br>{r['split']}</td>"
                f"<td>{r['w']}×{r['h']}<br>{html.escape(r['aspect'])}</td>"
                f"<td>{r['box']}</td>"
                f"<td>{r['bbox_area_ratio']:.3f}</td>"
                f"<td>{r['side']}</td>"
                f"<td>{r['crop_area_ratio']:.3f}</td>"
                f"<td>{r['pad_ratio']:.3f}</td>"
                f"<td class='flag'>{html.escape(flags)}</td>"
                f"<td>{cell(r, 'orig')}</td>"
                f"<td>{cell(r, 'bbox')}</td>"
                f"<td>{cell(r, 'crop')}</td>"
                "</tr>"
            )
        parts.append("</table>")
        return parts

    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>FOV 审计（正方形+padding）</title>",
        "<style>body{font-family:Consolas,monospace;background:#111;color:#ddd;margin:16px}",
        "h1{font-size:18px}h2{font-size:16px;margin-top:30px}h3{font-size:14px;margin-top:18px}",
        "table{border-collapse:collapse;width:100%}",
        "th,td{border-bottom:1px solid #333;padding:5px;vertical-align:top;font-size:12px}",
        "img{width:280px;display:block}.flag{color:#ff6b6b}",
        "</style></head><body>",
        "<h1>FOV 预处理审计（正方形 bbox + 一致 padding，无拉伸）</h1>",
        f"<p>{html.escape(json.dumps(meta, ensure_ascii=False))}</p>",
        "<p>红框 = FOV bbox；黄框 = 最终正方形 crop 区域（越界部分补黑）。</p>",
        "<h2>全量扫描统计</h2>",
    ]
    for s in stats:
        parts.append(f"<h3>{s['split']}（n={s['n']}）</h3>")
        parts.append(
            f"<p>detect_fail={s['detect_fail']} fallback={s['fallback']} "
            f"edge_touch={s['edge_touch']} needs_padding={s['needs_padding']} "
            f"pad_ratio p50/p95={s['pad_ratio_p50_p95']} "
            f"bbox_area p5/p50/p95={s['bbox_area_p5_p50_p95']}</p>"
        )
        parts.append("<table><tr><th>原始比例</th><th>n</th><th>fail</th><th>需padding</th>"
                     "<th>bbox面积均值</th><th>pad均值</th><th>pad p95</th></tr>")
        for tag, g in s["groups"].items():
            if g["n"]:
                parts.append(f"<tr><td>{html.escape(tag)}</td><td>{g['n']}</td>"
                             f"<td>{g['detect_fail']}</td><td>{g['needs_padding']}</td>"
                             f"<td>{g['mean_bbox_area']:.3f}</td><td>{g['mean_pad_ratio']:.3f}</td>"
                             f"<td>{g['pad_ratio_p95']:.3f}</td></tr>")
        parts.append("</table>")

    for key, title, rows_sel in sections["group_sections"]:
        parts.append(f"<h2>{html.escape(title)}</h2>")
        parts.extend(table(rows_sel))
    for key, title, rows_sel in sections["extra_sections"]:
        parts.append(f"<h2>{html.escape(title)}</h2>")
        parts.extend(table(rows_sel))

    parts.append("</body></html>")
    out = out_root / "audit.html"
    out.write_text("\n".join(parts), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = LOGS_DIR / "diag" / f"fov_v2_{stamp}"
    out_root.mkdir(parents=True, exist_ok=True)

    splits = {
        "train": (TRAIN_CSV, TRAIN_DIR),
        "valid": (VALID_CSV, VALID_DIR),
    }
    names_by_split: dict[str, list[str]] = {}
    arrs: dict[str, dict[str, np.ndarray]] = {}
    stats: list[dict] = []
    for split, (csv_path, image_dir) in splits.items():
        names = pd.read_csv(csv_path)["Image_name"].astype(str).tolist()
        names_by_split[split] = names
        arrs[split] = scan_split(split, csv_path, image_dir, names, args.workers)
        stats.append(stats_from_scan(split, names, arrs[split]))

    print("=" * 100)
    for s in stats:
        print(f"{s['split']:5s} n={s['n']} fail={s['detect_fail']} fallback={s['fallback']} "
              f"edge_touch={s['edge_touch']} needs_padding={s['needs_padding']} "
              f"pad p50/p95={s['pad_ratio_p50_p95']} bbox_area p5/p50/p95={s['bbox_area_p5_p50_p95']}")
        for tag, g in s["groups"].items():
            if g["n"]:
                print(f"      {tag:11s} n={g['n']:5d} pad={g['needs_padding']:5d} "
                      f"bbox_area={g['mean_bbox_area']:.3f} pad_mean={g['mean_pad_ratio']:.3f}")

    picked = {split: select_indices(split, arrs[split], args.seed) for split in arrs}
    extremes = pick_extremes(arrs)
    reps = pick_representatives(arrs)

    # 渲染：每 split 每组 20 张 + 极值 + 代表
    render_list: dict[tuple[str, int], set[str]] = {}
    def add(split: str, i: int, tag: str) -> None:
        render_list.setdefault((split, i), set()).add(tag)

    for split, groups in picked.items():
        for tag, idxs in groups.items():
            for i in idxs:
                add(split, i, f"group:{tag}")
    for key, items in extremes.items():
        for split, i in items:
            add(split, i, key)
    for split, i, tag in reps:
        add(split, i, f"rep:{tag}")

    rows: dict[tuple[str, int], dict] = {}
    indexes = {split: _index_images(splits[split][1]) for split in splits}
    print("-" * 100)
    print(f"render : {len(render_list)} 张唯一图片")
    for split, i in sorted(render_list):
        name = names_by_split[split][int(i)]
        image_dir = splits[split][1]
        path = image_dir / indexes[split][name.lower()]
        img = load_jpeg(path, RENDER_LONG_SIDE)
        w, h = img.size
        gray = np.asarray(img.convert("L"), dtype=np.uint8)
        box = detect_box(gray)
        p = square_params(w, h, box)
        flags = []
        if p["fallback"]:
            flags.append("detect_fail/fallback")
        if p["edge_touch"]:
            flags.append("edge_touch")
        if p["pad_ratio"] > 0.05:
            flags.append(f"pad>{p['pad_ratio']:.0%}")
        if p["bbox_area_ratio"] < 0.45:
            flags.append("bbox<45%")
        split_dir = out_root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        imgs = render_triplet(img, p, split_dir, Path(name).stem)
        rows[(split, int(i))] = {
            "split": split, "Image_name": name, "w": w, "h": h,
            "aspect": aspect_group(w, h), **p,
            "flags": flags, "images": imgs, "dir": split,
            "tags": sorted(render_list[(split, int(i))]),
        }

    group_sections = []
    for split in ("train", "valid"):
        for tag in ("square(1:1)", "4:3", "3:2"):
            sel = [rows[(split, i)] for i in picked[split].get(tag, []) if (split, i) in rows]
            group_sections.append(((split, tag), f"{split} · {tag}（{len(sel)} 张）", sel))

    extra_sections = []
    for key, title in (("smallest_bbox_area", "FOV bbox 面积最小 20 张"),
                       ("closest_to_border", "bbox 距图像边界最近 20 张")):
        sel = [rows[(s, i)] for s, i in extremes[key] if (s, i) in rows]
        extra_sections.append((key, f"{title}（{len(sel)} 张）", sel))
    rep_sel = [rows[(s, i)] for s, i, _ in reps if (s, i) in rows]
    extra_sections.append(("rep", f"1:1 / 4:3 / 3:2 各一组代表样本（{len(rep_sel)} 张）", rep_sel))

    meta = {
        "timestamp": stamp, "seed": args.seed,
        "scan_long_side": SCAN_LONG_SIDE, "render_long_side": RENDER_LONG_SIDE,
        "thr": THR, "min_ratio": MIN_RATIO, "per_group": PER_GROUP,
        "crop_design": "bbox中心 + 边长max(bw,bh) 的正方形 + 越界黑padding + resize512",
    }
    page = write_html(rows, {"group_sections": group_sections, "extra_sections": extra_sections},
                      meta, stats, out_root)
    (out_root / "summary.json").write_text(
        json.dumps({"meta": meta, "splits": stats, "rows": list(rows.values())},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    print("=" * 100)
    print(f"audit : {page}")
    print(f"json  : {out_root / 'summary.json'}")


if __name__ == "__main__":
    main()
