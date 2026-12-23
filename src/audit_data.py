#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
青光眼眼底图像二分类 · 阶段 B：只读数据审计

只读取官方数据，不做任何训练/调参。输出：
  1) 终端摘要（文件数、标签分布、年龄异常、解码结果、结构风险）
  2) logs/audit/audit_<时间戳>.json  （可复现的审计记录）
  3) logs/audit/samples_grid.jpg     （抽样可视化，人工核对图像与标签）

用法（在项目根目录 e:\\AICompetition 下）：
  .\\.venv\\Scripts\\python.exe src\\audit_data.py
  .\\.venv\\Scripts\\python.exe src\\audit_data.py --decode-sample 400
  .\\.venv\\Scripts\\python.exe src\\audit_data.py --full-decode      # 全量解码，较慢
  .\\.venv\\Scripts\\python.exe src\\audit_data.py --hash-check       # 全量 MD5，较慢

说明：测试集只做完整性检查（数量、文件名、可解码），
不用于任何训练、调参、阈值选择或统计拟合。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path(r"E:\AICompetition\glaucoma_first\glaucoma_first")

SPLITS = ("train", "valid", "test")
REQUIRED_FIELDS = {
    "train": {"Image_name", "Age", "True_Label"},
    "valid": {"Image_name", "Age", "True_Label"},
    "test": {"Image_name", "Age"},
}
PIL_AVAILABLE = True
try:
	from PIL import Image, ImageDraw, ImageFont, ImageOps
except Exception:  # Pillow 未安装时仍可完成 CSV/文件名审计
	PIL_AVAILABLE = False


def read_csv(path: Path):
	with path.open("r", encoding="utf-8-sig", newline="") as f:
		reader = csv.DictReader(f)
		rows = list(reader)
		fields = list(reader.fieldnames or [])
	return fields, rows


def scan_dir(img_dir: Path):
	"""返回 {小写文件名: 磁盘真实文件名}，用于同时处理大小写不一致。"""
	index = {}
	ext_counter = Counter()
	for entry in os.scandir(img_dir):
		if entry.is_file():
			index[entry.name.lower()] = entry.name
			ext_counter[Path(entry.name).suffix.lower()] += 1
	return index, ext_counter


def age_band(age):
	if age < 18:
		return "<18"
	if age < 40:
		return "18-39"
	if age < 50:
		return "40-49"
	if age < 60:
		return "50-59"
	if age < 70:
		return "60-69"
	if age < 80:
		return "70-79"
	if age <= 100:
		return "80-100"
	return ">100"


def numeric_id(name: str):
	digits = "".join(ch for ch in Path(name).stem if ch.isdigit())
	return int(digits) if digits else -1


def audit_age(rows, has_label, warnings, split):
	ages, missing, non_numeric, implausible = [], [], [], []
	for row in rows:
		raw = (row.get("Age") or "").strip()
		if raw == "":
			missing.append(row.get("Image_name", "?"))
			continue
		try:
			value = float(raw)
		except ValueError:
			non_numeric.append((row.get("Image_name", "?"), raw))
			continue
		ages.append(value)
		if value < 18 or value > 100:
			implausible.append((row.get("Image_name", "?"), value,
			                    row.get("True_Label", "?")))

	result = {
		"count": len(ages),
		"missing_count": len(missing),
		"missing_examples": missing[:10],
		"non_numeric_count": len(non_numeric),
		"non_numeric_examples": non_numeric[:10],
		"min": min(ages) if ages else None,
		"max": max(ages) if ages else None,
		"mean": round(statistics.fmean(ages), 2) if ages else None,
		"median": statistics.median(ages) if ages else None,
		"implausible_count": len(implausible),
		"implausible_examples": implausible[:10],
	}
	if has_label:
		bands = {}
		for row in rows:
			raw = (row.get("Age") or "").strip()
			if raw == "":
				continue
			try:
				value = float(raw)
			except ValueError:
				continue
			band = age_band(value)
			item = bands.setdefault(band, {"n": 0, "pos": 0})
			item["n"] += 1
			if str(row.get("True_Label", "")).strip() == "1":
				item["pos"] += 1
		order = ["<18", "18-39", "40-49", "50-59", "60-69", "70-79", "80-100", ">100"]
		result["by_band"] = {
			b: {
				"n": bands[b]["n"],
				"pos": bands[b]["pos"],
				"pos_rate": round(bands[b]["pos"] / bands[b]["n"], 4) if bands[b]["n"] else 0.0,
			}
			for b in order if b in bands
		}
	if missing:
		warnings.append(f"{split}: Age 缺失 {len(missing)} 行（示例 {missing[:3]}）")
	if non_numeric:
		warnings.append(f"{split}: Age 非数值 {len(non_numeric)} 行")
	if implausible:
		warnings.append(f"{split}: Age<18 或 >100 共 {len(implausible)} 行（示例 {implausible[:3]}）")
		for name, value, label in implausible[:5]:
			if value > 100:
				warnings.append(f"{split}: 可疑年龄 {value} -> {name} label={label}")
	return result


def audit_structure(rows, split, warnings):
	"""同一患者左右眼可能相邻：检查相邻行年龄一致的比例，评估切分泄漏风险。"""
	ids = [numeric_id(r.get("Image_name", "")) for r in rows]
	same_age_adjacent = 0
	for i in range(len(rows) - 1):
		a = (rows[i].get("Age") or "").strip()
		b = (rows[i + 1].get("Age") or "").strip()
		if a and b and a == b:
			same_age_adjacent += 1
	adjacent_ratio = same_age_adjacent / max(len(rows) - 1, 1)

	run_lengths = Counter()
	current_age, run = None, 0
	for row in rows:
		age = (row.get("Age") or "").strip()
		if age == current_age and age != "":
			run += 1
		else:
			if run:
				run_lengths[run] += 1
			current_age, run = age, 1
	if run:
		run_lengths[run] += 1

	valid_ids = [i for i in ids if i >= 0]
	result = {
		"id_min": min(valid_ids) if valid_ids else None,
		"id_max": max(valid_ids) if valid_ids else None,
		"id_unique": len(set(valid_ids)),
		"adjacent_same_age_ratio": round(adjacent_ratio, 4),
		"same_age_run_length_top": dict(sorted(run_lengths.items())[:6]),
	}
	if adjacent_ratio > 0.2:
		warnings.append(
			f"{split}: 相邻行同年龄比例 {adjacent_ratio:.1%}，提示数据可能按患者/双眼成对排列，"
			"官方切分若按图片随机划分则存在同患者泄漏风险（需在模型选择时注意）")
	return result


def audit_labels(rows, split, errors, warnings):
	label_counter = Counter()
	invalid = []
	for row in rows:
		raw = (row.get("True_Label") or "").strip()
		label_counter[raw] += 1
		if raw not in {"0", "1"}:
			invalid.append((row.get("Image_name", "?"), raw))
	if invalid:
		errors.append(f"{split}: 非法标签 {len(invalid)} 行（示例 {invalid[:5]}）")
	n = len(rows)
	result = {k: {"count": v, "rate": round(v / n, 4) if n else 0.0}
	          for k, v in sorted(label_counter.items())}
	if "1" in label_counter and n:
		pos_rate = label_counter["1"] / n
		result["positive_rate"] = round(pos_rate, 4)
		if pos_rate < 0.10:
			warnings.append(
				f"{split}: 正类占比 {pos_rate:.2%}，类别严重不平衡；"
				f"AUPRC 随机基线约等于正类比例，且指标方差大")
	return result


def iter_decode_targets(rows, disk, split, limit, seed, full_decode):
	if full_decode:
		pairs = [(r.get("Image_name", ""), disk.get(r.get("Image_name", "").lower())) for r in rows]
		return [p for p in pairs if p[1]]
	rng = random.Random(f"{seed}-{split}")
	rows = rows[:]
	rng.shuffle(rows)
	picked, seen = [], 0
	for row in rows:
		if seen >= limit:
			break
		actual = disk.get((row.get("Image_name") or "").lower())
		if actual:
			picked.append((row.get("Image_name"), actual))
			seen += 1
	return picked


def audit_decode(img_dir: Path, rows, disk, split, limit, seed, full_decode, errors):
	if not PIL_AVAILABLE:
		return {"skipped": "Pillow 未安装"}
	targets = iter_decode_targets(rows, disk, split, limit, seed, full_decode)
	sizes, modes, orientations = Counter(), Counter(), Counter()
	failures = []
	start = time.time()
	for i, (csv_name, actual_name) in enumerate(targets, 1):
		path = img_dir / actual_name
		try:
			with Image.open(path) as im:
				im.load()
				sizes[f"{im.width}x{im.height}"] += 1
				modes[im.mode] += 1
				orientation = im.getexif().get(274, 1)
				orientations[str(orientation)] += 1
		except Exception as exc:
			failures.append((csv_name, actual_name, repr(exc)[:160]))
			if len(failures) <= 5:
				errors.append(f"{split}: 解码失败 {actual_name}: {exc!r}")
		if full_decode and i % 5000 == 0:
			print(f"    [decode] {split} {i}/{len(targets)} ...", flush=True)
	elapsed = time.time() - start
	aspect = Counter()
	for key, count in sizes.items():
		w, h = key.split("x")
		ratio = round(float(w) / float(h), 2)
		aspect[str(ratio)] += count
	return {
		"decoded": len(targets),
		"failed": len(failures),
		"failure_examples": failures[:10],
		"elapsed_sec": round(elapsed, 2),
		"size_top": dict(sizes.most_common(10)),
		"distinct_sizes": len(sizes),
		"aspect_ratio_top": dict(aspect.most_common(8)),
		"mode": dict(modes),
		"exif_orientation": dict(orientations),
		"sampled_all": bool(full_decode),
	}


def hash_duplicates(data_root: Path, split_rows, errors, warnings):
	"""全量 MD5，检测跨 split 完全重复图片。需要读取全部图片，耗时较长。"""
	digest_map = {}
	total = 0
	start = time.time()
	for split in SPLITS:
		img_dir = data_root / split
		actual_names = [n for n in os.listdir(img_dir) if (Path(img_dir) / n).is_file()]
		for name in actual_names:
			path = img_dir / name
			h = hashlib.md5()
			with path.open("rb") as f:
				chunk = f.read(1024 * 1024)
				while chunk:
					h.update(chunk)
					chunk = f.read(1024 * 1024)
			digest_map.setdefault(h.hexdigest(), []).append((split, name))
			total += 1
			if total % 10000 == 0:
				print(f"    [hash] {total} files ...", flush=True)
	groups = {d: items for d, items in digest_map.items() if len(items) > 1}
	cross = {d: items for d, items in groups.items() if len({s for s, _ in items}) > 1}
	if cross:
		warnings.append(
			f"存在 {sum(len(v) for v in cross.values())} 张跨 split 完全重复图片（{len(cross)} 组），"
			"可能造成验证集指标偏乐观")
	result = {
		"files_hashed": total,
		"duplicate_groups": len(groups),
		"duplicate_images": sum(len(v) for v in groups.values()),
		"cross_split_groups": len(cross),
		"cross_split_images": sum(len(v) for v in cross.values()),
		"examples": [
			{"md5": d, "files": items}
			for d, items in list(cross.items())[:5]
		],
		"elapsed_sec": round(time.time() - start, 1),
	}
	return result


def build_montage(data_root: Path, split_rows, disk_by_split, out_path: Path, seed):
	if not PIL_AVAILABLE:
		print("[montage] 跳过：Pillow 未安装")
		return None
	rng = random.Random(seed)
	cells = []

	def pick(split, label, count):
		rows = split_rows[split]
		pool = [r for r in rows
		        if (r.get("True_Label") or "").strip() == str(label)
		        and disk_by_split[split].get((r.get("Image_name") or "").lower())]
		return rng.sample(pool, min(count, len(pool)))

	for split, n_pos, n_neg in (("train", 4, 4), ("valid", 4, 4)):
		for row in pick(split, 1, n_pos):
			cells.append((split, row, "1"))
		for row in pick(split, 0, n_neg):
			cells.append((split, row, "0"))
	test_pool = [r for r in split_rows["test"]
	             if disk_by_split["test"].get((r.get("Image_name") or "").lower())]
	for row in rng.sample(test_pool, min(4, len(test_pool))):
		cells.append(("test", row, "?"))
	if not cells:
		return None

	cell_w, cell_h, img_size, cap_h = 240, 262, 232, 30
	cols = 4
	rows_n = math.ceil(len(cells) / cols)
	canvas = Image.new("RGB", (cols * cell_w, rows_n * cell_h), "white")
	draw = ImageDraw.Draw(canvas)
	try:
		font = ImageFont.load_default(size=13)
	except TypeError:
		font = ImageFont.load_default()

	for i, (split, row, label) in enumerate(cells):
		actual = disk_by_split[split][row["Image_name"].lower()]
		path = data_root / split / actual
		try:
			with Image.open(path) as im:
				im = ImageOps.exif_transpose(im).convert("RGB")
				im.thumbnail((img_size, img_size))
		except Exception:
			continue
		x0 = (i % cols) * cell_w
		y0 = (i // cols) * cell_h
		canvas.paste(im, (x0 + (cell_w - im.width) // 2, y0 + (img_size - im.height) // 2))
		age = (row.get("Age") or "?").strip() or "?"
		caption = f"{split} {row['Image_name']} L={label} age={age}"
		draw.rectangle([x0, y0 + img_size, x0 + cell_w, y0 + cell_h], fill="white")
		draw.text((x0 + 4, y0 + img_size + 6), caption, fill="black", font=font)
	canvas.save(out_path, quality=85)
	return str(out_path)


def main():
	parser = argparse.ArgumentParser(description="青光眼数据集只读审计")
	parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
	parser.add_argument("--decode-sample", type=int, default=300,
	                    help="每个 split 抽样解码的图片数（默认 300）")
	parser.add_argument("--full-decode", action="store_true",
	                    help="解码全部图片（慢，但能发现所有坏图）")
	parser.add_argument("--hash-check", action="store_true",
	                    help="全量 MD5 重复图片检查（慢）")
	parser.add_argument("--no-montage", action="store_true")
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "logs" / "audit")
	args = parser.parse_args()

	data_root = args.data_root
	timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
	args.out_dir.mkdir(parents=True, exist_ok=True)
	report = {
		"timestamp": timestamp,
		"data_root": str(data_root),
		"system": {
			"python": sys.version.split()[0],
			"executable": sys.executable,
		},
		"test_usage": "仅完整性检查；不参与训练、调参、阈值选择或统计拟合",
		"splits": {},
	}
	warnings, errors = [], []

	split_rows, fields_by_split, disk_by_split = {}, {}, {}
	for split in SPLITS:
		print(f"\n[{split}] 读取 CSV 与文件清单 ...", flush=True)
		csv_path = data_root / f"{split}.csv"
		img_dir = data_root / split
		if not csv_path.exists():
			errors.append(f"缺少 {csv_path}")
			continue
		if not img_dir.is_dir():
			errors.append(f"缺少目录 {img_dir}")
			continue
		fields, rows = read_csv(csv_path)
		disk, ext_counter = scan_dir(img_dir)
		split_rows[split] = rows
		fields_by_split[split] = fields
		disk_by_split[split] = disk

		missing_fields = REQUIRED_FIELDS[split] - set(fields)
		if missing_fields:
			errors.append(f"{split}.csv 缺少列 {sorted(missing_fields)}")
		dup_names = [name for name, count in Counter(
			(r.get("Image_name", "").lower() for r in rows)).items() if count > 1]
		if dup_names:
			errors.append(f"{split}: CSV 内重复文件名 {len(dup_names)} 个（示例 {dup_names[:5]}）")

		missing, case_mismatch = [], 0
		for row in rows:
			name = row.get("Image_name", "")
			actual = disk.get(name.lower())
			if actual is None:
				missing.append(name)
			elif actual != name:
				case_mismatch += 1
		extra = sorted(set(disk) - {r.get("Image_name", "").lower() for r in rows})
		if missing:
			errors.append(f"{split}: CSV 中 {len(missing)} 个文件名在目录中不存在（示例 {missing[:5]}）")
		if case_mismatch:
			warnings.append(
				f"{split}: {case_mismatch} 个文件名大小写不一致（CSV 用 .jpg，磁盘为 .JPG）；"
				"Windows 可读，但 Linux 评测机可能找不到文件")
		if extra:
			warnings.append(f"{split}: 目录中有 {len(extra)} 个文件不在 CSV 中（示例 {extra[:5]}）")

		split_report = {
			"csv_fields": fields,
			"csv_rows": len(rows),
			"files_on_disk": len(disk),
			"extensions": dict(ext_counter),
			"missing_files": len(missing),
			"missing_examples": missing[:10],
			"case_mismatch": case_mismatch,
			"extra_files": len(extra),
			"extra_examples": extra[:10],
			"labels": audit_labels(rows, split, errors, warnings)
			          if "True_Label" in fields else {"skipped": "无标签列"},
			"age": audit_age(rows, "True_Label" in fields, warnings, split),
			"structure": audit_structure(rows, split, warnings),
		}
		if split != "test":
			pos = split_report["labels"].get("1", {}).get("count", 0)
			if pos < 300:
				warnings.append(
					f"{split}: 正类仅 {pos} 张，AUROC/AUPRC 估计方差大，"
					"建议以内部交叉验证为主、官方验证集做最终确认")
		print(f"   CSV {len(rows)} 行 | 磁盘 {len(disk)} 文件 | 缺失 {len(missing)} "
		      f"| 大小写不一致 {case_mismatch}")
		if "True_Label" in fields:
			labels = split_report["labels"]
			parts = [f"{k}={v['count']}({v['rate']:.2%})" for k, v in labels.items()
			         if isinstance(v, dict) and "count" in v]
			print("   标签: " + ", ".join(parts))
		print(f"   年龄: n={split_report['age']['count']} min={split_report['age']['min']} "
		      f"max={split_report['age']['max']} mean={split_report['age']['mean']} "
		      f"缺失={split_report['age']['missing_count']} "
		      f"可疑={split_report['age']['implausible_count']}")

		split_report["decode"] = audit_decode(
			img_dir, rows, disk, split, args.decode_sample, args.seed,
			args.full_decode, errors)
		if "decoded" in split_report["decode"]:
			dec = split_report["decode"]
			print(f"   解码: {dec['decoded']} 张，失败 {dec['failed']}，"
			      f"耗时 {dec['elapsed_sec']}s，不同尺寸 {dec['distinct_sizes']}")
		report["splits"][split] = split_report

	if args.hash_check:
		print("\n[hash] 全量 MD5 检查 ...", flush=True)
		report["duplicate_check"] = hash_duplicates(data_root, split_rows, errors, warnings)

	if not args.no_montage and PIL_AVAILABLE and all(s in disk_by_split for s in SPLITS):
		print("\n[montage] 生成抽样可视化 ...", flush=True)
		montage_path = args.out_dir / "samples_grid.jpg"
		report["montage"] = build_montage(data_root, split_rows, disk_by_split,
		                                  montage_path, args.seed)

	report["warnings"] = warnings
	report["errors"] = errors
	report["verdict"] = "FAIL" if errors else ("WARN" if warnings else "PASS")
	json_path = args.out_dir / f"audit_{timestamp}.json"
	with json_path.open("w", encoding="utf-8") as f:
		json.dump(report, f, ensure_ascii=False, indent=2)

	print("\n" + "=" * 72)
	print(f"审计结论: {report['verdict']}")
	if warnings:
		print(f"\n[WARN] {len(warnings)} 条：")
		for item in warnings:
			print("  - " + item)
	if errors:
		print(f"\n[ERROR] {len(errors)} 条：")
		for item in errors:
			print("  - " + item)
	print(f"\n审计 JSON: {json_path}")
	if report.get("montage"):
		print(f"抽样图集 : {report['montage']}")
	print("=" * 72)
	return 1 if errors else 0


if __name__ == "__main__":
	sys.exit(main())
