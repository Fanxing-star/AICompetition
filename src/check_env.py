#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
阶段 A/C：CUDA 可用性检查 + ResNet-50 显存/速度基准（不训练、不读数据）

用途：在正式训练前确定 batch size 与输入分辨率，避免盲目开训导致 OOM。
输出：终端表格 + logs/env/env_<时间戳>.json

用法（项目根目录 E:\\AICompetition）：
  .\\.venv\\Scripts\\python.exe src\\check_env.py
  .\\.venv\\Scripts\\python.exe src\\check_env.py --weights
  .\\.venv\\Scripts\\python.exe src\\check_env.py --resolutions 384 512 --batch-sizes 8 16 24
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
	parser = argparse.ArgumentParser(description="CUDA 环境与 ResNet-50 基准")
	parser.add_argument("--weights", action="store_true",
	                    help="加载并缓存 torchvision ImageNet 预训练权重")
	parser.add_argument("--resolutions", type=int, nargs="+", default=[384, 512])
	parser.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 16, 24])
	parser.add_argument("--warmup", type=int, default=3)
	parser.add_argument("--steps", type=int, default=5)
	parser.add_argument("--infer-iters", type=int, default=100)
	parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "logs" / "env")
	return parser.parse_args()


def build_model(pretrained: bool):
	from torchvision.models import ResNet50_Weights, resnet50
	weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
	model = resnet50(weights=weights)
	model.fc = nn.Linear(model.fc.in_features, 2)
	return model


def gb(num_bytes: float) -> float:
	return round(num_bytes / 1e9, 2)


def clean_cuda():
	gc.collect()
	torch.cuda.empty_cache()
	torch.cuda.reset_peak_memory_stats()


def bench_train(res: int, batch_size: int, warmup: int, steps: int):
	"""单次前向+反向（不含 optimizer.step），用于估算显存与步时。"""
	clean_cuda()
	model = build_model(False).cuda().train()
	criterion = nn.CrossEntropyLoss()
	x = torch.randn(batch_size, 3, res, res, device="cuda")
	y = torch.randint(0, 2, (batch_size,), device="cuda")
	timings = []
	for i in range(warmup + steps):
		model.zero_grad(set_to_none=True)
		torch.cuda.synchronize()
		start = time.perf_counter()
		logits = model(x)
		loss = criterion(logits, y)
		loss.backward()
		torch.cuda.synchronize()
		if i >= warmup:
			timings.append((time.perf_counter() - start) * 1000)
	result = {
		"res": res,
		"batch_size": batch_size,
		"mode": "train_fp32",
		"step_ms_mean": round(statistics.fmean(timings), 2),
		"peak_alloc_gb": gb(torch.cuda.max_memory_allocated()),
		"peak_reserved_gb": gb(torch.cuda.max_memory_reserved()),
		"loss_last": round(float(loss.detach().cpu()), 4),
		"status": "ok",
	}
	del model, x, y, logits, loss, criterion
	clean_cuda()
	return result


def bench_infer(res: int, iters: int):
	clean_cuda()
	model = build_model(False).cuda().eval()
	x = torch.randn(1, 3, res, res, device="cuda")
	with torch.inference_mode():
		for _ in range(10):
			model(x)
		torch.cuda.synchronize()
		timings = []
		for _ in range(iters):
			start = time.perf_counter()
			model(x)
			torch.cuda.synchronize()
			timings.append((time.perf_counter() - start) * 1000)
	result = {
		"res": res,
		"batch_size": 1,
		"mode": "infer_fp32",
		"latency_ms_mean": round(statistics.fmean(timings), 2),
		"latency_ms_p95": round(sorted(timings)[int(0.95 * len(timings)) - 1], 2),
		"latency_ms_min": round(min(timings), 2),
		"peak_alloc_gb": gb(torch.cuda.max_memory_allocated()),
		"peak_reserved_gb": gb(torch.cuda.max_memory_reserved()),
		"status": "ok",
	}
	del model, x
	clean_cuda()
	return result


def main():
	args = parse_args()
	args.out_dir.mkdir(parents=True, exist_ok=True)
	timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
	report = {"timestamp": timestamp, "argv": sys.argv}

	print("=" * 72)
	print(f"Python      : {sys.version.split()[0]} ({sys.executable})")
	print(f"PyTorch     : {torch.__version__}")
	print(f"torch CUDA  : {torch.version.cuda}")
	print(f"cuDNN       : {torch.backends.cudnn.version()}")
	if not torch.cuda.is_available():
		print("[FAIL] torch.cuda.is_available() = False，停止。")
		report["cuda_available"] = False
		with (args.out_dir / f"env_{timestamp}.json").open("w", encoding="utf-8") as f:
			json.dump(report, f, ensure_ascii=False, indent=2)
		return 3

	props = torch.cuda.get_device_properties(0)
	print(f"GPU         : {props.name}")
	print(f"capability  : {props.major}.{props.minor}")
	print(f"总显存      : {gb(props.total_memory)} GB")
	print(f"bf16 支持   : {torch.cuda.is_bf16_supported()}")
	report["cuda_available"] = True
	report["device"] = {
		"name": props.name,
		"capability": f"{props.major}.{props.minor}",
		"total_memory_gb": gb(props.total_memory),
		"torch_version": str(torch.__version__),
		"cuda_version": torch.version.cuda,
		"cudnn_version": torch.backends.cudnn.version(),
		"bf16_supported": bool(torch.cuda.is_bf16_supported()),
	}

	# 1) 真实 GPU 运算校验
	a = torch.randn(1024, 1024, device="cuda")
	b = torch.randn(1024, 1024, device="cuda")
	c = a @ b
	torch.cuda.synchronize()
	print(f"matmul 校验 : c[0,0]={c[0, 0].item():.6f}  (非 NaN 即正常)")
	del a, b, c
	clean_cuda()

	# 2) 可选：验证预训练权重可下载（只加载一次，之后走本地缓存）
	if args.weights:
		from torchvision.models import ResNet50_Weights
		weights = ResNet50_Weights.IMAGENET1K_V1
		print(f"[weights] url = {weights.url}")
		print("[weights] 正在加载/下载 ImageNet 权重 ...")
		start = time.perf_counter()
		model = build_model(True)
		elapsed = time.perf_counter() - start
		print(f"[weights] 加载成功，耗时 {elapsed:.1f}s；参数量 "
		      f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
		report["weights"] = {"url": weights.url, "load_sec": round(elapsed, 1)}
		del model
		clean_cuda()

	torch.backends.cudnn.benchmark = True
	torch.manual_seed(0)

	# 3) 训练显存/步时
	train_results = []
	print("\n[训练前向+反向基准]  (不含 optimizer.step)")
	print(f"{'res':>5} {'bs':>4} {'step_ms':>9} {'peak_alloc':>11} {'peak_rsv':>9}  status")
	for res in args.resolutions:
		for batch_size in args.batch_sizes:
			try:
				item = bench_train(res, batch_size, args.warmup, args.steps)
			except torch.cuda.OutOfMemoryError:
				clean_cuda()
				item = {"res": res, "batch_size": batch_size, "mode": "train_fp32",
				        "status": "OOM"}
			except RuntimeError as exc:
				clean_cuda()
				if "out of memory" not in str(exc).lower():
					raise
				item = {"res": res, "batch_size": batch_size, "mode": "train_fp32",
				        "status": "OOM"}
			train_results.append(item)
			if item["status"] == "ok":
				print(f"{res:>5} {batch_size:>4} {item['step_ms_mean']:>9} "
				      f"{item['peak_alloc_gb']:>11} {item['peak_reserved_gb']:>9}  ok")
			else:
				print(f"{res:>5} {batch_size:>4} {'-':>9} {'-':>11} {'-':>9}  OOM")
	report["train"] = train_results

	# 4) 单图推理延迟（仅模型前向，不含读图/预处理）
	infer_results = []
	print("\n[单图推理延迟]  (batch=1，仅 GPU 前向，不含读图与预处理)")
	print(f"{'res':>5} {'mean_ms':>8} {'p95_ms':>7} {'min_ms':>7} {'peak_alloc':>11}")
	for res in args.resolutions:
		item = bench_infer(res, args.infer_iters)
		infer_results.append(item)
		print(f"{res:>5} {item['latency_ms_mean']:>8} {item['latency_ms_p95']:>7} "
		      f"{item['latency_ms_min']:>7} {item['peak_alloc_gb']:>11}")
	report["infer"] = infer_results

	json_path = args.out_dir / f"env_{timestamp}.json"
	with json_path.open("w", encoding="utf-8") as f:
		json.dump(report, f, ensure_ascii=False, indent=2)

	print("\n" + "=" * 72)
	print(f"环境基准 JSON: {json_path}")
	print("注意：官方 100ms 上限是端到端（读图+预处理+推理+写出），此处只是 GPU 前向。")
	print("=" * 72)
	return 0


if __name__ == "__main__":
	sys.exit(main())
