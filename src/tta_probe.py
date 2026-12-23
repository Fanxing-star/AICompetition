"""S1：固定光度 TTA 探针（不训练，只对现有 checkpoint 做多视图推理）。

预注册变换：gamma=0.8；brightness=1.1 后 contrast=1.1（均作用在 [0,1] 像素上）。
用法：
  python src/tta_probe.py --ckpt runs/EXP-09.../best_auroc.pt \
      --views none,hflip,vflip,hvflip,gamma,gamma_hflip --out logs/s1/exp09_photo.csv
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import functional as TF

from config import IMAGENET_MEAN, IMAGENET_STD, VALID_CSV, VALID_DIR
from dataset import GlaucomaDataset
from ensemble import metrics
from model import build_model


def gamma_map(x: torch.Tensor, gamma: float) -> torch.Tensor:
    return x.clamp_min(1e-6).pow(gamma)


def bc_map(x: torch.Tensor, brightness: float, contrast: float) -> torch.Tensor:
    y = (x * brightness).clamp(0.0, 1.0)
    y = ((y - 0.5) * contrast + 0.5).clamp(0.0, 1.0)
    return y


def make_view(x: torch.Tensor, name: str, gamma: float, brightness: float, contrast: float):
    if name == "none":
        return x
    if name == "hflip":
        return TF.hflip(x)
    if name == "vflip":
        return TF.vflip(x)
    if name == "hvflip":
        return TF.vflip(TF.hflip(x))
    if name == "gamma":
        return gamma_map(x, gamma)
    if name == "gamma_hflip":
        return TF.hflip(gamma_map(x, gamma))
    if name == "bc":
        return bc_map(x, brightness, contrast)
    if name == "bc_hflip":
        return TF.hflip(bc_map(x, brightness, contrast))
    raise ValueError(f"未知视图: {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--views", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--gamma", type=float, default=0.8)
    parser.add_argument("--brightness", type=float, default=1.1)
    parser.add_argument("--contrast", type=float, default=1.1)
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    inf = ckpt["inference_config"]
    size = int(inf["image_size"])
    fov_crop = bool(inf.get("fov_crop", False))
    input_mode = str(inf.get("input_mode", "rgb"))

    ds = GlaucomaDataset(
        VALID_CSV, VALID_DIR, image_size=size, train=False,
        fov_crop=fov_crop, input_mode=input_mode,
    )
    ds.transform = transforms.ToTensor()
    if args.limit:
        ds.names = ds.names[: args.limit]
        ds.labels = ds.labels[: args.limit]
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True,
        persistent_workers=args.workers > 0,
    )

    device = torch.device("cuda")
    model = build_model(
        num_classes=int(inf["num_classes"]), pretrained=False,
        arch=str(inf.get("arch", "resnet50")), image_size=size,
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    view_names = [v.strip() for v in args.views.split(",") if v.strip()]
    probs = {v: [] for v in view_names}
    labels, names = [], []
    view_ms = {v: 0.0 for v in view_names}

    torch.backends.cudnn.benchmark = True
    with torch.inference_mode():
        for x, y, batch_names in loader:
            x = x.to(device, non_blocking=True)
            labels.append(y.numpy())
            names.extend(list(batch_names))
            for v in view_names:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                xv = (make_view(x, v, args.gamma, args.brightness, args.contrast) - mean) / std
                logit = model(xv)
                p = F.softmax(logit, dim=1)[:, 1]
                torch.cuda.synchronize()
                view_ms[v] += (time.perf_counter() - t0) * 1000
                probs[v].append(p.cpu().numpy())

    y = np.concatenate(labels)
    out = pd.DataFrame({"Image_name": names, "label": y})
    for v in view_names:
        out[f"prob_{v}"] = np.concatenate(probs[v])

    def pool(cols: list[str], name: str) -> None:
        if all(f"prob_{c}" in out.columns for c in cols):
            out[f"prob_{name}"] = out[[f"prob_{c}" for c in cols]].mean(axis=1)

    pool(["none", "hflip", "vflip", "hvflip"], "hv")
    pool(["none", "hflip", "gamma", "gamma_hflip"], "mix4")
    pool(["none", "bc"], "bc2")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8")
    n = len(out)
    print(f"ckpt {args.ckpt} | n={n} | views={view_names}")
    for v in view_names:
        print(f"  {v:12s} {view_ms[v] / n:6.3f} ms/img")
    for c in [c for c in out.columns if c.startswith("prob_")]:
        m = metrics(y, out[c].to_numpy(float))
        print(f"  {c:14s} AUROC={m['auroc']:.5f} AP={m['ap']:.5f}")
    print(f"out -> {args.out}")


if __name__ == "__main__":
    main()
