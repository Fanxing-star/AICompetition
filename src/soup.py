"""模型权重平均（model soup）：把多个同架构 checkpoint 的参数取均值。

用于零推理成本试验：平均后的模型与原成员推理开销相同，不增加视图数。
用法：
  python src/soup.py --ckpts runs/A/best_auroc.pt runs/B/best_auroc.pt \
      --out logs/soup/soup_A_B.pt --exp-id SOUP-A-B
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpts", nargs="+", required=True)
    parser.add_argument("--weights", type=str, default="", help="逗号分隔，缺省等权")
    parser.add_argument("--out", required=True)
    parser.add_argument("--exp-id", type=str, default="")
    args = parser.parse_args()

    ckpts = [torch.load(c, map_location="cpu", weights_only=False) for c in args.ckpts]
    def norm(inf: dict) -> tuple:
        return (
            str(inf.get("arch", "resnet50")),
            int(inf["image_size"]),
            int(inf["num_classes"]),
            bool(inf.get("fov_crop", False)),
        )

    inf0 = ckpts[0]["inference_config"]
    key0 = norm(inf0)
    for c in ckpts[1:]:
        if norm(c["inference_config"]) != key0:
            raise SystemExit(f"配置不一致: {norm(c['inference_config'])} vs {key0}")

    if args.weights:
        w = [float(x) for x in args.weights.split(",")]
        if len(w) != len(ckpts):
            raise SystemExit("weights 数量必须与 ckpts 一致")
        total = sum(w)
        w = [x / total for x in w]
    else:
        w = [1.0 / len(ckpts)] * len(ckpts)

    keys = set(ckpts[0]["model"].keys())
    for c in ckpts[1:]:
        if set(c["model"].keys()) != keys:
            raise SystemExit("state_dict 键集合不一致，无法平均")

    fused = {}
    for k in keys:
        v0 = ckpts[0]["model"][k]
        if not torch.is_floating_point(v0):
            fused[k] = v0.clone()
            continue
        acc = torch.zeros_like(v0, dtype=torch.float64)
        for c, wi in zip(ckpts, w):
            acc += c["model"][k].to(torch.float64) * wi
        fused[k] = acc.to(v0.dtype)

    payload = {
        "model": fused,
        "inference_config": inf0,
        "exp_id": args.exp_id,
        "epoch": None,
        "metrics": {},
        "soup_from": [str(Path(c).resolve()) for c in args.ckpts],
        "soup_weights": w,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"soup saved: {out_path}  ({out_path.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"members   : {len(ckpts)}  weights={w}")
    print(f"arch/size : {inf0.get('arch')} / {inf0.get('image_size')}")


if __name__ == "__main__":
    main()
