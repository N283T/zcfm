"""Export Baby-CheMeleon / Baby-Omni PyTorch checkpoints to SafeTensors."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file


def export_baby_omni(src: Path, dst: Path) -> None:
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    spec = ckpt.get("arch_spec")
    if spec is None and "hyper_parameters" in ckpt:
        hp = ckpt["hyper_parameters"]
        spec = {
            "d_h": int(hp["d_h"]),
            "depth": int(hp["depth"]),
            "mp_type": "dmpnn",
            "agg_type": "mean",
            "activation": str(hp.get("activation", "relu")).lower(),
            "d_v": int(hp["d_v"]),
            "d_e": int(hp["d_e"]),
        }
    if spec is None:
        raise ValueError(f"Unrecognized Baby-CheMeleon checkpoint keys: {list(ckpt.keys())}")

    tensors: dict[str, torch.Tensor] = {}
    for k, v in ckpt["state_dict"].items():
        tensors[f"mp.{k}"] = v.detach().to(torch.float32).contiguous()
    for k, v in (ckpt.get("agg_state_dict") or {}).items():
        tensors[f"agg.{k}"] = v.detach().to(torch.float32).contiguous()

    mrl_dims = ckpt.get("mrl_dims", [spec["d_h"]])
    metadata = {
        "model": "baby-omni",
        "d_h": str(spec["d_h"]),
        "depth": str(spec["depth"]),
        "mp_type": str(spec["mp_type"]),
        "agg_type": str(spec["agg_type"]),
        "activation": str(spec["activation"]),
        "d_v": str(spec["d_v"]),
        "d_e": str(spec["d_e"]),
        "mrl_dims": ",".join(str(x) for x in mrl_dims),
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(dst), metadata=metadata)
    print(f"Exported {len(tensors)} tensors -> {dst} ({dst.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=Path.home() / ".cache/zcfm/baby-omni/baby-omni.pt")
    p.add_argument("--dst", type=Path, default=Path.home() / ".cache/zcfm/safetensors/baby-omni.safetensors")
    args = p.parse_args()
    export_baby_omni(args.src, args.dst)


if __name__ == "__main__":
    main()
