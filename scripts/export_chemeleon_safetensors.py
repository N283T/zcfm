"""Export CheMeleon (chemeleon_mp.pt) from Zenodo 15460715 to safetensors."""

import argparse
from pathlib import Path
import torch
from safetensors.torch import save_file


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--src",
        type=Path,
        default=Path.home() / ".cache/zcfm/chemeleon/chemeleon_mp.pt",
    )
    p.add_argument(
        "--dst",
        type=Path,
        default=Path.home() / ".cache/zcfm/safetensors/chemeleon.safetensors",
    )
    args = p.parse_args()

    ck = torch.load(args.src, map_location="cpu", weights_only=True)
    hp = ck["hyper_parameters"]
    sd = ck["state_dict"]

    tensors: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        # Match baby_omni.zig key naming ("mp." prefix).
        tensors[f"mp.{k}"] = v.detach().float().contiguous()

    meta = {
        "model": "chemeleon",
        "d_v": str(hp.get("d_v", 72)),
        "d_e": str(hp.get("d_e", 14)),
        "d_h": str(hp.get("d_h", 2048)),
        "depth": str(hp.get("depth", 6)),
        "mp_type": "dmpnn",
        "agg_type": "mean",
        "activation": str(hp.get("activation", "relu")).lower(),
    }

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.dst), metadata=meta)
    print(f"Exported {len(tensors)} tensors ({args.dst.stat().st_size / 1e6:.2f} MB) -> {args.dst}")
    print("  metadata:", meta)


if __name__ == "__main__":
    main()
