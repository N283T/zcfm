"""Export Monroe GRIT encoder weights (+ periodic table constants) to SafeTensors."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file


def export_monroe(src_dir: Path, dst: Path) -> None:
    cfg = json.loads((src_dir / "config.json").read_text())
    enc_cfg = cfg["encoder"]
    raw_sd = torch.load(src_dir / "weights.pt", map_location="cpu", weights_only=False)

    tensors: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        clean_k = k.replace("._orig_mod.", ".")
        if not clean_k.startswith("encoder."):
            continue
        if clean_k.endswith("num_batches_tracked"):
            continue
        tensors[clean_k] = v.detach().to(torch.float32).contiguous()

    metadata = {
        "model": "monroe",
        "hidden_dim": str(enc_cfg["hidden_dim"]),
        "num_layers": str(enc_cfg["num_layers"]),
        "num_heads": str(enc_cfg["num_heads"]),
        "emb_dim": str(enc_cfg["emb_dim"]),
        "walk_len": str(enc_cfg["walk_len"]),
        "rbf_dim": str(enc_cfg["rbf_dim"]),
        "use_stereo_edges": "true" if enc_cfg.get("use_stereo_edges", True) else "false",
        "zero_vn_edge_rbf": "true" if enc_cfg.get("zero_vn_edge_rbf", False) else "false",
        "clamp": "5.0",
        "bn_eps": "1e-5",
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(dst), metadata=metadata)
    print(f"Exported {len(tensors)} tensors -> {dst} ({dst.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src-dir", type=Path, default=Path.home() / ".cache/zcfm/monroe")
    p.add_argument("--dst", type=Path, default=Path.home() / ".cache/zcfm/safetensors/monroe.safetensors")
    args = p.parse_args()
    export_monroe(args.src_dir, args.dst)


if __name__ == "__main__":
    main()
