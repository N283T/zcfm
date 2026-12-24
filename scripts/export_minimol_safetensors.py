"""Export MiniMol (graphcore-research/minimol) checkpoint to float32 safetensors.

Bakes the MuReadout `width_mult` (= 2.0 from base_shape.yaml: 336 / 168) directly
into each virtual-node `node_projection.weight` so inference uses standard linear layers.
"""

import argparse
from pathlib import Path
import torch
from safetensors.torch import save_file


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--src",
        type=Path,
        default=Path.home() / ".cache/zcfm/minimol/state_dict.pth",
    )
    p.add_argument(
        "--dst",
        type=Path,
        default=Path.home() / ".cache/zcfm/safetensors/minimol.safetensors",
    )
    p.add_argument("--vn-width-mult", type=float, default=2.0)
    args = p.parse_args()

    sd = torch.load(args.src, map_location="cpu", weights_only=False)
    keep_prefixes = (
        "model.encoder_manager.pe_encoders.",
        "model.pre_nn.",
        "model.pre_nn_edges.",
        "model.gnn.",
    )
    tensors: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not k.startswith(keep_prefixes):
            continue
        t = v.detach().float().contiguous()
        # Bake MuReadout scaling: forward(x) = linear(x / width_mult) = (x @ (W/width_mult)^T) + b
        if "virtual_node_layers." in k and k.endswith(".node_projection.weight"):
            t = (t / args.vn_width_mult).contiguous()
        short_k = k[len("model."):]
        tensors[short_k] = t

    meta = {
        "model": "minimol",
        "num_layers": "16",
        "node_in_dim": "117",
        "edge_in_dim": "13",
        "pe_dim": "32",
        "node_hid_dim": "336",
        "edge_hid_dim": "168",
        "out_dim": "512",
        "lap_num_pos": "8",
        "rw_ksteps": "16",
        "vn_width_mult_baked": str(args.vn_width_mult),
    }

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.dst), metadata=meta)
    print(f"Exported {len(tensors)} tensors ({args.dst.stat().st_size / 1e6:.2f} MB) -> {args.dst}")


if __name__ == "__main__":
    main()
