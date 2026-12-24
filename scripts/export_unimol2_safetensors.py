"""Export Uni-Mol2 (84M) checkpoint (`dptech/Uni-Mol2`) to float32 safetensors."""

import argparse
from pathlib import Path
import torch
from safetensors.torch import save_file


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--src",
        type=Path,
        default=Path.home() / ".cache/zcfm/unimol2/checkpoint_84m.pt",
    )
    p.add_argument(
        "--dst",
        type=Path,
        default=Path.home() / ".cache/zcfm/safetensors/unimol2.safetensors",
    )
    args = p.parse_args()

    ck = torch.load(args.src, map_location="cpu", weights_only=False)
    sd = ck["model"] if "model" in ck else ck

    keep_prefixes = (
        "embed_tokens.",
        "atom_feature.",
        "edge_feature.",
        "se3_invariant_kernel.",
        "encoder.",
    )
    tensors: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not k.startswith(keep_prefixes):
            continue
        tensors[k] = v.detach().float().contiguous()

    # Read actual dimensions from weights
    embed_dim = int(tensors["encoder.layer_norm.weight"].shape[0])
    pair_dim = int(tensors["encoder.pair_layer_norm.weight"].shape[0])
    pair_hidden = int(tensors["encoder.layers.0.pair_tri_mul.layer_norm_out.weight"].shape[0])
    ffn_dim = int(tensors["encoder.layers.0.ffn.linear_1.weight"].shape[0])
    num_heads = int(tensors["encoder.layers.0.self_attn.linear_bias.bias"].shape[0])
    num_kernels = int(tensors["se3_invariant_kernel.gaussian.mean"].shape[0])
    num_layers = sum(1 for k in tensors if k.endswith(".self_attn_layer_norm.weight"))

    # Note: GaussianKernel std = std_width * (mean[1] - mean[0]); std_width = 1.0
    means = tensors["se3_invariant_kernel.gaussian.mean"]
    g_std = float((means[1] - means[0]).item())

    meta = {
        "model": "unimol2-84m",
        "embed_dim": str(embed_dim),
        "pair_dim": str(pair_dim),
        "pair_hidden_dim": str(pair_hidden),
        "ffn_dim": str(ffn_dim),
        "num_heads": str(num_heads),
        "num_layers": str(num_layers),
        "num_kernels": str(num_kernels),
        "gaussian_std": f"{g_std:.9f}",
    }

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.dst), metadata=meta)
    print(f"Exported {len(tensors)} tensors ({args.dst.stat().st_size / 1e6:.2f} MB) -> {args.dst}")
    print("  metadata:", meta)


if __name__ == "__main__":
    main()
