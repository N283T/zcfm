"""Export Uni-Mol mol_pre_no_h_220816.pt (+ mol.dict.txt) to SafeTensors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def export_unimol(src_pt: Path, dict_path: Path, dst: Path) -> None:
    ckpt = torch.load(src_pt, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if "model" in ckpt else ckpt
    dict_lines = [line.strip() for line in dict_path.read_text().splitlines() if line.strip()]

    keep_prefixes = ("embed_tokens.", "encoder.", "gbf.", "gbf_proj.")
    tensors: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not k.startswith(keep_prefixes):
            continue
        tensors[k] = v.detach().to(torch.float32).contiguous()

    n_layers = sum(1 for k in tensors if k.endswith(".self_attn.out_proj.bias") and k.startswith("encoder.layers."))
    embed_dim = int(tensors["embed_tokens.weight"].shape[1])
    ffn_dim = int(tensors["encoder.layers.0.fc1.weight"].shape[0])
    num_heads = int(tensors["gbf_proj.linear2.weight"].shape[0])
    num_kernels = int(tensors["gbf.means.weight"].shape[1])
    vocab_size = int(tensors["embed_tokens.weight"].shape[0])

    metadata = {
        "model": "unimol",
        "embed_dim": str(embed_dim),
        "ffn_embed_dim": str(ffn_dim),
        "num_layers": str(n_layers),
        "num_heads": str(num_heads),
        "num_kernels": str(num_kernels),
        "vocab_size": str(vocab_size),
        "pad_idx": "0",
        "cls_idx": "1",
        "sep_idx": "2",
        "unk_idx": "3",
        "dict_json": json.dumps(dict_lines, separators=(",", ":")),
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(dst), metadata=metadata)
    print(f"Exported {len(tensors)} tensors (layers={n_layers}, d={embed_dim}, h={num_heads}) -> {dst} ({dst.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=Path.home() / ".cache/zmol/unimol/mol_pre_no_h_220816.pt")
    p.add_argument("--dict", type=Path, default=Path.home() / ".cache/zmol/unimol/mol.dict.txt")
    p.add_argument("--dst", type=Path, default=Path.home() / ".cache/zmol/safetensors/unimol.safetensors")
    args = p.parse_args()
    export_unimol(args.src, args.dict, args.dst)


if __name__ == "__main__":
    main()
