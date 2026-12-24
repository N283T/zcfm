"""Export MoLFormer-XL-both-10pct weights (with deterministic feature_map.weight) to SafeTensors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def export_molformer(src_dir: Path, dst: Path) -> None:
    cfg = json.loads((src_dir / "config.json").read_text())
    tok = json.loads((src_dir / "tokenizer.json").read_text())

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(src_dir / "model.safetensors"), framework="pt") as f:
        for k in f.keys():
            if not k.startswith("molformer."):
                continue
            tensors[k] = f.get_tensor(k).detach().to(torch.float32).contiguous()

    # Check that deterministic orthogonal random feature weights are present in the checkpoint.
    n_layers = int(cfg["num_hidden_layers"])
    for li in range(n_layers):
        fk = f"molformer.encoder.layer.{li}.attention.self.feature_map.weight"
        if fk not in tensors:
            raise KeyError(f"Missing {fk} in checkpoint")

    vocab = tok["model"]["vocab"]
    max_id = max(vocab.values())
    inv = [""] * (max_id + 1)
    for token, idx in vocab.items():
        inv[idx] = token

    metadata = {
        "model": "molformer",
        "hidden_size": str(cfg["hidden_size"]),
        "num_hidden_layers": str(cfg["num_hidden_layers"]),
        "num_attention_heads": str(cfg["num_attention_heads"]),
        "intermediate_size": str(cfg["intermediate_size"]),
        "max_position_embeddings": str(cfg["max_position_embeddings"]),
        "layer_norm_eps": str(cfg["layer_norm_eps"]),
        "linear_attention_eps": str(cfg["linear_attention_eps"]),
        "num_random_features": str(cfg["num_random_features"]),
        "vocab_size": str(cfg["vocab_size"]),
        "bos_token_id": str(vocab["<bos>"]),
        "eos_token_id": str(vocab["<eos>"]),
        "pad_token_id": str(vocab["<pad>"]),
        "unk_token_id": str(vocab["<unk>"]),
        "deterministic_eval_note": "exported checkpoint feature_map.weight; HF config defaults deterministic_eval=false",
        "vocab_json": json.dumps(inv, separators=(",", ":")),
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(dst), metadata=metadata)
    print(f"Exported {len(tensors)} tensors -> {dst} ({dst.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src-dir", type=Path, default=Path.home() / ".cache/zcfm/molformer")
    p.add_argument("--dst", type=Path, default=Path.home() / ".cache/zcfm/safetensors/molformer.safetensors")
    args = p.parse_args()
    export_molformer(args.src_dir, args.dst)


if __name__ == "__main__":
    main()
