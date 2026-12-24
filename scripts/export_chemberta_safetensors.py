"""Export ChemBERTa-77M-MTR PyTorch weights (+ vocab) to SafeTensors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def export_chemberta(src_dir: Path, dst: Path) -> None:
    cfg = json.loads((src_dir / "config.json").read_text())
    sd = torch.load(src_dir / "pytorch_model.bin", map_location="cpu", weights_only=False)
    tok = json.loads((src_dir / "tokenizer.json").read_text())

    tensors: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("roberta."):
            if k.endswith("position_ids"):
                continue
            tensors[k] = v.detach().to(torch.float32).contiguous()
        elif k.startswith("regression.") or k in ("norm_mean", "norm_std"):
            tensors[k] = v.detach().to(torch.float32).contiguous()

    # Pack vocab ordered by id as newline-separated string for self-contained loading if desired.
    vocab = tok["model"]["vocab"]
    max_id = max(vocab.values())
    inv = [""] * (max_id + 1)
    for token, idx in vocab.items():
        inv[idx] = token

    metadata = {
        "model": "chemberta",
        "hidden_size": str(cfg["hidden_size"]),
        "num_hidden_layers": str(cfg["num_hidden_layers"]),
        "num_attention_heads": str(cfg["num_attention_heads"]),
        "intermediate_size": str(cfg["intermediate_size"]),
        "max_position_embeddings": str(cfg["max_position_embeddings"]),
        "layer_norm_eps": str(cfg["layer_norm_eps"]),
        "vocab_size": str(cfg["vocab_size"]),
        "pad_token_id": str(cfg["pad_token_id"]),
        "cls_token_id": str(vocab["[CLS]"]),
        "sep_token_id": str(vocab["[SEP]"]),
        "unk_token_id": str(vocab["[UNK]"]),
        "tok_pad_id": str(vocab["[PAD]"]),
        "num_mtr_tasks": str(tensors["norm_mean"].shape[0]) if "norm_mean" in tensors else "0",
        "vocab_json": json.dumps(inv, separators=(",", ":")),
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(dst), metadata=metadata)
    print(f"Exported {len(tensors)} tensors -> {dst} ({dst.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src-dir", type=Path, default=Path.home() / ".cache/zcfm/chemberta")
    p.add_argument("--dst", type=Path, default=Path.home() / ".cache/zcfm/safetensors/chemberta.safetensors")
    args = p.parse_args()
    export_chemberta(args.src_dir, args.dst)


if __name__ == "__main__":
    main()
