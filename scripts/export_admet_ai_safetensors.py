"""Export ADMET-AI v2 (swansonk14/admet_ai) 10-model Chemprop v2 ensemble to safetensors.

Exports:
  - 5 classification models (31 TDC binary endpoints, NormAggregation(100), ReLU, sigmoid)
  - 5 regression models (10 TDC endpoints, NormAggregation(100), ReLU, UnscaleTransform)
"""

import argparse
import json
from pathlib import Path
import torch
from safetensors.torch import save_file


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src-dir", type=Path, default=Path.home() / ".cache/zcfm/admet_ai")
    p.add_argument(
        "--dst",
        type=Path,
        default=Path.home() / ".cache/zcfm/safetensors/admet-ai.safetensors",
    )
    args = p.parse_args()

    tensors: dict[str, torch.Tensor] = {}
    clf_cols: list[str] = []
    reg_cols: list[str] = []

    for sub, prefix, is_reg in [
        ("admet_classification", "clf", False),
        ("admet_regression", "reg", True),
    ]:
        for k in range(5):
            ck = torch.load(args.src_dir / sub / f"model_{k}.pt", map_location="cpu", weights_only=False)
            if k == 0:
                cols = list(ck["output_columns"])
                if is_reg:
                    reg_cols = cols
                else:
                    clf_cols = cols
            sd = ck["state_dict"]
            mp_p = f"{prefix}.{k}"
            tensors[f"{mp_p}.W_i.weight"] = sd["message_passing.W_i.weight"].detach().float().contiguous()
            tensors[f"{mp_p}.W_h.weight"] = sd["message_passing.W_h.weight"].detach().float().contiguous()
            tensors[f"{mp_p}.W_o.weight"] = sd["message_passing.W_o.weight"].detach().float().contiguous()
            tensors[f"{mp_p}.W_o.bias"] = sd["message_passing.W_o.bias"].detach().float().contiguous()
            tensors[f"{mp_p}.ffn0.weight"] = sd["predictor.ffn.0.0.weight"].detach().float().contiguous()
            tensors[f"{mp_p}.ffn0.bias"] = sd["predictor.ffn.0.0.bias"].detach().float().contiguous()
            tensors[f"{mp_p}.ffn1.weight"] = sd["predictor.ffn.1.2.weight"].detach().float().contiguous()
            tensors[f"{mp_p}.ffn1.bias"] = sd["predictor.ffn.1.2.bias"].detach().float().contiguous()
            if is_reg:
                tensors[f"{mp_p}.mean"] = sd["predictor.output_transform.mean"].detach().float().reshape(-1).contiguous()
                tensors[f"{mp_p}.scale"] = sd["predictor.output_transform.scale"].detach().float().reshape(-1).contiguous()

    meta = {
        "model": "admet-ai-v2",
        "d_v": "72",
        "d_e": "14",
        "d_h": "300",
        "depth": "3",
        "n_clf_models": "5",
        "n_reg_models": "5",
        "n_clf_tasks": str(len(clf_cols)),
        "n_reg_tasks": str(len(reg_cols)),
        "clf_cols_json": json.dumps(clf_cols),
        "reg_cols_json": json.dumps(reg_cols),
    }

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.dst), metadata=meta)
    print(f"Exported {len(tensors)} tensors ({args.dst.stat().st_size / 1e6:.2f} MB) -> {args.dst}")
    print(f"  clf tasks: {len(clf_cols)}, reg tasks: {len(reg_cols)}")


if __name__ == "__main__":
    main()
