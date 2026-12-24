"""Oracle verification: zcfm MoLFormer-XL-both-10pct vs HF PyTorch (deterministic feature map)."""

from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def metrics(ref: np.ndarray, got: np.ndarray) -> tuple[float, float, float]:
    diff = np.abs(ref - got)
    max_abs = float(diff.max())
    rmse = float(np.sqrt(np.mean((ref - got) ** 2)))
    cos = float(
        np.mean(
            np.sum(ref * got, axis=1)
            / (np.linalg.norm(ref, axis=1) * np.linalg.norm(got, axis=1) + 1e-12)
        )
    )
    return max_abs, rmse, cos


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    smi_path = repo / "tests/oracle_smiles.txt"
    smiles = [s.strip() for s in smi_path.read_text().splitlines() if s.strip()]
    src_dir = Path.home() / ".cache/zcfm/molformer"
    zcfm_bin = repo / "zig-out/bin/zcfm"

    tok = AutoTokenizer.from_pretrained(str(src_dir), trust_remote_code=True)
    model = AutoModel.from_pretrained(str(src_dir), trust_remote_code=True, deterministic_eval=True).eval()
    # Explicitly force deterministic orthogonal random feature map on every layer.
    for layer in model.encoder.layer:
        layer.attention.self.feature_map.deterministic = True

    refs = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in smiles:
            enc = tok(s, return_tensors="pt", add_special_tokens=True)
            out = model(**enc)
            refs.append(out.pooler_output[0].numpy().astype(np.float32))
    pt_ms = (time.perf_counter() - t0) * 1000.0
    ref = np.stack(refs)

    with tempfile.TemporaryDirectory() as td:
        for flag in ("--cpu", "--gpu"):
            out_npy = Path(td) / f"mf_{flag[2:]}.npy"
            res = subprocess.run(
                [str(zcfm_bin), "encode", "--model", "molformer", "--input", str(smi_path), "--out", str(out_npy), "--pool", "mean", flag],
                capture_output=True,
                text=True,
                check=True,
            )
            got = np.load(out_npy)
            max_abs, rmse, cos = metrics(ref, got)
            print(f"molformer {flag} | max_abs={max_abs:.3e} rmse={rmse:.3e} cos={cos:.8f} | {res.stderr.strip()}")
            assert max_abs < 1e-4 and cos > 0.99999

    print(f"PyTorch CPU reference time: {pt_ms:.1f} ms")


if __name__ == "__main__":
    main()
