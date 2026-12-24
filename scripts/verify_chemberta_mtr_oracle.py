"""Oracle verification: zcfm predict --model chemberta-mtr (199 tasks) vs HuggingFace PyTorch."""

from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer


def metrics(ref: np.ndarray, got: np.ndarray) -> tuple[float, float, float, float]:
    diff = np.abs(ref - got)
    max_abs = float(diff.max())
    rel_max = float(max_abs / (np.max(np.abs(ref)) + 1e-12))
    rmse = float(np.sqrt(np.mean((ref - got) ** 2)))
    cos = float(
        np.mean(
            np.sum(ref * got, axis=1)
            / (np.linalg.norm(ref, axis=1) * np.linalg.norm(got, axis=1) + 1e-12)
        )
    )
    return max_abs, rel_max, rmse, cos


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    smi_path = repo / "tests/oracle_smiles.txt"
    smiles = [s.strip() for s in smi_path.read_text().splitlines() if s.strip()]
    src_dir = Path.home() / ".cache/zcfm/chemberta"
    zcfm_bin = repo / "zig-out/bin/zcfm"

    tok = AutoTokenizer.from_pretrained(str(src_dir))
    cfg = AutoConfig.from_pretrained(str(src_dir))
    model = AutoModel.from_config(cfg)
    raw_sd = torch.load(src_dir / "pytorch_model.bin", map_location="cpu", weights_only=False)
    rob_sd = {k[len("roberta."):]: v for k, v in raw_sd.items() if k.startswith("roberta.")}
    model.load_state_dict(rob_sd, strict=False)
    model.eval()

    # NOTE: DeepChem/ChemBERTa-77M-MTR replaces 7 zero entries in config.json's norm_std with 1.0
    # inside the checkpoint state_dict buffers (`norm_mean`, `norm_std`). Match the exact checkpoint.
    norm_mean = raw_sd["norm_mean"].float().numpy()
    norm_std = raw_sd["norm_std"].float().numpy()
    dw = raw_sd["regression.dense.weight"].float()
    db = raw_sd["regression.dense.bias"].float()
    ow = raw_sd["regression.out_proj.weight"].float()
    ob = raw_sd["regression.out_proj.bias"].float()

    refs = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in smiles:
            enc = tok(s, return_tensors="pt", add_special_tokens=True)
            cls = model(**enc).last_hidden_state[0, 0]
            h = torch.relu(cls @ dw.T + db)
            y = (h @ ow.T + ob).numpy().astype(np.float32)
            refs.append(y * norm_std + norm_mean)
    pt_ms = (time.perf_counter() - t0) * 1000.0
    ref = np.stack(refs)

    with tempfile.TemporaryDirectory() as td:
        for flag in ("--cpu", "--gpu"):
            out_npy = Path(td) / f"cb_mtr_{flag[2:]}.npy"
            res = subprocess.run(
                [
                    str(zcfm_bin),
                    "predict",
                    "--model",
                    "chemberta-mtr",
                    "--input",
                    str(smi_path),
                    "--out",
                    str(out_npy),
                    flag,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            got = np.load(out_npy)
            assert got.shape == ref.shape, f"shape mismatch: {got.shape} vs {ref.shape}"
            max_abs, rel_max, rmse, cos = metrics(ref, got)
            print(
                f"chemberta-mtr {flag} | shape={got.shape} max_abs={max_abs:.3e} "
                f"rel_max={rel_max:.3e} rmse={rmse:.3e} cos={cos:.8f} | {res.stderr.strip()}"
            )
            assert max_abs < 1e-4 or rel_max < 1e-6, f"parity fail: max_abs={max_abs}, rel_max={rel_max}"
            assert cos > 0.99999, f"cos fail: {cos}"

    print(f"PyTorch CPU reference time: {pt_ms:.1f} ms")


if __name__ == "__main__":
    main()
