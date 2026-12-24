"""Oracle verification: zmol ChemBERTa-77M-MTR vs HuggingFace PyTorch."""

from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer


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
    src_dir = Path.home() / ".cache/zmol/chemberta"
    zmol_bin = repo / "zig-out/bin/zmol"

    tok = AutoTokenizer.from_pretrained(str(src_dir))
    cfg = AutoConfig.from_pretrained(str(src_dir))
    model = AutoModel.from_config(cfg)
    raw_sd = torch.load(src_dir / "pytorch_model.bin", map_location="cpu", weights_only=False)
    rob_sd = {k[len("roberta."):]: v for k, v in raw_sd.items() if k.startswith("roberta.")}
    model.load_state_dict(rob_sd, strict=False)
    model.eval()

    refs_mean, refs_cls = [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in smiles:
            enc = tok(s, return_tensors="pt", add_special_tokens=True)
            h = model(**enc).last_hidden_state[0].numpy().astype(np.float32)
            refs_mean.append(h.mean(axis=0))
            refs_cls.append(h[0])
    pt_ms = (time.perf_counter() - t0) * 1000.0
    ref_mean = np.stack(refs_mean)
    ref_cls = np.stack(refs_cls)

    with tempfile.TemporaryDirectory() as td:
        for flag in ("--cpu", "--gpu"):
            out_npy = Path(td) / f"cb_{flag[2:]}.npy"
            res = subprocess.run(
                [str(zmol_bin), "encode", "--model", "chemberta", "--input", str(smi_path), "--out", str(out_npy), "--pool", "mean", flag],
                capture_output=True,
                text=True,
                check=True,
            )
            got = np.load(out_npy)
            max_abs, rmse, cos = metrics(ref_mean, got)
            print(f"chemberta mean {flag} | max_abs={max_abs:.3e} rmse={rmse:.3e} cos={cos:.8f} | {res.stderr.strip()}")
            assert max_abs < 1e-4 and cos > 0.99999

        out_cls = Path(td) / "cb_cls.npy"
        subprocess.run(
            [str(zmol_bin), "encode", "--model", "chemberta", "--input", str(smi_path), "--out", str(out_cls), "--pool", "cls", "--cpu"],
            capture_output=True,
            text=True,
            check=True,
        )
        m_c, r_c, c_c = metrics(ref_cls, np.load(out_cls))
        print(f"chemberta cls  --cpu | max_abs={m_c:.3e} rmse={r_c:.3e} cos={c_c:.8f}")
        assert m_c < 1e-4 and c_c > 0.99999

    print(f"PyTorch CPU reference time: {pt_ms:.1f} ms")


if __name__ == "__main__":
    main()
