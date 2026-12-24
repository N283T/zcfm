"""Oracle verification: zcfm predict --model admet-ai (41 TDC endpoints) vs PyTorch Chemprop v2."""

from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from chemprop import data, featurizers, models, nn
from rdkit import Chem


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


def load_chemprop_model(ckpt_path: Path, is_reg: bool) -> tuple[models.MPNN, list[str]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    cols = list(ck["output_columns"])
    n_tasks = len(cols)

    mp = nn.BondMessagePassing(d_v=72, d_e=14, d_h=300, depth=3, dropout=0.0, activation="relu")
    agg = nn.NormAggregation(norm=100)
    if is_reg:
        mean = sd["predictor.output_transform.mean"].detach().float().reshape(-1)
        scale = sd["predictor.output_transform.scale"].detach().float().reshape(-1)
        out_tf = nn.UnscaleTransform(mean=mean, scale=scale)
        pred = nn.RegressionFFN(n_tasks=n_tasks, input_dim=300, hidden_dim=300, n_layers=1, dropout=0.0, activation="relu", output_transform=out_tf)
    else:
        pred = nn.BinaryClassificationFFN(n_tasks=n_tasks, input_dim=300, hidden_dim=300, n_layers=1, dropout=0.0, activation="relu")
    mpnn = models.MPNN(message_passing=mp, agg=agg, predictor=pred)
    sd_clean = {k: v for k, v in sd.items() if not k.startswith("metrics.")}
    missing, unexpected = mpnn.load_state_dict(sd_clean, strict=False)
    assert not unexpected, f"unexpected keys: {unexpected}"
    non_metric_missing = [k for k in missing if not k.startswith("metrics.")]
    assert not non_metric_missing, f"missing model keys: {non_metric_missing}"
    mpnn.eval()
    return mpnn, cols


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    smi_path = repo / "tests/oracle_smiles.txt"
    smiles = [s.strip() for s in smi_path.read_text().splitlines() if s.strip()]
    src_dir = Path.home() / ".cache/zcfm/admet_ai"
    zcfm_bin = repo / "zig-out/bin/zcfm"

    feat = featurizers.SimpleMoleculeMolGraphFeaturizer()
    mgs = [feat(Chem.MolFromSmiles(s)) for s in smiles]
    bmg = data.BatchMolGraph(mgs)

    t0 = time.perf_counter()
    with torch.no_grad():
        clf_preds = []
        clf_cols = []
        for k in range(5):
            m, cols = load_chemprop_model(src_dir / "admet_classification" / f"model_{k}.pt", is_reg=False)
            if k == 0:
                clf_cols = cols
            clf_preds.append(m(bmg).numpy().astype(np.float32))
        reg_preds = []
        reg_cols = []
        for k in range(5):
            m, cols = load_chemprop_model(src_dir / "admet_regression" / f"model_{k}.pt", is_reg=True)
            if k == 0:
                reg_cols = cols
            reg_preds.append(m(bmg).numpy().astype(np.float32))
    pt_ms = (time.perf_counter() - t0) * 1000.0
    ref = np.concatenate([np.mean(clf_preds, axis=0), np.mean(reg_preds, axis=0)], axis=1)

    with tempfile.TemporaryDirectory() as td:
        for flag in ("--cpu", "--gpu"):
            out_npy = Path(td) / f"admet_{flag[2:]}.npy"
            res = subprocess.run(
                [
                    str(zcfm_bin),
                    "predict",
                    "--model",
                    "admet-ai",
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
            max_abs, rmse, cos = metrics(ref, got)
            clf_max = float(np.abs(ref[:, : len(clf_cols)] - got[:, : len(clf_cols)]).max())
            reg_max = float(np.abs(ref[:, len(clf_cols) :] - got[:, len(clf_cols) :]).max())
            print(
                f"admet-ai {flag} | shape={got.shape} max_abs={max_abs:.3e} "
                f"(clf={clf_max:.3e} reg={reg_max:.3e}) rmse={rmse:.3e} cos={cos:.8f} | {res.stderr.strip()}"
            )
            assert max_abs < 1e-4 and cos > 0.99999, f"parity fail: max_abs={max_abs} cos={cos}"

        # Also check CSV header matches expected 41 endpoints
        out_csv = Path(td) / "admet.csv"
        subprocess.run(
            [str(zcfm_bin), "predict", "--model", "admet-ai", "--input", str(smi_path), "--out", str(out_csv), "--gpu"],
            capture_output=True,
            text=True,
            check=True,
        )
        hdr = out_csv.read_text().splitlines()[0].split(",")
        assert hdr == ["id"] + clf_cols + reg_cols, f"header mismatch: {hdr[:5]}..."
        print(f"CSV header check OK ({len(hdr) - 1} tasks)")

    print(f"PyTorch Chemprop v2 (incl. load) time: {pt_ms:.1f} ms")


if __name__ == "__main__":
    main()
