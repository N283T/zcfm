"""Oracle verification: zcfm CheMeleon (2048d Chemprop v2 D-MPNN) vs PyTorch."""

import subprocess
import time
from pathlib import Path
import numpy as np
import torch


def report(label: str, z: np.ndarray, ref: np.ndarray) -> dict:
    diff = np.abs(z - ref)
    max_abs = float(diff.max())
    rmse = float(np.sqrt(np.mean(diff**2)))
    cos = float(
        np.mean(
            np.sum(z * ref, axis=1)
            / (np.linalg.norm(z, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)
        )
    )
    print(f"  {label:<18} max_abs={max_abs:.3e}  rmse={rmse:.3e}  cos={cos:.8f}")
    return {"max_abs": max_abs, "rmse": rmse, "cos": cos}


def pt_chemeleon(smiles_list: list[str], ckpt_path: Path) -> tuple[np.ndarray, float]:
    from chemprop import featurizers, nn as cp_nn
    from chemprop.data import BatchMolGraph
    from chemprop.models import MPNN
    from chemprop.nn import RegressionFFN
    from rdkit import Chem

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    mp = cp_nn.BondMessagePassing(**ck["hyper_parameters"])
    mp.load_state_dict(ck["state_dict"])
    model = MPNN(
        message_passing=mp,
        agg=cp_nn.MeanAggregation(),
        predictor=RegressionFFN(input_dim=mp.output_dim),
    )
    model.eval()
    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()

    t0 = time.perf_counter()
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    bmg = BatchMolGraph([featurizer(m) for m in mols])
    with torch.no_grad():
        emb = model.fingerprint(bmg).numpy().astype(np.float32)
    ms = (time.perf_counter() - t0) * 1e3
    return emb, ms


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    zcfm_bin = repo / "zig-out/bin/zcfm"
    smi_path = repo / "tests/oracle_smiles.txt"
    ckpt = Path.home() / ".cache/zcfm/chemeleon/chemeleon_mp.pt"
    smiles = [l.strip() for l in smi_path.read_text().splitlines() if l.strip()]

    print(f"Running PyTorch Chemprop v2 CheMeleon oracle on {len(smiles)} SMILES...")
    ref, pt_ms = pt_chemeleon(smiles, ckpt)
    print(f"  PyTorch CPU: {pt_ms:.2f} ms, shape={ref.shape}")

    for flag, label in [("--cpu", "zcfm CPU"), ("--gpu", "zcfm Metal")]:
        out_npy = Path(f"/tmp/oracle_chemeleon_{flag[2:]}.npy")
        t0 = time.perf_counter()
        res = subprocess.run(
            [str(zcfm_bin), "encode", "--model", "chemeleon", "--input", str(smi_path), "--out", str(out_npy), flag],
            capture_output=True, text=True, check=True,
        )
        wall = (time.perf_counter() - t0) * 1e3
        z = np.load(out_npy)
        assert z.shape == ref.shape, (z.shape, ref.shape)
        assert np.all(np.isfinite(z)), "non-finite outputs"
        print(f"  {label}: {res.stdout.strip()} {res.stderr.strip()} (wall={wall:.1f} ms)")
        stats = report(label, z, ref)
        assert stats["max_abs"] < 1e-4, f"{label} max_abs too high: {stats['max_abs']}"
        assert stats["cos"] > 0.99999, f"{label} cos too low: {stats['cos']}"
    print("PASS: CheMeleon oracle verified.")


if __name__ == "__main__":
    main()
