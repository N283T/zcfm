"""Oracle verification: zmol Baby-Omni vs baby_chemeleon PyTorch.

Uses `baby_chemeleon.BabyCheMeleon` when `cuik_molmaker` is available, and falls back
to a pure-Python Chemprop v2 featurizer + the exact `baby-omni.pt` weights on platforms
without a `cuik-molmaker` wheel (such as macOS arm64).
"""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch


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


def encode_ref_fallback(pt_path: Path, smiles: list[str]) -> np.ndarray:
    from rdkit import Chem

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    agg_sd = ckpt["agg_state_dict"]
    spec = ckpt["arch_spec"]

    ATOM_NUMS = list(range(1, 37)) + [53]
    DEGS = list(range(0, 6))
    CHARGES = [-1, -2, 1, 2, 0]
    CHIRALS = [0, 1, 2, 3]
    NUM_HS = [0, 1, 2, 3, 4]
    HYBS = [1, 2, 3, 5, 4, 6, 7]

    def one_hot(val, choices):
        v = [0.0] * (len(choices) + 1)
        try:
            v[choices.index(val)] = 1.0
        except ValueError:
            v[-1] = 1.0
        return v

    out = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        V = torch.tensor(
            [
                one_hot(a.GetAtomicNum(), ATOM_NUMS)
                + one_hot(a.GetTotalDegree(), DEGS)
                + one_hot(a.GetFormalCharge(), CHARGES)
                + one_hot(int(a.GetChiralTag()), CHIRALS)
                + one_hot(a.GetTotalNumHs(), NUM_HS)
                + one_hot(int(a.GetHybridization()), HYBS)
                + [1.0 if a.GetIsAromatic() else 0.0, float(0.01 * a.GetMass())]
                for a in mol.GetAtoms()
            ],
            dtype=torch.float32,
        )
        E_rows, src, dst, rev = [], [], [], []
        for b in mol.GetBonds():
            bt = b.GetBondType()
            bf = [0.0] * 14
            if bt == Chem.BondType.SINGLE:
                bf[1] = 1.0
            elif bt == Chem.BondType.DOUBLE:
                bf[2] = 1.0
            elif bt == Chem.BondType.TRIPLE:
                bf[3] = 1.0
            elif bt == Chem.BondType.AROMATIC:
                bf[4] = 1.0
            bf[5] = 1.0 if b.GetIsConjugated() else 0.0
            bf[6] = 1.0 if b.IsInRing() else 0.0
            bf[7 + min(int(b.GetStereo()), 6)] = 1.0
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            e0 = len(src)
            src += [u, v]
            dst += [v, u]
            rev += [e0 + 1, e0]
            E_rows += [bf, bf]
        E = torch.tensor(E_rows, dtype=torch.float32)
        src_t = torch.tensor(src, dtype=torch.long)
        dst_t = torch.tensor(dst, dtype=torch.long)
        rev_t = torch.tensor(rev, dtype=torch.long)

        n_v = V.shape[0]
        H0 = torch.cat([V[src_t], E], dim=1) @ sd["W_i.weight"].T
        H = torch.nn.functional.leaky_relu(H0, 0.1)

        def agg_atoms(H_in):
            mv = torch.zeros(n_v, H_in.shape[1])
            mv.index_add_(0, dst_t, H_in)
            return mv

        hops = [agg_atoms(H)]
        for _ in range(1, spec["depth"]):
            M = hops[-1][src_t] - H[rev_t]
            H = torch.nn.functional.leaky_relu(H0 + M @ sd["W_h.weight"].T, 0.1)
            hops.append(agg_atoms(H))
        w = torch.softmax(sd["hop_logits"], dim=0).unsqueeze(1)
        M_jk = (torch.stack(hops, dim=0) * w).sum(dim=0)
        Hv = torch.cat([V, hops[0], M_jk], dim=1) @ sd["W_o.weight"].T + sd["W_o.bias"]
        mean = Hv.mean(dim=0, keepdim=True)
        mx = Hv.max(dim=0, keepdim=True).values
        sd_v = torch.sqrt(((Hv - mean) ** 2).mean(dim=0, keepdim=True) + 1e-5)
        d_h = spec["d_h"]
        m_n = torch.nn.functional.layer_norm(mean, (d_h,), agg_sd["ln_mean.weight"], agg_sd["ln_mean.bias"], 1e-5)
        mx_n = torch.nn.functional.layer_norm(mx, (d_h,), agg_sd["ln_max.weight"], agg_sd["ln_max.bias"], 1e-5)
        sd_n = torch.nn.functional.layer_norm(sd_v, (d_h,), agg_sd["ln_std.weight"], agg_sd["ln_std.bias"], 1e-5)
        ext = m_n * (math.log1p(n_v) / math.log(26.0))
        feat = torch.cat([m_n, ext, mx_n, sd_n], dim=-1)
        out.append((feat @ agg_sd["proj.weight"].T + agg_sd["proj.bias"])[0].numpy().astype(np.float32))
    return np.stack(out)


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    smi_path = repo / "tests/oracle_smiles.txt"
    smiles = [s.strip() for s in smi_path.read_text().splitlines() if s.strip()]
    pt_path = Path.home() / ".cache/zmol/baby-omni/baby-omni.pt"
    zmol_bin = repo / "zig-out/bin/zmol"

    t0 = time.perf_counter()
    try:
        sys.path.insert(0, str(Path.home() / "ghq/github.com/N283T/baby-chemeleon/src"))
        from baby_chemeleon import BabyCheMeleon

        enc = BabyCheMeleon.from_pretrained(pt_path, device="cpu")
        ref = enc.encode(smiles, dim=512, strict=True)
    except Exception:
        ref = encode_ref_fallback(pt_path, smiles)
    pt_ms = (time.perf_counter() - t0) * 1000.0

    with tempfile.TemporaryDirectory() as td:
        for flag in ("--cpu", "--gpu"):
            out_npy = Path(td) / f"baby_{flag[2:]}.npy"
            res = subprocess.run(
                [str(zmol_bin), "encode", "--model", "baby-omni", "--input", str(smi_path), "--out", str(out_npy), flag],
                capture_output=True,
                text=True,
                check=True,
            )
            got = np.load(out_npy)
            assert got.shape == ref.shape, (got.shape, ref.shape)
            max_abs, rmse, cos = metrics(ref, got)
            print(f"baby-omni {flag} | max_abs={max_abs:.3e} rmse={rmse:.3e} cos={cos:.8f} | {res.stderr.strip()}")
            assert max_abs < 1e-4 and cos > 0.99999

        out_128 = Path(td) / "baby_128.npy"
        subprocess.run(
            [str(zmol_bin), "encode", "--model", "baby-omni", "--input", str(smi_path), "--out", str(out_128), "--dim", "128", "--cpu"],
            capture_output=True,
            text=True,
            check=True,
        )
        m128, r128, c128 = metrics(ref[:, :128], np.load(out_128))
        print(f"baby-omni --dim 128 | max_abs={m128:.3e} rmse={r128:.3e} cos={c128:.8f}")
        assert m128 < 1e-4 and c128 > 0.99999

    print(f"PyTorch CPU reference time: {pt_ms:.1f} ms")


if __name__ == "__main__":
    main()
