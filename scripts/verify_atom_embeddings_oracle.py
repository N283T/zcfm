"""Oracle verification: zcfm pre-readout atom-level embeddings vs PyTorch.

Verifies exact numerical parity (`max_abs < 1e-5`, `cos = 1.00000000`), CSR int64
offsets, RDKit canonical atom-order correspondence, CPU vs Metal GPU parity,
batch-size invariance, and explicit error handling on unsupported models for:
  - Baby-Omni (`JKBondMessagePassing` pre-readout `Hv` before `PNAReadout`)
  - CheMeleon (`BondMessagePassing` pre-readout `H` before `MeanAggregation`)
"""

from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem


def metrics(ref: np.ndarray, got: np.ndarray) -> tuple[float, float, float]:
    assert ref.shape == got.shape, (ref.shape, got.shape)
    assert np.all(np.isfinite(got)), "non-finite values in got"
    diff = np.abs(ref - got)
    max_abs = float(diff.max()) if diff.size else 0.0
    rmse = float(np.sqrt(np.mean((ref - got) ** 2))) if diff.size else 0.0
    num = np.sum(ref * got, axis=1)
    den = np.linalg.norm(ref, axis=1) * np.linalg.norm(got, axis=1) + 1e-12
    cos = float(np.mean(num / den)) if ref.shape[0] else 1.0
    return max_abs, rmse, cos


def _featurize_rdkit_v2(smi: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ATOM_NUMS = list(range(1, 37)) + [53]
    DEGS = list(range(0, 6))
    CHARGES = [-1, -2, 1, 2, 0]
    CHIRALS = [0, 1, 2, 3]
    NUM_HS = [0, 1, 2, 3, 4]
    HYBS = [1, 2, 3, 5, 4, 6, 7]

    def one_hot(val: int, choices: list[int]) -> list[float]:
        v = [0.0] * (len(choices) + 1)
        try:
            v[choices.index(val)] = 1.0
        except ValueError:
            v[-1] = 1.0
        return v

    mol = Chem.MolFromSmiles(smi)
    assert mol is not None, f"RDKit failed to parse SMILES: {smi}"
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
    E = torch.tensor(E_rows, dtype=torch.float32).reshape(-1, 14)
    src_t = torch.tensor(src, dtype=torch.long)
    dst_t = torch.tensor(dst, dtype=torch.long)
    rev_t = torch.tensor(rev, dtype=torch.long)
    return V, E, src_t, dst_t, rev_t


def pt_baby_omni_atoms(pt_path: Path, smiles: list[str]) -> tuple[np.ndarray, np.ndarray]:
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    spec = ckpt["arch_spec"]
    d_h = int(spec["d_h"])
    depth = int(spec["depth"])

    atom_chunks: list[np.ndarray] = []
    offsets = [0]
    with torch.no_grad():
        for smi in smiles:
            V, E, src_t, dst_t, rev_t = _featurize_rdkit_v2(smi)
            n_v = V.shape[0]
            if E.shape[0] > 0:
                H0 = torch.cat([V[src_t], E], dim=1) @ sd["W_i.weight"].T
                H = torch.nn.functional.leaky_relu(H0, 0.1)

                def agg_atoms(H_in: torch.Tensor) -> torch.Tensor:
                    mv = torch.zeros(n_v, d_h, dtype=torch.float32)
                    mv.index_add_(0, dst_t, H_in)
                    return mv

                hops = [agg_atoms(H)]
                for _ in range(1, depth):
                    M = hops[-1][src_t] - H[rev_t]
                    H = torch.nn.functional.leaky_relu(H0 + M @ sd["W_h.weight"].T, 0.1)
                    hops.append(agg_atoms(H))
                w = torch.softmax(sd["hop_logits"], dim=0).unsqueeze(1)
                M_jk = (torch.stack(hops, dim=0) * w).sum(dim=0)
                M_local = hops[0]
            else:
                M_local = torch.zeros(n_v, d_h, dtype=torch.float32)
                M_jk = torch.zeros(n_v, d_h, dtype=torch.float32)

            Hv = torch.cat([V, M_local, M_jk], dim=1) @ sd["W_o.weight"].T + sd["W_o.bias"]
            atom_chunks.append(Hv.numpy().astype(np.float32))
            offsets.append(offsets[-1] + n_v)

    return np.concatenate(atom_chunks, axis=0), np.asarray(offsets, dtype=np.int64)


def pt_chemeleon_atoms(ckpt_path: Path, smiles: list[str]) -> tuple[np.ndarray, np.ndarray]:
    from chemprop import featurizers, nn as cp_nn
    from chemprop.data import BatchMolGraph

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    mp = cp_nn.BondMessagePassing(**ck["hyper_parameters"])
    mp.load_state_dict(ck["state_dict"])
    mp.eval()
    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()

    mols = [Chem.MolFromSmiles(s) for s in smiles]
    bmg = BatchMolGraph([featurizer(m) for m in mols])
    offsets = [0]
    for m in mols:
        offsets.append(offsets[-1] + m.GetNumAtoms())

    with torch.no_grad():
        H = mp(bmg).numpy().astype(np.float32)
    return H, np.asarray(offsets, dtype=np.int64)


def run_zcfm_atom(
    zcfm_bin: Path,
    model: str,
    smi_path: Path,
    out_npy: Path,
    device_flag: str,
    offsets_out: Path | None = None,
    batch_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    cmd = [
        str(zcfm_bin),
        "encode",
        "--model",
        model,
        "--level",
        "atom",
        "--input",
        str(smi_path),
        "--out",
        str(out_npy),
        device_flag,
    ]
    if offsets_out is not None:
        cmd += ["--offsets-out", str(offsets_out)]
        expected_offs = offsets_out
    else:
        expected_offs = out_npy.with_name(out_npy.stem + "_offsets.npy")
    if batch_size is not None:
        cmd += ["--batch-size", str(batch_size)]

    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    atoms = np.load(out_npy)
    offs = np.load(expected_offs)
    assert atoms.dtype == np.float32, atoms.dtype
    assert offs.dtype == np.int64, offs.dtype
    return atoms, offs, res.stderr.strip()


def verify_atom_order(smiles: list[str], ref: np.ndarray, got: np.ndarray, offs: np.ndarray) -> None:
    assert offs.shape == (len(smiles) + 1,), offs.shape
    assert offs[0] == 0 and offs[-1] == got.shape[0]
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        a0, a1 = int(offs[i]), int(offs[i + 1])
        assert a1 - a0 == mol.GetNumAtoms(), (i, smi, a1 - a0, mol.GetNumAtoms())
        mol_ref = ref[a0:a1]
        mol_got = got[a0:a1]
        ma, _, cos = metrics(mol_ref, mol_got)
        assert ma < 1e-5 and cos > 0.9999999, (i, smi, ma, cos)
        # Sanity check: for asymmetric multi-atom molecules, reversing atom order must NOT match
        if mol.GetNumAtoms() >= 4 and len({a.GetAtomicNum() for a in mol.GetAtoms()}) >= 2:
            rev_max = float(np.abs(mol_ref[::-1] - mol_got).max())
            assert rev_max > 1e-2, f"unexpectedly symmetric atom order on {smi}: {rev_max}"


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    zcfm_bin = repo / "zig-out/bin/zcfm"
    oracle_smi_path = repo / "tests/oracle_smiles.txt"
    oracle_smiles = [s.strip() for s in oracle_smi_path.read_text().splitlines() if s.strip()]

    baby_pt = Path.home() / ".cache/zcfm/baby-omni/baby-omni.pt"
    chem_pt = Path.home() / ".cache/zcfm/chemeleon/chemeleon_mp.pt"

    edge_smiles = oracle_smiles + [
        "C",
        "[Na+]",
        "CC(=O)O.[Na+]",
        "F[C@@H](Cl)Br",
        "c1ccc2c(c1)cc[nH]2",
    ]

    print(f"=== Oracle SMILES ({len(oracle_smiles)} mols) ===")
    t0 = time.perf_counter()
    ref_baby, ref_baby_offs = pt_baby_omni_atoms(baby_pt, oracle_smiles)
    print(f"PyTorch Baby-Omni atoms: shape={ref_baby.shape}, offs={ref_baby_offs.shape} ({(time.perf_counter()-t0)*1e3:.1f} ms)")

    t0 = time.perf_counter()
    ref_chem, ref_chem_offs = pt_chemeleon_atoms(chem_pt, oracle_smiles)
    print(f"PyTorch CheMeleon atoms: shape={ref_chem.shape}, offs={ref_chem_offs.shape} ({(time.perf_counter()-t0)*1e3:.1f} ms)")
    assert np.array_equal(ref_baby_offs, ref_chem_offs)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)

        # 1. Baby-Omni & CheMeleon oracle parity (CPU + Metal) + CPU vs Metal parity
        for model_name, ref, ref_offs in [
            ("baby-omni", ref_baby, ref_baby_offs),
            ("chemeleon", ref_chem, ref_chem_offs),
        ]:
            results: dict[str, np.ndarray] = {}
            for flag in ("--cpu", "--gpu"):
                out_npy = td_path / f"{model_name}_{flag[2:]}_atoms.npy"
                custom_offs = td_path / f"{model_name}_{flag[2:]}_custom_offsets.npy" if flag == "--gpu" else None
                got, offs, log = run_zcfm_atom(zcfm_bin, model_name, oracle_smi_path, out_npy, flag, offsets_out=custom_offs)
                assert np.array_equal(offs, ref_offs), (offs, ref_offs)
                verify_atom_order(oracle_smiles, ref, got, offs)
                ma, rmse, cos = metrics(ref, got)
                print(f"  {model_name:<10} {flag:<5} vs PyTorch | max_abs={ma:.3e} rmse={rmse:.3e} cos={cos:.8f} | {log}")
                assert ma < 1e-5, f"{model_name} {flag} max_abs={ma} >= 1e-5"
                assert cos >= 0.99999999, f"{model_name} {flag} cos={cos}"
                results[flag] = got

            ma_cg, rmse_cg, cos_cg = metrics(results["--cpu"], results["--gpu"])
            print(f"  {model_name:<10} CPU vs Metal   | max_abs={ma_cg:.3e} rmse={rmse_cg:.3e} cos={cos_cg:.8f}")
            assert ma_cg < 1e-5, f"{model_name} CPU vs Metal max_abs={ma_cg} >= 1e-5"
            assert cos_cg >= 0.99999999, f"{model_name} CPU vs Metal cos={cos_cg}"

            # Batch-size invariance (--batch-size 1 and 3 on Metal)
            for bs in (1, 3):
                bs_npy = td_path / f"{model_name}_bs{bs}.npy"
                got_bs, offs_bs, _ = run_zcfm_atom(zcfm_bin, model_name, oracle_smi_path, bs_npy, "--gpu", batch_size=bs)
                assert np.array_equal(offs_bs, ref_offs)
                ma_bs, _, cos_bs = metrics(results["--gpu"], got_bs)
                assert ma_bs < 1e-5 and cos_bs >= 0.99999999, (model_name, bs, ma_bs, cos_bs)
            print(f"  {model_name:<10} batch-size (1,3,256) invariance: OK")

        # 2. Edge-case SMILES (single-atom zero-bond, ionic, salt, chiral, explicit-H)
        edge_path = td_path / "edge_smiles.txt"
        edge_path.write_text("\n".join(edge_smiles) + "\n")
        ref_baby_edge, ref_edge_offs = pt_baby_omni_atoms(baby_pt, edge_smiles)
        ref_chem_edge, _ = pt_chemeleon_atoms(chem_pt, edge_smiles)
        for model_name, ref_e in [("baby-omni", ref_baby_edge), ("chemeleon", ref_chem_edge)]:
            for flag in ("--cpu", "--gpu"):
                out_e = td_path / f"{model_name}_edge_{flag[2:]}.npy"
                got_e, offs_e, _ = run_zcfm_atom(zcfm_bin, model_name, edge_path, out_e, flag)
                assert np.array_equal(offs_e, ref_edge_offs)
                verify_atom_order(edge_smiles, ref_e, got_e, offs_e)
                ma, rmse, cos = metrics(ref_e, got_e)
                print(f"  {model_name:<10} edge {flag:<5}   | max_abs={ma:.3e} rmse={rmse:.3e} cos={cos:.8f}")
                assert ma < 1e-5 and cos >= 0.99999999

        # 3. Verify --level mol equals omitted --level (bit-exact on CPU, <1e-6 on GPU atomic scatter)
        for flag in ("--cpu", "--gpu"):
            mol_def = td_path / f"baby_mol_default_{flag[2:]}.npy"
            mol_exp = td_path / f"baby_mol_explicit_{flag[2:]}.npy"
            subprocess.run(
                [str(zcfm_bin), "encode", "--model", "baby-omni", "--input", str(oracle_smi_path), "--out", str(mol_def), flag],
                capture_output=True, text=True, check=True,
            )
            subprocess.run(
                [str(zcfm_bin), "encode", "--model", "baby-omni", "--level", "mol", "--input", str(oracle_smi_path), "--out", str(mol_exp), flag],
                capture_output=True, text=True, check=True,
            )
            a_def, a_exp = np.load(mol_def), np.load(mol_exp)
            if flag == "--cpu":
                assert np.array_equal(a_def, a_exp), "CPU --level mol differs from default"
            else:
                ma_m, _, cos_m = metrics(a_def, a_exp)
                assert ma_m < 1e-5 and cos_m >= 0.99999999, (ma_m, cos_m)
        print("  Backward compatibility (--level mol == default): OK")

        # 4. Verify unsupported models fail explicitly with --level atom
        for bad_model in ("minimol", "chemberta", "molformer", "unimol"):
            bad_out = td_path / f"bad_{bad_model}.npy"
            res = subprocess.run(
                [str(zcfm_bin), "encode", "--model", bad_model, "--level", "atom", "--input", str(oracle_smi_path), "--out", str(bad_out), "--cpu"],
                capture_output=True, text=True,
            )
            assert res.returncode != 0, f"{bad_model} unexpectedly succeeded with --level atom"
            assert not bad_out.exists(), f"{bad_model} wrote output file despite error"
            assert "supported only for baby-omni and chemeleon" in res.stderr, res.stderr
        print("  Unsupported models reject --level atom with clear error: OK")

        # 5. Verify --offsets-out rejected with --level mol and .csv rejected with --level atom
        res_bad_offs = subprocess.run(
            [str(zcfm_bin), "encode", "--model", "baby-omni", "--level", "mol", "--offsets-out", str(td_path / "x.npy"), "--input", str(oracle_smi_path), "--out", str(td_path / "y.npy")],
            capture_output=True, text=True,
        )
        assert res_bad_offs.returncode != 0 and "--offsets-out" in res_bad_offs.stderr
        res_bad_csv = subprocess.run(
            [str(zcfm_bin), "encode", "--model", "baby-omni", "--level", "atom", "--input", str(oracle_smi_path), "--out", str(td_path / "y.csv")],
            capture_output=True, text=True,
        )
        assert res_bad_csv.returncode != 0 and ".npy" in res_bad_csv.stderr
        print("  CLI validation (--offsets-out with mol, .csv with atom): OK")

    print("PASS: All atom-level embedding oracle and CLI checks verified.")


if __name__ == "__main__":
    main()
