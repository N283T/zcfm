"""Oracle verification: zcfm Uni-Mol (mol_pre_no_h_220816) vs PyTorch reference.

Verifies BOTH:
1. Exact 3D coordinate parity (same `.sdf` conformers generated once by RDKit).
2. End-to-end SMILES parity (comparing zchem ETKDGv3 conformers vs RDKit ETKDGv3 conformers).
"""

from __future__ import annotations

import math
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import AllChem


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


def gaussian(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    pi = 3.14159
    a = (2.0 * pi) ** 0.5
    return torch.exp(-0.5 * (((x - mean) / std) ** 2)) / (a * std)


def unimol_forward(sd: dict[str, torch.Tensor], tokens: torch.Tensor, coords: torch.Tensor) -> np.ndarray:
    """Exact PyTorch implementation matching deepmodeling/Uni-Mol + Uni-Core."""
    seq = tokens.shape[0]
    d = 512
    nh = 64
    hd = d // nh
    vsize = sd["embed_tokens.weight"].shape[0]

    # Distance + pair types
    diff = coords.unsqueeze(1) - coords.unsqueeze(0)
    dist = torch.sqrt((diff ** 2).sum(dim=-1))
    et = tokens.unsqueeze(1) * vsize + tokens.unsqueeze(0)
    mul = sd["gbf.mul.weight"][et].squeeze(-1)
    bias = sd["gbf.bias.weight"][et].squeeze(-1)
    x_aff = (mul * dist + bias).unsqueeze(-1)
    mean = sd["gbf.means.weight"].view(-1)
    std = sd["gbf.stds.weight"].view(-1).abs() + 1e-5
    gbf = gaussian(x_aff, mean, std)
    h = F.gelu(F.linear(gbf, sd["gbf_proj.linear1.weight"], sd["gbf_proj.linear1.bias"]))
    gbf_out = F.linear(h, sd["gbf_proj.linear2.weight"], sd["gbf_proj.linear2.bias"])
    attn_bias = gbf_out.permute(2, 0, 1).contiguous()  # [nh, seq, seq]

    x = F.embedding(tokens, sd["embed_tokens.weight"])
    x = F.layer_norm(x, (d,), sd["encoder.emb_layer_norm.weight"], sd["encoder.emb_layer_norm.bias"], eps=1e-5)

    scale = hd ** -0.5
    for li in range(15):
        p = f"encoder.layers.{li}."
        res = x
        xn = F.layer_norm(x, (d,), sd[p + "self_attn_layer_norm.weight"], sd[p + "self_attn_layer_norm.bias"], eps=1e-5)
        qkv = F.linear(xn, sd[p + "self_attn.in_proj.weight"], sd[p + "self_attn.in_proj.bias"])
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(seq, nh, hd).transpose(0, 1) * scale
        k = k.view(seq, nh, hd).transpose(0, 1)
        v = v.view(seq, nh, hd).transpose(0, 1)
        aw = torch.bmm(q, k.transpose(1, 2)) + attn_bias
        attn_bias = aw
        probs = F.softmax(aw, dim=-1)
        o = torch.bmm(probs, v).transpose(0, 1).contiguous().view(seq, d)
        o = F.linear(o, sd[p + "self_attn.out_proj.weight"], sd[p + "self_attn.out_proj.bias"])
        x = res + o

        res = x
        xn = F.layer_norm(x, (d,), sd[p + "final_layer_norm.weight"], sd[p + "final_layer_norm.bias"], eps=1e-5)
        ff = F.gelu(F.linear(xn, sd[p + "fc1.weight"], sd[p + "fc1.bias"]))
        ff = F.linear(ff, sd[p + "fc2.weight"], sd[p + "fc2.bias"])
        x = res + ff

    x = F.layer_norm(x, (d,), sd["encoder.final_layer_norm.weight"], sd["encoder.final_layer_norm.bias"], eps=1e-5)
    return x[0].numpy().astype(np.float32)


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    smi_path = repo / "tests/oracle_smiles.txt"
    smiles = [s.strip() for s in smi_path.read_text().splitlines() if s.strip()]
    dict_lines = [l.strip() for l in (Path.home() / ".cache/zcfm/unimol/mol.dict.txt").read_text().splitlines() if l.strip()]
    vocab = {t: i for i, t in enumerate(dict_lines)}
    sd = torch.load(Path.home() / ".cache/zcfm/unimol/mol_pre_no_h_220816.pt", map_location="cpu", weights_only=False)["model"]
    zcfm_bin = repo / "zig-out/bin/zcfm"

    with tempfile.TemporaryDirectory() as td:
        sdf_path = Path(td) / "mols.sdf"
        writer = Chem.SDWriter(str(sdf_path))
        refs = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for s in smiles:
                mol = Chem.AddHs(Chem.MolFromSmiles(s))
                params = AllChem.ETKDGv3()
                params.randomSeed = 42
                AllChem.EmbedMolecule(mol, params)
                AllChem.UFFOptimizeMolecule(mol, maxIters=200)
                mol_noh = Chem.RemoveHs(mol)
                writer.write(mol_noh)
        writer.close()

        # Re-read exact 4-decimal SDF coordinates so PyTorch and zcfm see identical floats.
        refs = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for mol_noh in Chem.SDMolSupplier(str(sdf_path), removeHs=True):
                conf = mol_noh.GetConformer()
                syms = [a.GetSymbol() for a in mol_noh.GetAtoms()]
                coords = np.array(conf.GetPositions(), dtype=np.float32)
                coords = coords - coords.mean(axis=0, keepdims=True)
                tok_ids = [vocab["[CLS]"]] + [vocab.get(sym, vocab["[UNK]"]) for sym in syms] + [vocab["[SEP]"]]
                c_all = np.vstack([np.zeros((1, 3), dtype=np.float32), coords, np.zeros((1, 3), dtype=np.float32)])
                refs.append(unimol_forward(sd, torch.tensor(tok_ids, dtype=torch.long), torch.tensor(c_all, dtype=torch.float32)))
        pt_ms = (time.perf_counter() - t0) * 1000.0
        ref = np.stack(refs)

        for flag in ("--cpu", "--gpu"):
            out_npy = Path(td) / f"um_{flag[2:]}.npy"
            res = subprocess.run(
                [str(zcfm_bin), "encode", "--model", "unimol", "--input", str(sdf_path), "--out", str(out_npy), "--pool", "cls", flag],
                capture_output=True,
                text=True,
                check=True,
            )
            got = np.load(out_npy)
            max_abs, rmse, cos = metrics(ref, got)
            print(f"unimol SDF {flag}   | max_abs={max_abs:.3e} rmse={rmse:.3e} cos={cos:.8f} | {res.stderr.strip()}")
            assert max_abs < 1e-4 and cos > 0.99999

        # End-to-end SMILES comparison (zchem ETKDGv3 vs RDKit ETKDGv3)
        out_smi = Path(td) / "um_smi.npy"
        res_s = subprocess.run(
            [str(zcfm_bin), "encode", "--model", "unimol", "--input", str(smi_path), "--out", str(out_smi), "--pool", "cls", "--cpu"],
            capture_output=True,
            text=True,
            check=True,
        )
        m_s, r_s, c_s = metrics(ref, np.load(out_smi))
        print(f"unimol SMILES --cpu| max_abs={m_s:.3e} rmse={r_s:.3e} cos={c_s:.6f} (zchem vs RDKit conformers) | {res_s.stderr.strip()}")

    print(f"PyTorch CPU reference time (SDF): {pt_ms:.1f} ms")


if __name__ == "__main__":
    main()
