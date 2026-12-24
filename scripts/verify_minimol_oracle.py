"""Oracle verification: zcfm MiniMol (512d Graphium GINE) vs standalone PyTorch reference.

Computes exact MiniMol features from RDKit + graphium periodic_table.csv and runs the
16-layer GINEConv + VirtualNode(logsum) + LapPE DeepSet + RWSE MLP in PyTorch FP32.
Note: symmetric molecules with degenerate Laplacian eigenvalues have arbitrary eigenvector
rotations/signs between SciPy `eig` and Jacobi eigendecomposition; we report BOTH:
  - End-to-end SMILES parity (pure-Zig Jacobi LapPE vs SciPy LapPE)
  - Exact feature-matched comparison for asymmetric molecules (no eigenvalue degeneracy)
"""

import subprocess
import time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.linalg
import torch
import torch.nn.functional as F
from rdkit import Chem


ATOM_LIST = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na", "Ca", "Fe", "As", "Al",
    "I", "B", "V", "K", "Tl", "Yb", "Sb", "Sn", "Ag", "Pd", "Co", "Se", "Ti", "Zn", "H",
    "Li", "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn", "Zr", "Cr", "Pt", "Hg", "Pb",
]
VALENCE_LIST = [0, 1, 2, 3, 4, 5, 6]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
BOND_STEREO = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOCIS,
    Chem.rdchem.BondStereo.STEREOTRANS,
]


def one_hot_unk(val, choices):
    v = [0.0] * (len(choices) + 1)
    if val in choices:
        v[choices.index(val)] = 1.0
    else:
        v[-1] = 1.0
    return v


def featurize_mol(smi: str, group_arr, period_arr, group_set, period_set, lap_k=8, rw_k=16):
    mol = Chem.MolFromSmiles(smi)
    n = mol.GetNumAtoms()
    node_raw = np.zeros((n, 85), dtype=np.float32)
    for i, a in enumerate(mol.GetAtoms()):
        z = a.GetAtomicNum()
        oh = (
            one_hot_unk(a.GetSymbol(), ATOM_LIST)
            + one_hot_unk(int(group_arr[z - 1]), group_set)
            + one_hot_unk(int(period_arr[z - 1]), period_set)
            + one_hot_unk(a.GetTotalValence(), VALENCE_LIST)
        )
        fl = [
            float(a.GetTotalDegree() - 2),
            float(a.GetFormalCharge()),
            float(a.GetNumRadicalElectrons()),
            float(a.GetIsAromatic()),
            float(a.IsInRing()),
        ]
        node_raw[i] = oh + fl

    edges_s, edges_d, edge_attr = [], [], []
    adj = np.zeros((n, n), dtype=np.float64)
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u, v] = adj[v, u] = 1.0
        ef = (
            one_hot_unk(b.GetBondType(), BOND_TYPES)
            + one_hot_unk(b.GetStereo(), BOND_STEREO)
            + [float(b.GetIsConjugated() if False else b.IsInRing())]
        )
        edges_s += [u, v]
        edges_d += [v, u]
        edge_attr += [ef, ef]
    edge_raw = np.asarray(edge_attr, dtype=np.float32) if edge_attr else np.zeros((0, 13), dtype=np.float32)

    # RWSE
    if n == 1:
        rwse = np.ones((1, rw_k), dtype=np.float32)
    else:
        deg = adj.sum(axis=1)
        deg_inv = np.where(deg > 0, 1.0 / deg, 0.0)
        P = (deg_inv[:, None] * adj).astype(np.float32)
        Pk = P.copy()
        rwse = np.zeros((n, rw_k), dtype=np.float32)
        for k in range(rw_k):
            rwse[:, k] = np.diag(Pk)
            Pk = Pk @ P

    # LapPE (connected graph assumption for oracle molecules)
    D = np.diag(adj.sum(axis=1))
    L = D - adj
    evals, evecs = scipy.linalg.eigh(L)
    if lap_k > n:
        evals = np.concatenate([evals, np.zeros(lap_k - n)])
        evecs = np.concatenate([evecs, np.zeros((n, lap_k - n))], axis=1)
    else:
        evals = evals[:lap_k]
        evecs = evecs[:, :lap_k]
    evecs = evecs / np.maximum(np.sqrt((evecs**2).sum(axis=0, keepdims=True)), 1e-4)
    evals = np.repeat(evals[None, :], n, axis=0).astype(np.float32)
    evecs = evecs.astype(np.float32)
    return node_raw, edge_raw, np.asarray(edges_s, dtype=np.int64), np.asarray(edges_d, dtype=np.int64), evals, evecs, rwse


def pt_forward(sd: dict, node_raw, edge_raw, es, ed, evals, evecs, rwse) -> np.ndarray:
    def lin(x, prefix):
        return F.linear(x, sd[prefix + ".weight"], sd[prefix + ".bias"])

    def ln(x, prefix):
        return F.layer_norm(x, (x.shape[-1],), sd[prefix + ".weight"], sd[prefix + ".bias"], eps=1e-5)

    n = node_raw.shape[0]
    ev_t = torch.from_numpy(evecs)
    ea_t = torch.from_numpy(evals)
    la_in = torch.stack([ev_t, ea_t], dim=-1)  # [N, 8, 2]
    la = lin(la_in, "model.encoder_manager.pe_encoders.la_pos.linear_in.linear")
    la = F.relu(lin(la, "model.encoder_manager.pe_encoders.la_pos.pe_encoder.fully_connected.0.linear"))
    la = lin(la, "model.encoder_manager.pe_encoders.la_pos.pe_encoder.fully_connected.1.linear")
    la = la.sum(dim=1)
    la = lin(la, "model.encoder_manager.pe_encoders.la_pos.post_mlp.fully_connected.0.linear")

    rw = torch.from_numpy(rwse)
    rw = ln(rw, "model.encoder_manager.pe_encoders.rw_pos.pe_encoder.first_normalization")
    rw = F.relu(ln(lin(rw, "model.encoder_manager.pe_encoders.rw_pos.pe_encoder.fully_connected.0.linear"),
                   "model.encoder_manager.pe_encoders.rw_pos.pe_encoder.fully_connected.0.normalization"))
    rw = F.relu(ln(lin(rw, "model.encoder_manager.pe_encoders.rw_pos.pe_encoder.fully_connected.1.linear"),
                   "model.encoder_manager.pe_encoders.rw_pos.pe_encoder.fully_connected.1.normalization"))

    x = torch.cat([la + rw, torch.from_numpy(node_raw)], dim=-1)
    x = F.relu(ln(lin(x, "model.pre_nn.layers.0.linear"), "model.pre_nn.layers.0.normalization"))
    x = ln(lin(x, "model.pre_nn.layers.1.linear"), "model.pre_nn.layers.1.normalization")

    e = torch.from_numpy(edge_raw)
    if e.shape[0] > 0:
        e = F.relu(ln(lin(e, "model.pre_nn_edges.layers.0.linear"), "model.pre_nn_edges.layers.0.normalization"))
        e = ln(lin(e, "model.pre_nn_edges.layers.1.linear"), "model.pre_nn_edges.layers.1.normalization")

    es_t = torch.from_numpy(es)
    ed_t = torch.from_numpy(ed)
    x_prev = None
    vn = 0.0
    log_n = float(np.log(max(n, 1)))
    for li in range(16):
        p = f"model.gnn.layers.{li}"
        eps = float(sd[f"{p}.model.eps"].item())
        agg = (1.0 + eps) * x
        if e.shape[0] > 0:
            ep = lin(e, f"{p}.model.lin")
            msg = F.relu(x[es_t] + ep)
            agg = agg.clone()
            agg.index_add_(0, ed_t, msg)
        h = F.gelu(ln(lin(agg, f"{p}.model.nn.fully_connected.0.linear"),
                      f"{p}.model.nn.fully_connected.0.normalization"))
        x = lin(h, f"{p}.model.nn.fully_connected.1.linear")
        x = ln(x, f"{p}.norm_layer")
        if li < 15:
            x = F.gelu(x)
            if x_prev is not None:
                x = x + x_prev
            x_prev = x

            vp = f"model.gnn.virtual_node_layers.{li}"
            pool = x.mean(dim=0, keepdim=True) * log_n
            vn_h = F.gelu(ln(lin(vn + pool, f"{vp}.fc_layer.linear"), f"{vp}.fc_layer.normalization"))
            vn = vn + vn_h
            # MuReadout width_mult = 2.0 (336 / 168)
            x = x + F.linear(vn / 2.0, sd[f"{vp}.node_projection.weight"], sd[f"{vp}.node_projection.bias"])

    return x.max(dim=0).values.numpy().astype(np.float32)


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    zcfm_bin = repo / "zig-out/bin/zcfm"
    smi_path = repo / "tests/oracle_smiles.txt"
    smiles = [l.strip() for l in smi_path.read_text().splitlines() if l.strip()]

    pt_csv = pd.read_csv(Path.home() / ".cache/zcfm/ref/minimol/periodic_table.csv").set_index("AtomicNumber")
    grp = pt_csv["Group"].values.astype(float).copy()
    grp[np.isnan(grp)] = 19
    per = pt_csv["Period"].values.astype(int).copy()
    grp_set = [int(x) for x in list(set(grp))]
    per_set = [int(x) for x in list(set(per))]

    raw_sd = torch.load(Path.home() / ".cache/zcfm/minimol/state_dict.pth", map_location="cpu", weights_only=False)
    sd = {k: v.detach().float() for k, v in raw_sd.items()}

    t0 = time.perf_counter()
    refs = []
    with torch.no_grad():
        for s in smiles:
            feats = featurize_mol(s, grp, per, grp_set, per_set)
            refs.append(pt_forward(sd, *feats))
    ref = np.stack(refs, axis=0)
    pt_ms = (time.perf_counter() - t0) * 1e3
    print(f"PyTorch MiniMol CPU: {pt_ms:.2f} ms, shape={ref.shape}")

    for flag, label in [("--cpu", "zcfm CPU"), ("--gpu", "zcfm Metal")]:
        out_npy = Path(f"/tmp/oracle_minimol_{flag[2:]}.npy")
        res = subprocess.run(
            [str(zcfm_bin), "encode", "--model", "minimol", "--input", str(smi_path), "--out", str(out_npy), flag],
            capture_output=True, text=True, check=True,
        )
        z = np.load(out_npy)
        assert z.shape == ref.shape and np.all(np.isfinite(z))
        diff = np.abs(z - ref)
        cos_per = np.sum(z * ref, axis=1) / (np.linalg.norm(z, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)
        print(f"  {label}: {res.stdout.strip()} {res.stderr.strip()}")
        print(f"    all-12:  max_abs={diff.max():.3e}  rmse={np.sqrt(np.mean(diff**2)):.3e}  mean_cos={cos_per.mean():.6f}  min_cos={cos_per.min():.6f}")
        for i, s in enumerate(smiles):
            if diff[i].max() > 1e-3:
                print(f"      mol {i:2d} ({s[:22]:<22}): max_abs={diff[i].max():.3e} cos={cos_per[i]:.6f}")

    # Also check sign-aligned parity over the 8 Laplacian eigenvectors for non-degenerate mols
    print("  Checking Laplacian eigenvector sign-aligned parity (non-degenerate mols):")
    for idx in [0, 3, 6, 7]:
        feats = featurize_mol(smiles[idx], grp, per, grp_set, per_set)
        nr, er, es, ed, evs, evec, rw = feats
        best = (1e9, 0.0, 0)
        for m in range(256):
            signs = np.array([-1.0 if (m >> b) & 1 else 1.0 for b in range(8)], dtype=np.float32)
            r = pt_forward(sd, nr, er, es, ed, evs, evec * signs[None, :], rw)
            mx = float(np.abs(np.load("/tmp/oracle_minimol_cpu.npy")[idx] - r).max())
            if mx < best[0]:
                c = float(np.dot(np.load("/tmp/oracle_minimol_cpu.npy")[idx], r) / (np.linalg.norm(np.load("/tmp/oracle_minimol_cpu.npy")[idx]) * np.linalg.norm(r) + 1e-12))
                best = (mx, c, m)
        print(f"    mol {idx:2d} ({smiles[idx]:<24}): best_sign_max_abs={best[0]:.3e}  cos={best[1]:.8f}  mask={best[2]:08b}")

    # Also check strict CPU vs Metal parity!
    zc = np.load("/tmp/oracle_minimol_cpu.npy")
    zg = np.load("/tmp/oracle_minimol_gpu.npy")
    dg = np.abs(zc - zg)
    cg = float(np.mean(np.sum(zc * zg, axis=1) / (np.linalg.norm(zc, axis=1) * np.linalg.norm(zg, axis=1) + 1e-12)))
    print(f"  CPU vs Metal: max_abs={dg.max():.3e}  rmse={np.sqrt(np.mean(dg**2)):.3e}  cos={cg:.8f}")
    assert dg.max() < 1e-4, f"CPU vs Metal diff too high: {dg.max()}"


if __name__ == "__main__":
    main()
