"""Oracle verification: zcfm Uni-Mol2 (84M) vs official Uni-Mol2 PyTorch math."""

import subprocess
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import AllChem


ALLOWABLE = {
    "atomic_num": list(range(1, 119)) + ["misc"],
    "chirality": [
        "CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW",
        "CHI_TRIGONALBIPYRAMIDAL", "CHI_OCTAHEDRAL", "CHI_SQUAREPLANAR", "CHI_OTHER",
    ],
    "degree": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, "misc"],
    "charge": [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, "misc"],
    "numH": [0, 1, 2, 3, 4, 5, 6, 7, 8, "misc"],
    "rad": [0, 1, 2, 3, 4, "misc"],
    "hyb": ["SP", "SP2", "SP3", "SP3D", "SP3D2", "misc"],
    "arom": [False, True],
    "ring": [False, True],
    "bt": ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "misc"],
    "bs": ["STEREONONE", "STEREOZ", "STEREOE", "STEREOCIS", "STEREOTRANS", "STEREOANY"],
    "conj": [False, True],
}


def safe_idx(lst, val):
    return lst.index(val) if val in lst else len(lst) - 1


def featurize_mol(mol):
    N = mol.GetNumAtoms()
    src_tok = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int64)
    node_attr = []
    for a in mol.GetAtoms():
        node_attr.append([
            safe_idx(ALLOWABLE["chirality"], str(a.GetChiralTag())),
            safe_idx(ALLOWABLE["degree"], a.GetTotalDegree()),
            safe_idx(ALLOWABLE["charge"], a.GetFormalCharge()),
            safe_idx(ALLOWABLE["numH"], a.GetTotalNumHs()),
            safe_idx(ALLOWABLE["rad"], a.GetNumRadicalElectrons()),
            safe_idx(ALLOWABLE["hyb"], str(a.GetHybridization())),
            ALLOWABLE["arom"].index(a.GetIsAromatic()),
            ALLOWABLE["ring"].index(a.IsInRing()),
        ])
    atom_feat = np.array(node_attr, dtype=np.int64)
    for fi in range(8):
        atom_feat[:, fi] += 3 + fi * 16

    sp = np.full((N, N), 509, dtype=np.int64)
    np.fill_diagonal(sp, 0)
    edge_feat = np.full((N, N, 3), 2, dtype=np.int64)
    deg = np.zeros(N, dtype=np.int64)
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        deg[u] += 1
        deg[v] += 1
        sp[u, v] = sp[v, u] = 1
        ef = [
            safe_idx(ALLOWABLE["bt"], str(b.GetBondType())) + 4,
            ALLOWABLE["bs"].index(str(b.GetStereo())) + 20,
            ALLOWABLE["conj"].index(b.GetIsConjugated()) + 36,
        ]
        edge_feat[u, v] = edge_feat[v, u] = ef
    for k in range(N):
        sp = np.minimum(sp, sp[:, k:k+1] + sp[k:k+1, :])
    sp = np.minimum(sp, 509) + 1
    deg = deg + 2

    a0 = atom_feat[:, 0]
    pt = np.stack([
        np.repeat(a0[:, None], N, axis=1) + 1,
        np.repeat(a0[None, :], N, axis=0) + 129,
    ], axis=-1)
    conf = mol.GetConformer()
    pos = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(N)], dtype=np.float32)
    return src_tok, atom_feat, deg, edge_feat, sp, pt, pos


def pt_unimol2_forward(sd: dict, src_tok, atom_feat, deg, edge_feat, sp, pair_type, pos) -> np.ndarray:
    def lin(x, p, bias=True):
        return F.linear(x, sd[p + ".weight"], sd[p + ".bias"] if bias else None)

    def ln(x, p):
        return F.layer_norm(x, (x.shape[-1],), sd[p + ".weight"], sd[p + ".bias"], eps=1e-5)

    N = src_tok.shape[0]
    seq = N + 1
    tok_t = torch.from_numpy(src_tok)
    af_t = torch.from_numpy(atom_feat)
    deg_t = torch.from_numpy(deg)
    ef_t = torch.from_numpy(edge_feat)
    sp_t = torch.from_numpy(sp)
    pt_t = torch.from_numpy(pair_type)
    pos_t = torch.from_numpy(pos)

    x_a = F.embedding(af_t, sd["atom_feature.atom_encoder.weight"]).sum(dim=-2)
    x_a = x_a + F.embedding(deg_t, sd["atom_feature.degree_encoder.weight"])
    x_a = x_a + F.embedding(tok_t, sd["embed_tokens.weight"])
    vnode = sd["atom_feature.vnode_encoder.weight"]
    x = torch.cat([vnode, x_a], dim=0).unsqueeze(0)  # [1, seq, d]

    pd = sd["encoder.pair_layer_norm.weight"].shape[0]
    pair = torch.zeros((1, seq, seq, pd), dtype=torch.float32)
    t = sd["edge_feature.vnode_virtual_distance.weight"].view(1, 1, pd)
    pair[:, 1:, 0, :] = t
    pair[:, 0, :, :] = t
    pair[:, 1:, 1:, :] = (
        F.embedding(sp_t, sd["edge_feature.shorest_path_encoder.weight"])
        + F.embedding(ef_t, sd["edge_feature.edge_encoder.weight"]).mean(dim=-2)
    ).unsqueeze(0)

    # SE3InvariantKernel
    delta = pos_t.unsqueeze(0) - pos_t.unsqueeze(1)
    dist = delta.norm(dim=-1)
    mul = F.embedding(pt_t, sd["se3_invariant_kernel.gaussian.mul.weight"]).abs().sum(dim=-2)
    gb = F.embedding(pt_t, sd["se3_invariant_kernel.gaussian.bias.weight"]).sum(dim=-2)
    x_aff = (mul * dist.unsqueeze(-1) + gb).expand(-1, -1, 128)
    mean = sd["se3_invariant_kernel.gaussian.mean"]
    std = float((mean[1] - mean[0]).item())
    a = (2.0 * 3.14159) ** 0.5
    g = torch.exp(-0.5 * ((x_aff - mean) / std) ** 2) / (a * std)
    g = F.gelu(lin(g, "se3_invariant_kernel.out_proj.layer1"))
    g = lin(g, "se3_invariant_kernel.out_proj.layer2")
    pair[:, 1:, 1:, :] = pair[:, 1:, 1:, :] + g.unsqueeze(0)

    x = ln(x, "encoder.layer_norm")
    pair = ln(pair, "encoder.pair_layer_norm")

    num_heads = sd["encoder.layers.0.self_attn.linear_bias.bias"].shape[0]
    d = x.shape[-1]
    hd = d // num_heads
    scale = hd ** -0.5
    op_mask = torch.full((1, seq, 1), seq ** -0.5)
    op_norm = 1.0 / (1e-3 + torch.einsum("...bc,...dc->...bdc", op_mask, op_mask))
    pair_mask = torch.full((1, seq, seq, 1), seq ** -0.5)

    for li in range(12):
        lp = f"encoder.layers.{li}"
        res = x
        xn = ln(x, f"{lp}.self_attn_layer_norm")
        q = lin(xn, f"{lp}.self_attn.linear_q", bias=False) * scale
        k = lin(xn, f"{lp}.self_attn.linear_k", bias=False)
        v = lin(xn, f"{lp}.self_attn.linear_v", bias=False)
        q = q.view(1, seq, num_heads, hd).transpose(1, 2)
        k = k.view(1, seq, num_heads, hd).transpose(1, 2)
        v = v.view(1, seq, num_heads, hd).transpose(1, 2)
        attn = q @ k.transpose(-1, -2)
        bias = lin(pair, f"{lp}.self_attn.linear_bias").permute(0, 3, 1, 2)
        probs = F.softmax(attn + bias, dim=-1)
        o = (probs @ v).transpose(1, 2).contiguous().view(1, seq, d)
        x = res + lin(o, f"{lp}.self_attn.linear_o")

        xn = ln(x, f"{lp}.final_layer_norm")
        x = x + lin(F.gelu(lin(xn, f"{lp}.ffn.linear_1")), f"{lp}.ffn.linear_2")

        # OPM
        xn = ln(x, f"{lp}.x_layer_norm_opm")
        ab = lin(xn, f"{lp}.opm.linear_in") * op_mask
        a_t, b_t = ab.chunk(2, dim=-1)
        ph = a_t.shape[-1]
        outer = (a_t.view(1, seq, 1, ph, 1) * b_t.view(1, 1, seq, 1, ph)).view(1, seq, seq, ph * ph)
        pair = pair + lin(outer, f"{lp}.opm.linear_out") * op_norm

        # TriMul
        zn = ln(pair, f"{lp}.pair_layer_norm_trimul")
        gm = lin(zn, f"{lp}.pair_tri_mul.linear_g")
        ab = lin(zn, f"{lp}.pair_tri_mul.linear_ab_p") * pair_mask * torch.sigmoid(lin(zn, f"{lp}.pair_tri_mul.linear_ab_g"))
        a_t, b_t = ab.chunk(2, dim=-1)
        a1 = a_t.permute(0, 3, 1, 2)
        b1 = b_t.transpose(-1, -3)
        tm = torch.matmul(a1, b1)
        b2 = b_t.permute(0, 3, 1, 2)
        a2 = a_t.transpose(-1, -3)
        tm = (tm + torch.matmul(b2, a2)).permute(0, 2, 3, 1)
        tm = lin(ln(tm, f"{lp}.pair_tri_mul.layer_norm_out"), f"{lp}.pair_tri_mul.linear_z")
        pair = pair + gm * tm

        # Pair FFN
        zn = ln(pair, f"{lp}.pair_layer_norm_ffn")
        pair = pair + lin(F.gelu(lin(zn, f"{lp}.pair_ffn.linear_1")), f"{lp}.pair_ffn.linear_2")

    return x[0, 0, :].numpy().astype(np.float32)


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    zcfm_bin = repo / "zig-out/bin/zcfm"
    smi_path = repo / "tests/oracle_smiles.txt"
    smiles = [l.strip() for l in smi_path.read_text().splitlines() if l.strip()]

    sdf_path = Path("/tmp/oracle_unimol2.sdf")
    w = Chem.SDWriter(str(sdf_path))
    for s in smiles:
        m = Chem.AddHs(Chem.MolFromSmiles(s))
        AllChem.EmbedMolecule(m, randomSeed=42)
        AllChem.UFFOptimizeMolecule(m)
        m = Chem.RemoveHs(m)
        w.write(m)
    w.close()

    # Re-read exact 4-decimal SDF coordinates
    mols = [m for m in Chem.SDMolSupplier(str(sdf_path), removeHs=True) if m is not None]
    ck = torch.load(Path.home() / ".cache/zcfm/unimol2/checkpoint_84m.pt", map_location="cpu", weights_only=False)
    sd = {k: v.detach().float() for k, v in ck["model"].items()}

    t0 = time.perf_counter()
    refs = []
    with torch.no_grad():
        for m in mols:
            refs.append(pt_unimol2_forward(sd, *featurize_mol(m)))
    ref = np.stack(refs, axis=0)
    pt_ms = (time.perf_counter() - t0) * 1e3
    print(f"PyTorch Uni-Mol2 84M CPU: {pt_ms:.2f} ms, shape={ref.shape}")

    for flag, label in [("--cpu", "zcfm CPU"), ("--gpu", "zcfm Metal")]:
        out_npy = Path(f"/tmp/oracle_unimol2_{flag[2:]}.npy")
        res = subprocess.run(
            [str(zcfm_bin), "encode", "--model", "unimol2", "--input", str(sdf_path), "--out", str(out_npy), flag],
            capture_output=True, text=True, check=True,
        )
        z = np.load(out_npy)
        assert z.shape == ref.shape and np.all(np.isfinite(z))
        diff = np.abs(z - ref)
        rmse = float(np.sqrt(np.mean(diff**2)))
        rel_max = float(diff.max() / (np.abs(ref).max() + 1e-12))
        cos = float(np.mean(np.sum(z * ref, axis=1) / (np.linalg.norm(z, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)))
        print(f"  {label}: {res.stdout.strip()} {res.stderr.strip()}")
        print(f"    max_abs={diff.max():.3e}  rel_max={rel_max:.3e}  rmse={rmse:.3e}  cos={cos:.8f}")
        assert rel_max < 1e-5, f"{label} rel_max too high: {rel_max}"
        assert cos > 0.99999, f"{label} cos too low: {cos}"
    print("PASS: Uni-Mol2 84M oracle verified.")


if __name__ == "__main__":
    main()
