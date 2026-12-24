"""Oracle verification: zmol Monroe (GRIT 3D+stereo) vs official blazejba/Monroe PyTorch."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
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


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    smi_path = repo / "tests/oracle_smiles.txt"
    smiles = [s.strip() for s in smi_path.read_text().splitlines() if s.strip()]
    zmol_bin = repo / "zig-out/bin/zmol"

    # Build a clean standalone Monroe PyTorch oracle using downloaded monroe/model files
    ref_dir = Path.home() / ".cache/zmol/ref/monroe"
    src_dir = Path.home() / ".cache/zmol/monroe"
    import types
    monroe_pkg = types.ModuleType("monroe")
    model_pkg = types.ModuleType("monroe.model")
    sys.modules["monroe"] = monroe_pkg
    sys.modules["monroe.model"] = model_pkg

    # Patch importlib.resources.open_text for periodic_table.csv
    import importlib.resources
    orig_open_text = importlib.resources.open_text
    def patched_open_text(pkg, resource, *a, **kw):
        if pkg == "monroe.assets" and resource == "periodic_table.csv":
            return (ref_dir / "periodic_table.csv").open("r")
        return orig_open_text(pkg, resource, *a, **kw)
    importlib.resources.open_text = patched_open_text

    import importlib.util
    for mod_name in ("constants", "featurizer", "grit"):
        spec = importlib.util.spec_from_file_location(f"monroe.model.{mod_name}", ref_dir / f"{mod_name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"monroe.model.{mod_name}"] = mod
        spec.loader.exec_module(mod)

    constants = sys.modules["monroe.model.constants"]
    featurizer = sys.modules["monroe.model.featurizer"]
    grit_mod = sys.modules["monroe.model.grit"]
    from torch_geometric.data import Data

    cfg = json.loads((src_dir / "config.json").read_text())["encoder"]
    encoder = grit_mod.GritTransformer(
        node_feature_vocab=constants.NODE_FEAT_LIST_ONE_HOT,
        edge_feature_vocab=constants.EDGE_FEAT_LIST_ONE_HOT,
        node_float_dim=len(constants.NODE_FEAT_LIST_FLOAT),
        **cfg,
    ).eval()
    raw_sd = torch.load(src_dir / "weights.pt", map_location="cpu", weights_only=False)
    enc_sd = {k.replace("._orig_mod.", ".")[len("encoder."):]: v for k, v in raw_sd.items() if k.replace("._orig_mod.", ".").startswith("encoder.")}
    encoder.load_state_dict(enc_sd, strict=True)

    with tempfile.TemporaryDirectory() as td:
        sdf_path = Path(td) / "mols.sdf"
        writer = Chem.SDWriter(str(sdf_path))
        refs = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for s in smiles:
                mol = Chem.AddHs(Chem.MolFromSmiles(s))
                Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
                params = AllChem.ETKDGv3()
                params.randomSeed = 42
                params.enforceChirality = True
                params.useRandomCoords = True
                AllChem.EmbedMolecule(mol, params)
                mp = AllChem.MMFFGetMoleculeProperties(mol, "MMFF94s")
                if mp is not None:
                    AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s", maxIters=200)
                else:
                    AllChem.UFFOptimizeMolecule(mol, maxIters=200)
                writer.write(mol)
        writer.close()

        # Re-read exact 4-decimal SDF coordinates so PyTorch and zmol see identical floats.
        refs = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for mol in Chem.SDMolSupplier(str(sdf_path), removeHs=False):
                Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
                pos = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32)
                d = featurizer.build_from_mol_and_coords(
                    mol=mol, pos_rdkit=pos, pos=None, stereo_augmentation=True, symmetrize=True
                )
                batch = Data(
                    x=torch.from_numpy(d["node_float"]),
                    node_codes=torch.from_numpy(d["node_codes"]).long(),
                    pos_in=torch.from_numpy(d["pos_rdkit"]),
                    edge_index=torch.from_numpy(d["edge_index"]).long(),
                    edge_codes=torch.from_numpy(d["edge_codes"]).long(),
                    batch=torch.zeros(d["node_float"].shape[0], dtype=torch.long),
                    num_nodes=d["node_float"].shape[0],
                )
                g_emb, _ = encoder(batch)
                refs.append(g_emb[0].numpy().astype(np.float32))
        pt_ms = (time.perf_counter() - t0) * 1000.0
        ref = np.stack(refs)

        for flag in ("--cpu", "--gpu"):
            out_npy = Path(td) / f"mr_{flag[2:]}.npy"
            res = subprocess.run(
                [str(zmol_bin), "encode", "--model", "monroe", "--input", str(sdf_path), "--out", str(out_npy), flag],
                capture_output=True,
                text=True,
                check=True,
            )
            got = np.load(out_npy)
            max_abs, rmse, cos = metrics(ref, got)
            print(f"monroe SDF {flag}   | max_abs={max_abs:.3e} rmse={rmse:.3e} cos={cos:.8f} | {res.stderr.strip()}")
            assert max_abs < 1e-4 and cos > 0.9999

        out_smi = Path(td) / "mr_smi.npy"
        res_s = subprocess.run(
            [str(zmol_bin), "encode", "--model", "monroe", "--input", str(smi_path), "--out", str(out_smi), "--cpu"],
            capture_output=True,
            text=True,
            check=True,
        )
        m_s, r_s, c_s = metrics(ref, np.load(out_smi))
        print(f"monroe SMILES --cpu| max_abs={m_s:.3e} rmse={r_s:.3e} cos={c_s:.6f} (zchem vs RDKit conformers) | {res_s.stderr.strip()}")

    print(f"PyTorch CPU reference time (SDF): {pt_ms:.1f} ms")


if __name__ == "__main__":
    main()
