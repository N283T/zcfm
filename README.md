# zmol

Pure-Zig 0.17.1 inference suite for **5 Chemical Foundation Models (CFMs)** with SIMD CPU (`aarch64 NEON` + macOS Accelerate AMX) and Apple Metal GPU acceleration. No Python runtime is required at inference time.

## Supported Models

| Model | Upstream Source | Architecture | Output Dim | Input |
|---|---|---|---|---|
| **Baby-Omni** | `N283T/baby-chemeleon` (`v1.0.0`, `baby-omni.pt`) | Chemprop v2 (`d_v=72, d_e=14`), 6-hop `JKBondMessagePassing` (LeakyReLU 0.1 + learned per-channel softmax JK), `PNAReadout` (`pna_log`; also supports `dmpnn` + `pna_sum`/`mean`/`sum`/`norm`) | `512` (MRL: `64\|128\|256\|512`) | SMILES |
| **ChemBERTa-77M-MTR** | `DeepChem/ChemBERTa-77M-MTR` | RoBERTa encoder, 3 layers, `hidden=384, heads=12, intermediate=464, max_pos=515, eps=1e-12`, `pad_token_id=1` position offset, exact erf GELU | `384` (`mean` / `cls`) | SMILES |
| **MoLFormer-XL-both-10pct** | `ibm-research/MoLFormer-XL-both-10pct` | 12-layer `MolformerModel`, `hidden=768, heads=12, intermediate=768, max_pos=202`, RoPE + deterministic 32-feature ReLU linear attention, final LayerNorm | `768` (`mean` / `cls`) | SMILES |
| **Uni-Mol** (`no_h`) | `dptech/Uni-Mol-Models` (`mol_pre_no_h_220816.pt`) | 15-layer pre-LN `TransformerEncoderWithPair`, `embed_dim=512, ffn=2048, heads=64`, 128-kernel `GaussianLayer` pairwise distance + pair-type bias propagation | `512` (`cls` / `mean`) | `.sdf` or SMILES (`zchem` ETKDGv3 + UFF) |
| **Monroe** | `blazejba/Monroe` (`checkpoints/default/weights.pt`) | 10-layer GRIT 3D+stereo transformer, `hidden=720, heads=10, emb=128, walk_len=16, rbf=32`, RRWP, stereo virtual edges (`E/Z`, `R/S`), virtual node, BatchNorm1d, multi-head gated attention pooling | `720` | `.sdf` or SMILES (`zchem` ETKDGv3 + MMFF94s/UFF) |

## Build

Requires Zig **0.17.1** and a sibling checkout of [`zchem`](https://github.com/N283T/zchem) at `../zchem`.

```bash
zig build -Doptimize=ReleaseFast
zig build test --summary all
```

## Export Weights

Downloaded checkpoints and exported `.safetensors` files are kept out of git (default location: `~/.cache/zmol/safetensors/` or repo-local `weights/`):

```bash
uv run --with torch --with safetensors --with numpy python scripts/export_baby_omni_safetensors.py
uv run --with torch --with safetensors --with numpy python scripts/export_chemberta_safetensors.py
uv run --with torch --with safetensors --with numpy python scripts/export_molformer_safetensors.py
uv run --with torch --with safetensors --with numpy python scripts/export_unimol_safetensors.py
uv run --with torch --with safetensors --with numpy python scripts/export_monroe_safetensors.py
```

## CLI Usage

```bash
# Check environment, Metal GPU, and available weights
zmol doctor
zmol list

# Encode SMILES or SDF molecules to float32 2D .npy (compatible with ztab) or .csv
zmol encode --model baby-omni --input tests/oracle_smiles.txt --out out.npy --dim 512 --cpu
zmol encode --model chemberta --input tests/oracle_smiles.txt --out out.npy --pool mean --cpu
zmol encode --model molformer --input tests/oracle_smiles.txt --out out.npy --pool mean --cpu
zmol encode --model unimol    --input mols.sdf                --out out.npy --pool cls  --gpu
zmol encode --model monroe    --input mols.sdf                --out out.csv --cpu
```

## Oracle Verification (12 Diverse Drug/Chemical SMILES)

Evaluated on macOS ARM64 (**Apple M5 Ultra**) against PyTorch references using `tests/oracle_smiles.txt` (aspirin, caffeine, ibuprofen, nitrobenzene, DDT, fused thioamide, *E*-bromoacrylonitrile, indole, cyclododecane, salbutamol, tyrosine zwitterion, (*S*)-nicotine):

| Model | Mode | Backend | Max Abs Diff | RMSE | Cosine Sim | zmol Time | PyTorch CPU Time |
|---|---|---|---:|---:|---:|---:|---:|
| **Baby-Omni** (512d) | SMILES | CPU | `1.431e-06` | `2.309e-07` | `1.00000000` | 17.56 ms | 23.0 ms |
| **Baby-Omni** (512d) | SMILES | Metal | `1.144e-05` | `8.865e-07` | `1.00000000` | 51.01 ms | 23.0 ms |
| **Baby-Omni** (`--dim 128`) | SMILES | CPU | `1.192e-06` | — | — | 8.11 ms | — |
| **ChemBERTa-77M-MTR** (384d) | mean | CPU | `1.371e-06` | `2.014e-07` | `1.00000000` | 59.05 ms | 30.7 ms |
| **ChemBERTa-77M-MTR** (384d) | mean | Metal | `1.371e-06` | `2.014e-07` | `1.00000000` | 164.29 ms | 30.7 ms |
| **ChemBERTa-77M-MTR** (384d) | cls | CPU | `9.239e-07` | `1.866e-07` | `1.00000000` | — | — |
| **MoLFormer-XL-both-10pct** (768d) | mean (det. FM) | CPU | `3.707e-06` | `5.291e-07` | `1.00000000` | 318.85 ms | 414.5 ms |
| **MoLFormer-XL-both-10pct** (768d) | mean (det. FM) | Metal | `3.707e-06` | `5.291e-07` | `1.00000000` | 529.49 ms | 414.5 ms |
| **Uni-Mol** (`no_h`, 512d) | SDF (exact 3D) | CPU | `5.358e-05` | `6.030e-06` | `1.00000000` | 119.50 ms | 148.5 ms |
| **Uni-Mol** (`no_h`, 512d) | SDF (exact 3D) | Metal | `5.358e-05` | `6.030e-06` | `1.00000000` | 459.23 ms | 148.5 ms |
| **Uni-Mol** (`no_h`, 512d) | SMILES (`zchem` vs RDKit) | CPU | `2.849e-01` | `3.805e-02` | `0.999228` | 152.36 ms | — |
| **Monroe** (GRIT, 720d) | SDF (exact 3D) | CPU | `2.861e-06` | `2.169e-07` | `1.00000000` | 212.95 ms | 330.8 ms |
| **Monroe** (GRIT, 720d) | SDF (exact 3D) | Metal | `2.146e-06` | `2.145e-07` | `1.00000000` | 722.22 ms | 330.8 ms |
| **Monroe** (GRIT, 720d) | SMILES (`zchem` vs RDKit) | CPU | `2.221e-01` | `1.865e-02` | `0.998855` | 242.53 ms | — |

## Scientific & Implementation Caveats

- **ChemBERTa-77M-MTR tokenization**: The published HuggingFace `tokenizer.json` has `merges: []` and `unk_token: null`, causing `AutoTokenizer` to tokenize at single-character level and silently drop characters not in the 33 single-char tokens (e.g. `l` in `Cl`, `[`, `]`, `@`, `H`, `+`). `zmol` replicates this exact behavior to match HF PyTorch embeddings.
- **MoLFormer `deterministic_eval`**: Upstream `config.json` defaults `deterministic_eval` to `false`, which resamples orthogonal random feature weights on every forward pass. `zmol` exports and uses the checkpoint's stored `feature_map.weight` buffers deterministically (matching HF with `deterministic_eval=True`).
- **3D conformer differences (`zchem` vs RDKit)**: On identical `.sdf` coordinates, Uni-Mol and Monroe match PyTorch to `cos = 1.00000000`. Note that RDKit's V2000 SDF writer rounds coordinates to 4 decimal places (`±5e-5 Å`), so oracle scripts re-read the serialized SDF file to compare identical float inputs. From SMILES alone, pure-Zig `zchem.embed` (ETKDGv3 + UFF/MMFF94s) produces valid alternative low-energy conformers yielding `cos ≈ 0.9992` (Uni-Mol) and `cos ≈ 0.9989` (Monroe) relative to RDKit's conformers.
- **Monroe CIP neighbor tie-breaking**: For *R*/*S* stereocenters, `zmol` uses `zchem.legacy_cip.assign` for the *R*/*S* label and an approximate atomic-number/neighbor-shell rank (`computeApproxCipRanks`) to order substituents for `chi_star`/`chi_circle` virtual edges. This matched all tested molecules (including ibuprofen and (*S*)-nicotine) to `2.86e-6`, though highly symmetric distant-shell stereocenters could differ in substituent edge ordering.
- **Metal vs CPU throughput**: The current `--gpu` path executes individual `gemm_nt_f32` Metal kernel launches with per-call unified-memory buffer allocation rather than GPU-resident weight caching and batched command buffers. This guarantees strict numerical parity (`< 1.2e-5`), but on small 12-molecule batches macOS Accelerate AMX (`--cpu`) has lower dispatch overhead and is faster (outperforming PyTorch CPU on 4 of 5 models).
