# zcfm

Pure-Zig 0.17.1 inference suite for **8 Chemical Foundation Models (CFMs)** with SIMD CPU (`aarch64 NEON` + macOS Accelerate AMX) and Apple Metal GPU acceleration (GPU-resident weight cache, bump-allocated unified-memory scratch arena, `simdgroup_float8x8` FP32 GEMM, and single-command-buffer batched execution). No Python runtime is required at inference time.

## Supported Models

| Model | Upstream Source | Architecture | Output Dim | Input |
|---|---|---|---|---|
| **Baby-Omni** | `N283T/baby-chemeleon` (`v1.0.0`, `baby-omni.pt`) | Chemprop v2 (`d_v=72, d_e=14`), 6-hop `JKBondMessagePassing` (LeakyReLU 0.1 + learned per-channel softmax JK), `PNAReadout` (`pna_log`; also supports `dmpnn` + `pna_sum`/`mean`/`sum`/`norm`) | `512` (MRL: `64\|128\|256\|512`) | SMILES |
| **CheMeleon** | `JacksonBurns/chemeleon` (Zenodo `15460715`, `chemeleon_mp.pt`) | Chemprop v2 (`d_v=72, d_e=14`), 6-hop `BondMessagePassing` (`d_h=2048`, ReLU, `MeanAggregation`) | `2048` | SMILES |
| **MiniMol** | `graphcore-research/minimol` (`minimol_v1`, `state_dict.pth`) | Graphium 16-layer `GINEConv` (`hid=336, e_hid=168, out=512`, `LayerNorm` + `GELU`, simple residual, `VirtualNode(logsum)`, baked MuReadout `width_mult=2.0`), `LapPE` (`num_pos=8` DeepSet) + `RWSE` (`k=16` MLP), `global_max_pool` | `512` | SMILES |
| **ChemBERTa-77M-MTR** | `DeepChem/ChemBERTa-77M-MTR` | RoBERTa encoder, 3 layers, `hidden=384, heads=12, intermediate=464, max_pos=515, eps=1e-12`, `pad_token_id=1` position offset, exact erf GELU | `384` (`mean` / `cls`) | SMILES |
| **MoLFormer-XL-both-10pct** | `ibm-research/MoLFormer-XL-both-10pct` | 12-layer `MolformerModel`, `hidden=768, heads=12, intermediate=768, max_pos=202`, RoPE + deterministic 32-feature ReLU linear attention, final LayerNorm | `768` (`mean` / `cls`) | SMILES |
| **Uni-Mol** (`no_h`) | `dptech/Uni-Mol-Models` (`mol_pre_no_h_220816.pt`) | 15-layer pre-LN `TransformerEncoderWithPair`, `embed_dim=512, ffn=2048, heads=64`, 128-kernel `GaussianLayer` pairwise distance + pair-type bias propagation | `512` (`cls` / `mean`) | `.sdf` or SMILES (`zchem` ETKDGv3 + UFF) |
| **Uni-Mol2** (`84M`) | `dptech/Uni-Mol2` (`modelzoo/84M/checkpoint.pt`) | 12-layer two-track Atom+Pair Graph+3D Transformer (`embed=768, pair=512, pair_hid=64, ffn=768, heads=48`), OGB atom/edge features, Floyd-Warshall shortest path, 128-kernel `SE3InvariantKernel`, `OuterProduct`, `TriangleMultiplication` | `768` (`cls` / `mean`) | `.sdf` or SMILES (`zchem` ETKDGv3 + UFF) |
| **Monroe** | `blazejba/Monroe` (`checkpoints/default/weights.pt`) | 10-layer GRIT 3D+stereo transformer, `hidden=720, heads=10, emb=128, walk_len=16, rbf=32`, RRWP, stereo virtual edges (`E/Z`, `R/S`), virtual node, BatchNorm1d, multi-head gated attention pooling | `720` | `.sdf` or SMILES (`zchem` ETKDGv3 + MMFF94s/UFF) |

## Build

Requires Zig **0.17.1** and a sibling checkout of [`zchem`](https://github.com/N283T/zchem) at `../zchem`.

```bash
zig build -Doptimize=ReleaseFast
zig build test --summary all
```

## Export Weights

Downloaded checkpoints and exported `.safetensors` files are kept out of git (default location: `~/.cache/zcfm/safetensors/` or repo-local `weights/`):

```bash
uv run --with torch --with safetensors --with numpy python scripts/export_baby_omni_safetensors.py
uv run --with torch --with safetensors --with numpy python scripts/export_chemeleon_safetensors.py
uv run --with torch --with safetensors --with numpy python scripts/export_minimol_safetensors.py
uv run --with torch --with safetensors --with numpy python scripts/export_chemberta_safetensors.py
uv run --with torch --with safetensors --with numpy python scripts/export_molformer_safetensors.py
uv run --with torch --with safetensors --with numpy python scripts/export_unimol_safetensors.py
uv run --with torch --with safetensors --with numpy python scripts/export_unimol2_safetensors.py
uv run --with torch --with safetensors --with numpy python scripts/export_monroe_safetensors.py
```

## CLI Usage

```bash
# Check environment, Metal GPU, and available weights
zcfm doctor
zcfm list

# Encode SMILES or SDF molecules to float32 2D .npy (compatible with ztab) or .csv
zcfm encode --model baby-omni --input tests/oracle_smiles.txt --out out.npy --dim 512 --gpu
zcfm encode --model chemeleon --input tests/oracle_smiles.txt --out out.npy --gpu
zcfm encode --model minimol   --input tests/oracle_smiles.txt --out out.npy --cpu
zcfm encode --model chemberta --input tests/oracle_smiles.txt --out out.npy --pool mean --gpu
zcfm encode --model molformer --input tests/oracle_smiles.txt --out out.npy --pool mean --gpu
zcfm encode --model unimol    --input mols.sdf                --out out.npy --pool cls  --gpu
zcfm encode --model unimol2   --input mols.sdf                --out out.npy --pool cls  --gpu
zcfm encode --model monroe    --input mols.sdf                --out out.csv --cpu
```

## Metal Architecture (GPU-Resident Weights + Batched Command Buffers)

`src/metal.zig` compiles MSL 3.1 kernels at runtime via Objective-C (`dlopen` + `objc_msgSend`) with `fastMathEnabled = false` for strict FP32 parity:
- **GPU-resident weight cache**: weights are wrapped via zero-copy `newBufferWithBytesNoCopy` (when page-aligned) or uploaded once into persistent `MTLBuffer`s keyed by `(ptr, len)`.
- **Reusable scratch arena**: bump-allocated 64 MiB unified-memory `MTLBuffer` slabs (256-byte aligned), reset at `beginBatch()` with zero per-call buffer allocations after warmup.
- **Fast FP32 GEMM**: Apple7+ `simdgroup_float8x8` (`gemm_nt_sg_f32`, 32×32 tile, 4 simdgroups) for `M >= 8`, `simd_sum` GEMV (`gemv_nt_f32`) for `M == 1`, and 16×16 tiled fallback for `2 <= M < 8`.
- **Single-command-buffer execution**: full forward passes (all layers + norms + activations + attention + pooling) run on GPU for `baby-omni`, `chemeleon` (batched `BatchGraph`), `chemberta`, `molformer`, `unimol`, and `unimol2`.

## Oracle Verification (12 Diverse Drug/Chemical Molecules)

Evaluated on macOS ARM64 (**Apple M5 Ultra**, 64 GPU cores, 96 GiB unified memory) against PyTorch FP32 references using `tests/oracle_smiles.txt` (aspirin, caffeine, ibuprofen, nitrobenzene, DDT, fused thioamide, *E*-bromoacrylonitrile, indole, cyclododecane, salbutamol, tyrosine zwitterion, (*S*)-nicotine):

| Model | Mode | Backend | Max Abs Diff | RMSE | Cosine Sim | zcfm Time (12) | PyTorch CPU (12) |
|---|---|---|---:|---:|---:|---:|---:|
| **Baby-Omni** (512d) | SMILES | CPU | `1.192e-06` | `2.247e-07` | `1.00000000` | `16.08 ms` | `23.0 ms`† |
| **Baby-Omni** (512d) | SMILES | Metal | `1.281e-06` | `2.993e-07` | `1.00000000` | **`9.41 ms`** | `23.0 ms`† |
| **Baby-Omni** (`--dim 128`) | SMILES | CPU | `9.537e-07` | `2.336e-07` | `1.00000000` | — | — |
| **CheMeleon** (2048d) | SMILES | CPU | `2.384e-07` | `9.367e-09` | `1.00000000` | `34.60 ms` | `17.94 ms` |
| **CheMeleon** (2048d) | SMILES | Metal | `2.384e-07` | `1.018e-08` | `1.00000000` | **`17.17 ms`** | `17.94 ms` |
| **MiniMol** (512d) | SMILES (raw Jacobi vs SciPy) | CPU / Metal | `2.381e-02` | `2.608e-03` | `0.999996` (min `0.999988`) | **`24.92 ms`** / `106.00 ms` | `194.11 ms` |
| **MiniMol** (512d) | SMILES (sign-aligned non-deg.) | CPU | `3.338e-06` (`Br/C=C/C#N`) / `4.053e-06` (indole) | — | `1.00000000` | — | — |
| **MiniMol** (512d) | CPU vs Metal | — | `6.676e-06` | `8.364e-07` | `1.00000000` | — | — |
| **ChemBERTa-77M-MTR** (384d) | mean | CPU | `1.371e-06` | `2.014e-07` | `1.00000000` | `30.19 ms` | `35.3 ms` |
| **ChemBERTa-77M-MTR** (384d) | mean | Metal | `1.192e-06` | `2.006e-07` | `1.00000000` | **`27.74 ms`** | `35.3 ms` |
| **ChemBERTa-77M-MTR** (384d) | cls | CPU | `9.239e-07` | `1.866e-07` | `1.00000000` | — | — |
| **MoLFormer-XL-both-10pct** (768d) | mean (det. FM) | CPU | `4.500e-06` | `6.881e-07` | `0.99999994` | `340.41 ms` | `553.5 ms` |
| **MoLFormer-XL-both-10pct** (768d) | mean (det. FM) | Metal | `4.768e-06` | `6.765e-07` | `1.00000000` | **`155.03 ms`** | `553.5 ms` |
| **Uni-Mol** (`no_h`, 512d) | SDF (exact 3D) | CPU | `5.335e-05` | `5.628e-06` | `1.00000000` | `287.97 ms` | `164.4 ms` |
| **Uni-Mol** (`no_h`, 512d) | SDF (exact 3D) | Metal | `5.311e-05` | `5.503e-06` | `1.00000000` | **`100.87 ms`** | `164.4 ms` |
| **Uni-Mol** (`no_h`, 512d) | SMILES (`zchem` vs RDKit) | CPU | `2.849e-01` | `3.805e-02` | `0.999228` | `146.14 ms` | — |
| **Uni-Mol2** (`84M`, 768d) | SDF (exact 3D) | CPU | `1.831e-04` (`rel=2.96e-07`) | `4.289e-06` | `1.00000000` | `384.55 ms` | `412.83 ms` |
| **Uni-Mol2** (`84M`, 768d) | SDF (exact 3D) | Metal | `1.831e-04` (`rel=2.96e-07`) | `4.278e-06` | `1.00000000` | **`264.88 ms`** | `412.83 ms` |
| **Monroe** (GRIT, 720d) | SDF (exact 3D) | CPU | `2.861e-06` | `2.169e-07` | `1.00000000` | **`219.22 ms`** | `310.9 ms` |
| **Monroe** (GRIT, 720d) | SDF (exact 3D) | Metal | `2.146e-06` | `2.145e-07` | `1.00000000` | `376.86–435.83 ms` | `310.9 ms` |
| **Monroe** (GRIT, 720d) | SMILES (`zchem` vs RDKit) | CPU | `2.221e-01` | `1.865e-02` | `0.998855` | `230.68 ms` | — |

†Note: PyTorch `verify_baby_omni_oracle.py` cold import/compile time can spike on first run (`17.1 s`); warm steady-state baseline is `~23 ms`.

## Throughput Benchmarks: Old Metal vs New Metal vs CPU (12 & 256 Molecules)

| Model | Old Metal (12) | New Metal (12) | CPU (12) | Old Metal (256) | New Metal (256) | CPU (256) | 256 Metal Speedup vs Old |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baby-Omni** (512d) | `48.03 ms` | **`9.41 ms`** | `16.08 ms` | `754.28 ms` | **`22.29 ms`** (`11,485 mol/s`) | `75.72 ms` | **33.8×** |
| **CheMeleon** (2048d) | — | **`17.17 ms`** | `34.60 ms` | — | **`58.47 ms`** (`4,378 mol/s`) | `190.98 ms` | **3.3× vs CPU** |
| **MiniMol** (512d) | — | `106.00 ms` | **`24.92 ms`** | — | `1904.61 ms` | **`407.72 ms`** | — |
| **ChemBERTa** (384d) | `73.22 ms` | **`27.74 ms`** | `30.19 ms` | `1162.62 ms` | `331.34 ms` | **`169.58 ms`** | **3.5×** |
| **MoLFormer** (768d) | `436.28 ms` | **`155.03 ms`** | `340.41 ms` | `9084.41 ms` | **`2605.54 ms`** | `2762.92 ms` | **3.5×** |
| **Uni-Mol** (512d, SDF) | `418.76 ms` | **`100.87 ms`** | `287.97 ms` | — | **`1503.52 ms`** | `1929.02 ms` | **4.2× (12)** |
| **Uni-Mol2** (`84M`, 768d, SDF) | — | **`264.88 ms`** | `415.18 ms` | — | **`4570.27 ms`** | `7239.36 ms` | **1.6× vs CPU** |
| **Monroe** (720d, SDF) | `613.08 ms` | `435.83 ms` | **`219.22 ms`** | — | `7534.16 ms` | **`3702.72 ms`** | **1.4× (12)** |

## Scientific & Implementation Caveats

- **MiniMol Laplacian PE sign/degeneracy**: Upstream `graphium` `LapPENodeEncoder` applies random sign flips only during training (`self.training == True`) and does **not** canonicalize eigenvector signs or degenerate-eigenspace rotations at eval time. Consequently, different eigensolvers (pure-Zig cyclic Jacobi vs SciPy `eigh`) can produce flipped eigenvector signs, yielding raw end-to-end `max_abs = 2.381e-02` (`mean_cos = 0.999996`, `min_cos = 0.999988`) across the 12 test molecules. Sign-aligning the 8 eigenvectors on non-degenerate graphs (`Br/C=C/C#N`, indole) confirms exact network parity (`3.338e-06` and `4.053e-06`, `cos = 1.000000`).
- **Uni-Mol2 84M FP32 scale**: Uni-Mol2 CLS token outputs have L2 norm `~650` (max component `~619`), where 1 IEEE-754 `float32` ULP is `6.104e-05`. Observed `max_abs = 1.831e-04` is exactly `3 ULPs` (`rel_max = 2.96e-07`, `rmse = 4.28e-06`, `cos = 1.00000000`).
- **Per-layer CPU↔GPU sync on MiniMol and Monroe**: `minimol` (16 `GINEConv` + `VirtualNode` layers) and `monroe` (10 sparse GRIT edge-attention layers) still sync to CPU between layer GEMMs, so macOS Accelerate AMX (`--cpu`) has lower dispatch latency than `--gpu`. Similarly, `chemberta` at 256 single-molecule launches (3 small layers, `hidden=384`) is faster on CPU; adding padded sequence batching for Transformers is future work.
- **ChemBERTa-77M-MTR tokenization**: The published HuggingFace `tokenizer.json` has `merges: []` and `unk_token: null`, causing `AutoTokenizer` to tokenize at single-character level and silently drop characters not in the 33 single-char tokens (e.g. `l` in `Cl`, `[`, `]`, `@`, `H`, `+`). `zcfm` replicates this exact behavior to match HF PyTorch embeddings.
- **MoLFormer `deterministic_eval`**: Upstream `config.json` defaults `deterministic_eval` to `false`, which resamples orthogonal random feature weights on every forward pass. `zcfm` exports and uses the checkpoint's stored `feature_map.weight` buffers deterministically (matching HF with `deterministic_eval=True`).
- **3D conformer differences (`zchem` vs RDKit)**: On identical `.sdf` coordinates, Uni-Mol, Uni-Mol2, and Monroe match PyTorch to `cos = 1.00000000`. Note that RDKit's V2000 SDF writer rounds coordinates to 4 decimal places (`±5e-5 Å`), so oracle scripts re-read the serialized SDF file to compare identical float inputs. From SMILES alone, pure-Zig `zchem.embed` (ETKDGv3 + UFF/MMFF94s) produces valid alternative low-energy conformers yielding `cos ≈ 0.9992` (Uni-Mol) and `cos ≈ 0.9989` (Monroe) relative to RDKit's conformers.
- **Monroe CIP neighbor tie-breaking**: For *R*/*S* stereocenters, `zcfm` uses `zchem.legacy_cip.assign` for the *R*/*S* label and an approximate atomic-number/neighbor-shell rank (`computeApproxCipRanks`) to order substituents for `chi_star`/`chi_circle` virtual edges. This matched all tested molecules (including ibuprofen and (*S*)-nicotine) to `2.86e-6`, though highly symmetric distant-shell stereocenters could differ in substituent edge ordering.
- **Oracle Python note**: `verify_monroe_oracle.py` requires `torch<2.9` when run against current `torch_geometric` due to `torch.jit.script` removal in newer PyTorch builds; `verify_chemeleon_oracle.py` runs under Python 3.12 (`cuik_molmaker` wheel compatibility).
