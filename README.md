# zcfm

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25595755.svg)](https://doi.org/10.5281/zenodo.25595755)

Pure-Zig 0.17.1 inference suite for **8 Chemical Foundation Models (CFMs)** and **2 built-in property/ADMET predictors** with SIMD CPU (`aarch64 NEON` + macOS Accelerate AMX) and Apple Metal GPU acceleration (GPU-resident weight cache, bump-allocated unified-memory scratch arena, `simdgroup_float8x8` FP32 GEMM, and single-command-buffer batched execution). No Python runtime is required at inference time.

## Supported Models

### Encoders (`zcfm encode`)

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

### Predictors (`zcfm predict`)

| Model | Upstream Source | Architecture | Outputs | Input |
|---|---|---|---|---|
| **ChemBERTa-77M-MTR** (`chemberta-mtr`) | `DeepChem/ChemBERTa-77M-MTR` | `[CLS]` token -> `Linear(384->384)` -> `ReLU` -> `Linear(384->199)` -> `* norm_std + norm_mean` | `199` physicochemical regression tasks | SMILES |
| **ADMET-AI v2** (`admet-ai`) | `swansonk14/admet_ai` (`v2.0.0`, 10 models) | Pure Chemprop v2 ensemble (`d_v=72, d_e=14, d_h=300, depth=3`, ReLU, `NormAggregation(100)`): 5 classification (`sigmoid`, 31 tasks) + 5 regression (`UnscaleTransform`, 10 tasks) on shared `BatchGraph` | `41` TDC ADMET endpoints | SMILES |

## Build

Requires Zig **0.17.1** (`build.zig.zon` fetches the pinned public [`N283T/zchem`](https://github.com/N283T/zchem) dependency automatically). **Platform focus:** GPU acceleration and kernel tuning currently prioritize **macOS / Apple Silicon (Metal)**; the CPU backend runs cross-platform.

```bash
zig build -Doptimize=ReleaseFast
zig build test --summary all
```

## Export Weights

Downloaded checkpoints and exported `.safetensors` files are kept out of git (default location: `~/.cache/zcfm/safetensors/` or repo-local `weights/`):

```bash
uv run --python 3.12 --with torch --with safetensors --with numpy python scripts/export_baby_omni_safetensors.py
uv run --python 3.12 --with torch --with safetensors --with numpy python scripts/export_chemeleon_safetensors.py
uv run --python 3.12 --with torch --with safetensors --with numpy python scripts/export_minimol_safetensors.py
uv run --python 3.12 --with torch --with safetensors --with numpy python scripts/export_chemberta_safetensors.py   # includes MTR 199-task head
uv run --python 3.12 --with torch --with safetensors --with numpy python scripts/export_molformer_safetensors.py
uv run --python 3.12 --with torch --with safetensors --with numpy python scripts/export_unimol_safetensors.py
uv run --python 3.12 --with torch --with safetensors --with numpy python scripts/export_unimol2_safetensors.py
uv run --python 3.12 --with torch --with safetensors --with numpy python scripts/export_monroe_safetensors.py
uv run --python 3.12 --with torch --with safetensors --with numpy python scripts/export_admet_ai_safetensors.py
```

## CLI Usage

```bash
# Check environment, Metal GPU, and available weights
zcfm doctor
zcfm list

# Encode SMILES or SDF molecules to float32 2D .npy or .csv
zcfm encode --model baby-omni --input tests/oracle_smiles.txt --out out.npy --dim 512 --gpu
zcfm encode --model chemeleon --input tests/oracle_smiles.txt --out out.npy --gpu
zcfm encode --model minimol   --input tests/oracle_smiles.txt --out out.npy --gpu
zcfm encode --model chemberta --input tests/oracle_smiles.txt --out out.npy --pool mean --gpu
zcfm encode --model molformer --input tests/oracle_smiles.txt --out out.npy --pool mean --gpu
zcfm encode --model unimol    --input mols.sdf                --out out.npy --pool cls  --gpu
zcfm encode --model unimol2   --input mols.sdf                --out out.npy --pool cls  --gpu
zcfm encode --model monroe    --input mols.sdf                --out out.csv --gpu

# Export pre-readout contextualized atom-level embeddings ([total_atoms, d_h] float32 .npy)
# plus int64 CSR molecule offsets ([N+1], default <out_stem>_offsets.npy)
zcfm encode --model baby-omni --level atom --input tests/oracle_smiles.txt --out atoms.npy --gpu
zcfm encode --model chemeleon --level atom --input tests/oracle_smiles.txt --out atoms.npy --offsets-out offsets.npy --gpu

# Predict physicochemical properties / ADMET endpoints directly
zcfm predict --model chemberta-mtr --input tests/oracle_smiles.txt --out mtr.csv --gpu
zcfm predict --model admet-ai      --input tests/oracle_smiles.txt --out admet.csv --gpu
```

## Metal Architecture (GPU-Resident Weights + Batched Command Buffers)

`src/metal.zig` compiles MSL 3.1 kernels at runtime via Objective-C (`dlopen` + `objc_msgSend`) with `fastMathEnabled = false` for strict FP32 parity:
- **GPU-resident weight cache**: weights are wrapped via zero-copy `newBufferWithBytesNoCopy` (when page-aligned) or uploaded once into persistent `MTLBuffer`s keyed by `(ptr, len)`.
- **Reusable scratch arena**: bump-allocated 64 MiB unified-memory `MTLBuffer` slabs (256-byte aligned), reset at `beginBatch()` with zero per-call buffer allocations after warmup.
- **Fast FP32 GEMM**: Apple7+ `simdgroup_float8x8` (`gemm_nt_sg_f32`, 32×32 tile, 4 simdgroups) for `M >= 8`, `simd_sum` GEMV (`gemv_nt_f32`) for `M == 1`, and 16×16 tiled fallback for `2 <= M < 8`.
- **Single-command-buffer batched execution across all 8 encoders + ADMET-AI**:
  - `baby-omni`, `chemeleon`, `admet-ai` (all 10 models on one shared `BatchGraph`)
  - `minimol` (super-graph + `gine_self_scale_f32` / `gine_msg_add_f32` / `vn_logsum_pool_f32` / `vn_broadcast_add_f32` / `max_pool_batch_f32`)
  - `chemberta` (padded `[B, max_seq, d]` + `mha_pad_batch_f32` / `mean_pool_masked_batch_f32` / `cls_pool_batch_f32`)
  - `monroe` (super-graph + deterministic zero-atomic CSR incoming edges + `grit_edge_score_f32` / `grit_agg_csr_f32` / `grit_pool_batch_f32`)
  - `molformer`, `unimol`, `unimol2`

## Oracle Verification (12 Diverse Drug/Chemical Molecules)

Evaluated on macOS ARM64 (**Apple M5 Ultra**, 64 GPU cores, 96 GiB unified memory) against PyTorch FP32 references using `tests/oracle_smiles.txt`:

| Model | Mode | Backend | Max Abs Diff | RMSE | Cosine Sim | zcfm Time (12) | PyTorch CPU (12) |
|---|---|---|---:|---:|---:|---:|---:|
| **Baby-Omni** (512d) | SMILES | CPU | `1.192e-06` | `2.247e-07` | `1.00000000` | `16.08 ms` | `23.0 ms`† |
| **Baby-Omni** (512d) | SMILES | Metal | `1.281e-06` | `2.993e-07` | `1.00000000` | **`9.41 ms`** | `23.0 ms`† |
| **Baby-Omni** (`--dim 128`) | SMILES | CPU | `9.537e-07` | `2.336e-07` | `1.00000000` | — | — |
| **CheMeleon** (2048d) | SMILES | CPU | `2.384e-07` | `9.367e-09` | `1.00000000` | `34.60 ms` | `17.94 ms` |
| **CheMeleon** (2048d) | SMILES | Metal | `2.384e-07` | `1.018e-08` | `1.00000000` | **`17.17 ms`** | `17.94 ms` |
| **MiniMol** (512d) | SMILES (raw Jacobi vs SciPy) | CPU / Metal | `2.381e-02` | `2.608e-03` | `0.999996` (min `0.999988`) | `25.85 ms` / **`23.31 ms`** | `74.28 ms` |
| **MiniMol** (512d) | SMILES (sign-aligned non-deg.) | CPU | `3.338e-06` (`Br/C=C/C#N`) / `2.861e-06` (indole) | — | `1.00000000` | — | — |
| **MiniMol** (512d) | CPU vs Metal | — | `6.676e-06` | `1.018e-06` | `1.00000000` | — | — |
| **ChemBERTa-77M-MTR** (384d) | mean | CPU | `1.371e-06` | `2.014e-07` | `1.00000000` | `24.63 ms` | `32.9 ms` |
| **ChemBERTa-77M-MTR** (384d) | mean | Metal | `1.252e-06` | `2.025e-07` | `1.00000000` | **`12.10 ms`** | `32.9 ms` |
| **ChemBERTa-77M-MTR** (384d) | cls | CPU | `9.239e-07` | `1.866e-07` | `1.00000000` | — | — |
| **ChemBERTa-MTR Head** (199t) | predict | CPU | `3.052e-04` (`rel=4.79e-07`) | `1.478e-05` | `1.00000000` | **`11.22 ms`** | `24.1 ms` |
| **ChemBERTa-MTR Head** (199t) | predict | Metal | `3.662e-04` (`rel=5.75e-07`) | `1.477e-05` | `1.00000000` | `13.35 ms` | `24.1 ms` |
| **ADMET-AI v2** (41 endpoints) | predict | CPU | `1.526e-05` (`clf=1.19e-07`) | `2.091e-06` | `1.00000000` | `29.88 ms` | `44.7 ms` |
| **ADMET-AI v2** (41 endpoints) | predict | Metal | `8.583e-06` (`clf=1.19e-07`) | `1.470e-06` | `1.00000000` | **`13.88 ms`** | `44.7 ms` |
| **MoLFormer-XL-both-10pct** (768d) | mean (det. FM) | CPU | `4.500e-06` | `6.881e-07` | `0.99999994` | `340.41 ms` | `553.5 ms` |
| **MoLFormer-XL-both-10pct** (768d) | mean (det. FM) | Metal | `4.768e-06` | `6.765e-07` | `1.00000000` | **`155.03 ms`** | `553.5 ms` |
| **Uni-Mol** (`no_h`, 512d) | SDF (exact 3D) | CPU | `5.335e-05` | `5.628e-06` | `1.00000000` | `287.97 ms` | `164.4 ms` |
| **Uni-Mol** (`no_h`, 512d) | SDF (exact 3D) | Metal | `5.311e-05` | `5.503e-06` | `1.00000000` | **`100.87 ms`** | `164.4 ms` |
| **Uni-Mol** (`no_h`, 512d) | SMILES (`zchem` vs RDKit) | CPU | `2.849e-01` | `3.805e-02` | `0.999228` | `146.14 ms` | — |
| **Uni-Mol2** (`84M`, 768d) | SDF (exact 3D) | CPU | `1.831e-04` (`rel=2.96e-07`) | `4.289e-06` | `1.00000000` | `384.55 ms` | `412.83 ms` |
| **Uni-Mol2** (`84M`, 768d) | SDF (exact 3D) | Metal | `1.831e-04` (`rel=2.96e-07`) | `4.278e-06` | `1.00000000` | **`264.88 ms`** | `412.83 ms` |
| **Monroe** (GRIT, 720d) | SDF (exact 3D) | CPU | `2.861e-06` | `2.169e-07` | `1.00000000` | `210.43 ms` | `336.0 ms` |
| **Monroe** (GRIT, 720d) | SDF (exact 3D) | Metal | `3.099e-06` | `2.279e-07` | `1.00000000` | **`76.80 ms`** | `336.0 ms` |
| **Monroe** (GRIT, 720d) | SMILES (`zchem` vs RDKit) | CPU | `2.221e-01` | `1.865e-02` | `0.998855` | `244.86 ms` | — |

†PyTorch `verify_baby_omni_oracle.py` cold import/compile can spike on first run (`17.1 s`); warm steady-state baseline is `~23 ms`.

### Pinned Oracle Commands

```bash
uv run --python 3.12 --with "torch<2.9" --with chemprop --with rdkit --with numpy python scripts/verify_baby_omni_oracle.py
uv run --python 3.12 --with "torch<2.9" --with chemprop --with rdkit --with numpy python scripts/verify_chemeleon_oracle.py
uv run --python 3.12 --with "torch<2.9" --with torch-geometric --with rdkit --with numpy --with scipy --with pandas python scripts/verify_minimol_oracle.py
uv run --python 3.12 --with torch --with transformers --with numpy python scripts/verify_chemberta_oracle.py
uv run --python 3.12 --with torch --with transformers --with numpy python scripts/verify_chemberta_mtr_oracle.py
uv run --python 3.12 --with "torch<2.9" --with chemprop --with rdkit --with numpy python scripts/verify_admet_ai_oracle.py
uv run --python 3.12 --with torch --with transformers --with numpy python scripts/verify_molformer_oracle.py
uv run --python 3.12 --with torch --with rdkit --with numpy python scripts/verify_unimol_oracle.py
uv run --python 3.12 --with torch --with rdkit --with numpy python scripts/verify_unimol2_oracle.py
uv run --python 3.12 --with "torch<2.9" --with torch-geometric --with rdkit --with numpy --with pandas python scripts/verify_monroe_oracle.py
```

## Throughput Benchmarks: CPU vs Metal (12 & 256 ESOL Molecules)

All **8 encoders** and **2 predictors** now beat CPU on 256-molecule batches (Apple M5 Ultra, `ReleaseFast`):

| Command | Model | 12 CPU | 12 GPU | 256 CPU | **256 GPU** | **256 GPU/CPU** | Wave 1 GPU (256) | CPU–GPU `max_abs` (256) | `cos` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `encode` | **Baby-Omni** (512d) | `6.84 ms` | `10.76 ms` | `72.74 ms` | **`26.42 ms`** | **2.75×** | `22.29 ms` | `1.907e-06` | `1.00000000` |
| `encode` | **CheMeleon** (2048d) | `16.89 ms` | `15.44 ms` | `182.36 ms` | **`51.44 ms`** | **3.55×** | `58.47 ms` | `2.384e-07` | `1.00000000` |
| `encode` | **MiniMol** (512d) | `26.00 ms` | **`19.72 ms`** | `428.31 ms` | **`37.45 ms`** | **11.44×** | `1904.61 ms` | `1.335e-05` | `1.00000000` |
| `encode` | **ChemBERTa** (384d) | `11.92 ms` | **`9.17 ms`** | `168.76 ms` | **`37.03 ms`** | **4.56×** | `331.34 ms` | `7.749e-07` | `1.00000000` |
| `encode` | **MoLFormer** (768d) | `146.94 ms` | `151.61 ms` | `2645.91 ms` | **`2503.17 ms`** | **1.06×** | `2605.54 ms` | `1.192e-05` | `1.00000000` |
| `encode` | **Uni-Mol** (512d, SDF) | `114.25 ms` | **`102.05 ms`** | `2022.43 ms` | **`1529.12 ms`** | **1.32×** | `1503.52 ms` | `4.649e-06` | `1.00000000` |
| `encode` | **Uni-Mol2** (84M, SDF) | `392.03 ms` | **`265.71 ms`** | `8248.34 ms` | **`4627.17 ms`** | **1.78×** | `4570.27 ms` | `2.441e-04`† | `1.00000000` |
| `encode` | **Monroe** (720d, SDF) | `207.10 ms` | **`76.49 ms`** | `3881.10 ms` | **`299.86 ms`** | **12.94×** | `7534.16 ms` | `8.415e-06` | `1.00000000` |
| `predict` | **ChemBERTa-MTR** (199t) | `11.45 ms` | `11.45 ms` | `169.49 ms` | **`34.98 ms`** | **4.85×** | — | `2.441e-04`† | `1.00000000` |
| `predict` | **ADMET-AI v2** (41t) | `10.25 ms` | `13.94 ms` | `125.40 ms` | **`22.26 ms`** | **5.63×** | — | `2.289e-05` | `1.00000000` |

†Outputs reach `~600–640`, where `2.441e-04` is exactly `4` IEEE-754 `float32` ULPs (`rel < 5e-7`, `cos = 1.00000000`).

Wave 2 single-CB batching speedups vs Wave 1 Metal (256 molecules): **MiniMol `50.9×`** (`1904.61 -> 37.45 ms`), **Monroe `25.1×`** (`7534.16 -> 299.86 ms`), **ChemBERTa `8.9×`** (`331.34 -> 37.03 ms`).

## Zero-Python QSAR Integration (`zcfm` -> `ztab` on ESOL)

End-to-end pure-Zig pipeline on the full **ESOL / Delaney solubility** dataset (`n = 1,128`, `target = measured log solubility in mols per litre`, `std = 2.096`), encoding on Metal GPU with `zcfm` and running 5-fold CV with sibling [`ztab`](https://github.com/N283T/ztab) (v0.2.0):

| Model | Encode GPU (1,128) | `ztab` Estimator | `ztab` 5-fold CV Time | CV `R²` | CV `RMSE` | CV `MAE` |
|---|---:|---|---:|---:|---:|---:|
| **Baby-Omni** (512d) | `69.61 ms` | `ridge` (`alpha=100`) | `242 ms` | **`0.91810`** | **`0.59969`** | `0.43664` |
| **Baby-Omni** (512d) | `69.61 ms` | `lgbm` (`200` trees) | `17.44 s` | `0.90370` | `0.65027` | `0.47859` |
| **CheMeleon** (2048d) | `206.75 ms` | `lgbm` (`200` trees) | `31.92 s` | `0.88542` | `0.70933` | `0.51216` |
| **CheMeleon** (2048d) | `206.75 ms` | `ridge` (`alpha=1000`) | `7.15 s` | `0.84624` | `0.82169` | `0.51774` |
| **ChemBERTa** (384d) | `139.03 ms` | `ridge` (`alpha=10`) | `123 ms` | `0.86309` | `0.77535` | `0.57656` |
| **ChemBERTa** (384d) | `139.03 ms` | `lgbm` (`200` trees) | `12.58 s` | `0.82691` | `0.87181` | `0.64866` |
| **MiniMol** (512d) | `165.74 ms` | `lgbm` (`200` trees) | `17.09 s` | `0.78122` | `0.98015` | `0.73482` |
| **MiniMol** (512d) | `165.74 ms` | `ridge` (`alpha=100`) | `239 ms` | `0.77508` | `0.99380` | `0.77997` |
| **ADMET-AI v2** (zero-shot)* | `84.06 ms` | `Solubility_AqSolDB` | — | `0.9449`* | `0.4919`* | — |

\*Caveats: (1) ESOL overlaps the AqSolDB training set used by `ADMET-AI v2`, so zero-shot `Solubility_AqSolDB` is **not** a clean out-of-distribution evaluation. (2) For `CheMeleon` (`p = 2048 > n_train = 902` per fold), unregularized/weakly regularized Ridge (`alpha = 10`) severely overfits (`R² = -0.19152`); `alpha = 1000` is required (`0.84624`). (3) Note that `Baby-Omni + ridge(alpha=100)` finishes the entire 1,128-molecule encoding + 5-fold CV in **`~312 ms`** of pure Zig (excluding CLI CSV target merge).

## Scientific & Implementation Caveats

- **ChemBERTa-77M-MTR `norm_std` discrepancy**: HuggingFace `config.json` contains `7` zero entries in `norm_std`, whereas the published `pytorch_model.bin` checkpoint buffers store `1.0` for those 7 entries. `zcfm` exports and applies the exact checkpoint `norm_mean`/`norm_std` buffers to match PyTorch predictions (`rel_max = 4.79e-7` CPU, `5.75e-7` Metal). The regression head uses **199 tasks** (not 200) and `ReLU` activation (`Linear -> ReLU -> Linear -> unscale`).
- **MiniMol Laplacian PE sign/degeneracy**: Upstream `graphium` `LapPENodeEncoder` applies random sign flips only during training (`self.training == True`) and does **not** canonicalize eigenvector signs or degenerate-eigenspace rotations at eval time. Consequently, different eigensolvers (pure-Zig cyclic Jacobi vs SciPy `eigh`) can produce flipped eigenvector signs, yielding raw end-to-end `max_abs = 2.381e-02` (`mean_cos = 0.999996`, `min_cos = 0.999988`). Sign-aligning the 8 eigenvectors on non-degenerate graphs (`Br/C=C/C#N`, indole) confirms exact network parity (`3.338e-06` and `2.861e-06`, `cos = 1.000000`).
- **Uni-Mol2 84M & ChemBERTa-MTR FP32 scale**: Uni-Mol2 CLS token outputs have L2 norm `~650` (max component `~619`), and ChemBERTa-MTR molecular-weight-scale descriptors reach `~637`; 1 IEEE-754 `float32` ULP at `~600` is `6.104e-05`, so observed `max_abs` (`1.83e-4` to `3.66e-4`) is 3–6 ULPs (`rel < 6e-7`, `cos = 1.00000000`).
- **MiniMol PE compute**: While all 16 `GINEConv` + `VirtualNode` layers run in a single Metal command buffer (`37.45 ms` on 256 mols, `11.44×` vs CPU), the tiny LapPE DeepSet + RWSE MLP still executes on CPU once per batch before upload.
- **ChemBERTa-77M-MTR tokenization**: The published HuggingFace `tokenizer.json` has `merges: []` and `unk_token: null`, causing `AutoTokenizer` to tokenize at single-character level and silently drop characters not in the 33 single-char tokens (e.g. `l` in `Cl`, `[`, `]`, `@`, `H`, `+`). `zcfm` replicates this exact behavior to match HF PyTorch embeddings.
- **MoLFormer `deterministic_eval`**: Upstream `config.json` defaults `deterministic_eval` to `false`, which resamples orthogonal random feature weights on every forward pass. `zcfm` exports and uses the checkpoint's stored `feature_map.weight` buffers deterministically (matching HF with `deterministic_eval=True`).
- **3D conformer differences (`zchem` vs RDKit)**: On identical `.sdf` coordinates, Uni-Mol, Uni-Mol2, and Monroe match PyTorch to `cos = 1.00000000`. Note that RDKit's V2000 SDF writer rounds coordinates to 4 decimal places (`±5e-5 Å`), so oracle scripts re-read the serialized SDF file to compare identical float inputs. From SMILES alone, pure-Zig `zchem.embed` (ETKDGv3 + UFF/MMFF94s) produces valid alternative low-energy conformers yielding `cos ≈ 0.9992` (Uni-Mol) and `cos ≈ 0.9989` (Monroe) relative to RDKit's conformers.
- **Monroe CIP neighbor tie-breaking**: For *R*/*S* stereocenters, `zcfm` uses `zchem.legacy_cip.assign` for the *R*/*S* label and an approximate atomic-number/neighbor-shell rank (`computeApproxCipRanks`) to order substituents for `chi_star`/`chi_circle` virtual edges. This matched all tested molecules (including ibuprofen and (*S*)-nicotine) to `2.86e-6`, though highly symmetric distant-shell stereocenters could differ in substituent edge ordering.
- **Oracle Python pins**: `verify_monroe_oracle.py`, `verify_minimol_oracle.py`, `verify_chemeleon_oracle.py`, `verify_baby_omni_oracle.py`, and `verify_admet_ai_oracle.py` require `torch<2.9` on Python 3.12 due to `torch.jit.script` removal in newer PyTorch builds (`torch_geometric`) and `cuik_molmaker` wheel compatibility.
