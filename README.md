# znma

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25615867.svg)](https://doi.org/10.5281/zenodo.25615867)

Clean-room pure-Zig 0.17.1 **Normal Mode Analysis (NMA)** & **sparse symmetric eigenvalue solver** for biomolecular structures, with Lean 4.36.0 formal proofs of core Hessian and projection invariants.

- **Zero external native/Python dependencies** at build or runtime (only [`zbiokit-commons`](https://github.com/N283T/zbiokit-commons) `v0.11.2`). On Apple Silicon (`aarch64-macos`), an optional self-contained `dlopen` Apple Metal compute backend compiles embedded MSL shaders at runtime (no Xcode SDK or extra link flags); Linux/x86 builds fall back cleanly to CPU.
- **Models**: `ANM` (cutoff 15.0 Å), `GNM` (cutoff 10.0 Å), `pfANM` (`γ / r²` spring weight), and `RTB` (Rotations-Translations of Blocks Galerkin projection `Pᵀ H P`).
- **Solvers**:
  - Dense symmetric Householder tridiagonalization (`tred2`) + implicit-shift QL (`tql2`, Wilkinson shift).
  - Sparse CSR `SparseSym` + thick-restarted Shift-Invert Lanczos with double-CGS full reorthogonalization and Eckart-projected Jacobi-PCG solves.
- **Apple Metal GPU kernels** (`src/metal.zig`, `src/shaders/nma.metal`, `--device auto|metal|cpu`):
  - `pfanm_hessian` + `pfanm_hessian_diag`: parallel `O(N²)` `3N×3N` ANM/pfANM Hessian assembly (Kahan-compensated diagonal blocks).
  - `dense_symv`: simdgroup-per-row threadgroup-tiled symmetric matvec `y = (H + σI)x` for `pfANM` Shift-Invert Lanczos.
  - `csr_spmv` / `csr_spmv_simd`: sparse CSR matvec `y = (A + σI)x` (1 thread/row for short GNM rows, 1 simdgroup/row for denser ANM rows).
  - `dccm_accum`: parallel `N×N` raw covariance accumulation (diagonal normalized to exact `1.0` on CPU in FP64).
- **Analysis**: MSF & theoretical B-factors (Pearson `r` vs experimental), DCCM, Perturbation Response Scanning / Linear Response Theory (PRS/LRT effectiveness, sensitivity, site-pair allosteric coupling, mechanical compliance), rigid-residue all-atom mode lifting, Brüschweiler collectivity, per-residue deformation energy, Kabsch-aligned conformational overlap & RMSIP, and multi-model PDB/mmCIF mode animation.
- **Formats**: `.pdb`, `.cif`/`.mmcif`, `.bcif` (transparently compressed with `.gz`, `.zst`, `.lz4`).
- **License**: [MIT](LICENSE) (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

## Quick Start

```bash
zig build -Doptimize=ReleaseFast
./zig-out/bin/znma help

# ANM / GNM / pfANM / RTB (--device auto|metal|cpu supported on all subcommands)
./zig-out/bin/znma anm 1ubq.cif.gz --modes 20 --cutoff 15.0 --json
./zig-out/bin/znma gnm 1ubq.cif.gz --solver lanczos --modes 20 --cutoff 10.0 --json
./zig-out/bin/znma anm 4hhb.cif.gz --pfanm --solver lanczos --device metal --modes 10 --json
./zig-out/bin/znma anm 4hhb.cif.gz --emit-dccm --device auto --json
./zig-out/bin/znma rtb 4hhb.cif.gz --block-size 5 --modes 20 --json

# Conformational overlap (e.g. open 4AKE vs closed 1AKE, chain A)
./zig-out/bin/znma overlap 4ake.cif.gz 1ake.cif.gz --chain A --modes 20 --json

# Multi-model mode animation (PDB or mmCIF)
./zig-out/bin/znma animate 1crn.cif.gz --mode 1 --frames 20 --amplitude 2.0 --format pdb --out mode1.pdb

# Perturbation Response Scanning (PRS / LRT effectiveness, sensitivity & compliance)
./zig-out/bin/znma prs 1ubq.cif.gz --pfanm --modes 20 --prs-norm prody --json
./zig-out/bin/znma prs 1ubq.cif.gz --modes 20 --csv --out prs_1ubq.csv
```

## Apple Metal GPU Acceleration & Benchmarks

Metal runs FP32 kernels with `fastMathEnabled = false` and Kahan compensated summation, while outer Krylov orthogonalization, Rayleigh-Ritz extraction, dense `eigh`, and DCCM diagonal normalization remain in FP64 so eigenspectra stay tight. On non-`aarch64-macos` targets, `metal.enabled` is `false` at comptime and `--device` falls back transparently to CPU.

Measured on **Apple M5 Ultra** (`ReleaseFast`, one-time Metal init + MSL compile: **71.6 ms**):

### Isolated Kernel Microbenchmarks (Warm, Single-Dispatch)

| Kernel | Problem Size | CPU | Metal | Speedup | Max \|Δ\| vs CPU FP64 |
| --- | --- | ---: | ---: | ---: | ---: |
| `pfanm_hessian` (incl. FP32→FP64 widen) | `N=574` (`dim=1722`) | 1.42 ms | 1.86 ms (`0.68 ms` FP32-only) | 0.76× (2.07× FP32) | `1.37e-7` |
| `pfanm_hessian` (incl. FP32→FP64 widen) | `N=1000` (`dim=3000`) | 5.75 ms | 4.98 ms (`1.28 ms` FP32-only) | 1.16× (4.49× FP32) | `1.98e-7` |
| `pfanm_hessian` (incl. FP32→FP64 widen) | `N=1200` (`dim=3600`) | 9.31 ms | 6.73 ms (`1.70 ms` FP32-only) | 1.38× (5.48× FP32) | `2.00e-7` |
| `pfanm_hessian` (incl. FP32→FP64 widen) | `N=1500` (`dim=4500`) | 15.69 ms | 12.49 ms (`2.74 ms` FP32-only) | 1.26× (5.73× FP32) | `2.83e-7` |
| `dense_symv` (persistent buffer) | `dim=768` (`N=256`) | 0.307 ms | 0.258 ms | **1.19×** | `1.03e-7` |
| `dense_symv` (persistent buffer) | `dim=1722` (`N=574`) | 1.641 ms | 0.271 ms | **6.05×** | `1.31e-7` |
| `dense_symv` (persistent buffer) | `dim=3600` (`N=1200`) | 7.375 ms | 0.327 ms | **22.52×** | `1.83e-7` |
| `dense_symv` (persistent buffer) | `dim=4500` (`N=1500`) | 11.462 ms | 0.470 ms | **24.38×** | `2.19e-7` |
| `csr_spmv_simd` (ANM 15 Å, persistent) | `N=574` (`291k nnz`) | 0.124 ms | 0.237 ms | 0.52× | — |
| `csr_spmv_simd` (ANM 15 Å, persistent) | `N=1200` (`675k nnz`) | 0.290 ms | 0.220 ms | **1.32×** | — |
| `csr_spmv_simd` (ANM 15 Å, persistent) | `N=1500` (`886k nnz`) | 0.378 ms | 0.255 ms | **1.48×** | — |
| `dccm_accum` (`k` modes, raw cov) | `N=256, k=20` | 0.247 ms | 0.260 ms | 0.95× | `1.65e-8` |
| `dccm_accum` (`k` modes, raw cov) | `N=574, k=20` | 1.240 ms | 0.486 ms | **2.55×** | `1.91e-8` |
| `dccm_accum` (`k` modes, raw cov) | `N=1500, k=20` | 8.309 ms | 1.614 ms | **5.15×** | `1.98e-8` |
| `dccm_accum` (`k` modes, raw cov) | `N=1500, k=100` | 41.048 ms | 2.301 ms | **17.84×** | `1.97e-8` |

`--device auto` uses these measured crossover thresholds: `N ≥ 800` for dense FP64-widened Hessian build, `dim ≥ 768` for `dense_symv`, `nnz ≥ 500,000` for `csr_spmv`, and `k·N² ≥ 1.5×10⁶` for `dccm_accum`.

### End-to-End CLI Parity & Wall-Clock (CPU vs Metal)

| Case | `max\|Δλ\|` | Subspace RMSIP | DCCM `max\|Δ\|` | CPU Solve | Metal Solve | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `4HHB` ANM dense (`N=574, k=20`) | `7.72e-08` | `1.00000000` | `2.90e-07` | 7273 ms | 6852 ms | CPU `eigh` dominates |
| `4HHB` pfANM dense (`N=574, k=20`) | `6.95e-09` | `1.00000000` | — | 6923 ms | 6578 ms | CPU `eigh` dominates |
| `4HHB` GNM lanczos (`N=574, k=20`) | `8.21e-09` | `1.00000000` | `4.86e-05` | 49.1 ms | 2285 ms | `--device metal` forced; dispatch-bound |
| Synthetic helix `N=1200` GNM lanczos (`k=20`) | `7.39e-09` | `1.00000000` | `6.09e-05` | 104.7 ms | 2710 ms | `--device metal` forced; dispatch-bound |
| Synthetic helix `N=1500` GNM lanczos (`k=20`) | `5.44e-09` | `1.00000000` | `5.43e-05` | 144.2 ms | 3642 ms | `--device metal` forced; dispatch-bound |
| Synthetic helix `N=1200` pfANM lanczos (`k=6`) | `2.96e-10` | `1.00000000` | — | 22280 ms | **4538 ms** | **4.91× faster** (`dense_symv`) |

> **Caveats**:
> - For dense `ANM`/`pfANM` (`--solver dense`), `O(N³)` CPU Householder `tred2`/`tql2` dominates total runtime (~99% at `N=574`), so GPU Hessian construction alone changes wall time only modestly unless paired with `--solver lanczos` or `--emit-dccm`.
> - For sparse `GNM` (`10 Å` cutoff, ~15 nonzeros/row), forcing `--device metal` executes one Metal command-buffer round-trip per PCG iteration and is ~25–46× *slower* than CPU; `--device auto` keeps sparse GNM on CPU.
> - `pfANM` with `--solver lanczos` currently still materializes an FP64 CSR matrix for final exact Rayleigh-Ritz polishing; dense `pfANM` memory scales as `O(N²)` (`4500×4500` FP32 = 81 MB, FP64 = 162 MB at `N=1500`).
> - First GPU call per process incurs ~72 ms one-time `dlopen` + MSL shader compilation overhead.
> - All-zero-mode/degeneracy caveat: `1lyz` carries degenerate/uniform Cα B-factors in the mmCIF entry (`bfac_r=0.0`).

## Formal Verification (Lean 4.36.0)

[`proofs/NmaSoundness.lean`](proofs/NmaSoundness.lean) uses pure Lean 4.36.0 (zero Mathlib, zero `sorry`, zero custom axioms; only `[propext, Classical.choice, Quot.sound]`) to prove:
1. 3×3 ANM spring outer-product symmetry & PSD.
2. Full ANM Hessian bilinear form symmetry & PSD over any finite spring network with `k ≥ 0`.
3. Exact 3-translation and 3-rotation zero modes (Eckart nullspace).
4. GNM Kirchhoff Laplacian symmetry, PSD, and constant zero mode.
5. RTB Galerkin projection `Pᵀ H P` preserves symmetry, PSD, and block-recentered global rigid-body modes.
6. Rayleigh quotient and eigenvalue non-negativity for PSD matrices.

[`proofs/PrsSoundness.lean`](proofs/PrsSoundness.lean) additionally proves (pure Lean 4.36.0, zero Mathlib, zero `sorry`, standard axioms only):
1. Low-rank LRT covariance `C = ∑ (1/λ_m) u_m u_mᵀ` symmetry & PSD.
2. `3×3` block transpose symmetry `C_ji = C_ijᵀ` and exact identity `tr(C_ii) = MSF_i ≥ 0`.
3. Isotropic unit-force PRS response symmetry & non-negativity (`R_ij = R_ji ≥ 0`) and site-pair allosteric coupling symmetry (`couple(A, B) = couple(B, A)`).
4. Exact intra-residue distance preservation (`‖x'_i − x'_j‖² = ‖x_i − x_j‖²`) under rigid-residue translation and proper orthogonal frame rotation lifting.

```bash
lean proofs/NmaSoundness.lean
lean proofs/PrsSoundness.lean
```

## Oracle Verification (ProDy / SciPy / NumPy)

Run offline parity checks against ProDy (when available) and SciPy/NumPy:

```bash
PDB_MIRROR_DIR=/path/to/pdb \
  uv run --with prody --with scipy --with numpy scripts/verify_nma_oracle.py
```

Measured on Apple M5 Ultra (`ReleaseFast`, `ProDy` + `SciPy` verified, `HAS_PRODY=True`):

| PDB | N (Cα) | ANM `max\|Δλ\|` vs ProDy | ANM RMSIP | GNM `max\|Δλ\|` vs ProDy | GNM Lanczos vs Dense | `bfac_r` (ANM/GNM) | RTB (`bs=5`) RMSIP₁₀ / Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1crn` | 46 | `4.19e-13` | `1.00000000` | `4.46e-13` | `0.00e+00` | `0.4109` / `0.5083` | `0.7468` / `17.5×` |
| `1ubq` | 76 | `5.51e-13` | `1.00000000` | `4.99e-13` | `0.00e+00` | `0.5739` / `0.8073` | `0.7998` / `13.1×` |
| `1lyz` | 129 | `5.18e-13` | `1.00000000` | `5.13e-13` | `1.00e-12` | `0.0000`* / `0.0000`* | `0.8415` / `14.4×` |
| `4ake` | 428 | `5.87e-13` | `1.00000000` | `4.77e-13` | `0.00e+00` (`2.2×` faster) | `0.6496` / `0.6044` | `0.9928` / `17.1×` |
| `4hhb` | 574 | `5.99e-13` | `1.00000000` | `5.03e-13` | `1.00e-12` (`3.7×` faster) | `0.6266` / `0.6038` | `0.9785` / `23.6×` |

- `pfANM` (`γ/r²`) vs SciPy `eigh`: `4.81e-13` (`1crn`), `4.63e-13` (`1ubq`), `4.98e-13` (`1lyz`), all `rmsip = 1.00000000`.
- `ANM` Lanczos vs Dense (`1crn`/`1ubq`/`1lyz`): `max|Δλ| ≤ 1.00e-12`, all `rmsip = 1.00000000`.
- `4AKE` vs `1AKE` chain A (`N=214`, `RMSD=7.131 Å`): `best_mode=1`, `|overlap|=0.7986`, `cum_20=0.9693`, `rmsip_10=0.6170`.
- *Caveats*: `1lyz` carries degenerate/uniform Cα B-factors in the mmCIF entry (`bfac_r=0.0`). On small proteins (`N ≤ 129`), dense `eigh` is faster than Jacobi-PCG Shift-Invert Lanczos for ANM; for larger complexes, RTB (`bs=5`) achieves `13–24×` speedup over dense ANM while retaining `0.98–0.99` low-frequency subspace overlap.

## Build & Test

```bash
zig fmt --check src/ build.zig
zig build test --summary all
zig build -Doptimize=ReleaseFast
lean proofs/NmaSoundness.lean
lean proofs/PrsSoundness.lean
```
