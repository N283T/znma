# znma

Clean-room pure-Zig 0.17.1 **Normal Mode Analysis (NMA)** & **sparse symmetric eigenvalue solver** for biomolecular structures, with Lean 4.36.0 formal proofs of core Hessian and projection invariants.

- **Zero external native/Python dependencies** at build or runtime (only [`zbiokit-commons`](https://github.com/N283T/zbiokit-commons) `v0.11.2`).
- **Models**: `ANM` (cutoff 15.0 Å), `GNM` (cutoff 10.0 Å), `pfANM` (`γ / r²` spring weight), and `RTB` (Rotations-Translations of Blocks Galerkin projection `Pᵀ H P`).
- **Solvers**:
  - Dense symmetric Householder tridiagonalization (`tred2`) + implicit-shift QL (`tql2`, Wilkinson shift).
  - Sparse CSR `SparseSym` + thick-restarted Shift-Invert Lanczos with double-CGS full reorthogonalization and Eckart-projected Jacobi-PCG solves.
- **Analysis**: MSF & theoretical B-factors (Pearson `r` vs experimental), DCCM, Brüschweiler collectivity, per-residue deformation energy, Kabsch-aligned conformational overlap & RMSIP, and multi-model PDB/mmCIF mode animation.
- **Formats**: `.pdb`, `.cif`/`.mmcif`, `.bcif` (transparently compressed with `.gz`, `.zst`, `.lz4`).
- **License**: [MIT](LICENSE) (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

## Quick Start

```bash
zig build -Doptimize=ReleaseFast
./zig-out/bin/znma help

# ANM / GNM / pfANM / RTB
./zig-out/bin/znma anm 1ubq.cif.gz --modes 20 --cutoff 15.0 --json
./zig-out/bin/znma gnm 1ubq.cif.gz --solver lanczos --modes 20 --cutoff 10.0 --json
./zig-out/bin/znma anm 1ubq.cif.gz --pfanm --modes 10 --json
./zig-out/bin/znma rtb 4hhb.cif.gz --block-size 5 --modes 20 --json

# Conformational overlap (e.g. open 4AKE vs closed 1AKE, chain A)
./zig-out/bin/znma overlap 4ake.cif.gz 1ake.cif.gz --chain A --modes 20 --json

# Multi-model mode animation (PDB or mmCIF)
./zig-out/bin/znma animate 1crn.cif.gz --mode 1 --frames 20 --amplitude 2.0 --format pdb --out mode1.pdb
```

## Formal Verification (Lean 4.36.0)

[`proofs/NmaSoundness.lean`](proofs/NmaSoundness.lean) uses pure Lean 4.36.0 (zero Mathlib, zero `sorry`, zero custom axioms; only `[propext, Classical.choice, Quot.sound]`) to prove:
1. 3×3 ANM spring outer-product symmetry & PSD.
2. Full ANM Hessian bilinear form symmetry & PSD over any finite spring network with `k ≥ 0`.
3. Exact 3-translation and 3-rotation zero modes (Eckart nullspace).
4. GNM Kirchhoff Laplacian symmetry, PSD, and constant zero mode.
5. RTB Galerkin projection `Pᵀ H P` preserves symmetry, PSD, and block-recentered global rigid-body modes.
6. Rayleigh quotient and eigenvalue non-negativity for PSD matrices.

```bash
lean proofs/NmaSoundness.lean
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
```
