# Third-Party Notices

`znma` is original clean-room code licensed under the [MIT License](LICENSE), Copyright (c) 2026 N283T.

## Direct Software Dependencies

- **`zbiokit-commons`** (`v0.11.2`, `https://github.com/N283T/zbiokit-commons`) — MIT License. Used for biomolecular file parsing (`.pdb`, `.cif`/`.mmcif`, `.bcif`), transparent decompression (`.gz`, `.zst`, `.lz4`), format detection, JSON writing, and Horn/Kabsch proper-rotation superposition.

## Reference Algorithms & Scientific Literature

All algorithms in `znma` were implemented clean-room in pure Zig from published mathematical descriptions. No source code was copied from Bio3D (GPL-2+/3) or any other copyleft package.

- **ANM (Anisotropic Network Model)**: Atilgan, A. R. et al. (2001). *Anisotropy of fluctuation dynamics of proteins with an elastic network model.* Biophys. J. 80(1), 505–515.
- **GNM (Gaussian Network Model)**: Bahar, I., Atilgan, A. R., & Erman, B. (1997). *Direct evaluation of thermal fluctuations in proteins using a single-parameter harmonic potential.* Fold. Des. 2(3), 173–181.
- **pfANM (Parameter-Free ANM)**: Yang, L., Song, G., & Jernigan, R. L. (2009). *Protein elastic network models and the ranges of cooperativity.* Proc. Natl. Acad. Sci. USA 106(30), 12347–12352.
- **RTB (Rotations-Translations of Blocks)**: Tama, F., Gadea, F. X., Marques, O., & Sanejouand, Y. H. (2000). *Building-block approach for determining low-frequency normal modes of macromolecules.* Proteins 41(1), 1–7.
- **Collectivity**: Brüschweiler, R. (1995). *Collective protein dynamics and nuclear spin relaxation.* J. Chem. Phys. 102(8), 3396–3403.
- **RMSIP**: Amadei, A., Ceruso, M. A., & Di Nola, A. (1999). *On the convergence of the conformational coordinates basis set obtained by the essential dynamics analysis of proteins' molecular dynamics simulations.* Proteins 36(4), 419–424.
- **Symmetric Eigensolver**: Householder tridiagonalization (`tred2`) and implicit-shift symmetric QL (`tql2`) follow the classic EISPACK / Golub & Van Loan textbook algorithms.
- **Oracle Comparison**: `scripts/verify_nma_oracle.py` optionally invokes [ProDy](https://github.com/prody/ProDy) (MIT License), NumPy (BSD-3-Clause), and SciPy (BSD-3-Clause) purely for offline numerical cross-validation. None of these are runtime or build dependencies of `znma`.
