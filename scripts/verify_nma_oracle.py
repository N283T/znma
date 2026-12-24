#!/usr/bin/env python3
"""Cross-validate znma against ProDy (when available) and SciPy/NumPy reference.

Environment:
    PDB_MIRROR_DIR: Root directory of a local PDB mmCIF mirror containing
                    structures/divided/mmCIF/<mid>/<id>.cif.gz (required).
    ZNMA_BIN:       Optional path to znma binary (defaults to ./zig-out/bin/znma).

Usage:
    PDB_MIRROR_DIR=/path/to/pdb uv run --with scipy --with numpy scripts/verify_nma_oracle.py
    PDB_MIRROR_DIR=/path/to/pdb uv run --with prody --with scipy --with numpy scripts/verify_nma_oracle.py
"""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh as scipy_eigh

try:
    import prody  # type: ignore

    prody.confProDy(verbosity="none")
    HAS_PRODY = True
except Exception:
    HAS_PRODY = False


def resolve_cif(mirror: Path, pdb_id: str) -> Path:
    pid = pdb_id.lower()
    mid = pid[1:3]
    candidates = [
        mirror / "structures" / "divided" / "mmCIF" / mid / f"{pid}.cif.gz",
        mirror / "mmCIF" / mid / f"{pid}.cif.gz",
        mirror / f"{pid}.cif.gz",
        mirror / f"{pid}.cif",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find {pdb_id} under PDB_MIRROR_DIR={mirror}")


def run_znma(znma_bin: str, args: list[str]) -> tuple[dict, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [znma_bin, *args],
        capture_output=True,
        text=True,
        check=True,
    )
    dt_ms = (time.perf_counter() - t0) * 1e3
    return json.loads(proc.stdout), dt_ms


def load_ca_cif_scipy(path: Path, chain: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Minimal mmCIF _atom_site parser matching znma's CA/model-1/altloc-A selection."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        lines = fh.readlines()

    cols: list[str] = []
    in_atom = False
    first_model: str | None = None
    seen: set[tuple[str, str, str]] = set()
    coords: list[list[float]] = []
    bfacs: list[float] = []

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line == "loop_":
            cols = []
            in_atom = False
            i += 1
            while i < len(lines) and lines[i].strip().startswith("_"):
                tok = lines[i].strip()
                if tok.startswith("_atom_site."):
                    in_atom = True
                    cols.append(tok.split(".", 1)[1])
                else:
                    in_atom = False
                i += 1
            if in_atom:
                c_idx = {name: k for k, name in enumerate(cols)}
                n_cols = len(cols)
                while i < len(lines):
                    row_line = lines[i].strip()
                    if not row_line or row_line.startswith("#") or row_line.startswith("loop_") or row_line.startswith("_") or row_line.startswith("data_"):
                        break
                    toks = row_line.split()
                    i += 1
                    if len(toks) < n_cols:
                        continue
                    if toks[c_idx["group_PDB"]] != "ATOM":
                        continue
                    m = toks[c_idx["pdbx_PDB_model_num"]] if "pdbx_PDB_model_num" in c_idx else "1"
                    if first_model is None:
                        first_model = m
                    elif m != first_model:
                        continue
                    aname = toks[c_idx["label_atom_id"]]
                    if aname != "CA":
                        continue
                    alt = toks[c_idx["label_alt_id"]] if "label_alt_id" in c_idx else "."
                    if alt not in (".", "?", "A", "a", "1"):
                        continue
                    ach = toks[c_idx["auth_asym_id"]] if "auth_asym_id" in c_idx else toks[c_idx["label_asym_id"]]
                    lch = toks[c_idx["label_asym_id"]] if "label_asym_id" in c_idx else ach
                    if chain is not None and ach != chain and lch != chain:
                        continue
                    aseq = toks[c_idx["auth_seq_id"]] if "auth_seq_id" in c_idx else toks[c_idx["label_seq_id"]]
                    ins = toks[c_idx["pdbx_PDB_ins_code"]] if "pdbx_PDB_ins_code" in c_idx else "?"
                    if ins in (".", "?"):
                        ins = ""
                    key = (ach, aseq, ins)
                    if key in seen:
                        continue
                    seen.add(key)
                    coords.append([
                        float(toks[c_idx["Cartn_x"]]),
                        float(toks[c_idx["Cartn_y"]]),
                        float(toks[c_idx["Cartn_z"]]),
                    ])
                    bf = toks[c_idx["B_iso_or_equiv"]] if "B_iso_or_equiv" in c_idx else "0.0"
                    bfacs.append(float(bf) if bf not in (".", "?") else 0.0)
                break
            continue
        i += 1
    return np.asarray(coords, dtype=np.float64), np.asarray(bfacs, dtype=np.float64)


def build_anm_hessian_ref(coords: np.ndarray, cutoff: float = 15.0, gamma: float = 1.0, pfanm: bool = False) -> np.ndarray:
    n = coords.shape[0]
    h = np.zeros((3 * n, 3 * n), dtype=np.float64)
    cutoff_sq = cutoff * cutoff if cutoff > 0 else 0.0
    for i in range(n):
        diff = coords[i + 1 :] - coords[i]
        r2 = np.sum(diff * diff, axis=1)
        mask = r2 > 1e-12
        if cutoff_sq > 0:
            mask &= r2 <= cutoff_sq
        js = np.nonzero(mask)[0] + (i + 1)
        for idx, j in enumerate(js):
            d = diff[j - i - 1]
            d2 = r2[j - i - 1]
            w = gamma / (d2 * d2) if pfanm else gamma / d2
            block = w * np.outer(d, d)
            bi, bj = 3 * i, 3 * j
            h[bi : bi + 3, bj : bj + 3] = -block
            h[bj : bj + 3, bi : bi + 3] = -block
            h[bi : bi + 3, bi : bi + 3] += block
            h[bj : bj + 3, bj : bj + 3] += block
    return h


def build_gnm_kirchhoff_ref(coords: np.ndarray, cutoff: float = 10.0, gamma: float = 1.0) -> np.ndarray:
    diff = coords[:, None, :] - coords[None, :, :]
    r2 = np.sum(diff * diff, axis=2)
    adj = (r2 > 1e-12) & (r2 <= cutoff * cutoff)
    k = -gamma * adj.astype(np.float64)
    np.fill_diagonal(k, -np.sum(k, axis=1))
    return k


def subspace_rmsip(u: np.ndarray, v: np.ndarray) -> float:
    """u, v have shape (k, dim) with orthonormal rows."""
    k = u.shape[0]
    gram = u @ v.T
    return float(np.sqrt(np.sum(gram * gram) / k))


def min_subspace_cosine(u: np.ndarray, v: np.ndarray) -> float:
    """Minimum singular value of U @ V^T (1.0 = identical subspaces)."""
    svals = np.linalg.svd(u @ v.T, compute_uv=False)
    return float(np.min(svals))


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-15 or np.std(b) < 1e-15:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main() -> int:
    mirror_env = os.environ.get("PDB_MIRROR_DIR")
    if not mirror_env:
        print("ERROR: PDB_MIRROR_DIR environment variable is required", file=sys.stderr)
        return 2
    mirror = Path(mirror_env)
    znma_bin = os.environ.get("ZNMA_BIN", "./zig-out/bin/znma")
    if not Path(znma_bin).exists():
        print(f"ERROR: znma binary not found at {znma_bin}", file=sys.stderr)
        return 2

    print(f"znma oracle verification | HAS_PRODY={HAS_PRODY} | mirror={mirror}")
    print("=" * 92)

    all_ok = True
    k_modes = 20

    # 1. ANM & GNM parity + Lanczos vs dense + pfANM
    structures = ["1crn", "1ubq", "1lyz", "4ake", "4hhb"]
    for pdb_id in structures:
        path = resolve_cif(mirror, pdb_id)
        coords, exp_b = load_ca_cif_scipy(path)
        n = coords.shape[0]
        print(f"\n[{pdb_id.upper()}] N_CA = {n}")

        # --- ANM ---
        if HAS_PRODY:
            ag = prody.parseMMCIF(str(path), subset="calpha", altloc="A")
            # Ensure matching atom selection when ProDy includes slightly different altloc/model handling.
            p_coords = ag.getCoords()
            if p_coords.shape == coords.shape and np.max(np.abs(p_coords - coords)) < 1e-2:
                anm_p = prody.ANM(pdb_id)
                anm_p.buildHessian(ag, cutoff=15.0, gamma=1.0)
                anm_p.calcModes(k_modes, zeros=False)
                ref_vals = anm_p.getEigvals()
                ref_vecs = anm_p.getEigvecs().T
                ref_src = "ProDy"
            else:
                h_ref = build_anm_hessian_ref(coords, cutoff=15.0, gamma=1.0)
                w, v = scipy_eigh(h_ref)
                ref_vals = w[6 : 6 + k_modes]
                ref_vecs = v[:, 6 : 6 + k_modes].T
                ref_src = "SciPy (ProDy atom-count/altloc diff)"
        else:
            h_ref = build_anm_hessian_ref(coords, cutoff=15.0, gamma=1.0)
            w, v = scipy_eigh(h_ref)
            ref_vals = w[6 : 6 + k_modes]
            ref_vecs = v[:, 6 : 6 + k_modes].T
            ref_src = "SciPy"

        z_anm, dt_anm = run_znma(znma_bin, ["anm", str(path), "--solver", "dense", "--modes", str(k_modes), "--cutoff", "15.0", "--emit-vectors", "--json"])
        z_vals = np.asarray(z_anm["eigenvalues"])
        z_vecs = np.asarray(z_anm["eigenvectors"])
        anm_eval_err = float(np.max(np.abs(z_vals - ref_vals)))
        anm_ov = subspace_rmsip(z_vecs, ref_vecs)
        anm_cos = min_subspace_cosine(z_vecs, ref_vecs)
        anm_ok = anm_eval_err < 1e-6 and anm_ov > 0.99999
        all_ok &= anm_ok
        print(
            f"  ANM dense ({ref_src}): max|dlam|={anm_eval_err:.2e} rmsip={anm_ov:.8f} min_cos={anm_cos:.8f} "
            f"bfac_r={z_anm['bfactor_pearson_r']:.4f} znma={z_anm['elapsed_ms']:.1f}ms wall={dt_anm:.1f}ms {'PASS' if anm_ok else 'FAIL'}"
        )

        # --- ANM Lanczos vs Dense ---
        if n <= 300:
            z_lan, _ = run_znma(znma_bin, ["anm", str(path), "--solver", "lanczos", "--modes", str(k_modes), "--cutoff", "15.0", "--emit-vectors", "--json"])
            zl_vals = np.asarray(z_lan["eigenvalues"])
            zl_vecs = np.asarray(z_lan["eigenvectors"])
            lan_err = float(np.max(np.abs(zl_vals - z_vals)))
            lan_ov = subspace_rmsip(zl_vecs, z_vecs)
            lan_ok = lan_err < 1e-5 and lan_ov > 0.99999
            all_ok &= lan_ok
            print(
                f"  ANM lanczos vs dense: max|dlam|={lan_err:.2e} rmsip={lan_ov:.8f} "
                f"znma={z_lan['elapsed_ms']:.1f}ms {'PASS' if lan_ok else 'FAIL'}"
            )

        # --- GNM ---
        if HAS_PRODY:
            ag = prody.parseMMCIF(str(path), subset="calpha", altloc="A")
            p_coords = ag.getCoords()
            if p_coords.shape == coords.shape and np.max(np.abs(p_coords - coords)) < 1e-2:
                gnm_p = prody.GNM(pdb_id)
                gnm_p.buildKirchhoff(ag, cutoff=10.0, gamma=1.0)
                gnm_p.calcModes(k_modes, zeros=False)
                g_ref_vals = gnm_p.getEigvals()
                g_ref_vecs = gnm_p.getEigvecs().T
                g_src = "ProDy"
            else:
                k_ref = build_gnm_kirchhoff_ref(coords, cutoff=10.0, gamma=1.0)
                gw, gv = scipy_eigh(k_ref)
                g_ref_vals = gw[1 : 1 + k_modes]
                g_ref_vecs = gv[:, 1 : 1 + k_modes].T
                g_src = "SciPy (ProDy altloc diff)"
        else:
            k_ref = build_gnm_kirchhoff_ref(coords, cutoff=10.0, gamma=1.0)
            gw, gv = scipy_eigh(k_ref)
            g_ref_vals = gw[1 : 1 + k_modes]
            g_ref_vecs = gv[:, 1 : 1 + k_modes].T
            g_src = "SciPy"

        z_gnm, _ = run_znma(znma_bin, ["gnm", str(path), "--solver", "dense", "--modes", str(k_modes), "--cutoff", "10.0", "--emit-vectors", "--json"])
        zg_vals = np.asarray(z_gnm["eigenvalues"])
        zg_vecs = np.asarray(z_gnm["eigenvectors"])
        gnm_eval_err = float(np.max(np.abs(zg_vals - g_ref_vals)))
        gnm_ov = subspace_rmsip(zg_vecs, g_ref_vecs)
        gnm_ok = gnm_eval_err < 1e-6 and gnm_ov > 0.99999
        all_ok &= gnm_ok
        print(
            f"  GNM dense ({g_src}): max|dlam|={gnm_eval_err:.2e} rmsip={gnm_ov:.8f} "
            f"bfac_r={z_gnm['bfactor_pearson_r']:.4f} znma={z_gnm['elapsed_ms']:.1f}ms {'PASS' if gnm_ok else 'FAIL'}"
        )

        # --- GNM Lanczos vs Dense ---
        z_gnm_lan, _ = run_znma(znma_bin, ["gnm", str(path), "--solver", "lanczos", "--modes", str(k_modes), "--cutoff", "10.0", "--emit-vectors", "--json"])
        zgl_vals = np.asarray(z_gnm_lan["eigenvalues"])
        zgl_vecs = np.asarray(z_gnm_lan["eigenvectors"])
        gl_err = float(np.max(np.abs(zgl_vals - zg_vals)))
        gl_ov = subspace_rmsip(zgl_vecs, zg_vecs)
        gl_ok = gl_err < 1e-5 and gl_ov > 0.99999
        all_ok &= gl_ok
        print(
            f"  GNM lanczos vs dense: max|dlam|={gl_err:.2e} rmsip={gl_ov:.8f} "
            f"znma={z_gnm_lan['elapsed_ms']:.1f}ms {'PASS' if gl_ok else 'FAIL'}"
        )

        # --- pfANM on small structures (verify 1/r^2 exactness) ---
        if n <= 150:
            pf_ref = build_anm_hessian_ref(coords, cutoff=0.0, gamma=1.0, pfanm=True)
            pw, pv = scipy_eigh(pf_ref)
            z_pf, _ = run_znma(znma_bin, ["anm", str(path), "--pfanm", "--modes", "10", "--emit-vectors", "--json"])
            pf_err = float(np.max(np.abs(np.asarray(z_pf["eigenvalues"]) - pw[6:16])))
            pf_ov = subspace_rmsip(np.asarray(z_pf["eigenvectors"]), pv[:, 6:16].T)
            pf_ok = pf_err < 1e-6 and pf_ov > 0.99999
            all_ok &= pf_ok
            print(f"  pfANM dense (SciPy): max|dlam|={pf_err:.2e} rmsip={pf_ov:.8f} {'PASS' if pf_ok else 'FAIL'}")

        # --- RTB benchmark vs dense ANM ---
        z_rtb, _ = run_znma(znma_bin, ["rtb", str(path), "--block-size", "5", "--modes", str(k_modes), "--cutoff", "15.0", "--emit-vectors", "--json"])
        rtb_vecs = np.asarray(z_rtb["eigenvectors"])
        rtb_rmsip = subspace_rmsip(rtb_vecs[:10], z_vecs[:10])
        speedup = z_anm["elapsed_ms"] / max(z_rtb["elapsed_ms"], 1e-3)
        print(
            f"  RTB (bs=5, B={z_rtb['n_blocks']}, dim={z_rtb['reduced_dim']} vs {z_anm['dim']}): "
            f"rmsip_10={rtb_rmsip:.4f} znma={z_rtb['elapsed_ms']:.2f}ms ({speedup:.1f}x vs dense ANM)"
        )

    # 2. Conformational overlap: 4AKE vs 1AKE (chain A)
    p_4ake = resolve_cif(mirror, "4ake")
    p_1ake = resolve_cif(mirror, "1ake")
    z_ov, _ = run_znma(znma_bin, ["overlap", str(p_4ake), str(p_1ake), "--chain", "A", "--modes", "20", "--json"])
    print(f"\n[OVERLAP 4AKE vs 1AKE chain A] N={z_ov['n_nodes']} RMSD={z_ov['rmsd']:.3f} A "
          f"best_mode={z_ov['best_mode']} |overlap|={z_ov['best_mode_overlap']:.4f} "
          f"cum_20={z_ov['cumulative_overlaps'][-1]:.4f} rmsip_10={z_ov['rmsip_10']:.4f}")
    ov_ok = z_ov["best_mode_overlap"] > 0.5 and z_ov["cumulative_overlaps"][-1] > 0.8
    all_ok &= ov_ok
    print(f"  4AKE/1AKE overlap check: {'PASS' if ov_ok else 'FAIL'}")

    # 3. Animate smoke test (PDB & mmCIF)
    with tempfile.TemporaryDirectory() as td:
        p_pdb = Path(td) / "mode1.pdb"
        p_cif = Path(td) / "mode1.cif"
        subprocess.run([znma_bin, "animate", str(resolve_cif(mirror, "1crn")), "--mode", "1", "--frames", "10", "--amplitude", "2.0", "--format", "pdb", "--out", str(p_pdb)], check=True)
        subprocess.run([znma_bin, "animate", str(resolve_cif(mirror, "1crn")), "--mode", "1", "--frames", "10", "--amplitude", "2.0", "--format", "cif", "--out", str(p_cif)], check=True)
        n_models = sum(1 for ln in p_pdb.read_text().splitlines() if ln.startswith("MODEL "))
        anim_ok = n_models == 10 and "data_znma_mode" in p_cif.read_text()
        all_ok &= anim_ok
        print(f"  animate smoke (1crn mode 1, 10 frames PDB+CIF): models={n_models} {'PASS' if anim_ok else 'FAIL'}")

    print("=" * 92)
    print(f"OVERALL: {'ALL CHECKS PASSED' if all_ok else 'FAILED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
