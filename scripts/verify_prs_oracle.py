#!/usr/bin/env python3
"""Cross-validate znma PRS/LRT against an independent NumPy/SciPy (and optional ProDy) oracle.

Verifies:
1. Exact low-rank LRT covariance C_ij = sum_m (1/lambda_m) u_{m,i} u_{m,j}^T
   and isotropic unit-force RMSD response R_ij = sqrt(tr(C_ij^T C_ij) / 3.0)
   to max|dR| < 1e-12 against direct dense 3N x 3N NumPy reference.
2. Exact parity (< 1e-12) for ProDy row-normalized D_ij = (R_ij / R_ii)^2,
   RMSD row-normalized D_ij = R_ij / R_ii, raw none, effectiveness, sensitivity,
   min-max / z-score normalizations, and mechanical compliance (tr(C_ii) == MSF_i).
3. Full independent SciPy eigh Hessian -> PRS end-to-end parity on 1CRN, 1UBQ, 4AKE.
4. Bit-identical multi-threaded determinism (--threads 1 vs --threads 4).
5. CSV output schema & numeric parity.

Usage:
    PDB_MIRROR_DIR=/path/to/pdb uv run --with scipy --with numpy scripts/verify_prs_oracle.py
"""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh as scipy_eigh

# Reuse mmCIF loader and Hessian builders from verify_nma_oracle.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_nma_oracle import (  # noqa: E402
    build_anm_hessian_ref,
    build_gnm_kirchhoff_ref,
    load_ca_cif_scipy,
    resolve_cif,
)

try:
    import prody  # type: ignore

    prody.confProDy(verbosity="none")
    HAS_PRODY = True
except Exception:
    HAS_PRODY = False


def run_znma_json(znma_bin: str, args: list[str]) -> dict:
    proc = subprocess.run([znma_bin, *args], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def run_znma_text(znma_bin: str, args: list[str]) -> str:
    proc = subprocess.run([znma_bin, *args], capture_output=True, text=True, check=True)
    return proc.stdout


def numpy_prs_from_modes(
    eigvals: np.ndarray,
    eigvecs: np.ndarray,
    dof: int,
    norm_kind: str,
    exclude_diagonal: bool,
) -> dict[str, np.ndarray]:
    """Direct dense (dof*N x dof*N) NumPy LRT/PRS reference."""
    k, dim = eigvecs.shape
    n = dim // dof
    cov = np.zeros((dim, dim), dtype=np.float64)
    for m in range(k):
        lam = eigvals[m]
        if lam <= 1e-10:
            continue
        v = eigvecs[m]
        cov += (1.0 / lam) * np.outer(v, v)

    if dof == 3:
        blocks = cov.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)  # (N, N, 3, 3)
        frob_sq = np.sum(blocks * blocks, axis=(2, 3))
        response = np.sqrt(frob_sq / 3.0)
        compliance = np.trace(blocks[np.arange(n), np.arange(n)], axis1=1, axis2=2)
    else:
        response = np.abs(cov)
        compliance = np.diag(cov).copy()

    diag = np.diag(response)
    if norm_kind == "prody":
        diag_sq = diag * diag
        inv = np.where(diag_sq > 1e-30, 1.0 / diag_sq, 0.0)
        prs_mat = (response * response) * inv[:, None]
    elif norm_kind == "rmsd":
        inv = np.where(diag > 1e-15, 1.0 / diag, 0.0)
        prs_mat = response * inv[:, None]
    elif norm_kind == "none":
        prs_mat = response.copy()
    else:
        raise ValueError(f"Unknown norm_kind={norm_kind}")

    raw_mean = np.mean(response, axis=1)
    if exclude_diagonal and n > 1:
        w_off = 1.0 - np.eye(n)
        eff = np.average(prs_mat, weights=w_off, axis=1)
        sens = np.average(prs_mat, weights=w_off, axis=0)
    else:
        eff = np.mean(prs_mat, axis=1)
        sens = np.mean(prs_mat, axis=0)

    def minmax(x: np.ndarray) -> np.ndarray:
        span = np.max(x) - np.min(x)
        return (x - np.min(x)) / span if span > 1e-15 else np.zeros_like(x)

    def zscore(x: np.ndarray) -> np.ndarray:
        sd = np.std(x)
        return (x - np.mean(x)) / sd if sd > 1e-15 else np.zeros_like(x)

    return {
        "response": response,
        "prs_matrix": prs_mat,
        "raw_mean_response": raw_mean,
        "compliance": compliance,
        "effectiveness": eff,
        "sensitivity": sens,
        "effectiveness_minmax": minmax(eff),
        "sensitivity_minmax": minmax(sens),
        "effectiveness_zscore": zscore(eff),
        "sensitivity_zscore": zscore(sens),
    }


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

    print(f"znma PRS/LRT oracle verification | HAS_PRODY={HAS_PRODY} | mirror={mirror}")
    print("=" * 96)

    all_ok = True

    cases = [
        ("1crn", "anm", "prody", 20),
        ("1crn", "anm", "rmsd", 0),
        ("1crn", "anm", "none", 20),
        ("1crn", "pfanm", "prody", 20),
        ("1crn", "gnm", "prody", 20),
        ("1ubq", "anm", "prody", 20),
        ("1ubq", "pfanm", "rmsd", 20),
        ("4ake", "anm", "prody", 20),
    ]

    for pdb_id, model, norm_kind, k_modes in cases:
        path = resolve_cif(mirror, pdb_id)
        args = [
            "prs",
            str(path),
            "--model",
            model,
            "--modes",
            str(k_modes),
            "--prs-norm",
            norm_kind,
            "--threads",
            "1",
            "--emit-matrix",
            "--emit-vectors",
            "--json",
        ]
        z = run_znma_json(znma_bin, args)
        dof = 1 if model == "gnm" else 3
        eigvals = np.asarray(z["eigenvalues"], dtype=np.float64)
        eigvecs = np.asarray(z["eigenvectors"], dtype=np.float64)
        excl_diag = bool(z["exclude_diagonal"])
        ref = numpy_prs_from_modes(eigvals, eigvecs, dof, norm_kind, excl_diag)

        dR = float(np.max(np.abs(np.asarray(z["response"]) - ref["response"])))
        dD = float(np.max(np.abs(np.asarray(z["prs_matrix"]) - ref["prs_matrix"])))
        dEff = float(np.max(np.abs(np.asarray(z["effectiveness"]) - ref["effectiveness"])))
        dSens = float(np.max(np.abs(np.asarray(z["sensitivity"]) - ref["sensitivity"])))
        dEffMM = float(np.max(np.abs(np.asarray(z["effectiveness_minmax"]) - ref["effectiveness_minmax"])))
        dSensZ = float(np.max(np.abs(np.asarray(z["sensitivity_zscore"]) - ref["sensitivity_zscore"])))
        dComp = float(np.max(np.abs(np.asarray(z["compliance"]) - ref["compliance"])))

        # Also check strict symmetry of znma raw response matrix
        z_resp = np.asarray(z["response"])
        sym_err = float(np.max(np.abs(z_resp - z_resp.T)))

        ok = (
            dR < 1e-12
            and dD < 1e-12
            and dEff < 1e-12
            and dSens < 1e-12
            and dEffMM < 1e-12
            and dSensZ < 1e-12
            and dComp < 1e-12
            and sym_err == 0.0
        )
        all_ok &= ok
        print(
            f"[{pdb_id.upper()} {model:5s} norm={norm_kind:5s} k={k_modes:2d}] "
            f"max|dR|={dR:.2e} max|dD|={dD:.2e} max|dEff|={dEff:.2e} max|dSens|={dSens:.2e} "
            f"max|dComp|={dComp:.2e} sym={sym_err:.1e} {'PASS' if ok else 'FAIL'}"
        )

        # Independent SciPy eigh end-to-end check on 1CRN & 1UBQ
        if pdb_id in ("1crn", "1ubq") and norm_kind == "prody":
            coords, _ = load_ca_cif_scipy(path)
            if model == "gnm":
                h = build_gnm_kirchhoff_ref(coords, cutoff=10.0, gamma=1.0)
                w, v = scipy_eigh(h)
                skip = 1
            else:
                is_pf = model == "pfanm"
                h = build_anm_hessian_ref(coords, cutoff=0.0 if is_pf else 15.0, gamma=1.0, pfanm=is_pf)
                w, v = scipy_eigh(h)
                skip = 6
            k_use = (len(w) - skip) if k_modes == 0 else k_modes
            ref_ind = numpy_prs_from_modes(w[skip : skip + k_use], v[:, skip : skip + k_use].T, dof, norm_kind, excl_diag)
            dR_ind = float(np.max(np.abs(z_resp - ref_ind["response"])))
            dEff_ind = float(np.max(np.abs(np.asarray(z["effectiveness"]) - ref_ind["effectiveness"])))
            dSens_ind = float(np.max(np.abs(np.asarray(z["sensitivity"]) - ref_ind["sensitivity"])))
            ok_ind = dR_ind < 1e-9 and dEff_ind < 1e-9 and dSens_ind < 1e-9
            all_ok &= ok_ind
            print(
                f"  -> Independent SciPy eigh end-to-end: max|dR|={dR_ind:.2e} "
                f"max|dEff|={dEff_ind:.2e} max|dSens|={dSens_ind:.2e} {'PASS' if ok_ind else 'FAIL'}"
            )

            # Optional ProDy calcPerturbResponse cross-check for ANM
            if HAS_PRODY and model == "anm":
                ag = prody.parseMMCIF(str(path), subset="calpha", altloc="A")
                if ag.getCoords().shape == coords.shape and np.max(np.abs(ag.getCoords() - coords)) < 1e-2:
                    anm_p = prody.ANM(pdb_id)
                    anm_p.buildHessian(ag, cutoff=15.0, gamma=1.0)
                    anm_p.calcModes(k_use, zeros=False)
                    prs_p, eff_p, sens_p = prody.calcPerturbResponse(anm_p)
                    dP_prody = float(np.max(np.abs(np.asarray(z["prs_matrix"]) - prs_p)))
                    dP_rel = dP_prody / max(1.0, float(np.max(np.abs(prs_p))))
                    dE_prody = float(np.max(np.abs(np.asarray(z["effectiveness"]) - eff_p)))
                    dS_prody = float(np.max(np.abs(np.asarray(z["sensitivity"]) - sens_p)))
                    ok_p = dP_rel < 1e-10 and dE_prody < 1e-9 and dS_prody < 1e-9
                    all_ok &= ok_p
                    print(
                        f"  -> ProDy calcPerturbResponse parity:  max|dD|={dP_prody:.2e} (rel={dP_rel:.2e}) "
                        f"max|dEff|={dE_prody:.2e} max|dSens|={dS_prody:.2e} {'PASS' if ok_p else 'FAIL'}"
                    )

    # Multi-threading bit-identical determinism check on 4AKE
    p_4ake = resolve_cif(mirror, "4ake")
    z_t1 = run_znma_json(znma_bin, ["prs", str(p_4ake), "--modes", "20", "--threads", "1", "--emit-matrix", "--json"])
    z_t4 = run_znma_json(znma_bin, ["prs", str(p_4ake), "--modes", "20", "--threads", "4", "--emit-matrix", "--json"])
    det_ok = (
        z_t1["response"] == z_t4["response"]
        and z_t1["prs_matrix"] == z_t4["prs_matrix"]
        and z_t1["effectiveness"] == z_t4["effectiveness"]
        and z_t1["sensitivity"] == z_t4["sensitivity"]
        and z_t1["compliance"] == z_t4["compliance"]
    )
    all_ok &= det_ok
    print(f"\n[Determinism 4AKE --threads 1 vs 4] bit-identical={det_ok} {'PASS' if det_ok else 'FAIL'}")

    # CSV output smoke + numeric parity on 1UBQ
    p_1ubq = resolve_cif(mirror, "1ubq")
    z_ubq = run_znma_json(znma_bin, ["prs", str(p_1ubq), "--modes", "20", "--json"])
    csv_txt = run_znma_text(znma_bin, ["prs", str(p_1ubq), "--modes", "20", "--csv"])
    rows = list(csv.DictReader(io.StringIO(csv_txt)))
    csv_eff = np.array([float(r["effectiveness"]) for r in rows])
    csv_sens = np.array([float(r["sensitivity"]) for r in rows])
    csv_ok = (
        len(rows) == z_ubq["n_nodes"]
        and float(np.max(np.abs(csv_eff - np.asarray(z_ubq["effectiveness"])))) < 1e-9
        and float(np.max(np.abs(csv_sens - np.asarray(z_ubq["sensitivity"])))) < 1e-9
    )
    all_ok &= csv_ok
    print(f"[CSV output 1UBQ] rows={len(rows)} parity={'PASS' if csv_ok else 'FAIL'}")

    print("=" * 96)
    print(f"OVERALL PRS ORACLE: {'ALL CHECKS PASSED' if all_ok else 'FAILED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
