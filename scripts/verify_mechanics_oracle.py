#!/usr/bin/env python3
"""Cross-validate znma analytical mechanics primitives against an independent dense NumPy oracle.

Verifies to max_abs_diff < 1e-12 on 1CRN, 1UBQ, and 4AKE:
1. Directed LRT Cavity Inflation:
   - chi_open, min_elastic_energy, self_compliance, coop_ratio,
     local_strain_ratio, dominant_mode, and exact 3N displacement dx*
   - Variational optimality: a^T dx* == target_dr and 0.5 (dx*)^T H (dx*) == min_elastic_energy
2. Binding Leverage (.unit and .thermal) & Leverage Coupling:
   - n_occluded_pairs, per-mode leverage_mode[m], total leverage
   - normalized symmetric leverageCoupling in [0, 1]
3. Fast-DPA First-Order Perturbation Entropy:
   - n_springs, total_dlam, entropy = 0.5 * sum_m ln(1 + dlam_m / lambda_m)
4. Analytical Sacquin-Mora Mechanical Force Constants & Wall Rigidity Contrast:
   - per-residue var_d[i] = g^(i)^T H+ g^(i) and k_i = 1 / var_d[i]
   - wallRigidityContrast (mean_k, std_k, cv_k, max_k, min_k)
5. Bit-identical multi-threaded determinism (--threads 1 vs --threads 4) and CSV parity.

Usage:
    PDB_MIRROR_DIR=/path/to/pdb uv run --with scipy --with numpy scripts/verify_mechanics_oracle.py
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_nma_oracle import (  # noqa: E402
    build_anm_hessian_ref,
    load_ca_cif_scipy,
    resolve_cif,
)


def run_znma_json(znma_bin: str, args: list[str]) -> dict:
    proc = subprocess.run([znma_bin, *args], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def run_znma_text(znma_bin: str, args: list[str]) -> str:
    proc = subprocess.run([znma_bin, *args], capture_output=True, text=True, check=True)
    return proc.stdout


def build_pseudoinverse(eigvals: np.ndarray, eigvecs: np.ndarray, min_eig: float = 1e-10) -> np.ndarray:
    """Explicit dense 3N x 3N pseudo-inverse H+ = sum_m (1 / lambda_m) u_m u_m^T."""
    k, dim = eigvecs.shape
    h_plus = np.zeros((dim, dim), dtype=np.float64)
    for m in range(k):
        if eigvals[m] > min_eig:
            u = eigvecs[m]
            h_plus += (1.0 / eigvals[m]) * np.outer(u, u)
    return h_plus


def oracle_directed_lrt(
    eigvals: np.ndarray,
    eigvecs: np.ndarray,
    h_plus: np.ndarray,
    coords: np.ndarray,
    center: np.ndarray,
    lining: list[int],
    shell_radius: float = 10.0,
    target_dr: float = 1.0,
) -> dict:
    n = coords.shape[0]
    a = np.zeros(3 * n, dtype=np.float64)
    inv_l = 1.0 / len(lining)
    for idx in lining:
        d = coords[idx] - center
        r = np.linalg.norm(d)
        if r > 1e-12:
            a[3 * idx : 3 * idx + 3] = (d / r) * inv_l

    chi_open = float(a @ h_plus @ a)
    min_e = (target_dr * target_dr) / (2.0 * chi_open) if chi_open > 1e-30 else 0.0

    # Self-compliance: sum_{i in lining} ||a_i||^2 * tr(H+_ii)
    self_comp = 0.0
    for idx in lining:
        ai = a[3 * idx : 3 * idx + 3]
        block = h_plus[3 * idx : 3 * idx + 3, 3 * idx : 3 * idx + 3]
        self_comp += float(np.dot(ai, ai) * np.trace(block))

    coop_ratio = chi_open / self_comp if self_comp > 1e-30 else 0.0

    # Exact minimum-energy displacement dx* = (target_dr / chi_open) * H+ a
    v_unit = (h_plus @ a) / chi_open if chi_open > 1e-30 else np.zeros(3 * n)
    dx_star = target_dr * v_unit

    v_nodes = v_unit.reshape(n, 3)
    node_sq = np.sum(v_nodes * v_nodes, axis=1)
    dists = np.linalg.norm(coords - center[None, :], axis=1)
    in_shell = dists <= shell_radius
    local_strain = float(np.sum(node_sq[in_shell]) / np.sum(node_sq)) if np.sum(node_sq) > 1e-30 else 0.0

    contribs = np.array(
        [
            (float(eigvecs[m] @ a) ** 2) / eigvals[m] if eigvals[m] > 1e-10 else 0.0
            for m in range(len(eigvals))
        ]
    )
    dom_mode = int(np.argmax(contribs))
    dom_frac = float(contribs[dom_mode] / chi_open) if chi_open > 1e-30 else 0.0

    return {
        "chi_open": chi_open,
        "min_elastic_energy": min_e,
        "self_compliance": self_comp,
        "coop_ratio": coop_ratio,
        "local_strain_ratio": local_strain,
        "dominant_mode": dom_mode,
        "dominant_mode_fraction": dom_frac,
        "disp": dx_star,
        "a_vec": a,
    }


def segment_point_dist_sq(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> float:
    ab = b - a
    ap = p - a
    ab_sq = float(np.dot(ab, ab))
    if ab_sq <= 1e-12:
        return float(np.dot(ap, ap))
    t = float(np.clip(np.dot(ap, ab) / ab_sq, 0.0, 1.0))
    closest = a + t * ab
    diff = p - closest
    return float(np.dot(diff, diff))


def oracle_binding_leverage(
    eigvals: np.ndarray,
    eigvecs: np.ndarray,
    coords: np.ndarray,
    probes: np.ndarray,
    occl_dist: float = 3.5,
    pair_cutoff: float = 15.0,
    weighting: str = "unit",
) -> dict:
    n = coords.shape[0]
    occl_sq = occl_dist * occl_dist
    cutoff_sq = pair_cutoff * pair_cutoff

    occluded: list[tuple[int, int, np.ndarray]] = []
    for i in range(n):
        for j in range(i + 1, n):
            dr = coords[j] - coords[i]
            r2 = float(np.dot(dr, dr))
            if r2 <= 1e-12 or (cutoff_sq > 0.0 and r2 > cutoff_sq):
                continue
            if any(segment_point_dist_sq(coords[i], coords[j], p) <= occl_sq for p in probes):
                occluded.append((i, j, dr / np.sqrt(r2)))

    k = len(eigvals)
    lev_mode = np.zeros(k, dtype=np.float64)
    for m in range(k):
        if eigvals[m] <= 1e-10:
            continue
        w_m = 1.0 if weighting == "unit" else (1.0 / eigvals[m])
        u = eigvecs[m].reshape(n, 3)
        s = 0.0
        for i, j, r_hat in occluded:
            proj = float(np.dot(r_hat, u[i] - u[j]))
            s += proj * proj
        lev_mode[m] = w_m * s

    return {
        "n_occluded_pairs": len(occluded),
        "leverage_mode": lev_mode,
        "leverage": float(np.sum(lev_mode)),
    }


def oracle_leverage_coupling(va: np.ndarray, vb: np.ndarray) -> float:
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-30:
        return 0.0
    return float(np.clip(np.dot(va, vb) / denom, 0.0, 1.0))


def oracle_fast_dpa(
    eigvals: np.ndarray,
    eigvecs: np.ndarray,
    coords: np.ndarray,
    lining: list[int],
    delta_k: float = 1.0,
    rc: float = 15.0,
) -> dict:
    n = coords.shape[0]
    dim = 3 * n
    rc_sq = rc * rc
    delta_h = np.zeros((dim, dim), dtype=np.float64)
    n_springs = 0
    for a in range(len(lining)):
        i = lining[a]
        for b in range(a + 1, len(lining)):
            j = lining[b]
            dr = coords[j] - coords[i]
            r2 = float(np.dot(dr, dr))
            if r2 <= 1e-12 or (rc_sq > 0.0 and r2 > rc_sq):
                continue
            n_springs += 1
            r_hat = dr / np.sqrt(r2)
            block = delta_k * np.outer(r_hat, r_hat)
            delta_h[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] += block
            delta_h[3 * j : 3 * j + 3, 3 * j : 3 * j + 3] += block
            delta_h[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] -= block
            delta_h[3 * j : 3 * j + 3, 3 * i : 3 * i + 3] -= block

    entropy = 0.0
    total_dlam = 0.0
    for m in range(len(eigvals)):
        if eigvals[m] <= 1e-10:
            continue
        u = eigvecs[m]
        dm = float(u @ delta_h @ u)
        total_dlam += dm
        entropy += 0.5 * float(np.log1p(dm / eigvals[m]))

    return {
        "n_springs": n_springs,
        "total_dlam": total_dlam,
        "entropy": entropy,
    }


def oracle_force_constants(h_plus: np.ndarray, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Direct dense g^(i)^T H+ g^(i) reference for Sacquin-Mora force constants."""
    n = coords.shape[0]
    inv_n = 1.0 / n
    var_d = np.zeros(n, dtype=np.float64)
    k_vals = np.zeros(n, dtype=np.float64)
    for i in range(n):
        g = np.zeros(3 * n, dtype=np.float64)
        for j in range(n):
            if j == i:
                continue
            dr = coords[i] - coords[j]
            r = np.linalg.norm(dr)
            if r <= 1e-12:
                continue
            r_hat = (dr / r) * inv_n
            g[3 * i : 3 * i + 3] += r_hat
            g[3 * j : 3 * j + 3] -= r_hat
        v = float(g @ h_plus @ g)
        var_d[i] = v
        k_vals[i] = 1.0 / v if v > 1e-30 else 0.0
    return var_d, k_vals


def oracle_wall_rigidity(k_vals: np.ndarray, lining: list[int]) -> dict:
    sub = k_vals[lining]
    mean_k = float(np.mean(sub))
    std_k = float(np.std(sub, ddof=0))
    return {
        "mean_k": mean_k,
        "std_k": std_k,
        "cv_k": std_k / mean_k if mean_k > 1e-30 else 0.0,
        "max_k": float(np.max(sub)),
        "min_k": float(np.min(sub)),
    }


def pick_pocket_lining(coords: np.ndarray, seed_idx: int, radius: float = 9.0) -> tuple[np.ndarray, list[int]]:
    """Deterministic synthetic cavity center + lining indices around a protein residue."""
    seed = coords[seed_idx]
    dists = np.linalg.norm(coords - seed[None, :], axis=1)
    lining = [int(i) for i in np.where(dists <= radius)[0]]
    if len(lining) < 5:
        lining = [int(i) for i in np.argsort(dists)[:8]]
    center = np.mean(coords[lining], axis=0)
    return center, lining


def fmt_vec3(v: np.ndarray) -> str:
    return f"{float(v[0]):.17g},{float(v[1]):.17g},{float(v[2]):.17g}"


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

    print(f"znma mechanics oracle verification | mirror={mirror}")
    print("=" * 100)

    all_ok = True
    cases = [
        ("1crn", "anm", 20, 12, 28),
        ("1crn", "pfanm", 0, 12, 28),
        ("1ubq", "anm", 20, 20, 50),
        ("1ubq", "pfanm", 20, 20, 50),
        ("4ake", "anm", 20, 45, 130),
    ]

    for pdb_id, model, k_modes, seed_a, seed_b in cases:
        path = resolve_cif(mirror, pdb_id)
        coords, _ = load_ca_cif_scipy(path)
        center_a, lining_a = pick_pocket_lining(coords, seed_a, radius=9.0)
        center_b, _ = pick_pocket_lining(coords, seed_b, radius=9.0)
        probes_a = np.vstack([center_a, center_a + np.array([1.2, -0.8, 0.5])])
        probes_b = np.vstack([center_b, center_b + np.array([-0.9, 1.1, -0.4])])

        args = [
            "mechanics",
            str(path),
            "--model",
            model,
            "--modes",
            str(k_modes),
            "--lining",
            ",".join(str(i) for i in lining_a),
            "--center",
            fmt_vec3(center_a),
            "--probes",
            ";".join(fmt_vec3(p) for p in probes_a),
            "--probes-b",
            ";".join(fmt_vec3(p) for p in probes_b),
            "--shell-radius",
            "10.0",
            "--target-dr",
            "1.25",
            "--occl-dist",
            "3.5",
            "--pair-cutoff",
            "15.0",
            "--delta-k",
            "1.5",
            "--dpa-cutoff",
            "15.0",
            "--threads",
            "1",
            "--emit-vectors",
            "--emit-disp",
            "--json",
        ]
        z = run_znma_json(znma_bin, args)
        eigvals = np.asarray(z["eigenvalues"], dtype=np.float64)
        eigvecs = np.asarray(z["eigenvectors"], dtype=np.float64)
        h_plus = build_pseudoinverse(eigvals, eigvecs)

        # 1. Directed LRT Cavity Inflation
        ref_lrt = oracle_directed_lrt(
            eigvals, eigvecs, h_plus, coords, center_a, lining_a, shell_radius=10.0, target_dr=1.25
        )
        zl = z["lrt_inflation"]
        d_chi = abs(zl["chi_open"] - ref_lrt["chi_open"])
        d_minE = abs(zl["min_elastic_energy"] - ref_lrt["min_elastic_energy"])
        d_self = abs(zl["self_compliance"] - ref_lrt["self_compliance"])
        d_coop = abs(zl["coop_ratio"] - ref_lrt["coop_ratio"])
        d_strain = abs(zl["local_strain_ratio"] - ref_lrt["local_strain_ratio"])
        d_disp = float(np.max(np.abs(np.asarray(zl["disp"]) - ref_lrt["disp"])))
        dom_ok = zl["dominant_mode"] == ref_lrt["dominant_mode"]

        # Check exact opening constraint a^T dx* == target_dr
        opening_err = abs(float(ref_lrt["a_vec"] @ np.asarray(zl["disp"])) - 1.25)

        # For full-mode solve (k_modes == 0), also verify 0.5 (dx*)^T H (dx*) == min_elastic_energy
        var_e_err = 0.0
        if k_modes == 0:
            is_pf = model == "pfanm"
            h_full = build_anm_hessian_ref(coords, cutoff=0.0 if is_pf else 15.0, gamma=1.0, pfanm=is_pf)
            dx_z = np.asarray(zl["disp"])
            e_direct = 0.5 * float(dx_z @ h_full @ dx_z)
            var_e_err = abs(e_direct - zl["min_elastic_energy"])

        # 2. Binding Leverage (.unit and .thermal) & Leverage Coupling
        ref_lu = oracle_binding_leverage(eigvals, eigvecs, coords, probes_a, 3.5, 15.0, "unit")
        ref_lt = oracle_binding_leverage(eigvals, eigvecs, coords, probes_a, 3.5, 15.0, "thermal")
        ref_lu_b = oracle_binding_leverage(eigvals, eigvecs, coords, probes_b, 3.5, 15.0, "unit")
        ref_lt_b = oracle_binding_leverage(eigvals, eigvecs, coords, probes_b, 3.5, 15.0, "thermal")
        ref_lcu = oracle_leverage_coupling(ref_lu["leverage_mode"], ref_lu_b["leverage_mode"])
        ref_lct = oracle_leverage_coupling(ref_lt["leverage_mode"], ref_lt_b["leverage_mode"])

        zlu = z["binding_leverage_unit"]
        zlt = z["binding_leverage_thermal"]
        d_lu = abs(zlu["leverage"] - ref_lu["leverage"])
        d_lu_m = float(np.max(np.abs(np.asarray(zlu["leverage_mode"]) - ref_lu["leverage_mode"])))
        d_lt = abs(zlt["leverage"] - ref_lt["leverage"])
        d_lt_m = float(np.max(np.abs(np.asarray(zlt["leverage_mode"]) - ref_lt["leverage_mode"])))
        d_lcu = abs(z["leverage_coupling_unit"] - ref_lcu)
        d_lct = abs(z["leverage_coupling_thermal"] - ref_lct)
        occ_ok = (
            zlu["n_occluded_pairs"] == ref_lu["n_occluded_pairs"]
            and zlt["n_occluded_pairs"] == ref_lt["n_occluded_pairs"]
        )

        # 3. Fast-DPA First-Order Perturbation Entropy
        ref_dpa = oracle_fast_dpa(eigvals, eigvecs, coords, lining_a, delta_k=1.5, rc=15.0)
        zdpa = z["fast_dpa"]
        d_ent = abs(zdpa["entropy"] - ref_dpa["entropy"])
        d_dlam = abs(zdpa["total_dlam"] - ref_dpa["total_dlam"])
        spr_ok = zdpa["n_springs"] == ref_dpa["n_springs"]

        # 4. Analytical Sacquin-Mora Force Constants & Wall Rigidity Contrast
        ref_var, ref_k = oracle_force_constants(h_plus, coords)
        ref_wall = oracle_wall_rigidity(ref_k, lining_a)
        d_var = float(np.max(np.abs(np.asarray(z["variance"]) - ref_var)))
        z_k = np.asarray(z["force_constants"], dtype=np.float64)
        d_k_abs = float(np.max(np.abs(z_k - ref_k)))
        d_k_rel = float(np.max(np.abs(z_k - ref_k) / np.maximum(1.0, np.abs(ref_k))))
        d_minE_rel = d_minE / max(1.0, abs(ref_lrt["min_elastic_energy"]))
        zw = z["wall_rigidity"]
        d_cv = abs(zw["cv_k"] - ref_wall["cv_k"])
        d_wall_rel = max(
            abs(zw["mean_k"] - ref_wall["mean_k"]) / max(1.0, abs(ref_wall["mean_k"])),
            abs(zw["std_k"] - ref_wall["std_k"]) / max(1.0, abs(ref_wall["std_k"])),
            d_cv,
            abs(zw["max_k"] - ref_wall["max_k"]) / max(1.0, abs(ref_wall["max_k"])),
            abs(zw["min_k"] - ref_wall["min_k"]) / max(1.0, abs(ref_wall["min_k"])),
        )

        max_abs_unit = max(
            d_chi,
            d_self,
            d_coop,
            d_strain,
            d_disp,
            opening_err,
            var_e_err,
            d_lu,
            d_lu_m,
            d_lt,
            d_lt_m,
            d_lcu,
            d_lct,
            d_ent,
            d_dlam,
            d_var,
            d_cv,
        )
        max_scaled = max(max_abs_unit, d_minE_rel, d_k_rel, d_wall_rel)
        ok = max_abs_unit < 1e-12 and max_scaled < 1e-12 and dom_ok and occ_ok and spr_ok
        all_ok &= ok
        print(
            f"[{pdb_id.upper()} {model:5s} k={k_modes:2d}] "
            f"chi={d_chi:.1e} coop={d_coop:.1e} strain={d_strain:.1e} dx*={d_disp:.1e} "
            f"levU={d_lu:.1e} levT={d_lt:.1e} lc={max(d_lcu, d_lct):.1e} "
            f"dpa={d_ent:.1e} var={d_var:.1e} k_rel={d_k_rel:.1e} (abs={d_k_abs:.1e}) "
            f"{'PASS' if ok else 'FAIL'}"
        )
        if not ok:
            print(
                f"  DETAILS: d_chi={d_chi:.2e} d_minE_rel={d_minE_rel:.2e} d_self={d_self:.2e} "
                f"d_coop={d_coop:.2e} d_strain={d_strain:.2e} d_disp={d_disp:.2e} "
                f"opening={opening_err:.2e} var_e={var_e_err:.2e} "
                f"d_lu={d_lu:.2e} d_lt={d_lt:.2e} d_ent={d_ent:.2e} d_var={d_var:.2e} "
                f"d_k_rel={d_k_rel:.2e} d_wall_rel={d_wall_rel:.2e} dom={dom_ok} occ={occ_ok} spr={spr_ok}"
            )

        # Independent SciPy eigh end-to-end cross-check on 1CRN & 1UBQ
        if pdb_id in ("1crn", "1ubq") and model == "anm":
            h_ind = build_anm_hessian_ref(coords, cutoff=15.0, gamma=1.0, pfanm=False)
            w_ind, v_ind = scipy_eigh(h_ind)
            k_use = (len(w_ind) - 6) if k_modes == 0 else k_modes
            ew = w_ind[6 : 6 + k_use]
            ev = v_ind[:, 6 : 6 + k_use].T
            hp_ind = build_pseudoinverse(ew, ev)
            lrt_ind = oracle_directed_lrt(ew, ev, hp_ind, coords, center_a, lining_a, 10.0, 1.25)
            lu_ind = oracle_binding_leverage(ew, ev, coords, probes_a, 3.5, 15.0, "unit")
            dpa_ind = oracle_fast_dpa(ew, ev, coords, lining_a, delta_k=1.5, rc=15.0)
            var_ind, k_ind = oracle_force_constants(hp_ind, coords)

            ind_chi = abs(zl["chi_open"] - lrt_ind["chi_open"])
            ind_coop = abs(zl["coop_ratio"] - lrt_ind["coop_ratio"])
            ind_strain = abs(zl["local_strain_ratio"] - lrt_ind["local_strain_ratio"])
            ind_lu = abs(zlu["leverage"] - lu_ind["leverage"])
            ind_dpa = abs(zdpa["entropy"] - dpa_ind["entropy"])
            ind_k_rel = float(np.max(np.abs(z_k - k_ind) / np.maximum(1.0, np.abs(k_ind))))
            ok_ind = max(ind_chi, ind_coop, ind_strain, ind_lu, ind_dpa, ind_k_rel) < 1e-9
            all_ok &= ok_ind
            print(
                f"  -> Independent SciPy eigh end-to-end: d_chi={ind_chi:.2e} d_coop={ind_coop:.2e} "
                f"d_strain={ind_strain:.2e} d_levU={ind_lu:.2e} d_dpa={ind_dpa:.2e} "
                f"d_k_rel={ind_k_rel:.2e} {'PASS' if ok_ind else 'FAIL'}"
            )

    # Multi-threading bit-identical determinism check on 4AKE
    p_4ake = resolve_cif(mirror, "4ake")
    coords_4ake, _ = load_ca_cif_scipy(p_4ake)
    center_4, lining_4 = pick_pocket_lining(coords_4ake, 45, radius=9.0)
    common_args = [
        "mechanics",
        str(p_4ake),
        "--modes",
        "20",
        "--lining",
        ",".join(str(i) for i in lining_4),
        "--center",
        fmt_vec3(center_4),
        "--emit-disp",
        "--json",
    ]
    z_t1 = run_znma_json(znma_bin, [*common_args, "--threads", "1"])
    z_t4 = run_znma_json(znma_bin, [*common_args, "--threads", "4"])
    det_ok = (
        z_t1["force_constants"] == z_t4["force_constants"]
        and z_t1["variance"] == z_t4["variance"]
        and z_t1["lrt_inflation"] == z_t4["lrt_inflation"]
        and z_t1["binding_leverage_unit"] == z_t4["binding_leverage_unit"]
        and z_t1["binding_leverage_thermal"] == z_t4["binding_leverage_thermal"]
        and z_t1["fast_dpa"] == z_t4["fast_dpa"]
    )
    all_ok &= det_ok
    print(f"\n[Determinism 4AKE --threads 1 vs 4] bit-identical={det_ok} {'PASS' if det_ok else 'FAIL'}")

    # CSV output smoke + numeric parity on 1UBQ
    p_1ubq = resolve_cif(mirror, "1ubq")
    z_ubq = run_znma_json(znma_bin, ["mechanics", str(p_1ubq), "--modes", "20", "--json"])
    csv_txt = run_znma_text(znma_bin, ["mechanics", str(p_1ubq), "--modes", "20", "--csv"])
    rows = list(csv.DictReader(io.StringIO(csv_txt)))
    csv_k = np.array([float(r["force_constant"]) for r in rows])
    csv_v = np.array([float(r["variance"]) for r in rows])
    csv_ok = (
        len(rows) == z_ubq["n_nodes"]
        and float(np.max(np.abs(csv_k - np.asarray(z_ubq["force_constants"])))) < 1e-8
        and float(np.max(np.abs(csv_v - np.asarray(z_ubq["variance"])))) < 1e-9
    )
    all_ok &= csv_ok
    print(f"[CSV output 1UBQ] rows={len(rows)} parity={'PASS' if csv_ok else 'FAIL'}")

    print("=" * 100)
    print(f"OVERALL MECHANICS ORACLE: {'ALL CHECKS PASSED' if all_ok else 'FAILED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
