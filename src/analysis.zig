//! Downstream Normal Mode Analysis observables:
//! - Mean-square fluctuations (MSF) and theoretical B-factors (Pearson r vs exp.)
//! - Dynamic cross-correlation matrix (DCCM)
//! - Bruschweiler collectivity
//! - Per-residue deformation energy
//! - Conformational overlap, cumulative overlap, and subspace RMSIP
//! - Multi-model PDB and mmCIF mode animation writers

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const enm = @import("enm.zig");
const linalg = @import("linalg.zig");
const metal = @import("metal.zig");
const cuda = @import("cuda.zig");

pub const Vec3 = commons.geom.Vec3;

pub const Error = error{
    LengthMismatch,
    EmptyInput,
    InvalidModeIndex,
} || Allocator.Error || std.Io.Writer.Error || commons.geom.Error || commons.io.pdb.Error;

/// Compute mean-square fluctuations per residue from the stored modes:
/// `MSF_i = sum_m ||v_{m,i}||^2 / lambda_m` (skipping near-zero eigenvalues).
pub fn calcMsf(allocator: Allocator, res: *const enm.NmaResult, n_modes_use: usize) Error![]f64 {
    const n = res.n_nodes;
    const msf = try allocator.alloc(f64, n);
    @memset(msf, 0.0);

    const k = @min(if (n_modes_use == 0) res.n_modes else n_modes_use, res.n_modes);
    const dof = res.dof_per_node;
    for (0..k) |m| {
        const lam = res.eigenvalues[m];
        if (lam <= 1e-10) continue;
        const inv_lam = 1.0 / lam;
        const v = res.mode(m);
        if (dof == 1) {
            for (0..n) |i| msf[i] += v[i] * v[i] * inv_lam;
        } else {
            for (0..n) |i| {
                const vx = v[3 * i + 0];
                const vy = v[3 * i + 1];
                const vz = v[3 * i + 2];
                msf[i] += (vx * vx + vy * vy + vz * vz) * inv_lam;
            }
        }
    }
    return msf;
}

/// Pearson correlation coefficient between two equal-length vectors.
/// Returns `0.0` if variance is degenerate.
pub fn pearsonCorr(a: []const f64, b: []const f64) Error!f64 {
    if (a.len != b.len) return error.LengthMismatch;
    if (a.len < 2) return 0.0;
    var ma: f64 = 0.0;
    var mb: f64 = 0.0;
    for (a, b) |x, y| {
        ma += x;
        mb += y;
    }
    const inv_n = 1.0 / @as(f64, @floatFromInt(a.len));
    ma *= inv_n;
    mb *= inv_n;

    var num: f64 = 0.0;
    var da: f64 = 0.0;
    var db: f64 = 0.0;
    for (a, b) |x, y| {
        const dx = x - ma;
        const dy = y - mb;
        num += dx * dy;
        da += dx * dx;
        db += dy * dy;
    }
    const denom = @sqrt(da * db);
    if (denom <= 1e-15) return 0.0;
    return num / denom;
}

/// Theoretical B-factors scaled to match the mean of experimental B-factors
/// (`B_i = scale * (8 pi^2 / 3) * MSF_i`), returning both values and Pearson r.
pub const BFactorResult = struct {
    allocator: Allocator,
    theo_b: []f64,
    scale: f64,
    pearson_r: f64,

    pub fn deinit(self: *BFactorResult) void {
        self.allocator.free(self.theo_b);
        self.* = undefined;
    }
};

pub fn calcBFactors(
    allocator: Allocator,
    msf: []const f64,
    exp_b: []const f64,
) Error!BFactorResult {
    if (msf.len != exp_b.len) return error.LengthMismatch;
    if (msf.len == 0) return error.EmptyInput;

    const factor = (8.0 * std.math.pi * std.math.pi) / 3.0;
    var sum_raw: f64 = 0.0;
    var sum_exp: f64 = 0.0;
    for (msf, exp_b) |m, eb| {
        sum_raw += factor * m;
        sum_exp += eb;
    }
    const scale = if (sum_raw > 1e-15 and sum_exp > 0.0) sum_exp / sum_raw else 1.0;

    const theo_b = try allocator.alloc(f64, msf.len);
    errdefer allocator.free(theo_b);
    for (msf, 0..) |m, i| {
        theo_b[i] = scale * factor * m;
    }
    const r = try pearsonCorr(theo_b, exp_b);
    return .{
        .allocator = allocator,
        .theo_b = theo_b,
        .scale = scale,
        .pearson_r = r,
    };
}

/// Normalized Dynamic Cross-Correlation Matrix (`N x N`, entries in `[-1, 1]`).
pub fn calcDccm(allocator: Allocator, res: *const enm.NmaResult, n_modes_use: usize) Error![]f64 {
    return calcDccmWithDevice(allocator, res, n_modes_use, .cpu, null);
}

/// Normalized DCCM with optional Metal GPU covariance accumulation (`dccm_accum`).
/// Raw covariance is accumulated on GPU in FP32 with Kahan summation when Metal
/// is selected and available, then normalized to `[-1, 1]` on CPU in FP64 so the
/// diagonal is guaranteed exact `1.0`.
pub fn calcDccmWithDevice(
    allocator: Allocator,
    res: *const enm.NmaResult,
    n_modes_use: usize,
    device: metal.DeviceKind,
    used_device: ?*metal.DeviceKind,
) Error![]f64 {
    const n = res.n_nodes;
    const cov = try allocator.alloc(f64, n * n);
    @memset(cov, 0.0);

    const k = @min(if (n_modes_use == 0) res.n_modes else n_modes_use, res.n_modes);
    const dof = res.dof_per_node;
    var ran_dev: metal.DeviceKind = .cpu;

    const want_metal = switch (device) {
        .cpu, .cuda => false,
        .metal => metal.enabled,
        .auto => metal.enabled and (k * n * n >= metal.auto_dccm_min_work),
    };
    const want_cuda = switch (device) {
        .cpu, .metal => false,
        .cuda => cuda.enabled,
        .auto => !want_metal and cuda.enabled and (k * n * n >= metal.auto_dccm_min_work),
    };
    if (want_metal and k > 0) {
        var diag: metal.Diag = .{};
        if (metal.getSharedContext(&diag)) |ctx| {
            const weights = try allocator.alloc(f64, k);
            defer allocator.free(weights);
            for (0..k) |m| {
                const lam = res.eigenvalues[m];
                weights[m] = if (lam > 1e-10) 1.0 / lam else 0.0;
            }
            if (ctx.dccmAccum(res.eigenvectors, weights, n, k, dof, cov, &diag)) |_| {
                ran_dev = .metal;
            } else |_| {
                @memset(cov, 0.0);
            }
        }
    } else if (want_cuda and k > 0) {
        var diag: cuda.Diag = .{};
        if (cuda.getSharedContext(&diag)) |ctx| {
            const weights = try allocator.alloc(f64, k);
            defer allocator.free(weights);
            for (0..k) |m| {
                const lam = res.eigenvalues[m];
                weights[m] = if (lam > 1e-10) 1.0 / lam else 0.0;
            }
            if (ctx.dccmAccum(res.eigenvectors, weights, n, k, dof, cov, &diag)) |_| {
                ran_dev = .cuda;
            } else |_| {
                @memset(cov, 0.0);
            }
        }
    }

    if (ran_dev == .cpu) {
        for (0..k) |m| {
            const lam = res.eigenvalues[m];
            if (lam <= 1e-10) continue;
            const inv_lam = 1.0 / lam;
            const v = res.mode(m);
            if (dof == 1) {
                for (0..n) |i| {
                    const vi = v[i] * inv_lam;
                    for (i..n) |j| {
                        cov[i * n + j] += vi * v[j];
                    }
                }
            } else {
                for (0..n) |i| {
                    const ix = v[3 * i + 0] * inv_lam;
                    const iy = v[3 * i + 1] * inv_lam;
                    const iz = v[3 * i + 2] * inv_lam;
                    for (i..n) |j| {
                        cov[i * n + j] += ix * v[3 * j + 0] + iy * v[3 * j + 1] + iz * v[3 * j + 2];
                    }
                }
            }
        }
    }

    if (used_device) |ud| ud.* = ran_dev;

    const inv_sqrt_diag = try allocator.alloc(f64, n);
    defer allocator.free(inv_sqrt_diag);
    for (0..n) |i| {
        const d = cov[i * n + i];
        inv_sqrt_diag[i] = if (d > 1e-15) 1.0 / @sqrt(d) else 0.0;
    }

    for (0..n) |i| {
        for (i..n) |j| {
            const val = cov[i * n + j] * inv_sqrt_diag[i] * inv_sqrt_diag[j];
            const clamped = std.math.clamp(val, -1.0, 1.0);
            cov[i * n + j] = clamped;
            cov[j * n + i] = clamped;
        }
    }
    return cov;
}

/// Bruschweiler (1995) collectivity `kappa in [1/N, 1]` for mode `m`:
/// `kappa = (1/N) * exp(-sum_i d_i ln(d_i))` with normalized `d_i = ||v_i||^2`.
pub fn calcCollectivity(res: *const enm.NmaResult, mode_idx: usize) Error!f64 {
    if (mode_idx >= res.n_modes) return error.InvalidModeIndex;
    const n = res.n_nodes;
    const v = res.mode(mode_idx);
    const dof = res.dof_per_node;

    var total: f64 = 0.0;
    for (0..n) |i| {
        if (dof == 1) {
            total += v[i] * v[i];
        } else {
            const x = v[3 * i + 0];
            const y = v[3 * i + 1];
            const z = v[3 * i + 2];
            total += x * x + y * y + z * z;
        }
    }
    if (total <= 1e-30) return 0.0;

    var entropy: f64 = 0.0;
    for (0..n) |i| {
        const d2 = if (dof == 1)
            v[i] * v[i]
        else blk: {
            const x = v[3 * i + 0];
            const y = v[3 * i + 1];
            const z = v[3 * i + 2];
            break :blk x * x + y * y + z * z;
        };
        const p = d2 / total;
        if (p > 1e-30) entropy -= p * @log(p);
    }
    return @exp(entropy) / @as(f64, @floatFromInt(n));
}

/// Per-residue deformation energy for a 3D mode `mode_vec` (length `3*N`):
/// `E_i = 0.5 * sum_{j in N(i)} gamma_ij * ((v_j - v_i) . (r_j - r_i) / r_ij)^2`.
/// Note: `sum_i E_i = v^T H v` (= `lambda_m` for a unit eigenvector).
pub fn calcDeformationEnergy(
    allocator: Allocator,
    coords: []const Vec3,
    mode_vec: []const f64,
    cutoff: f64,
    gamma: f64,
    pfanm: bool,
) Error![]f64 {
    const n = coords.len;
    if (mode_vec.len != 3 * n) return error.LengthMismatch;
    const cutoff_sq = if (cutoff > 0.0) cutoff * cutoff else 0.0;

    const e = try allocator.alloc(f64, n);
    @memset(e, 0.0);

    for (0..n) |i| {
        const pi = coords[i];
        const vi = Vec3.init(mode_vec[3 * i + 0], mode_vec[3 * i + 1], mode_vec[3 * i + 2]);
        for (i + 1..n) |j| {
            const dr = coords[j].sub(pi);
            const r2 = dr.normSq();
            if (r2 <= 1e-12) continue;
            if (cutoff_sq > 0.0 and r2 > cutoff_sq) continue;
            const k_ij = if (pfanm) gamma / r2 else gamma;
            const vj = Vec3.init(mode_vec[3 * j + 0], mode_vec[3 * j + 1], mode_vec[3 * j + 2]);
            const proj = vj.sub(vi).dot(dr);
            const pair_e = 0.5 * k_ij * (proj * proj) / r2;
            e[i] += pair_e;
            e[j] += pair_e;
        }
    }
    return e;
}

/// Absolute cosine overlap `|v . u| / (||v|| ||u||)` between two vectors.
pub fn calcOverlap(a: []const f64, b: []const f64) Error!f64 {
    if (a.len != b.len) return error.LengthMismatch;
    const na = linalg.norm2(a);
    const nb = linalg.norm2(b);
    if (na <= 1e-30 or nb <= 1e-30) return 0.0;
    return @abs(linalg.dot(a, b)) / (na * nb);
}

/// Root Mean Square Inner Product (RMSIP, Amadei et al. 1999) between the first
/// `k1` modes of `a` and `k2` modes of `b`:
/// `sqrt( (1 / k1) * sum_{i=0}^{k1-1} sum_{j=0}^{k2-1} (v_i . w_j)^2 )`.
pub fn calcRmsip(a: *const enm.NmaResult, b: *const enm.NmaResult, k1_in: usize, k2_in: usize) Error!f64 {
    if (a.dim != b.dim) return error.LengthMismatch;
    const k1 = @min(if (k1_in == 0) a.n_modes else k1_in, a.n_modes);
    const k2 = @min(if (k2_in == 0) b.n_modes else k2_in, b.n_modes);
    if (k1 == 0 or k2 == 0) return error.EmptyInput;

    var sum_sq: f64 = 0.0;
    for (0..k1) |i| {
        const vi = a.mode(i);
        for (0..k2) |j| {
            const ov = linalg.dot(vi, b.mode(j));
            sum_sq += ov * ov;
        }
    }
    return @sqrt(sum_sq / @as(f64, @floatFromInt(k1)));
}

/// Conformational overlap analysis comparing normal modes of `ref_coords` to
/// the Kabsch-superposed displacement vector `target_aligned - ref_coords`.
pub const ConformationalOverlap = struct {
    allocator: Allocator,
    n_modes: usize,
    rmsd: f64,
    disp_norm: f64,
    mode_overlaps: []f64,
    cumulative_overlaps: []f64,
    best_mode_idx: usize,
    best_mode_overlap: f64,

    pub fn deinit(self: *ConformationalOverlap) void {
        self.allocator.free(self.mode_overlaps);
        self.allocator.free(self.cumulative_overlaps);
        self.* = undefined;
    }
};

pub fn calcConformationalOverlap(
    allocator: Allocator,
    ref_coords: []const Vec3,
    target_coords: []const Vec3,
    res: *const enm.NmaResult,
    n_modes_use: usize,
) Error!ConformationalOverlap {
    if (ref_coords.len != target_coords.len) return error.LengthMismatch;
    if (res.dof_per_node != 3 or res.n_nodes != ref_coords.len) return error.LengthMismatch;

    const fit = try commons.geom.kabsch(target_coords, ref_coords);
    const disp = try allocator.alloc(f64, 3 * ref_coords.len);
    defer allocator.free(disp);

    for (ref_coords, target_coords, 0..) |r, t, i| {
        const ta = fit.apply(t);
        const d = ta.sub(r);
        disp[3 * i + 0] = d.x;
        disp[3 * i + 1] = d.y;
        disp[3 * i + 2] = d.z;
    }
    const disp_norm = linalg.norm2(disp);

    const k = @min(if (n_modes_use == 0) res.n_modes else n_modes_use, res.n_modes);
    const overlaps = try allocator.alloc(f64, k);
    errdefer allocator.free(overlaps);
    const cum_ov = try allocator.alloc(f64, k);
    errdefer allocator.free(cum_ov);

    var sum_sq: f64 = 0.0;
    var best_idx: usize = 0;
    var best_ov: f64 = 0.0;
    for (0..k) |m| {
        const ov = if (disp_norm > 1e-15) @abs(linalg.dot(res.mode(m), disp)) / disp_norm else 0.0;
        overlaps[m] = ov;
        sum_sq += ov * ov;
        cum_ov[m] = @sqrt(@min(sum_sq, 1.0));
        if (ov > best_ov) {
            best_ov = ov;
            best_idx = m;
        }
    }

    return .{
        .allocator = allocator,
        .n_modes = k,
        .rmsd = fit.rmsd,
        .disp_norm = disp_norm,
        .mode_overlaps = overlaps,
        .cumulative_overlaps = cum_ov,
        .best_mode_idx = best_idx,
        .best_mode_overlap = best_ov,
    };
}

// ============================================================================
// Multi-Model PDB / mmCIF Mode Animation
// ============================================================================

/// Write a sinusoidal multi-model PDB animation along 3D mode `mode_vec`.
/// `rmsd_amp` is the peak RMSD displacement per atom in Angstrom.
pub fn writeModeAnimationPdb(
    w: *std.Io.Writer,
    nodes: []const enm.Node,
    mode_vec: []const f64,
    n_frames: usize,
    rmsd_amp: f64,
) Error!void {
    if (mode_vec.len != 3 * nodes.len) return error.LengthMismatch;
    if (nodes.len == 0 or n_frames == 0) return error.EmptyInput;

    const scale = rmsd_amp * @sqrt(@as(f64, @floatFromInt(nodes.len)));
    for (0..n_frames) |f| {
        const phase = 2.0 * std.math.pi * @as(f64, @floatFromInt(f)) / @as(f64, @floatFromInt(n_frames));
        const s = scale * @sin(phase);
        try w.print("MODEL     {d:4}\n", .{f + 1});
        for (nodes, 0..) |nd, i| {
            const ch: u8 = if (nd.chain_len > 0) nd.chain_id[0] else 'A';
            try commons.io.pdb.writeAtomRecord(w, .{
                .is_hetatm = false,
                .serial = @intCast(i + 1),
                .raw_name = nd.atomNameSlice(),
                .name = nd.atomNameSlice(),
                .alt_loc = 0,
                .res_name = nd.resNameSlice(),
                .chain_id = ch,
                .res_seq = nd.res_seq,
                .i_code = nd.ins_code,
                .x = nd.pos.x + s * mode_vec[3 * i + 0],
                .y = nd.pos.y + s * mode_vec[3 * i + 1],
                .z = nd.pos.z + s * mode_vec[3 * i + 2],
                .occupancy = nd.occupancy,
                .temp_factor = nd.b_factor,
                .element = "C",
                .charge = "",
                .model_num = @intCast(f + 1),
            });
        }
        try w.writeAll("ENDMDL\n");
    }
    try w.writeAll("END\n");
}

/// Write a sinusoidal multi-model mmCIF animation along 3D mode `mode_vec`.
pub fn writeModeAnimationCif(
    w: *std.Io.Writer,
    nodes: []const enm.Node,
    mode_vec: []const f64,
    n_frames: usize,
    rmsd_amp: f64,
) Error!void {
    if (mode_vec.len != 3 * nodes.len) return error.LengthMismatch;
    if (nodes.len == 0 or n_frames == 0) return error.EmptyInput;

    const scale = rmsd_amp * @sqrt(@as(f64, @floatFromInt(nodes.len)));
    try w.writeAll(
        \\data_znma_mode
        \\loop_
        \\_atom_site.group_PDB
        \\_atom_site.id
        \\_atom_site.type_symbol
        \\_atom_site.label_atom_id
        \\_atom_site.label_comp_id
        \\_atom_site.label_asym_id
        \\_atom_site.label_seq_id
        \\_atom_site.Cartn_x
        \\_atom_site.Cartn_y
        \\_atom_site.Cartn_z
        \\_atom_site.occupancy
        \\_atom_site.B_iso_or_equiv
        \\_atom_site.pdbx_PDB_model_num
        \\
    );
    var atom_id: usize = 1;
    for (0..n_frames) |f| {
        const phase = 2.0 * std.math.pi * @as(f64, @floatFromInt(f)) / @as(f64, @floatFromInt(n_frames));
        const s = scale * @sin(phase);
        for (nodes, 0..) |nd, i| {
            try w.print(
                "ATOM {d} C {s} {s} {s} {d} {d:.3} {d:.3} {d:.3} {d:.2} {d:.2} {d}\n",
                .{
                    atom_id,
                    nd.atomNameSlice(),
                    nd.resNameSlice(),
                    nd.chainSlice(),
                    nd.res_seq,
                    nd.pos.x + s * mode_vec[3 * i + 0],
                    nd.pos.y + s * mode_vec[3 * i + 1],
                    nd.pos.z + s * mode_vec[3 * i + 2],
                    nd.occupancy,
                    nd.b_factor,
                    f + 1,
                },
            );
            atom_id += 1;
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

test "deformation energy sums to eigenvalue and DCCM diagonal is 1" {
    const alloc = std.testing.allocator;
    const coords = [_]Vec3{
        Vec3.init(0, 0, 0),
        Vec3.init(3.8, 0, 0),
        Vec3.init(7.0, 2.0, 0),
        Vec3.init(9.5, 4.5, 1.8),
        Vec3.init(11.0, 2.0, 4.0),
        Vec3.init(8.0, -0.5, 5.5),
        Vec3.init(5.0, 1.0, 4.0),
        Vec3.init(2.0, 3.0, 2.5),
    };
    var res = try enm.solve(alloc, &coords, .{ .model = .anm, .solver = .dense, .n_modes = 0, .cutoff = 15.0 });
    defer res.deinit();

    // Verify deformation energy sums to eigenvalue.
    const e0 = try calcDeformationEnergy(alloc, &coords, res.mode(0), 15.0, 1.0, false);
    defer alloc.free(e0);
    var sum_e: f64 = 0.0;
    for (e0) |v| sum_e += v;
    try std.testing.expectApproxEqAbs(res.eigenvalues[0], sum_e, 1e-11);

    // Collectivity lies in [1/N, 1].
    const kappa = try calcCollectivity(&res, 0);
    try std.testing.expect(kappa >= 1.0 / @as(f64, @floatFromInt(coords.len)) - 1e-12);
    try std.testing.expect(kappa <= 1.0 + 1e-12);

    // DCCM diagonal is 1 and matrix is symmetric.
    const dccm = try calcDccm(alloc, &res, 0);
    defer alloc.free(dccm);
    for (0..coords.len) |i| {
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), dccm[i * coords.len + i], 1e-12);
        for (i + 1..coords.len) |j| {
            try std.testing.expectApproxEqAbs(dccm[i * coords.len + j], dccm[j * coords.len + i], 1e-12);
        }
    }

    // Self-RMSIP is 1.0.
    const rmsip_self = try calcRmsip(&res, &res, 6, 6);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), rmsip_self, 1e-12);
}

test "conformational overlap recovers exact displacement along mode 0" {
    const alloc = std.testing.allocator;
    const coords = [_]Vec3{
        Vec3.init(0, 0, 0),
        Vec3.init(3.8, 0, 0),
        Vec3.init(7.0, 2.0, 0),
        Vec3.init(9.5, 4.5, 1.8),
        Vec3.init(11.0, 2.0, 4.0),
        Vec3.init(8.0, -0.5, 5.5),
    };
    var res = try enm.solve(alloc, &coords, .{ .model = .anm, .solver = .dense, .n_modes = 0, .cutoff = 15.0 });
    defer res.deinit();

    // Perturb exactly along mode 0 (orthogonal to rigid body modes).
    var target: [coords.len]Vec3 = undefined;
    const m0 = res.mode(0);
    for (coords, 0..) |p, i| {
        target[i] = Vec3.init(p.x + 0.5 * m0[3 * i], p.y + 0.5 * m0[3 * i + 1], p.z + 0.5 * m0[3 * i + 2]);
    }
    var ov = try calcConformationalOverlap(alloc, &coords, &target, &res, 0);
    defer ov.deinit();
    try std.testing.expect(ov.mode_overlaps[0] > 0.9999);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), ov.cumulative_overlaps[ov.n_modes - 1], 1e-12);
}
