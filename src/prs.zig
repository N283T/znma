//! Perturbation Response Scanning (PRS) / Linear Response Theory (LRT)
//! and Rigid-Residue All-Atom Mode Lifting for Elastic Network Models.
//!
//! References:
//! - Atilgan & Atilgan (2009), PLoS Comput Biol 5(10): e1000544
//!   (Perturbation-Response Scanning / Linear Response Theory)
//! - General, Liu, Blackburn, Mao, Gierasch & Bahar (2014), PLoS Comput Biol
//!   10(4): e1003563 (ProDy row-normalized PRS effectiveness & sensitivity)
//!
//! Mathematical summary:
//! Given non-trivial normal modes `{lambda_m, u_m}` (`m = 0..K-1`, `lambda_m > 0`),
//! the low-rank pseudo-inverse Hessian (covariance) `3x3` block between residues
//! `i` and `j` is computed directly in `O(K * N^2)` without forming a `3N x 3N` matrix:
//!
//!   `C_ij = sum_{m=0}^{K-1} (1 / lambda_m) * u_{m,i} * u_{m,j}^T`
//!
//! Under an isotropic unit force uniformly distributed on the unit sphere `S^2`,
//! the exact RMSD displacement response of residue `i` to a force at residue `j` is:
//!
//!   `R_ij = sqrt(tr(C_ij^T C_ij) / 3.0) = sqrt(||C_ij||_F^2 / 3.0)`
//!
//! which is strictly symmetric (`R_ij == R_ji >= 0`).
//! Row-normalized PRS matrices (row `i` = perturbed residue, col `j` = responding
//! residue) break symmetry by dividing each row by its diagonal self-response:
//! - `.row_prody` (General et al. 2014): `D_ij = tr(C_ij^T C_ij) / tr(C_ii^T C_ii) = (R_ij / R_ii)^2`
//! - `.row_rmsd`: `D_ij = R_ij / R_ii`
//! - `.none`: `D_ij = R_ij`
//! Effectiveness `E_i = mean_j D_ij` (row mean) measures how strongly perturbing `i`
//! propagates signal; Sensitivity `S_j = mean_i D_ij` (column mean) measures how
//! strongly `j` responds to perturbations across the protein.

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const enm = @import("enm.zig");

pub const Vec3 = commons.geom.Vec3;
pub const Mat3 = commons.geom.Mat3;

/// Sentinel residue index in `atom_to_residue` indicating an unmapped atom
/// (e.g., heteroatom or ligand) that should remain unmoved during rigid lifting.
pub const unmapped_residue: usize = std.math.maxInt(usize);

pub const Error = error{
    EmptyInput,
    LengthMismatch,
    IndexOutOfBounds,
    InvalidModeCount,
    Requires3DModes,
} || Allocator.Error || commons.geom.Error;

/// Normalization convention for the directional PRS matrix `D_ij` (row `i` = perturbed,
/// col `j` = responding). Note that `PrsResult.response` ALWAYS stores the exact
/// symmetric raw isotropic unit-force RMSD response `R_ij = sqrt(tr(C_ij^T C_ij) / 3)`.
pub const Normalization = enum {
    /// ProDy / General et al. (2014) convention:
    /// `D_ij = tr(C_ij^T C_ij) / tr(C_ii^T C_ii) = (R_ij / R_ii)^2` (diagonal = 1.0).
    row_prody,
    /// Row-normalized RMSD convention:
    /// `D_ij = R_ij / R_ii` (diagonal = 1.0).
    row_rmsd,
    /// Unnormalized symmetric RMSD response: `D_ij = R_ij`.
    none,

    pub fn parse(s: []const u8) ?Normalization {
        if (std.ascii.eqlIgnoreCase(s, "prody") or std.ascii.eqlIgnoreCase(s, "row_prody")) return .row_prody;
        if (std.ascii.eqlIgnoreCase(s, "rmsd") or std.ascii.eqlIgnoreCase(s, "row_rmsd")) return .row_rmsd;
        if (std.ascii.eqlIgnoreCase(s, "none") or std.ascii.eqlIgnoreCase(s, "raw")) return .none;
        return null;
    }

    pub fn name(self: Normalization) []const u8 {
        return switch (self) {
            .row_prody => "prody",
            .row_rmsd => "rmsd",
            .none => "none",
        };
    }
};

pub const PrsOptions = struct {
    /// Number of lowest non-trivial modes to include (`0` = all stored modes).
    n_modes: usize = 0,
    /// Eigenvalues `<= min_eigenvalue` are treated as rigid-body/zero modes and skipped.
    min_eigenvalue: f64 = 1e-10,
    /// Normalization convention for `prs_matrix`, `effectiveness`, and `sensitivity`.
    normalization: Normalization = .row_prody,
    /// Exclude diagonal self-response (`i == j`) when computing `effectiveness` and
    /// `sensitivity`. `null` (default) uses `true` for `.row_prody` (matching ProDy
    /// `calcPerturbResponse`'s `W = 1 - I` convention) and `false` for `.row_rmsd`/`.none`.
    exclude_diagonal: ?bool = null,
    /// Number of CPU threads (`0` = auto, `1` = single-threaded).
    /// Output is strictly bit-identical regardless of thread count.
    n_threads: usize = 0,
};

/// Result of Perturbation Response Scanning (PRS / LRT).
pub const PrsResult = struct {
    allocator: Allocator,
    n_nodes: usize,
    n_modes_used: usize,
    dof_per_node: usize,
    normalization: Normalization,
    exclude_diagonal: bool,

    /// Exact symmetric raw isotropic unit-force RMSD response matrix (`N x N`, row-major):
    /// `R_ij = sqrt(tr(C_ij^T C_ij) / 3.0)` for 3D modes (`|C_ij|` for 1D GNM).
    /// Guaranteed `R_ij == R_ji >= 0`.
    response: []f64,

    /// Directional PRS matrix (`N x N`, row-major; row `i` = perturbed, col `j` = responding)
    /// normalized according to `normalization`.
    prs_matrix: []f64,

    /// Per-residue raw mean response (`mean_j R_ij == mean_i R_ij`, length `N`).
    raw_mean_response: []f64,

    /// Per-residue mechanical compliance (`tr(C_ii) == MSF_i`, length `N`).
    compliance: []f64,

    /// Per-residue Effectiveness (`E_i = mean_j D_ij`, length `N`).
    effectiveness: []f64,
    /// Per-residue Sensitivity (`S_j = mean_i D_ij`, length `N`).
    sensitivity: []f64,

    /// Min-max normalized Effectiveness in `[0, 1]` (`0` if constant, length `N`).
    effectiveness_minmax: []f64,
    /// Min-max normalized Sensitivity in `[0, 1]` (`0` if constant, length `N`).
    sensitivity_minmax: []f64,

    /// Z-score normalized Effectiveness (`0` if degenerate variance, length `N`).
    effectiveness_zscore: []f64,
    /// Z-score normalized Sensitivity (`0` if degenerate variance, length `N`).
    sensitivity_zscore: []f64,

    pub fn deinit(self: *PrsResult) void {
        self.allocator.free(self.response);
        self.allocator.free(self.prs_matrix);
        self.allocator.free(self.raw_mean_response);
        self.allocator.free(self.compliance);
        self.allocator.free(self.effectiveness);
        self.allocator.free(self.sensitivity);
        self.allocator.free(self.effectiveness_minmax);
        self.allocator.free(self.sensitivity_minmax);
        self.allocator.free(self.effectiveness_zscore);
        self.allocator.free(self.sensitivity_zscore);
        self.* = undefined;
    }

    pub inline fn responseAt(self: *const PrsResult, i: usize, j: usize) f64 {
        return self.response[i * self.n_nodes + j];
    }

    pub inline fn prsAt(self: *const PrsResult, perturbed: usize, responding: usize) f64 {
        return self.prs_matrix[perturbed * self.n_nodes + responding];
    }
};

/// Allosteric coupling metrics between two residue sets (e.g., two binding pockets).
pub const SitePairCoupling = struct {
    /// Symmetric mean raw RMSD response: `mean_{i in A, j in B} R_ij`.
    mean_response: f64,
    /// Symmetric max raw RMSD response: `max_{i in A, j in B} R_ij`.
    max_response: f64,
    /// Symmetric mean normalized PRS coupling: `0.5 * (a_to_b + b_to_a)`.
    mean_normalized: f64,
    /// Symmetric max normalized PRS coupling: `max(max_{i in A, j in B} D_ij, max_{j in B, i in A} D_ji)`.
    max_normalized: f64,
    /// Directional A -> B normalized coupling: `mean_{i in A, j in B} D_ij` (perturbing A, response at B).
    a_to_b_normalized: f64,
    /// Directional B -> A normalized coupling: `mean_{j in B, i in A} D_ji` (perturbing B, response at A).
    b_to_a_normalized: f64,
};

/// Compute the exact `3x3` cross-covariance block `C_ij = sum_m (1 / lambda_m) u_{m,i} u_{m,j}^T`
/// for a 3D `NmaResult` (`ANM`, `pfANM`, `RTB`).
pub fn covarianceBlock(
    res: *const enm.NmaResult,
    n_modes_use: usize,
    i: usize,
    j: usize,
) Error!Mat3 {
    if (res.dof_per_node != 3) return error.Requires3DModes;
    if (i >= res.n_nodes or j >= res.n_nodes) return error.IndexOutOfBounds;

    const k = @min(if (n_modes_use == 0) res.n_modes else n_modes_use, res.n_modes);
    var c: Mat3 = .{
        .{ 0.0, 0.0, 0.0 },
        .{ 0.0, 0.0, 0.0 },
        .{ 0.0, 0.0, 0.0 },
    };

    for (0..k) |m| {
        const lam = res.eigenvalues[m];
        if (lam <= 1e-10) continue;
        const inv_lam = 1.0 / lam;
        const v = res.mode(m);
        const ix = v[3 * i + 0] * inv_lam;
        const iy = v[3 * i + 1] * inv_lam;
        const iz = v[3 * i + 2] * inv_lam;
        const jx = v[3 * j + 0];
        const jy = v[3 * j + 1];
        const jz = v[3 * j + 2];

        c[0][0] += ix * jx;
        c[0][1] += ix * jy;
        c[0][2] += ix * jz;
        c[1][0] += iy * jx;
        c[1][1] += iy * jy;
        c[1][2] += iy * jz;
        c[2][0] += iz * jx;
        c[2][1] += iz * jy;
        c[2][2] += iz * jz;
    }
    return c;
}

/// Compute Perturbation Response Scanning (PRS / LRT) directly from `NmaResult`
/// in `O(K * N^2)` without forming a `3N x 3N` dense matrix.
/// Multi-threaded execution via `zbiokit_commons.thread.parallelForRange` is
/// strictly bit-identical across any thread count.
pub fn calcPrs(
    allocator: Allocator,
    res: *const enm.NmaResult,
    opts: PrsOptions,
) Error!PrsResult {
    const n = res.n_nodes;
    if (n == 0) return error.EmptyInput;

    const k_req = @min(if (opts.n_modes == 0) res.n_modes else opts.n_modes, res.n_modes);
    const dof = res.dof_per_node;

    // Collect valid (non-zero) mode indices.
    var valid_modes: std.ArrayList(usize) = .empty;
    defer valid_modes.deinit(allocator);
    try valid_modes.ensureTotalCapacity(allocator, k_req);
    for (0..k_req) |m| {
        if (res.eigenvalues[m] > opts.min_eigenvalue) {
            valid_modes.appendAssumeCapacity(m);
        }
    }
    const k_valid = valid_modes.items.len;

    const response = try allocator.alloc(f64, n * n);
    errdefer allocator.free(response);
    const prs_matrix = try allocator.alloc(f64, n * n);
    errdefer allocator.free(prs_matrix);
    const raw_mean_response = try allocator.alloc(f64, n);
    errdefer allocator.free(raw_mean_response);
    const compliance = try allocator.alloc(f64, n);
    errdefer allocator.free(compliance);
    const effectiveness = try allocator.alloc(f64, n);
    errdefer allocator.free(effectiveness);
    const sensitivity = try allocator.alloc(f64, n);
    errdefer allocator.free(sensitivity);
    const effectiveness_minmax = try allocator.alloc(f64, n);
    errdefer allocator.free(effectiveness_minmax);
    const sensitivity_minmax = try allocator.alloc(f64, n);
    errdefer allocator.free(sensitivity_minmax);
    const effectiveness_zscore = try allocator.alloc(f64, n);
    errdefer allocator.free(effectiveness_zscore);
    const sensitivity_zscore = try allocator.alloc(f64, n);
    errdefer allocator.free(sensitivity_zscore);

    @memset(response, 0.0);
    @memset(compliance, 0.0);

    if (k_valid > 0) {
        // Pack node-major mode blocks for sequential L1/L2 cache streaming:
        // `u_packed[i * k_valid * dof + m * dof + d] = u_{m, i, d}`
        // `su_packed[i * k_valid * dof + m * dof + d] = (1 / lambda_m) * u_{m, i, d}`
        const stride = k_valid * dof;
        const u_packed = try allocator.alloc(f64, n * stride);
        defer allocator.free(u_packed);
        const su_packed = try allocator.alloc(f64, n * stride);
        defer allocator.free(su_packed);

        for (valid_modes.items, 0..) |m_idx, vm| {
            const inv_lam = 1.0 / res.eigenvalues[m_idx];
            const v = res.mode(m_idx);
            if (dof == 3) {
                for (0..n) |i| {
                    const dst = i * stride + 3 * vm;
                    const vx = v[3 * i + 0];
                    const vy = v[3 * i + 1];
                    const vz = v[3 * i + 2];
                    u_packed[dst + 0] = vx;
                    u_packed[dst + 1] = vy;
                    u_packed[dst + 2] = vz;
                    su_packed[dst + 0] = vx * inv_lam;
                    su_packed[dst + 1] = vy * inv_lam;
                    su_packed[dst + 2] = vz * inv_lam;
                }
            } else {
                for (0..n) |i| {
                    const dst = i * stride + vm;
                    const vx = v[i];
                    u_packed[dst] = vx;
                    su_packed[dst] = vx * inv_lam;
                }
            }
        }

        // Compute upper triangle (i <= j) in parallel; each row `i` writes ONLY
        // to `response[i * n + j]` (j >= i) and `compliance[i]` -> zero races
        // and 100% bit-identical across thread counts.
        const Ctx = struct {
            n: usize,
            k_valid: usize,
            stride: usize,
            dof: usize,
            u_packed: []const f64,
            su_packed: []const f64,
            response: []f64,
            compliance: []f64,

            fn run(ctx: @This(), start: usize, end: usize) void {
                const inv_three: f64 = 1.0 / 3.0;
                if (ctx.dof == 3) {
                    for (start..end) |i| {
                        const su_i = ctx.su_packed[i * ctx.stride .. (i + 1) * ctx.stride];
                        const row_out = ctx.response[i * ctx.n .. (i + 1) * ctx.n];
                        for (i..ctx.n) |j| {
                            const u_j = ctx.u_packed[j * ctx.stride .. (j + 1) * ctx.stride];
                            var c00: f64 = 0.0;
                            var c01: f64 = 0.0;
                            var c02: f64 = 0.0;
                            var c10: f64 = 0.0;
                            var c11: f64 = 0.0;
                            var c12: f64 = 0.0;
                            var c20: f64 = 0.0;
                            var c21: f64 = 0.0;
                            var c22: f64 = 0.0;
                            for (0..ctx.k_valid) |m| {
                                const o = 3 * m;
                                const sx = su_i[o + 0];
                                const sy = su_i[o + 1];
                                const sz = su_i[o + 2];
                                const ux = u_j[o + 0];
                                const uy = u_j[o + 1];
                                const uz = u_j[o + 2];
                                c00 += sx * ux;
                                c01 += sx * uy;
                                c02 += sx * uz;
                                c10 += sy * ux;
                                c11 += sy * uy;
                                c12 += sy * uz;
                                c20 += sz * ux;
                                c21 += sz * uy;
                                c22 += sz * uz;
                            }
                            if (i == j) {
                                ctx.compliance[i] = c00 + c11 + c22;
                            }
                            const frob_sq =
                                c00 * c00 + c01 * c01 + c02 * c02 +
                                c10 * c10 + c11 * c11 + c12 * c12 +
                                c20 * c20 + c21 * c21 + c22 * c22;
                            row_out[j] = @sqrt(frob_sq * inv_three);
                        }
                    }
                } else {
                    for (start..end) |i| {
                        const su_i = ctx.su_packed[i * ctx.stride .. (i + 1) * ctx.stride];
                        const row_out = ctx.response[i * ctx.n .. (i + 1) * ctx.n];
                        for (i..ctx.n) |j| {
                            const u_j = ctx.u_packed[j * ctx.stride .. (j + 1) * ctx.stride];
                            var cij: f64 = 0.0;
                            for (0..ctx.k_valid) |m| {
                                cij += su_i[m] * u_j[m];
                            }
                            if (i == j) {
                                ctx.compliance[i] = cij;
                            }
                            row_out[j] = @abs(cij);
                        }
                    }
                }
            }
        };

        try commons.thread.parallelForRange(
            allocator,
            n,
            .{
                .n_threads = opts.n_threads,
                .min_items_per_thread = 16,
            },
            Ctx{
                .n = n,
                .k_valid = k_valid,
                .stride = stride,
                .dof = dof,
                .u_packed = u_packed,
                .su_packed = su_packed,
                .response = response,
                .compliance = compliance,
            },
            Ctx.run,
        );

        // Mirror upper triangle -> lower triangle for exact bit-for-bit symmetry.
        for (0..n) |i| {
            for (i + 1..n) |j| {
                response[j * n + i] = response[i * n + j];
            }
        }
    }

    // Build directional PRS matrix `D_ij` (row `i` = perturbed, col `j` = responding).
    switch (opts.normalization) {
        .none => {
            @memcpy(prs_matrix, response);
        },
        .row_rmsd => {
            for (0..n) |i| {
                const diag = response[i * n + i];
                const inv_diag = if (diag > 1e-15) 1.0 / diag else 0.0;
                for (0..n) |j| {
                    prs_matrix[i * n + j] = response[i * n + j] * inv_diag;
                }
            }
        },
        .row_prody => {
            for (0..n) |i| {
                const diag = response[i * n + i];
                const diag_sq = diag * diag;
                const inv_diag_sq = if (diag_sq > 1e-30) 1.0 / diag_sq else 0.0;
                for (0..n) |j| {
                    const r = response[i * n + j];
                    prs_matrix[i * n + j] = (r * r) * inv_diag_sq;
                }
            }
        },
    }

    // Per-residue raw mean response, effectiveness (row mean of D), sensitivity (col mean of D).
    const excl_diag = (opts.exclude_diagonal orelse (opts.normalization == .row_prody)) and n > 1;
    const inv_n = 1.0 / @as(f64, @floatFromInt(n));
    const inv_eff = if (excl_diag) 1.0 / @as(f64, @floatFromInt(n - 1)) else inv_n;

    for (0..n) |i| {
        var raw_sum: f64 = 0.0;
        var eff_sum: f64 = 0.0;
        for (0..n) |j| {
            raw_sum += response[i * n + j];
            if (!excl_diag or i != j) {
                eff_sum += prs_matrix[i * n + j];
            }
        }
        raw_mean_response[i] = raw_sum * inv_n;
        effectiveness[i] = eff_sum * inv_eff;
    }
    for (0..n) |j| {
        var sens_sum: f64 = 0.0;
        for (0..n) |i| {
            if (!excl_diag or i != j) {
                sens_sum += prs_matrix[i * n + j];
            }
        }
        sensitivity[j] = sens_sum * inv_eff;
    }

    normalizeMinMax(effectiveness, effectiveness_minmax);
    normalizeMinMax(sensitivity, sensitivity_minmax);
    normalizeZScore(effectiveness, effectiveness_zscore);
    normalizeZScore(sensitivity, sensitivity_zscore);

    return .{
        .allocator = allocator,
        .n_nodes = n,
        .n_modes_used = k_valid,
        .dof_per_node = dof,
        .normalization = opts.normalization,
        .exclude_diagonal = excl_diag,
        .response = response,
        .prs_matrix = prs_matrix,
        .raw_mean_response = raw_mean_response,
        .compliance = compliance,
        .effectiveness = effectiveness,
        .sensitivity = sensitivity,
        .effectiveness_minmax = effectiveness_minmax,
        .sensitivity_minmax = sensitivity_minmax,
        .effectiveness_zscore = effectiveness_zscore,
        .sensitivity_zscore = sensitivity_zscore,
    };
}

fn normalizeMinMax(src: []const f64, dst: []f64) void {
    if (src.len == 0) return;
    var lo = src[0];
    var hi = src[0];
    for (src[1..]) |v| {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    const span = hi - lo;
    if (span <= 1e-15) {
        @memset(dst, 0.0);
        return;
    }
    const inv_span = 1.0 / span;
    for (src, dst) |v, *o| {
        o.* = (v - lo) * inv_span;
    }
}

fn normalizeZScore(src: []const f64, dst: []f64) void {
    if (src.len == 0) return;
    var sum: f64 = 0.0;
    for (src) |v| sum += v;
    const mean = sum / @as(f64, @floatFromInt(src.len));

    var var_sum: f64 = 0.0;
    for (src) |v| {
        const d = v - mean;
        var_sum += d * d;
    }
    const std_dev = @sqrt(var_sum / @as(f64, @floatFromInt(src.len)));
    if (std_dev <= 1e-15) {
        @memset(dst, 0.0);
        return;
    }
    const inv_std = 1.0 / std_dev;
    for (src, dst) |v, *o| {
        o.* = (v - mean) * inv_std;
    }
}

// ============================================================================
// Site / Pocket Allosteric Coupling API
// ============================================================================

/// Mean Effectiveness across a site/pocket's residue indices (0-based).
pub fn siteEffectiveness(prs_res: *const PrsResult, site_residues: []const usize) Error!f64 {
    if (site_residues.len == 0) return error.EmptyInput;
    var sum: f64 = 0.0;
    for (site_residues) |idx| {
        if (idx >= prs_res.n_nodes) return error.IndexOutOfBounds;
        sum += prs_res.effectiveness[idx];
    }
    return sum / @as(f64, @floatFromInt(site_residues.len));
}

/// Mean Sensitivity across a site/pocket's residue indices (0-based).
pub fn siteSensitivity(prs_res: *const PrsResult, site_residues: []const usize) Error!f64 {
    if (site_residues.len == 0) return error.EmptyInput;
    var sum: f64 = 0.0;
    for (site_residues) |idx| {
        if (idx >= prs_res.n_nodes) return error.IndexOutOfBounds;
        sum += prs_res.sensitivity[idx];
    }
    return sum / @as(f64, @floatFromInt(site_residues.len));
}

/// Symmetric and directional allosteric coupling between two sites/pockets `site_a` and `site_b`.
/// `mean_response`, `max_response`, `mean_normalized`, and `max_normalized` are strictly
/// symmetric in `(site_a, site_b)`.
pub fn sitePairCoupling(
    prs_res: *const PrsResult,
    site_a: []const usize,
    site_b: []const usize,
) Error!SitePairCoupling {
    if (site_a.len == 0 or site_b.len == 0) return error.EmptyInput;
    for (site_a) |ia| {
        if (ia >= prs_res.n_nodes) return error.IndexOutOfBounds;
    }
    for (site_b) |ib| {
        if (ib >= prs_res.n_nodes) return error.IndexOutOfBounds;
    }

    var sum_raw: f64 = 0.0;
    var max_raw: f64 = 0.0;
    var sum_ab: f64 = 0.0;
    var sum_ba: f64 = 0.0;
    var max_norm: f64 = 0.0;

    for (site_a) |ia| {
        for (site_b) |ib| {
            const r = prs_res.responseAt(ia, ib);
            sum_raw += r;
            if (r > max_raw) max_raw = r;

            const dab = prs_res.prsAt(ia, ib);
            const dba = prs_res.prsAt(ib, ia);
            sum_ab += dab;
            sum_ba += dba;
            if (dab > max_norm) max_norm = dab;
            if (dba > max_norm) max_norm = dba;
        }
    }

    const inv_pairs = 1.0 / @as(f64, @floatFromInt(site_a.len * site_b.len));
    const a_to_b = sum_ab * inv_pairs;
    const b_to_a = sum_ba * inv_pairs;
    return .{
        .mean_response = sum_raw * inv_pairs,
        .max_response = max_raw,
        .mean_normalized = 0.5 * (a_to_b + b_to_a),
        .max_normalized = max_norm,
        .a_to_b_normalized = a_to_b,
        .b_to_a_normalized = b_to_a,
    };
}

/// Mechanical compliance (local softness) of a site/pocket directly from `NmaResult`:
/// `mean_{i in site} tr(C_ii) = mean_{i in site} sum_{m: lambda_m > 1e-10} ||u_{m,i}||^2 / lambda_m`.
/// Identically equal to the mean local MSF of the site residues.
pub fn siteCompliance(
    res: *const enm.NmaResult,
    site_residues: []const usize,
    n_modes_use: usize,
) Error!f64 {
    if (site_residues.len == 0) return error.EmptyInput;
    for (site_residues) |idx| {
        if (idx >= res.n_nodes) return error.IndexOutOfBounds;
    }

    const k = @min(if (n_modes_use == 0) res.n_modes else n_modes_use, res.n_modes);
    const dof = res.dof_per_node;
    var total: f64 = 0.0;

    for (0..k) |m| {
        const lam = res.eigenvalues[m];
        if (lam <= 1e-10) continue;
        const inv_lam = 1.0 / lam;
        const v = res.mode(m);
        var mode_sum: f64 = 0.0;
        if (dof == 1) {
            for (site_residues) |i| {
                mode_sum += v[i] * v[i];
            }
        } else {
            for (site_residues) |i| {
                const vx = v[3 * i + 0];
                const vy = v[3 * i + 1];
                const vz = v[3 * i + 2];
                mode_sum += vx * vx + vy * vy + vz * vz;
            }
        }
        total += mode_sum * inv_lam;
    }

    return total / @as(f64, @floatFromInt(site_residues.len));
}

// ============================================================================
// Mode Amplitude Helpers & Rigid-Residue All-Atom Mode Lifting
// ============================================================================

/// Compute the Boltzmann thermal RMS amplitude `sqrt(kT / lambda_m)` along a
/// harmonic normal mode with eigenvalue `lambda_m`. Returns `0.0` if `lambda_m <= 1e-10`
/// or `kt <= 0.0`.
pub fn thermalAmplitude(lambda_m: f64, kt: f64) f64 {
    if (lambda_m <= 1e-10 or kt <= 0.0) return 0.0;
    return @sqrt(kt / lambda_m);
}

/// Compute the scalar multiplier `s` such that the per-node RMSD of `s * disp`
/// equals `target_rmsd` (`sqrt((1/n_nodes) * ||s * disp||^2) == target_rmsd`).
/// For a unit-norm eigenvector (`||disp|| = 1`), returns `target_rmsd * sqrt(n_nodes)`.
pub fn scaleToTargetRmsd(n_nodes: usize, target_rmsd: f64, disp: []const f64) Error!f64 {
    if (n_nodes == 0) return error.EmptyInput;
    if (disp.len != 3 * n_nodes) return error.LengthMismatch;
    var sum_sq: f64 = 0.0;
    for (disp) |x| sum_sq += x * x;
    const cur_rmsd = @sqrt(sum_sq / @as(f64, @floatFromInt(n_nodes)));
    if (cur_rmsd <= 1e-15) return 0.0;
    return target_rmsd / cur_rmsd;
}

/// Scale a `3 * n_nodes` displacement vector in-place to achieve `target_rmsd`,
/// returning the applied scale factor.
pub fn scaleDispInPlaceToRmsd(disp: []f64, target_rmsd: f64) Error!f64 {
    if (disp.len == 0 or disp.len % 3 != 0) return error.LengthMismatch;
    const n_nodes = disp.len / 3;
    const s = try scaleToTargetRmsd(n_nodes, target_rmsd, disp);
    for (disp) |*x| x.* *= s;
    return s;
}

/// Combine multiple 3D normal modes into a single C-alpha displacement vector:
/// `out[k] = sum_{m=0}^{amplitudes.len-1} amplitudes[m] * res.mode(m)[k]`.
pub fn combineModesInto(
    res: *const enm.NmaResult,
    amplitudes: []const f64,
    out_disp: []f64,
) Error!void {
    if (res.dof_per_node != 3) return error.Requires3DModes;
    if (amplitudes.len > res.n_modes) return error.InvalidModeCount;
    if (out_disp.len != res.dim) return error.LengthMismatch;

    @memset(out_disp, 0.0);
    for (amplitudes, 0..) |amp, m| {
        if (amp == 0.0) continue;
        const v = res.mode(m);
        for (out_disp, v) |*dst, vi| {
            dst.* += amp * vi;
        }
    }
}

/// Allocate and return a linear combination of 3D normal modes `sum_m q_m u_m`.
pub fn combineModes(
    allocator: Allocator,
    res: *const enm.NmaResult,
    amplitudes: []const f64,
) Error![]f64 {
    if (res.dof_per_node != 3) return error.Requires3DModes;
    const out = try allocator.alloc(f64, res.dim);
    errdefer allocator.free(out);
    try combineModesInto(res, amplitudes, out);
    return out;
}

/// Rigid-residue lifting strategy for transferring C-alpha displacements to all heavy atoms.
pub const RigidLiftMode = enum {
    /// Pure rigid-residue translation: `x'_a = x_a + du_ca[r]`.
    /// Preserves all intra-residue distances identically (`< 1e-15`).
    translation,
    /// Rigid-residue translation + local Kabsch proper rotation fitted from each
    /// residue's bonded C-alpha triad `(ca[r-1], ca[r], ca[r+1])` (or terminal
    /// 3-residue window), falling back to identity at chain breaks or collinear triads.
    /// Preserves all intra-residue distances identically (`< 1e-12`).
    local_frame_kabsch,
    /// Rigid-residue translation + exact Gram-Schmidt orthonormal local frame
    /// rotation `Q_r = F'_r * F_r^T` from the local C-alpha triad.
    /// Preserves all intra-residue distances identically (`< 1e-12`).
    local_frame_gram_schmidt,
};

pub const RigidLiftOptions = struct {
    mode: RigidLiftMode = .translation,
    /// Scalar multiplier applied to `ca_disp` before lifting (default `1.0`).
    scale: f64 = 1.0,
    /// Maximum sequential C-alpha distance (Angstrom) considered covalently bonded
    /// when forming local triads for frame rotation (default `4.5` A).
    max_ca_neighbor_dist: f64 = 4.5,
};

const identity_mat3: Mat3 = .{
    .{ 1.0, 0.0, 0.0 },
    .{ 0.0, 1.0, 0.0 },
    .{ 0.0, 0.0, 1.0 },
};

fn buildOrthonormalFrame(origin: Vec3, p_fwd: Vec3, p_bwd: Vec3) ?Mat3 {
    const v1 = p_fwd.sub(origin);
    const n1 = v1.norm();
    if (n1 <= 1e-8) return null;
    const e1 = v1.scale(1.0 / n1);

    const v2 = p_bwd.sub(origin);
    const cross = e1.cross(v2);
    const nc = cross.norm();
    if (nc <= 1e-8) return null;
    const e3 = cross.scale(1.0 / nc);
    const e2 = e3.cross(e1);

    // Columns are e1, e2, e3 (exact right-handed orthonormal frame, det = +1).
    return .{
        .{ e1.x, e2.x, e3.x },
        .{ e1.y, e2.y, e3.y },
        .{ e1.z, e2.z, e3.z },
    };
}

/// Compute proper orthogonal rotation `Q = F_new * F_old^T` mapping local triad
/// `(p_origin, p_fwd, p_bwd)` onto `(q_origin, q_fwd, q_bwd)` via Gram-Schmidt.
/// Returns identity if either triad is degenerate/collinear.
pub fn frameRotationGramSchmidt(
    p_origin: Vec3,
    p_fwd: Vec3,
    p_bwd: Vec3,
    q_origin: Vec3,
    q_fwd: Vec3,
    q_bwd: Vec3,
) Mat3 {
    const f_old = buildOrthonormalFrame(p_origin, p_fwd, p_bwd) orelse return identity_mat3;
    const f_new = buildOrthonormalFrame(q_origin, q_fwd, q_bwd) orelse return identity_mat3;
    var rot: Mat3 = undefined;
    inline for (0..3) |r| {
        inline for (0..3) |c| {
            rot[r][c] = f_new[r][0] * f_old[c][0] +
                f_new[r][1] * f_old[c][1] +
                f_new[r][2] * f_old[c][2];
        }
    }
    return rot;
}

/// Compute proper orthogonal rotation (`det(Q) = +1`) mapping local triad
/// `(p0, p1, p2)` onto `(q0, q1, q2)` via Horn's quaternion Kabsch alignment.
/// Returns identity if degenerate.
pub fn frameRotationKabsch(
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    q0: Vec3,
    q1: Vec3,
    q2: Vec3,
) Mat3 {
    const mobile = [3]Vec3{ p0, p1, p2 };
    const target = [3]Vec3{ q0, q1, q2 };
    const fit = commons.geom.kabsch(&mobile, &target) catch return identity_mat3;
    return fit.rotation;
}

/// Select a bonded 3-residue C-alpha triad `(i0, i1, i2)` containing residue `r`
/// (centered at `r` when interior, or terminal 3-residue window at chain ends).
fn selectLocalTriad(ca_coords: []const Vec3, r: usize, max_dist_sq: f64) ?[3]usize {
    const n = ca_coords.len;
    if (n < 3) return null;

    const has_prev = r > 0 and ca_coords[r].distSq(ca_coords[r - 1]) <= max_dist_sq;
    const has_next = r + 1 < n and ca_coords[r].distSq(ca_coords[r + 1]) <= max_dist_sq;

    if (has_prev and has_next) {
        return .{ r - 1, r, r + 1 };
    }
    if (has_next and r + 2 < n and ca_coords[r + 1].distSq(ca_coords[r + 2]) <= max_dist_sq) {
        return .{ r, r + 1, r + 2 };
    }
    if (has_prev and r >= 2 and ca_coords[r - 1].distSq(ca_coords[r - 2]) <= max_dist_sq) {
        return .{ r - 2, r - 1, r };
    }
    return null;
}

inline fn dispVec(ca_disp: []const f64, r: usize, scale: f64) Vec3 {
    return Vec3.init(
        scale * ca_disp[3 * r + 0],
        scale * ca_disp[3 * r + 1],
        scale * ca_disp[3 * r + 2],
    );
}

/// Displace all heavy atoms into `out_atoms` via rigid-residue lifting from C-alpha
/// displacement vector `ca_disp` (length `3 * n_res`).
///
/// Every residue's atoms undergo a single rigid Euclidean isometry (pure translation
/// or proper rotation + translation around its C-alpha), strictly preserving every
/// intra-residue bond length `||x'_a - x'_b|| == ||x_a - x_b||` to `< 1e-12`.
/// Atoms with `atom_to_residue[a] == unmapped_residue` are copied unmoved.
pub fn displaceAllAtomRigid(
    allocator: Allocator,
    atoms: []const Vec3,
    atom_to_residue: []const usize,
    ca_coords: []const Vec3,
    ca_disp: []const f64,
    opts: RigidLiftOptions,
    out_atoms: []Vec3,
) Error!void {
    if (atoms.len != atom_to_residue.len or atoms.len != out_atoms.len) return error.LengthMismatch;
    const n_res = ca_coords.len;
    if (ca_disp.len != 3 * n_res) return error.LengthMismatch;

    if (opts.mode == .translation) {
        for (atoms, atom_to_residue, out_atoms) |pos, r, *dst| {
            if (r == unmapped_residue) {
                dst.* = pos;
                continue;
            }
            if (r >= n_res) return error.IndexOutOfBounds;
            dst.* = pos.add(dispVec(ca_disp, r, opts.scale));
        }
        return;
    }

    // Precompute one proper orthogonal rotation matrix `Q_r` per residue so every
    // atom in residue `r` receives the exact same Euclidean isometry.
    const rots = try allocator.alloc(Mat3, n_res);
    defer allocator.free(rots);
    const max_dist_sq = opts.max_ca_neighbor_dist * opts.max_ca_neighbor_dist;

    for (0..n_res) |r| {
        const triad = selectLocalTriad(ca_coords, r, max_dist_sq) orelse {
            rots[r] = identity_mat3;
            continue;
        };
        const p0 = ca_coords[triad[0]];
        const p1 = ca_coords[triad[1]];
        const p2 = ca_coords[triad[2]];
        const q0 = p0.add(dispVec(ca_disp, triad[0], opts.scale));
        const q1 = p1.add(dispVec(ca_disp, triad[1], opts.scale));
        const q2 = p2.add(dispVec(ca_disp, triad[2], opts.scale));

        rots[r] = switch (opts.mode) {
            .local_frame_kabsch => frameRotationKabsch(p0, p1, p2, q0, q1, q2),
            .local_frame_gram_schmidt => frameRotationGramSchmidt(p1, p2, p0, q1, q2, q0),
            .translation => identity_mat3,
        };
    }

    for (atoms, atom_to_residue, out_atoms) |pos, r, *dst| {
        if (r == unmapped_residue) {
            dst.* = pos;
            continue;
        }
        if (r >= n_res) return error.IndexOutOfBounds;
        const ca = ca_coords[r];
        const ca_new = ca.add(dispVec(ca_disp, r, opts.scale));
        const rel = pos.sub(ca);
        dst.* = ca_new.add(commons.geom.mat3MulVec(rots[r], rel));
    }
}

/// Allocate and return rigid-residue lifted all-atom coordinates from C-alpha
/// displacement vector `ca_disp` (length `3 * ca_coords.len`).
pub fn liftModeRigidResidues(
    allocator: Allocator,
    atoms: []const Vec3,
    atom_to_residue: []const usize,
    ca_coords: []const Vec3,
    ca_disp: []const f64,
    opts: RigidLiftOptions,
) Error![]Vec3 {
    const out = try allocator.alloc(Vec3, atoms.len);
    errdefer allocator.free(out);
    try displaceAllAtomRigid(allocator, atoms, atom_to_residue, ca_coords, ca_disp, opts, out);
    return out;
}

/// Convenience helper: combine modes `sum_m amplitudes[m] * res.mode(m)` and lift
/// to all heavy atoms via rigid-residue displacement.
pub fn liftMultiModeRigid(
    allocator: Allocator,
    atoms: []const Vec3,
    atom_to_residue: []const usize,
    ca_coords: []const Vec3,
    res: *const enm.NmaResult,
    amplitudes: []const f64,
    opts: RigidLiftOptions,
) Error![]Vec3 {
    if (res.n_nodes != ca_coords.len) return error.LengthMismatch;
    const combined = try combineModes(allocator, res, amplitudes);
    defer allocator.free(combined);
    return liftModeRigidResidues(allocator, atoms, atom_to_residue, ca_coords, combined, opts);
}

/// Diagnostic helper: compute the maximum absolute change in intra-residue
/// pairwise atomic distance `| ||x'_a - x'_b|| - ||x_a - x_b|| |` across all
/// atom pairs belonging to the same residue.
pub fn maxIntraResidueDistError(
    orig: []const Vec3,
    lifted: []const Vec3,
    atom_to_residue: []const usize,
) Error!f64 {
    if (orig.len != lifted.len or orig.len != atom_to_residue.len) return error.LengthMismatch;
    var max_err: f64 = 0.0;
    for (0..orig.len) |a| {
        const ra = atom_to_residue[a];
        if (ra == unmapped_residue) continue;
        for (a + 1..orig.len) |b| {
            if (atom_to_residue[b] != ra) continue;
            const d0 = orig[a].dist(orig[b]);
            const d1 = lifted[a].dist(lifted[b]);
            const err = @abs(d1 - d0);
            if (err > max_err) max_err = err;
        }
    }
    return max_err;
}

// ============================================================================
// Unit Tests
// ============================================================================

const analysis = @import("analysis.zig");

fn makeSyntheticHelix(allocator: Allocator, n: usize) ![]Vec3 {
    const coords = try allocator.alloc(Vec3, n);
    for (0..n) |i| {
        const t = @as(f64, @floatFromInt(i));
        const theta = t * (100.0 * std.math.pi / 180.0);
        coords[i] = Vec3.init(
            2.3 * @cos(theta),
            2.3 * @sin(theta),
            1.5 * t,
        );
    }
    return coords;
}

test "PRS response matrix symmetry, non-negativity, PSD covariance, and compliance == MSF" {
    const alloc = std.testing.allocator;
    const coords = try makeSyntheticHelix(alloc, 18);
    defer alloc.free(coords);

    var res = try enm.solve(alloc, coords, .{
        .model = .anm,
        .solver = .dense,
        .n_modes = 12,
        .cutoff = 15.0,
    });
    defer res.deinit();

    var p = try calcPrs(alloc, &res, .{ .n_modes = 12, .normalization = .row_prody, .n_threads = 1 });
    defer p.deinit();

    const msf = try analysis.calcMsf(alloc, &res, 12);
    defer alloc.free(msf);

    // 1. Response matrix symmetry & non-negativity, ProDy diagonal == 1.0, compliance == MSF.
    for (0..coords.len) |i| {
        try std.testing.expectApproxEqAbs(msf[i], p.compliance[i], 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), p.prsAt(i, i), 1e-12);
        for (0..coords.len) |j| {
            const rij = p.responseAt(i, j);
            const rji = p.responseAt(j, i);
            try std.testing.expect(rij >= 0.0);
            try std.testing.expectEqual(rij, rji);
        }
    }

    // 2. Covariance 3x3 blocks satisfy C_ji = C_ij^T and match R_ij = sqrt(tr(C_ij^T C_ij)/3).
    for (0..6) |i| {
        for (0..6) |j| {
            const cij = try covarianceBlock(&res, 12, i, j);
            const cji = try covarianceBlock(&res, 12, j, i);
            var frob_sq: f64 = 0.0;
            for (0..3) |a| {
                for (0..3) |b| {
                    try std.testing.expectApproxEqAbs(cij[a][b], cji[b][a], 1e-13);
                    frob_sq += cij[a][b] * cij[a][b];
                }
            }
            try std.testing.expectApproxEqAbs(@sqrt(frob_sq / 3.0), p.responseAt(i, j), 1e-13);
        }
    }

    // 3. Full covariance quadratic form f^T C f >= 0 for random force vectors (PSD).
    var prng = std.Random.DefaultPrng.init(0x5A_4E_4D_41);
    const rng = prng.random();
    const f = try alloc.alloc(Vec3, coords.len);
    defer alloc.free(f);
    for (0..5) |_| {
        for (f) |*fi| {
            fi.* = Vec3.init(rng.float(f64) - 0.5, rng.float(f64) - 0.5, rng.float(f64) - 0.5);
        }
        var quad: f64 = 0.0;
        for (0..coords.len) |i| {
            for (0..coords.len) |j| {
                const cij = try covarianceBlock(&res, 12, i, j);
                quad += f[i].dot(commons.geom.mat3MulVec(cij, f[j]));
            }
        }
        try std.testing.expect(quad >= -1e-12);
    }

    // 4. Site/pocket coupling symmetry and siteCompliance == mean(MSF[site]).
    const site_a = [_]usize{ 0, 1, 2, 3 };
    const site_b = [_]usize{ 12, 13, 14, 15, 16 };
    const cab = try sitePairCoupling(&p, &site_a, &site_b);
    const cba = try sitePairCoupling(&p, &site_b, &site_a);
    try std.testing.expectApproxEqAbs(cab.mean_response, cba.mean_response, 1e-14);
    try std.testing.expectApproxEqAbs(cab.max_response, cba.max_response, 1e-14);
    try std.testing.expectApproxEqAbs(cab.mean_normalized, cba.mean_normalized, 1e-14);
    try std.testing.expectApproxEqAbs(cab.max_normalized, cba.max_normalized, 1e-14);
    try std.testing.expectApproxEqAbs(cab.a_to_b_normalized, cba.b_to_a_normalized, 1e-14);
    try std.testing.expectApproxEqAbs(cab.b_to_a_normalized, cba.a_to_b_normalized, 1e-14);

    const eff_a = try siteEffectiveness(&p, &site_a);
    const sens_a = try siteSensitivity(&p, &site_a);
    try std.testing.expect(eff_a > 0.0 and sens_a > 0.0);

    const comp_a = try siteCompliance(&res, &site_a, 12);
    var expected_comp: f64 = 0.0;
    for (site_a) |idx| expected_comp += msf[idx];
    expected_comp /= @as(f64, @floatFromInt(site_a.len));
    try std.testing.expectApproxEqAbs(expected_comp, comp_a, 1e-13);
}

test "PRS multi-threading produces bit-identical results across thread counts" {
    const alloc = std.testing.allocator;
    const coords = try makeSyntheticHelix(alloc, 48);
    defer alloc.free(coords);

    var res = try enm.solve(alloc, coords, .{
        .model = .pfanm,
        .solver = .dense,
        .n_modes = 15,
    });
    defer res.deinit();

    var p1 = try calcPrs(alloc, &res, .{ .n_modes = 15, .normalization = .row_prody, .n_threads = 1 });
    defer p1.deinit();
    var p4 = try calcPrs(alloc, &res, .{ .n_modes = 15, .normalization = .row_prody, .n_threads = 4 });
    defer p4.deinit();

    try std.testing.expectEqualSlices(f64, p1.response, p4.response);
    try std.testing.expectEqualSlices(f64, p1.prs_matrix, p4.prs_matrix);
    try std.testing.expectEqualSlices(f64, p1.compliance, p4.compliance);
    try std.testing.expectEqualSlices(f64, p1.effectiveness, p4.effectiveness);
    try std.testing.expectEqualSlices(f64, p1.sensitivity, p4.sensitivity);
    try std.testing.expectEqualSlices(f64, p1.effectiveness_minmax, p4.effectiveness_minmax);
    try std.testing.expectEqualSlices(f64, p1.sensitivity_zscore, p4.sensitivity_zscore);
}

test "rigid-residue all-atom mode lifting strictly preserves all intra-residue bond lengths" {
    const alloc = std.testing.allocator;
    const n_res: usize = 12;
    const ca_coords = try makeSyntheticHelix(alloc, n_res);
    defer alloc.free(ca_coords);

    // Build 5 heavy atoms per residue (N, CA, C, O, CB) + 1 unmapped cofactor atom.
    var atoms_list: std.ArrayList(Vec3) = .empty;
    defer atoms_list.deinit(alloc);
    var map_list: std.ArrayList(usize) = .empty;
    defer map_list.deinit(alloc);

    const offsets = [_]Vec3{
        Vec3.init(-1.46, 0.0, 0.0), // N
        Vec3.init(0.0, 0.0, 0.0), // CA
        Vec3.init(1.52, 0.0, 0.0), // C
        Vec3.init(2.10, 1.08, 0.0), // O
        Vec3.init(-0.52, -0.78, 1.22), // CB
    };
    for (ca_coords, 0..) |ca, r| {
        for (offsets) |off| {
            try atoms_list.append(alloc, ca.add(off));
            try map_list.append(alloc, r);
        }
    }
    const cofactor_pos = Vec3.init(20.0, -5.0, 3.0);
    try atoms_list.append(alloc, cofactor_pos);
    try map_list.append(alloc, unmapped_residue);

    var res = try enm.solve(alloc, ca_coords, .{
        .model = .anm,
        .solver = .dense,
        .n_modes = 6,
        .cutoff = 15.0,
    });
    defer res.deinit();

    // Scale mode 0 to target RMSD = 2.0 A, and also test multi-mode thermal combination.
    const scale = try scaleToTargetRmsd(n_res, 2.0, res.mode(0));
    try std.testing.expectApproxEqAbs(2.0 * @sqrt(@as(f64, @floatFromInt(n_res))), scale, 1e-12);

    const kt: f64 = 0.6; // ~300K in kcal/mol
    const amp0 = thermalAmplitude(res.eigenvalues[0], kt);
    const amp1 = thermalAmplitude(res.eigenvalues[1], kt);
    try std.testing.expect(amp0 >= amp1 and amp1 > 0.0);
    try std.testing.expectEqual(@as(f64, 0.0), thermalAmplitude(0.0, kt));

    const modes_to_test = [_]RigidLiftMode{ .translation, .local_frame_kabsch, .local_frame_gram_schmidt };
    for (modes_to_test) |lift_mode| {
        const lifted = try liftModeRigidResidues(
            alloc,
            atoms_list.items,
            map_list.items,
            ca_coords,
            res.mode(0),
            .{ .mode = lift_mode, .scale = scale },
        );
        defer alloc.free(lifted);

        // Exact intra-residue bond-length preservation (< 1e-12).
        const max_err = try maxIntraResidueDistError(atoms_list.items, lifted, map_list.items);
        try std.testing.expect(max_err < 1e-12);

        // Unmapped cofactor remains strictly unmoved.
        try std.testing.expectEqual(@as(f64, 0.0), lifted[lifted.len - 1].dist(cofactor_pos));

        // C-alpha atom of each residue lands at exact displaced C-alpha position.
        const m0 = res.mode(0);
        for (0..n_res) |r| {
            const ca_atom_idx = r * 5 + 1;
            const expected_ca = ca_coords[r].add(Vec3.init(
                scale * m0[3 * r + 0],
                scale * m0[3 * r + 1],
                scale * m0[3 * r + 2],
            ));
            try std.testing.expect(lifted[ca_atom_idx].dist(expected_ca) < 1e-12);
        }

        // Multi-mode lifting also preserves all intra-residue distances < 1e-12.
        const amps = [_]f64{ amp0, -0.5 * amp1, 0.25 * amp1 };
        const multi = try liftMultiModeRigid(
            alloc,
            atoms_list.items,
            map_list.items,
            ca_coords,
            &res,
            &amps,
            .{ .mode = lift_mode },
        );
        defer alloc.free(multi);
        const multi_err = try maxIntraResidueDistError(atoms_list.items, multi, map_list.items);
        try std.testing.expect(multi_err < 1e-12);
    }
}

test "PRS normalization modes: raw none makes effectiveness == sensitivity" {
    const alloc = std.testing.allocator;
    const coords = try makeSyntheticHelix(alloc, 10);
    defer alloc.free(coords);

    var res = try enm.solve(alloc, coords, .{ .model = .anm, .solver = .dense, .n_modes = 8 });
    defer res.deinit();

    var p_raw = try calcPrs(alloc, &res, .{ .normalization = .none });
    defer p_raw.deinit();
    var p_rmsd = try calcPrs(alloc, &res, .{ .normalization = .row_rmsd });
    defer p_rmsd.deinit();

    for (0..coords.len) |i| {
        try std.testing.expectApproxEqAbs(p_raw.effectiveness[i], p_raw.sensitivity[i], 1e-14);
        try std.testing.expectApproxEqAbs(p_raw.effectiveness[i], p_raw.raw_mean_response[i], 1e-14);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), p_rmsd.prsAt(i, i), 1e-12);
    }
}
