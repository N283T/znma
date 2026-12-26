//! Analytical Elastic-Network Mechanics Primitives for Pocket Breathing,
//! Allosteric Leverage, Perturbation Entropy, and Mechanical Rigidity.
//!
//! All observables are computed analytically from a single `znma` normal-mode
//! eigendecomposition `{lambda_m, u_m}` (`H+ = sum_m (1 / lambda_m) u_m u_m^T`)
//! with zero re-diagonalization and strictly bit-identical multi-threading via
//! `zbiokit_commons.thread.parallelForRange`.
//!
//! Primitives and references:
//! - **Directed LRT Cavity Inflation (`directedLrtInflation`)**:
//!   Minimum-energy harmonic displacement `dx* = (target_dr / chi_open) * (H+ a)`
//!   achieving unit radial wall opening `a^T dx* = target_dr`, elastic opening
//!   compliance `chi_open = a^T H+ a`, cooperative breathing ratio
//!   `chi_open / self_compliance`, and shell strain localization ratio.
//! - **Binding Leverage (`bindingLeverage`, `leverageCoupling`)**:
//!   Mitternacht & Berezovsky (2011), PLoS Comput Biol 7(9): e1002148;
//!   Clarke et al. (2016), Nat Commun 7: 11264.
//! - **Fast-DPA First-Order Perturbation Entropy (`fastDpaEntropy`)**:
//!   Ming, Cohn & Wall (2008), BMC Struct Biol 8: 5.
//! - **Analytical Mechanical Force Constants (`residueForceConstants`,
//!   `wallRigidityContrast`)**:
//!   Sacquin-Mora & Lavery (2006), Biophys J 90(8): 2706-2717;
//!   Sacquin-Mora, Laforet & Lavery (2007), Proteins 67(2): 350-359.

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const enm = @import("enm.zig");
const linalg = @import("linalg.zig");

pub const Vec3 = commons.geom.Vec3;

pub const Error = error{
    EmptyInput,
    LengthMismatch,
    IndexOutOfBounds,
    InvalidParameter,
    Requires3DModes,
} || Allocator.Error;

const PairUnit = struct {
    i: usize,
    j: usize,
    r_hat: Vec3,
};

// ============================================================================
// 1. Directed LRT Cavity Inflation
// ============================================================================

pub const LrtInflationOptions = struct {
    /// Local shell cutoff radius around `center` (Angstrom) for `local_strain_ratio`.
    shell_radius: f64 = 10.0,
    /// Target radial opening expansion `a^T dx* = target_dr` (Angstrom).
    target_dr: f64 = 1.0,
    /// Number of lowest non-trivial modes to include (`0` = all stored modes).
    n_modes: usize = 0,
    /// Eigenvalues `<= min_eigenvalue` are treated as rigid-body/zero modes and skipped.
    min_eigenvalue: f64 = 1e-10,
    /// Number of CPU threads (`0` = auto, `1` = single-threaded).
    /// Output is strictly bit-identical regardless of thread count.
    n_threads: usize = 0,
    /// Optional caller-owned buffer of length `3 * ca_pos.len` to receive the exact
    /// minimum-energy 3N displacement `dx* = (target_dr / chi_open) * (H+ a)`.
    out_disp: ?[]f64 = null,
};

pub const LrtInflationResult = struct {
    /// Elastic opening compliance `chi_open = a^T H+ a = sum_m (u_m^T a)^2 / lambda_m >= 0`.
    chi_open: f64,
    /// Minimum harmonic elastic energy `(target_dr)^2 / (2 * chi_open)` (`0.0` if degenerate).
    min_elastic_energy: f64,
    /// Uncorrelated residue floppiness `sum_{i in lining} ||a_i||^2 * tr(H+_ii) >= 0`.
    self_compliance: f64,
    /// Cooperative breathing ratio `chi_open / self_compliance` (`0.0` if degenerate).
    coop_ratio: f64,
    /// Fraction of minimum-energy displacement localized within `shell_radius` of `center`:
    /// `||dx*_shell||^2 / ||dx*||^2` in `[0, 1]`.
    local_strain_ratio: f64,
    /// 0-based mode index contributing the largest `(u_m^T a)^2 / lambda_m`.
    dominant_mode: usize,
    /// Fractional contribution of `dominant_mode` to `chi_open` in `[0, 1]`.
    dominant_mode_fraction: f64,
    /// Number of valid modes (`lambda_m > min_eigenvalue`) included.
    n_modes_used: usize,
};

/// Compute exact Directed Linear Response Theory (LRT) cavity inflation mechanics
/// from a single 3D `NmaResult` without re-diagonalization.
///
/// Forms the outward unit radial opening gradient:
///   `a_i = normalize(r_i - center) / |lining|` for `i in lining` (`0` elsewhere),
/// and evaluates `chi_open = a^T H+ a`, minimum harmonic opening energy,
/// cooperative breathing ratio `chi_open / self_compliance`, exact minimum-energy
/// displacement `dx* = (target_dr / chi_open) * (H+ a)`, shell strain localization
/// ratio, and the dominant opening mode.
pub fn directedLrtInflation(
    allocator: Allocator,
    res: *const enm.NmaResult,
    ca_pos: []const Vec3,
    center: Vec3,
    lining: []const usize,
    opts: LrtInflationOptions,
) Error!LrtInflationResult {
    if (res.dof_per_node != 3) return error.Requires3DModes;
    const n = ca_pos.len;
    if (n == 0 or lining.len == 0) return error.EmptyInput;
    if (res.n_nodes != n) return error.LengthMismatch;
    if (opts.shell_radius < 0.0) return error.InvalidParameter;
    if (opts.out_disp) |buf| {
        if (buf.len != res.dim) return error.LengthMismatch;
    }

    const LiningGrad = struct {
        idx: usize,
        a: Vec3,
        a_norm_sq: f64,
    };

    const grads = try allocator.alloc(LiningGrad, lining.len);
    defer allocator.free(grads);

    const inv_l = 1.0 / @as(f64, @floatFromInt(lining.len));
    const inv_l_sq = inv_l * inv_l;
    for (lining, 0..) |idx, k| {
        if (idx >= n) return error.IndexOutOfBounds;
        const d = ca_pos[idx].sub(center);
        const r = d.norm();
        if (r > 1e-12) {
            grads[k] = .{
                .idx = idx,
                .a = d.scale(inv_l / r),
                .a_norm_sq = inv_l_sq,
            };
        } else {
            grads[k] = .{
                .idx = idx,
                .a = Vec3.zero,
                .a_norm_sq = 0.0,
            };
        }
    }

    const k_req = @min(if (opts.n_modes == 0) res.n_modes else opts.n_modes, res.n_modes);
    const mode_weights = try allocator.alloc(f64, k_req);
    defer allocator.free(mode_weights);
    @memset(mode_weights, 0.0);

    var chi_open: f64 = 0.0;
    var self_compliance: f64 = 0.0;
    var dominant_mode: usize = 0;
    var max_contrib: f64 = -1.0;
    var n_modes_used: usize = 0;

    for (0..k_req) |m| {
        const lam = res.eigenvalues[m];
        if (lam <= opts.min_eigenvalue) continue;
        n_modes_used += 1;
        const inv_lam = 1.0 / lam;
        const v = res.mode(m);

        var proj: f64 = 0.0;
        var self_mode: f64 = 0.0;
        for (grads) |g| {
            const vx = v[3 * g.idx + 0];
            const vy = v[3 * g.idx + 1];
            const vz = v[3 * g.idx + 2];
            proj += vx * g.a.x + vy * g.a.y + vz * g.a.z;
            self_mode += g.a_norm_sq * (vx * vx + vy * vy + vz * vz);
        }

        const contrib = (proj * proj) * inv_lam;
        chi_open += contrib;
        self_compliance += self_mode * inv_lam;
        mode_weights[m] = proj * inv_lam;

        if (contrib > max_contrib) {
            max_contrib = contrib;
            dominant_mode = m;
        }
    }

    const min_elastic_energy: f64 = if (opts.target_dr == 0.0)
        0.0
    else if (chi_open > 1e-30)
        (opts.target_dr * opts.target_dr) / (2.0 * chi_open)
    else
        0.0;

    const coop_ratio: f64 = if (self_compliance > 1e-30)
        chi_open / self_compliance
    else
        0.0;

    const dominant_mode_fraction: f64 = if (chi_open > 1e-30 and max_contrib > 0.0)
        std.math.clamp(max_contrib / chi_open, 0.0, 1.0)
    else
        0.0;

    var local_strain_ratio: f64 = 0.0;
    if (chi_open > 1e-30 and k_req > 0) {
        const inv_chi = 1.0 / chi_open;
        for (mode_weights) |*w| {
            w.* *= inv_chi;
        }

        const node_norm_sq = try allocator.alloc(f64, n);
        defer allocator.free(node_norm_sq);

        const Ctx = struct {
            res: *const enm.NmaResult,
            k_req: usize,
            unit_weights: []const f64,
            target_dr: f64,
            out_disp: ?[]f64,
            node_norm_sq: []f64,

            fn run(ctx: @This(), start: usize, end: usize) void {
                for (start..end) |i| {
                    var dx: f64 = 0.0;
                    var dy: f64 = 0.0;
                    var dz: f64 = 0.0;
                    for (0..ctx.k_req) |m| {
                        const w = ctx.unit_weights[m];
                        if (w == 0.0) continue;
                        const v = ctx.res.mode(m);
                        dx += w * v[3 * i + 0];
                        dy += w * v[3 * i + 1];
                        dz += w * v[3 * i + 2];
                    }
                    ctx.node_norm_sq[i] = dx * dx + dy * dy + dz * dz;
                    if (ctx.out_disp) |buf| {
                        buf[3 * i + 0] = ctx.target_dr * dx;
                        buf[3 * i + 1] = ctx.target_dr * dy;
                        buf[3 * i + 2] = ctx.target_dr * dz;
                    }
                }
            }
        };

        try commons.thread.parallelForRange(
            allocator,
            n,
            .{
                .n_threads = opts.n_threads,
                .min_items_per_thread = 64,
            },
            Ctx{
                .res = res,
                .k_req = k_req,
                .unit_weights = mode_weights,
                .target_dr = opts.target_dr,
                .out_disp = opts.out_disp,
                .node_norm_sq = node_norm_sq,
            },
            Ctx.run,
        );

        const shell_r_sq = opts.shell_radius * opts.shell_radius;
        var total_norm_sq: f64 = 0.0;
        var shell_norm_sq: f64 = 0.0;
        for (0..n) |i| {
            const ns = node_norm_sq[i];
            total_norm_sq += ns;
            if (ca_pos[i].distSq(center) <= shell_r_sq) {
                shell_norm_sq += ns;
            }
        }
        if (total_norm_sq > 1e-30) {
            local_strain_ratio = std.math.clamp(shell_norm_sq / total_norm_sq, 0.0, 1.0);
        }
    } else if (opts.out_disp) |buf| {
        @memset(buf, 0.0);
    }

    return .{
        .chi_open = chi_open,
        .min_elastic_energy = min_elastic_energy,
        .self_compliance = self_compliance,
        .coop_ratio = coop_ratio,
        .local_strain_ratio = local_strain_ratio,
        .dominant_mode = dominant_mode,
        .dominant_mode_fraction = dominant_mode_fraction,
        .n_modes_used = n_modes_used,
    };
}

// ============================================================================
// 2. Binding Leverage & Leverage Coupling
// ============================================================================

/// Mode weighting convention for Binding Leverage.
pub const LeverageWeighting = enum {
    /// Equal mode weight `w_m = 1.0` (Mitternacht & Berezovsky 2011).
    unit,
    /// Thermal inverse-eigenvalue weight `w_m = 1.0 / lambda_m`.
    thermal,

    pub fn parse(s: []const u8) ?LeverageWeighting {
        if (std.ascii.eqlIgnoreCase(s, "unit")) return .unit;
        if (std.ascii.eqlIgnoreCase(s, "thermal")) return .thermal;
        return null;
    }

    pub fn name(self: LeverageWeighting) []const u8 {
        return switch (self) {
            .unit => "unit",
            .thermal => "thermal",
        };
    }
};

pub const BindingLeverageOptions = struct {
    /// Occlusion distance threshold (Angstrom) between a C-alpha pair segment and a probe point.
    occl_dist: f64 = 3.5,
    /// Maximum C-alpha pair distance (Angstrom) considered (`0.0` = all pairs).
    pair_cutoff: f64 = 15.0,
    /// Mode weighting scheme (`.unit` or `.thermal`).
    weighting: LeverageWeighting = .unit,
    /// Number of lowest non-trivial modes to include (`0` = all stored modes).
    n_modes: usize = 0,
    /// Eigenvalues `<= min_eigenvalue` are treated as rigid-body/zero modes and skipped.
    min_eigenvalue: f64 = 1e-10,
    /// Number of CPU threads (`0` = auto, `1` = single-threaded).
    /// Output is strictly bit-identical regardless of thread count.
    n_threads: usize = 0,
};

pub const BindingLeverageResult = struct {
    allocator: Allocator,
    n_modes_used: usize,
    weighting: LeverageWeighting,
    /// Number of unique C-alpha pairs `(i, j)` (`i < j`) occluded by `probes`.
    n_occluded_pairs: usize,
    /// Total binding leverage `sum_m leverage_mode[m] >= 0`.
    leverage: f64,
    /// Per-mode binding leverage `leverage_mode[m] >= 0` (length `k_req`).
    leverage_mode: []f64,

    pub fn deinit(self: *BindingLeverageResult) void {
        self.allocator.free(self.leverage_mode);
        self.* = undefined;
    }
};

/// Exact squared Euclidean distance from point `p` to closed line segment `[a, b]`.
pub inline fn segmentPointDistSq(a: Vec3, b: Vec3, p: Vec3) f64 {
    const ab = b.sub(a);
    const ap = p.sub(a);
    const ab_len_sq = ab.normSq();
    if (ab_len_sq <= 1e-12) return ap.normSq();
    const t = std.math.clamp(ap.dot(ab) / ab_len_sq, 0.0, 1.0);
    const closest = a.add(ab.scale(t));
    return p.distSq(closest);
}

/// Compute Binding Leverage (Mitternacht & Berezovsky 2011; Clarke et al. 2016)
/// over all C-alpha pairs `(i, j)` (`i < j`, `0 < d_ij <= pair_cutoff`) whose
/// connecting line segment passes within `occl_dist` of any point in `probes`.
///
///   `leverage_mode[m] = w_m * sum_{(i,j) occluded} (r_hat_ij . (u_{m,i} - u_{m,j}))^2`
///   `leverage = sum_m leverage_mode[m]`
pub fn bindingLeverage(
    allocator: Allocator,
    res: *const enm.NmaResult,
    ca_pos: []const Vec3,
    probes: []const Vec3,
    opts: BindingLeverageOptions,
) Error!BindingLeverageResult {
    if (res.dof_per_node != 3) return error.Requires3DModes;
    const n = ca_pos.len;
    if (n == 0 or probes.len == 0) return error.EmptyInput;
    if (res.n_nodes != n) return error.LengthMismatch;
    if (opts.occl_dist < 0.0 or opts.pair_cutoff < 0.0) return error.InvalidParameter;

    const k_req = @min(if (opts.n_modes == 0) res.n_modes else opts.n_modes, res.n_modes);
    const leverage_mode = try allocator.alloc(f64, k_req);
    errdefer allocator.free(leverage_mode);
    @memset(leverage_mode, 0.0);

    var n_modes_used: usize = 0;
    for (0..k_req) |m| {
        if (res.eigenvalues[m] > opts.min_eigenvalue) n_modes_used += 1;
    }

    // Exact triangle-inequality spatial prefilter: if `pair_cutoff > 0`, a segment
    // `[r_i, r_j]` of length `<= pair_cutoff` can pass within `occl_dist` of a probe
    // `p` only if `||r_i - p|| <= pair_cutoff + occl_dist` (and likewise for `r_j`).
    const occl_sq = opts.occl_dist * opts.occl_dist;
    const cutoff_sq = if (opts.pair_cutoff > 0.0) opts.pair_cutoff * opts.pair_cutoff else 0.0;

    var active_nodes: std.ArrayList(usize) = .empty;
    defer active_nodes.deinit(allocator);
    try active_nodes.ensureTotalCapacity(allocator, n);

    if (opts.pair_cutoff > 0.0) {
        const reach = opts.pair_cutoff + opts.occl_dist;
        const reach_sq = reach * reach;
        for (ca_pos, 0..) |pos, i| {
            var near_any = false;
            for (probes) |p| {
                if (pos.distSq(p) <= reach_sq) {
                    near_any = true;
                    break;
                }
            }
            if (near_any) active_nodes.appendAssumeCapacity(i);
        }
    } else {
        for (0..n) |i| active_nodes.appendAssumeCapacity(i);
    }

    // Collect occluded pairs in canonical lexicographic `(i, j)` order.
    var pairs: std.ArrayList(PairUnit) = .empty;
    defer pairs.deinit(allocator);

    const active = active_nodes.items;
    for (active, 0..) |i, ai| {
        const pi = ca_pos[i];
        for (active[ai + 1 ..]) |j| {
            const pj = ca_pos[j];
            const dr = pj.sub(pi);
            const r2 = dr.normSq();
            if (r2 <= 1e-12) continue;
            if (cutoff_sq > 0.0 and r2 > cutoff_sq) continue;

            var occluded = false;
            for (probes) |p| {
                if (segmentPointDistSq(pi, pj, p) <= occl_sq) {
                    occluded = true;
                    break;
                }
            }
            if (occluded) {
                try pairs.append(allocator, .{
                    .i = i,
                    .j = j,
                    .r_hat = dr.scale(1.0 / @sqrt(r2)),
                });
            }
        }
    }

    const occluded_pairs = pairs.items;
    if (occluded_pairs.len > 0 and k_req > 0) {
        const Ctx = struct {
            res: *const enm.NmaResult,
            pairs: []const PairUnit,
            weighting: LeverageWeighting,
            min_eigenvalue: f64,
            leverage_mode: []f64,

            fn run(ctx: @This(), start: usize, end: usize) void {
                for (start..end) |m| {
                    const lam = ctx.res.eigenvalues[m];
                    if (lam <= ctx.min_eigenvalue) {
                        ctx.leverage_mode[m] = 0.0;
                        continue;
                    }
                    const w_m: f64 = switch (ctx.weighting) {
                        .unit => 1.0,
                        .thermal => 1.0 / lam,
                    };
                    const v = ctx.res.mode(m);
                    var sum_sq: f64 = 0.0;
                    for (ctx.pairs) |pr| {
                        const dux = v[3 * pr.i + 0] - v[3 * pr.j + 0];
                        const duy = v[3 * pr.i + 1] - v[3 * pr.j + 1];
                        const duz = v[3 * pr.i + 2] - v[3 * pr.j + 2];
                        const proj = pr.r_hat.x * dux + pr.r_hat.y * duy + pr.r_hat.z * duz;
                        sum_sq += proj * proj;
                    }
                    ctx.leverage_mode[m] = w_m * sum_sq;
                }
            }
        };

        try commons.thread.parallelForRange(
            allocator,
            k_req,
            .{
                .n_threads = opts.n_threads,
                .min_items_per_thread = 4,
            },
            Ctx{
                .res = res,
                .pairs = occluded_pairs,
                .weighting = opts.weighting,
                .min_eigenvalue = opts.min_eigenvalue,
                .leverage_mode = leverage_mode,
            },
            Ctx.run,
        );
    }

    var total: f64 = 0.0;
    for (leverage_mode) |lm| total += lm;

    return .{
        .allocator = allocator,
        .n_modes_used = n_modes_used,
        .weighting = opts.weighting,
        .n_occluded_pairs = occluded_pairs.len,
        .leverage = total,
        .leverage_mode = leverage_mode,
    };
}

/// Normalized symmetric leverage coupling in `[0, 1]` between two non-negative
/// per-mode binding leverage vectors:
///   `LC(a, b) = (a . b) / (||a||_2 * ||b||_2)`.
/// Returns `0.0` if either vector has zero norm.
pub fn leverageCoupling(vec_a: []const f64, vec_b: []const f64) Error!f64 {
    if (vec_a.len != vec_b.len) return error.LengthMismatch;
    if (vec_a.len == 0) return error.EmptyInput;

    var dot_ab: f64 = 0.0;
    var na_sq: f64 = 0.0;
    var nb_sq: f64 = 0.0;
    for (vec_a, vec_b) |a, b| {
        dot_ab += a * b;
        na_sq += a * a;
        nb_sq += b * b;
    }
    const denom = @sqrt(na_sq) * @sqrt(nb_sq);
    if (denom <= 1e-30) return 0.0;
    return std.math.clamp(dot_ab / denom, 0.0, 1.0);
}

// ============================================================================
// 3. Fast-DPA First-Order Perturbation Entropy
// ============================================================================

pub const FastDpaOptions = struct {
    /// Virtual spring stiffening factor `delta_k >= 0` across lining pairs.
    delta_k: f64 = 1.0,
    /// Pair distance cutoff `rc` (Angstrom) for forming virtual stiffening springs (`0.0` = all lining pairs).
    rc: f64 = 15.0,
    /// Number of lowest non-trivial modes to include (`0` = all stored modes).
    n_modes: usize = 0,
    /// Eigenvalues `<= min_eigenvalue` are treated as rigid-body/zero modes and skipped.
    min_eigenvalue: f64 = 1e-10,
    /// Number of CPU threads (`0` = auto, `1` = single-threaded).
    /// Output is strictly bit-identical regardless of thread count.
    n_threads: usize = 0,
    /// Optional caller-owned buffer of length `min(n_modes, res.n_modes)` (or `res.n_modes`
    /// when `n_modes == 0`) to receive exact first-order eigenvalue shifts `dlam_m`.
    out_dlam: ?[]f64 = null,
};

pub const FastDpaResult = struct {
    /// First-order vibrational entropy shift `0.5 * sum_m ln(1 + dlam_m / lambda_m) >= 0`.
    entropy: f64,
    /// Number of virtual stiffening springs formed across `lining` within `rc`.
    n_springs: usize,
    /// Number of valid modes (`lambda_m > min_eigenvalue`) included.
    n_modes_used: usize,
    /// Total first-order eigenvalue shift `sum_m dlam_m >= 0`.
    total_dlam: f64,
    /// 0-based mode index contributing the largest `0.5 * ln(1 + dlam_m / lambda_m)`.
    dominant_mode: usize,
    /// Entropy contribution of `dominant_mode`.
    dominant_mode_entropy: f64,
};

/// Compute Fast-DPA first-order perturbation entropy (Ming, Cohn & Wall 2008)
/// from a single 3D `NmaResult` without re-diagonalization.
///
/// Forms virtual stiffening springs of stiffness `delta_k` across pairs `(i, j)`
/// in `lining` (`0 < d_ij <= rc`), evaluates exact first-order Rayleigh-Schrodinger
/// eigenvalue shifts:
///   `dlam_m = u_m^T (delta_H) u_m = sum_{(i,j)} delta_k * (r_hat_ij . (u_{m,i} - u_{m,j}))^2 >= 0`
/// and returns:
///   `entropy = 0.5 * sum_m ln(1.0 + dlam_m / lambda_m)`.
pub fn fastDpaEntropy(
    allocator: Allocator,
    res: *const enm.NmaResult,
    ca_pos: []const Vec3,
    lining: []const usize,
    opts: FastDpaOptions,
) Error!FastDpaResult {
    if (res.dof_per_node != 3) return error.Requires3DModes;
    const n = ca_pos.len;
    if (n == 0 or lining.len == 0) return error.EmptyInput;
    if (res.n_nodes != n) return error.LengthMismatch;
    if (opts.delta_k < 0.0 or opts.rc < 0.0) return error.InvalidParameter;

    for (lining) |idx| {
        if (idx >= n) return error.IndexOutOfBounds;
    }

    const k_req = @min(if (opts.n_modes == 0) res.n_modes else opts.n_modes, res.n_modes);
    if (opts.out_dlam) |buf| {
        if (buf.len != k_req) return error.LengthMismatch;
    }

    const rc_sq = if (opts.rc > 0.0) opts.rc * opts.rc else 0.0;
    var springs: std.ArrayList(PairUnit) = .empty;
    defer springs.deinit(allocator);

    for (lining, 0..) |i, a| {
        const pi = ca_pos[i];
        for (lining[a + 1 ..]) |j| {
            const dr = ca_pos[j].sub(pi);
            const r2 = dr.normSq();
            if (r2 <= 1e-12) continue;
            if (rc_sq > 0.0 and r2 > rc_sq) continue;
            try springs.append(allocator, .{
                .i = i,
                .j = j,
                .r_hat = dr.scale(1.0 / @sqrt(r2)),
            });
        }
    }

    const dlam = try allocator.alloc(f64, k_req);
    defer allocator.free(dlam);
    @memset(dlam, 0.0);

    const spring_items = springs.items;
    if (spring_items.len > 0 and k_req > 0 and opts.delta_k > 0.0) {
        const Ctx = struct {
            res: *const enm.NmaResult,
            springs: []const PairUnit,
            delta_k: f64,
            min_eigenvalue: f64,
            dlam: []f64,

            fn run(ctx: @This(), start: usize, end: usize) void {
                for (start..end) |m| {
                    const lam = ctx.res.eigenvalues[m];
                    if (lam <= ctx.min_eigenvalue) {
                        ctx.dlam[m] = 0.0;
                        continue;
                    }
                    const v = ctx.res.mode(m);
                    var sum_sq: f64 = 0.0;
                    for (ctx.springs) |s| {
                        const dux = v[3 * s.i + 0] - v[3 * s.j + 0];
                        const duy = v[3 * s.i + 1] - v[3 * s.j + 1];
                        const duz = v[3 * s.i + 2] - v[3 * s.j + 2];
                        const proj = s.r_hat.x * dux + s.r_hat.y * duy + s.r_hat.z * duz;
                        sum_sq += proj * proj;
                    }
                    ctx.dlam[m] = ctx.delta_k * sum_sq;
                }
            }
        };

        try commons.thread.parallelForRange(
            allocator,
            k_req,
            .{
                .n_threads = opts.n_threads,
                .min_items_per_thread = 4,
            },
            Ctx{
                .res = res,
                .springs = spring_items,
                .delta_k = opts.delta_k,
                .min_eigenvalue = opts.min_eigenvalue,
                .dlam = dlam,
            },
            Ctx.run,
        );
    }

    var entropy: f64 = 0.0;
    var total_dlam: f64 = 0.0;
    var n_modes_used: usize = 0;
    var dominant_mode: usize = 0;
    var max_ent: f64 = -1.0;

    for (0..k_req) |m| {
        const lam = res.eigenvalues[m];
        if (lam <= opts.min_eigenvalue) continue;
        n_modes_used += 1;
        const dm = dlam[m];
        total_dlam += dm;
        const ent_m = 0.5 * std.math.log1p(dm / lam);
        entropy += ent_m;
        if (ent_m > max_ent) {
            max_ent = ent_m;
            dominant_mode = m;
        }
    }

    if (opts.out_dlam) |buf| {
        @memcpy(buf, dlam);
    }

    return .{
        .entropy = entropy,
        .n_springs = spring_items.len,
        .n_modes_used = n_modes_used,
        .total_dlam = total_dlam,
        .dominant_mode = dominant_mode,
        .dominant_mode_entropy = if (max_ent > 0.0) max_ent else 0.0,
    };
}

// ============================================================================
// 4. Analytical Mechanical Force Constants (Sacquin-Mora & Lavery)
// ============================================================================

pub const ForceConstantsOptions = struct {
    /// Number of lowest non-trivial modes to include (`0` = all stored modes).
    n_modes: usize = 0,
    /// Eigenvalues `<= min_eigenvalue` are treated as rigid-body/zero modes and skipped.
    min_eigenvalue: f64 = 1e-10,
    /// Number of CPU threads (`0` = auto, `1` = single-threaded).
    /// Output is strictly bit-identical regardless of thread count.
    n_threads: usize = 0,
};

pub const ForceConstantsResult = struct {
    allocator: Allocator,
    n_nodes: usize,
    n_modes_used: usize,
    /// Analytical harmonic variance `var_d[i] = sum_m (u_m^T g^(i))^2 / lambda_m >= 0` (length `N`).
    variance: []f64,
    /// Analytical mechanical force constants `k_i = 1.0 / var_d[i]` (`0.0` if degenerate, length `N`).
    force_constants: []f64,

    pub fn deinit(self: *ForceConstantsResult) void {
        self.allocator.free(self.variance);
        self.allocator.free(self.force_constants);
        self.* = undefined;
    }
};

/// Compute analytical per-residue mechanical force constants
/// (Sacquin-Mora & Lavery 2006/2007) directly from a single 3D `NmaResult`.
///
/// For each residue `i`, the gradient `g^(i)` of its mean distance
/// `d_i = (1 / N) * sum_{j != i} ||r_i - r_j||` is:
///   `g^(i)_i = (1 / N) * sum_{j != i} r_hat_ij`,
///   `g^(i)_j = -(1 / N) * r_hat_ij`  (`j != i`, `r_hat_ij = (r_i - r_j) / ||r_i - r_j||`).
/// Its exact harmonic variance is `var_d[i] = sum_m (u_m^T g^(i))^2 / lambda_m`,
/// giving mechanical rigidity `k_i = 1.0 / var_d[i]`.
pub fn residueForceConstants(
    allocator: Allocator,
    res: *const enm.NmaResult,
    ca_pos: []const Vec3,
    opts: ForceConstantsOptions,
) Error!ForceConstantsResult {
    if (res.dof_per_node != 3) return error.Requires3DModes;
    const n = ca_pos.len;
    if (n == 0) return error.EmptyInput;
    if (res.n_nodes != n) return error.LengthMismatch;

    const k_req = @min(if (opts.n_modes == 0) res.n_modes else opts.n_modes, res.n_modes);

    var valid_modes: std.ArrayList(usize) = .empty;
    defer valid_modes.deinit(allocator);
    try valid_modes.ensureTotalCapacity(allocator, k_req);
    for (0..k_req) |m| {
        if (res.eigenvalues[m] > opts.min_eigenvalue) {
            valid_modes.appendAssumeCapacity(m);
        }
    }
    const k_valid = valid_modes.items.len;

    const variance = try allocator.alloc(f64, n);
    errdefer allocator.free(variance);
    const force_constants = try allocator.alloc(f64, n);
    errdefer allocator.free(force_constants);
    @memset(variance, 0.0);
    @memset(force_constants, 0.0);

    if (k_valid > 0 and n > 1) {
        const stride = k_valid * 3;
        const u_packed = try allocator.alloc(f64, n * stride);
        defer allocator.free(u_packed);
        const inv_lam = try allocator.alloc(f64, k_valid);
        defer allocator.free(inv_lam);

        for (valid_modes.items, 0..) |m_idx, vm| {
            inv_lam[vm] = 1.0 / res.eigenvalues[m_idx];
            const v = res.mode(m_idx);
            for (0..n) |i| {
                const dst = i * stride + 3 * vm;
                u_packed[dst + 0] = v[3 * i + 0];
                u_packed[dst + 1] = v[3 * i + 1];
                u_packed[dst + 2] = v[3 * i + 2];
            }
        }

        const Ctx = struct {
            n: usize,
            k_valid: usize,
            stride: usize,
            inv_n: f64,
            ca_pos: []const Vec3,
            u_packed: []const f64,
            inv_lam: []const f64,
            variance: []f64,
            force_constants: []f64,

            fn run(ctx: @This(), start: usize, end: usize) void {
                const m_tile: usize = 256;
                for (start..end) |i| {
                    const pi = ctx.ca_pos[i];
                    const u_i = ctx.u_packed[i * ctx.stride .. (i + 1) * ctx.stride];
                    var var_i: f64 = 0.0;

                    var m0: usize = 0;
                    while (m0 < ctx.k_valid) : (m0 += m_tile) {
                        const m_len = @min(m_tile, ctx.k_valid - m0);
                        var proj: [m_tile]f64 = @splat(0.0);

                        for (0..ctx.n) |j| {
                            if (j == i) continue;
                            const dr = pi.sub(ctx.ca_pos[j]);
                            const r2 = dr.normSq();
                            if (r2 <= 1e-12) continue;
                            const inv_r = 1.0 / @sqrt(r2);
                            const rx = dr.x * inv_r;
                            const ry = dr.y * inv_r;
                            const rz = dr.z * inv_r;

                            const u_j = ctx.u_packed[j * ctx.stride .. (j + 1) * ctx.stride];
                            for (0..m_len) |t| {
                                const o = 3 * (m0 + t);
                                const dux = u_i[o + 0] - u_j[o + 0];
                                const duy = u_i[o + 1] - u_j[o + 1];
                                const duz = u_i[o + 2] - u_j[o + 2];
                                proj[t] += rx * dux + ry * duy + rz * duz;
                            }
                        }

                        for (0..m_len) |t| {
                            const p = proj[t] * ctx.inv_n;
                            var_i += (p * p) * ctx.inv_lam[m0 + t];
                        }
                    }

                    ctx.variance[i] = var_i;
                    ctx.force_constants[i] = if (var_i > 1e-30) 1.0 / var_i else 0.0;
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
                .inv_n = 1.0 / @as(f64, @floatFromInt(n)),
                .ca_pos = ca_pos,
                .u_packed = u_packed,
                .inv_lam = inv_lam,
                .variance = variance,
                .force_constants = force_constants,
            },
            Ctx.run,
        );
    }

    return .{
        .allocator = allocator,
        .n_nodes = n,
        .n_modes_used = k_valid,
        .variance = variance,
        .force_constants = force_constants,
    };
}

/// Summary of pocket/wall mechanical rigidity contrast across a residue lining.
/// `std_k` is the population standard deviation `sqrt(mean((k - mean_k)^2))`.
pub const WallRigidityContrast = struct {
    mean_k: f64,
    std_k: f64,
    cv_k: f64,
    max_k: f64,
    min_k: f64,
};

/// Compute rigidity contrast statistics (`mean_k`, `std_k`, `cv_k = std_k / mean_k`,
/// `max_k`, `min_k`) over a set of pocket-lining residue indices.
pub fn wallRigidityContrast(k_vals: []const f64, lining: []const usize) Error!WallRigidityContrast {
    if (lining.len == 0) return error.EmptyInput;

    var sum: f64 = 0.0;
    var min_k: f64 = std.math.inf(f64);
    var max_k: f64 = -std.math.inf(f64);
    for (lining) |idx| {
        if (idx >= k_vals.len) return error.IndexOutOfBounds;
        const k = k_vals[idx];
        sum += k;
        if (k < min_k) min_k = k;
        if (k > max_k) max_k = k;
    }

    const inv_m = 1.0 / @as(f64, @floatFromInt(lining.len));
    const mean_k = sum * inv_m;

    var var_sum: f64 = 0.0;
    for (lining) |idx| {
        const d = k_vals[idx] - mean_k;
        var_sum += d * d;
    }
    const std_k = @sqrt(var_sum * inv_m);
    const cv_k = if (mean_k > 1e-30) std_k / mean_k else 0.0;

    return .{
        .mean_k = mean_k,
        .std_k = std_k,
        .cv_k = cv_k,
        .max_k = max_k,
        .min_k = min_k,
    };
}

// ============================================================================
// Unit Tests
// ============================================================================

fn testProteinCoords() [10]Vec3 {
    return .{
        Vec3.init(0.0, 0.0, 0.0),
        Vec3.init(3.8, 0.4, 0.2),
        Vec3.init(7.1, 2.2, 0.5),
        Vec3.init(9.4, 5.1, 1.9),
        Vec3.init(8.2, 8.3, 3.6),
        Vec3.init(4.9, 9.2, 5.1),
        Vec3.init(1.6, 7.6, 4.4),
        Vec3.init(-0.5, 4.5, 3.2),
        Vec3.init(2.3, 3.8, 6.4),
        Vec3.init(5.8, 4.1, 6.8),
    };
}

test "directedLrtInflation satisfies variational optimality, exact target_dr, and shell bounds" {
    const alloc = std.testing.allocator;
    const coords = testProteinCoords();
    var res = try enm.solve(alloc, &coords, .{
        .model = .anm,
        .solver = .dense,
        .n_modes = 0,
        .cutoff = 15.0,
    });
    defer res.deinit();

    const center = Vec3.init(4.2, 4.5, 3.2);
    const lining = [_]usize{ 1, 3, 5, 7, 8 };
    const target_dr: f64 = 1.25;

    const dx = try alloc.alloc(f64, res.dim);
    defer alloc.free(dx);

    const infl = try directedLrtInflation(alloc, &res, &coords, center, &lining, .{
        .shell_radius = 6.0,
        .target_dr = target_dr,
        .out_disp = dx,
        .n_threads = 1,
    });

    try std.testing.expect(infl.chi_open > 0.0);
    try std.testing.expect(infl.self_compliance > 0.0);
    try std.testing.expect(infl.min_elastic_energy > 0.0);
    try std.testing.expect(infl.coop_ratio > 0.0);
    try std.testing.expect(infl.local_strain_ratio >= 0.0 and infl.local_strain_ratio <= 1.0);
    try std.testing.expect(infl.dominant_mode < res.n_modes);
    try std.testing.expect(infl.dominant_mode_fraction > 0.0 and infl.dominant_mode_fraction <= 1.0);

    // Check exact radial opening constraint: a^T dx* == target_dr
    var a_dot_dx: f64 = 0.0;
    const inv_l = 1.0 / @as(f64, @floatFromInt(lining.len));
    for (lining) |i| {
        const d = coords[i].sub(center);
        const r_hat = d.scale(1.0 / d.norm());
        const dxi = Vec3.init(dx[3 * i + 0], dx[3 * i + 1], dx[3 * i + 2]);
        a_dot_dx += r_hat.dot(dxi) * inv_l;
    }
    try std.testing.expectApproxEqAbs(target_dr, a_dot_dx, 1e-12);

    // Check exact harmonic energy 0.5 * (dx*)^T H (dx*) == min_elastic_energy
    const h_dense = try enm.buildAnmDense(alloc, &coords, 15.0, 1.0, false);
    defer alloc.free(h_dense);
    var e_opt: f64 = 0.0;
    for (0..res.dim) |r| {
        var row_dot: f64 = 0.0;
        for (0..res.dim) |c| {
            row_dot += h_dense[r * res.dim + c] * dx[c];
        }
        e_opt += 0.5 * dx[r] * row_dot;
    }
    try std.testing.expectApproxEqAbs(infl.min_elastic_energy, e_opt, 1e-11);

    // Variational lower bound: any alternative displacement with same opening has >= energy
    // Perturb dx* by adding a component orthogonal to `a` (zero change in a^T dx).
    const dx_alt = try alloc.dupe(f64, dx);
    defer alloc.free(dx_alt);
    // Add mode 0 scaled + mode 1 scaled so a^T delta = 0
    const m0 = res.mode(0);
    const m1 = res.mode(1);
    var a0: f64 = 0.0;
    var a1: f64 = 0.0;
    for (lining) |i| {
        const d = coords[i].sub(center);
        const r_hat = d.scale(inv_l / d.norm());
        a0 += r_hat.x * m0[3 * i] + r_hat.y * m0[3 * i + 1] + r_hat.z * m0[3 * i + 2];
        a1 += r_hat.x * m1[3 * i] + r_hat.y * m1[3 * i + 1] + r_hat.z * m1[3 * i + 2];
    }
    for (0..res.dim) |k| {
        dx_alt[k] += a1 * m0[k] - a0 * m1[k];
    }
    var e_alt: f64 = 0.0;
    for (0..res.dim) |r| {
        var row_dot: f64 = 0.0;
        for (0..res.dim) |c| {
            row_dot += h_dense[r * res.dim + c] * dx_alt[c];
        }
        e_alt += 0.5 * dx_alt[r] * row_dot;
    }
    try std.testing.expect(e_alt >= infl.min_elastic_energy - 1e-12);

    // Multi-thread bit-identical determinism
    const dx_t4 = try alloc.alloc(f64, res.dim);
    defer alloc.free(dx_t4);
    const infl_t4 = try directedLrtInflation(alloc, &res, &coords, center, &lining, .{
        .shell_radius = 6.0,
        .target_dr = target_dr,
        .out_disp = dx_t4,
        .n_threads = 4,
    });
    try std.testing.expectEqual(infl.chi_open, infl_t4.chi_open);
    try std.testing.expectEqual(infl.local_strain_ratio, infl_t4.local_strain_ratio);
    try std.testing.expectEqualSlices(f64, dx, dx_t4);
}

test "bindingLeverage and leverageCoupling satisfy non-negativity, symmetry, and [0, 1] bounds" {
    const alloc = std.testing.allocator;
    const coords = testProteinCoords();
    var res = try enm.solve(alloc, &coords, .{
        .model = .anm,
        .solver = .dense,
        .n_modes = 0,
        .cutoff = 15.0,
    });
    defer res.deinit();

    const probes_a = [_]Vec3{ Vec3.init(4.2, 4.5, 3.2), Vec3.init(3.5, 5.0, 2.5) };
    const probes_b = [_]Vec3{Vec3.init(6.0, 3.5, 4.0)};

    var lev_a_u = try bindingLeverage(alloc, &res, &coords, &probes_a, .{ .weighting = .unit, .n_threads = 1 });
    defer lev_a_u.deinit();
    var lev_a_t = try bindingLeverage(alloc, &res, &coords, &probes_a, .{ .weighting = .thermal, .n_threads = 4 });
    defer lev_a_t.deinit();
    var lev_b_u = try bindingLeverage(alloc, &res, &coords, &probes_b, .{ .weighting = .unit, .n_threads = 2 });
    defer lev_b_u.deinit();

    try std.testing.expect(lev_a_u.n_occluded_pairs > 0);
    try std.testing.expectEqual(lev_a_u.n_occluded_pairs, lev_a_t.n_occluded_pairs);
    try std.testing.expect(lev_a_u.leverage > 0.0);
    try std.testing.expect(lev_a_t.leverage > 0.0);

    // Thermal leverage equals unit leverage scaled by 1 / lambda_m per mode
    for (0..res.n_modes) |m| {
        try std.testing.expectApproxEqAbs(
            lev_a_u.leverage_mode[m] / res.eigenvalues[m],
            lev_a_t.leverage_mode[m],
            1e-12,
        );
    }

    const lc_ab = try leverageCoupling(lev_a_u.leverage_mode, lev_b_u.leverage_mode);
    const lc_ba = try leverageCoupling(lev_b_u.leverage_mode, lev_a_u.leverage_mode);
    const lc_aa = try leverageCoupling(lev_a_u.leverage_mode, lev_a_u.leverage_mode);
    try std.testing.expectEqual(lc_ab, lc_ba);
    try std.testing.expect(lc_ab >= 0.0 and lc_ab <= 1.0);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), lc_aa, 1e-14);
}

test "fastDpaEntropy matches exact first-order eigenvalue shifts and is monotone in delta_k" {
    const alloc = std.testing.allocator;
    const coords = testProteinCoords();
    var res = try enm.solve(alloc, &coords, .{
        .model = .anm,
        .solver = .dense,
        .n_modes = 0,
        .cutoff = 15.0,
    });
    defer res.deinit();

    const lining = [_]usize{ 0, 2, 4, 6, 8 };
    const dlam = try alloc.alloc(f64, res.n_modes);
    defer alloc.free(dlam);

    const dpa1 = try fastDpaEntropy(alloc, &res, &coords, &lining, .{
        .delta_k = 1.0,
        .rc = 15.0,
        .n_threads = 1,
        .out_dlam = dlam,
    });
    const dpa2 = try fastDpaEntropy(alloc, &res, &coords, &lining, .{
        .delta_k = 2.0,
        .rc = 15.0,
        .n_threads = 4,
    });
    const dpa0 = try fastDpaEntropy(alloc, &res, &coords, &lining, .{
        .delta_k = 0.0,
        .rc = 15.0,
    });

    try std.testing.expect(dpa1.n_springs > 0);
    try std.testing.expect(dpa1.entropy > 0.0);
    try std.testing.expect(dpa2.entropy > dpa1.entropy);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), dpa0.entropy, 1e-15);
    try std.testing.expectApproxEqAbs(2.0 * dpa1.total_dlam, dpa2.total_dlam, 1e-12);
    for (dlam) |dm| try std.testing.expect(dm >= 0.0);
}

test "residueForceConstants and wallRigidityContrast match explicit H+ quadratic form" {
    const alloc = std.testing.allocator;
    const coords = testProteinCoords();
    var res = try enm.solve(alloc, &coords, .{
        .model = .anm,
        .solver = .dense,
        .n_modes = 0,
        .cutoff = 15.0,
    });
    defer res.deinit();

    var fc1 = try residueForceConstants(alloc, &res, &coords, .{ .n_threads = 1 });
    defer fc1.deinit();
    var fc4 = try residueForceConstants(alloc, &res, &coords, .{ .n_threads = 4 });
    defer fc4.deinit();

    try std.testing.expectEqualSlices(f64, fc1.variance, fc4.variance);
    try std.testing.expectEqualSlices(f64, fc1.force_constants, fc4.force_constants);

    // Cross-check directly against explicit gradient vector g^(i) dotted with each mode
    const n = coords.len;
    const inv_n = 1.0 / @as(f64, @floatFromInt(n));
    const g = try alloc.alloc(f64, res.dim);
    defer alloc.free(g);

    for (0..n) |i| {
        @memset(g, 0.0);
        for (0..n) |j| {
            if (j == i) continue;
            const dr = coords[i].sub(coords[j]);
            const r_hat = dr.scale(inv_n / dr.norm());
            g[3 * i + 0] += r_hat.x;
            g[3 * i + 1] += r_hat.y;
            g[3 * i + 2] += r_hat.z;
            g[3 * j + 0] -= r_hat.x;
            g[3 * j + 1] -= r_hat.y;
            g[3 * j + 2] -= r_hat.z;
        }
        var var_ref: f64 = 0.0;
        for (0..res.n_modes) |m| {
            const p = linalg.dot(res.mode(m), g);
            var_ref += (p * p) / res.eigenvalues[m];
        }
        try std.testing.expectApproxEqAbs(var_ref, fc1.variance[i], 1e-13);
        try std.testing.expectApproxEqAbs(1.0 / var_ref, fc1.force_constants[i], 1e-12);
        try std.testing.expect(fc1.force_constants[i] > 0.0);
    }

    const lining = [_]usize{ 0, 2, 4, 6, 8 };
    const contrast = try wallRigidityContrast(fc1.force_constants, &lining);
    try std.testing.expect(contrast.min_k > 0.0);
    try std.testing.expect(contrast.min_k <= contrast.mean_k);
    try std.testing.expect(contrast.mean_k <= contrast.max_k);
    try std.testing.expect(contrast.std_k >= 0.0);
    try std.testing.expectApproxEqAbs(contrast.std_k / contrast.mean_k, contrast.cv_k, 1e-14);
}

test "mechanics edge cases: segmentPointDistSq, zero/degenerate inputs, and GNM guard" {
    const alloc = std.testing.allocator;
    const coords = testProteinCoords();

    // segmentPointDistSq exact geometry
    const a = Vec3.init(0.0, 0.0, 0.0);
    const b = Vec3.init(4.0, 0.0, 0.0);
    try std.testing.expectApproxEqAbs(@as(f64, 9.0), segmentPointDistSq(a, b, Vec3.init(2.0, 3.0, 0.0)), 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), segmentPointDistSq(a, b, Vec3.init(-1.0, 0.0, 0.0)), 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), segmentPointDistSq(a, b, Vec3.init(6.0, 0.0, 0.0)), 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, 25.0), segmentPointDistSq(a, a, Vec3.init(3.0, 4.0, 0.0)), 1e-14);

    // GNM (1D) rejected with Requires3DModes
    var gnm_res = try enm.solve(alloc, &coords, .{ .model = .gnm, .solver = .dense, .n_modes = 5 });
    defer gnm_res.deinit();
    const lining = [_]usize{ 0, 1, 2 };
    const probes = [_]Vec3{Vec3.init(3.0, 3.0, 3.0)};
    try std.testing.expectError(error.Requires3DModes, directedLrtInflation(alloc, &gnm_res, &coords, probes[0], &lining, .{}));
    try std.testing.expectError(error.Requires3DModes, bindingLeverage(alloc, &gnm_res, &coords, &probes, .{}));
    try std.testing.expectError(error.Requires3DModes, fastDpaEntropy(alloc, &gnm_res, &coords, &lining, .{}));
    try std.testing.expectError(error.Requires3DModes, residueForceConstants(alloc, &gnm_res, &coords, .{}));

    var res = try enm.solve(alloc, &coords, .{ .model = .anm, .solver = .dense, .n_modes = 6, .cutoff = 15.0 });
    defer res.deinit();

    // Far-away probe produces 0 occluded pairs and 0 leverage; zero-vector coupling returns 0.0
    const far = [_]Vec3{Vec3.init(1000.0, 1000.0, 1000.0)};
    var lev_far = try bindingLeverage(alloc, &res, &coords, &far, .{});
    defer lev_far.deinit();
    try std.testing.expectEqual(@as(usize, 0), lev_far.n_occluded_pairs);
    try std.testing.expectEqual(@as(f64, 0.0), lev_far.leverage);
    const lc_zero = try leverageCoupling(lev_far.leverage_mode, lev_far.leverage_mode);
    try std.testing.expectEqual(@as(f64, 0.0), lc_zero);

    // Coincident center with a lining node and target_dr == 0.0 handled cleanly
    const infl_zero = try directedLrtInflation(alloc, &res, &coords, coords[0], &lining, .{ .target_dr = 0.0 });
    try std.testing.expect(infl_zero.chi_open > 0.0);
    try std.testing.expectEqual(@as(f64, 0.0), infl_zero.min_elastic_energy);
    try std.testing.expect(infl_zero.local_strain_ratio >= 0.0 and infl_zero.local_strain_ratio <= 1.0);

    // Negative parameter validation
    try std.testing.expectError(error.InvalidParameter, fastDpaEntropy(alloc, &res, &coords, &lining, .{ .delta_k = -1.0 }));
    try std.testing.expectError(error.InvalidParameter, bindingLeverage(alloc, &res, &coords, &probes, .{ .occl_dist = -0.5 }));
    try std.testing.expectError(error.IndexOutOfBounds, wallRigidityContrast(&[_]f64{ 1.0, 2.0 }, &[_]usize{5}));
}
