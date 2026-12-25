//! Elastic Network Models (ENM) for coarse-grained protein Normal Mode Analysis:
//! - ANM   (Anisotropic Network Model, Atilgan et al. 2001, default cutoff 15.0 A)
//! - pfANM (Parameter-Free ANM, Yang et al. 2009, spring weight gamma / r^2,
//!          directional Hessian entry -gamma * dr_a * dr_b / r^4)
//! - GNM   (Gaussian Network Model, Bahar et al. 1997, default cutoff 10.0 A)
//! - RTB   (Rotations-Translations of Blocks, Tama et al. 2000, Galerkin
//!          projection P^T H P from 3N x 3N to <= 6B x 6B without materializing
//!          the full dense Hessian)

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const linalg = @import("linalg.zig");
const metal = @import("metal.zig");
const cuda = @import("cuda.zig");

pub const Vec3 = commons.geom.Vec3;
pub const DeviceKind = metal.DeviceKind;

pub const Error = error{
    TooFewNodes,
    InvalidCutoff,
    InvalidBlockSize,
} || linalg.Error;

pub const ModelKind = enum {
    anm,
    pfanm,
    gnm,
    rtb,

    pub fn isScalar(self: ModelKind) bool {
        return self == .gnm;
    }

    pub fn name(self: ModelKind) []const u8 {
        return switch (self) {
            .anm => "anm",
            .pfanm => "pfanm",
            .gnm => "gnm",
            .rtb => "rtb",
        };
    }

    pub fn defaultCutoff(self: ModelKind) f64 {
        return switch (self) {
            .gnm => 10.0,
            .anm, .rtb => 15.0,
            .pfanm => 0.0, // 0 = all pairs (no hard cutoff)
        };
    }
};

pub const SolverKind = enum {
    dense,
    lanczos,

    pub fn parse(s: []const u8) ?SolverKind {
        if (std.ascii.eqlIgnoreCase(s, "dense")) return .dense;
        if (std.ascii.eqlIgnoreCase(s, "lanczos")) return .lanczos;
        return null;
    }

    pub fn name(self: SolverKind) []const u8 {
        return switch (self) {
            .dense => "dense",
            .lanczos => "lanczos",
        };
    }
};

/// Coarse-grained node metadata (typically a protein C-alpha atom).
pub const Node = struct {
    pos: Vec3,
    chain_id: [4]u8 = .{ 'A', 0, 0, 0 },
    chain_len: u8 = 1,
    res_name: [4]u8 = .{ 'A', 'L', 'A', 0 },
    res_name_len: u8 = 3,
    atom_name: [4]u8 = .{ 'C', 'A', 0, 0 },
    atom_name_len: u8 = 2,
    res_seq: i32 = 1,
    ins_code: u8 = 0,
    b_factor: f64 = 0.0,
    occupancy: f64 = 1.0,
    serial: i32 = 1,

    pub fn chainSlice(self: *const Node) []const u8 {
        return self.chain_id[0..self.chain_len];
    }

    pub fn resNameSlice(self: *const Node) []const u8 {
        return self.res_name[0..self.res_name_len];
    }

    pub fn atomNameSlice(self: *const Node) []const u8 {
        return self.atom_name[0..self.atom_name_len];
    }
};

/// Result of an NMA solve containing the requested lowest non-trivial modes.
pub const NmaResult = struct {
    allocator: Allocator,
    model: ModelKind,
    solver: SolverKind,
    /// Execution backend actually used (`.metal` if GPU kernels ran, else `.cpu`).
    device_used: DeviceKind = .cpu,
    n_nodes: usize,
    /// Coordinate dimension per node: 3 for ANM/pfANM/RTB, 1 for GNM.
    dof_per_node: usize,
    /// Total DOF space (`n_nodes * dof_per_node`).
    dim: usize,
    /// Reduced matrix dimension actually diagonalized (`dim` for ANM/GNM/pfANM, `<= 6*B` for RTB).
    reduced_dim: usize,
    /// Number of trivial rigid-body/constant modes skipped (6 for 3D, 1 for GNM).
    zero_modes_skipped: usize,
    /// Eigenvalues of the skipped zero modes (diagnostic; near 0).
    zero_eigenvalues: [6]f64,
    /// Number of non-trivial modes stored.
    n_modes: usize,
    /// Cutoff used in Angstrom (0 for all-pairs pfANM).
    cutoff: f64,
    /// Spring constant gamma.
    gamma: f64,
    /// RTB block size (0 for non-RTB models).
    block_size: usize,
    /// RTB number of blocks (0 for non-RTB models).
    n_blocks: usize,
    /// Number of connected components in the contact graph (1 = connected; >1 implies extra zero modes).
    n_components: usize = 1,
    /// Non-trivial eigenvalues sorted ascending.
    eigenvalues: []f64,
    /// Non-trivial eigenvectors stored contiguously: `mode(k)` has length `dim`.
    eigenvectors: []f64,

    pub fn deinit(self: *NmaResult) void {
        self.allocator.free(self.eigenvalues);
        self.allocator.free(self.eigenvectors);
        self.* = undefined;
    }

    pub inline fn mode(self: *const NmaResult, k: usize) []const f64 {
        return self.eigenvectors[k * self.dim .. (k + 1) * self.dim];
    }
};

// ============================================================================
// Eckart Rigid-Body Basis
// ============================================================================

/// Build an orthonormal Eckart rigid-body basis for 3D coordinates (up to 6
/// vectors: 3 translations + 3 infinitesimal rotations around the centroid).
/// Returns `(basis, n_kept)` where `basis` is allocated as `n_kept * (3*N)`.
pub fn buildRigidBodyBasis(allocator: Allocator, coords: []const Vec3) Error!struct {
    basis: []f64,
    n_kept: usize,
} {
    const n = coords.len;
    const dim = 3 * n;
    if (n == 0) return error.TooFewNodes;

    const c = commons.geom.centroid(coords);
    const tmp = try allocator.alloc(f64, 6 * dim);
    @memset(tmp, 0.0);

    // 3 translations
    for (0..n) |i| {
        tmp[0 * dim + 3 * i + 0] = 1.0;
        tmp[1 * dim + 3 * i + 1] = 1.0;
        tmp[2 * dim + 3 * i + 2] = 1.0;
    }
    // 3 infinitesimal rotations: omega x (r_i - c)
    for (coords, 0..) |p, i| {
        const dx = p.x - c.x;
        const dy = p.y - c.y;
        const dz = p.z - c.z;
        // Rx: (1,0,0) x (dx,dy,dz) = (0, -dz, dy)
        tmp[3 * dim + 3 * i + 1] = -dz;
        tmp[3 * dim + 3 * i + 2] = dy;
        // Ry: (0,1,0) x (dx,dy,dz) = (dz, 0, -dx)
        tmp[4 * dim + 3 * i + 0] = dz;
        tmp[4 * dim + 3 * i + 2] = -dx;
        // Rz: (0,0,1) x (dx,dy,dz) = (-dy, dx, 0)
        tmp[5 * dim + 3 * i + 0] = -dy;
        tmp[5 * dim + 3 * i + 1] = dx;
    }

    const n_kept = linalg.orthonormalizeRows(tmp, 6, dim, 1e-12);
    if (n_kept == 6) {
        return .{ .basis = tmp, .n_kept = 6 };
    }
    const shrunk = try allocator.dupe(f64, tmp[0 .. n_kept * dim]);
    allocator.free(tmp);
    return .{ .basis = shrunk, .n_kept = n_kept };
}

/// Count connected components in the contact graph via BFS (if > 1, the network
/// has extra rigid-body zero modes beyond 6 for ANM/RTB or 1 for GNM).
pub fn countComponents(allocator: Allocator, coords: []const Vec3, cutoff: f64) Allocator.Error!usize {
    const n = coords.len;
    if (n == 0) return 0;
    if (cutoff <= 0.0) return 1; // all-pairs pfANM is a complete graph
    const cutoff_sq = cutoff * cutoff;

    const visited = try allocator.alloc(bool, n);
    defer allocator.free(visited);
    @memset(visited, false);

    const queue = try allocator.alloc(usize, n);
    defer allocator.free(queue);

    var comps: usize = 0;
    for (0..n) |start| {
        if (visited[start]) continue;
        comps += 1;
        visited[start] = true;
        var head: usize = 0;
        var tail: usize = 1;
        queue[0] = start;
        while (head < tail) : (head += 1) {
            const u = queue[head];
            const pu = coords[u];
            for (0..n) |v| {
                if (visited[v]) continue;
                const r2 = coords[v].distSq(pu);
                if (r2 > 1e-12 and r2 <= cutoff_sq) {
                    visited[v] = true;
                    queue[tail] = v;
                    tail += 1;
                }
            }
        }
    }
    return comps;
}

/// Build the 1D constant null-space vector `1 / sqrt(N)` for GNM.
pub fn buildGnmNullBasis(allocator: Allocator, n: usize) Error![]f64 {
    if (n == 0) return error.TooFewNodes;
    const v = try allocator.alloc(f64, n);
    const inv = 1.0 / @sqrt(@as(f64, @floatFromInt(n)));
    @memset(v, inv);
    return v;
}

// ============================================================================
// Hessian / Kirchhoff Builders (ANM, pfANM, GNM)
// ============================================================================

/// Compute spring weight prefactor `w = gamma_ij / r_ij^2` such that the 3x3
/// off-diagonal block is `-w * (dr outer dr)`.
/// - ANM:   `w = gamma / r^2` (for `0 < r <= cutoff`)
/// - pfANM: `w = gamma / r^4` (since `gamma_ij = gamma / r^2`)
inline fn anmPairPrefactor(dr_sq: f64, cutoff_sq: f64, gamma: f64, pfanm: bool) ?f64 {
    if (dr_sq <= 1e-12) return null;
    if (cutoff_sq > 0.0 and dr_sq > cutoff_sq) return null;
    if (pfanm) {
        return gamma / (dr_sq * dr_sq);
    }
    return gamma / dr_sq;
}

/// Build dense `3N x 3N` ANM or pfANM Hessian matrix (row-major).
pub fn buildAnmDense(
    allocator: Allocator,
    coords: []const Vec3,
    cutoff: f64,
    gamma: f64,
    pfanm: bool,
) Error![]f64 {
    const n = coords.len;
    if (n < 2) return error.TooFewNodes;
    const dim = 3 * n;
    const cutoff_sq = if (cutoff > 0.0) cutoff * cutoff else 0.0;

    const h = try allocator.alloc(f64, dim * dim);
    @memset(h, 0.0);

    for (0..n) |i| {
        const pi = coords[i];
        const bi = 3 * i;
        for (i + 1..n) |j| {
            const dr = coords[j].sub(pi);
            const r2 = dr.normSq();
            const w = anmPairPrefactor(r2, cutoff_sq, gamma, pfanm) orelse continue;

            const s00 = w * dr.x * dr.x;
            const s01 = w * dr.x * dr.y;
            const s02 = w * dr.x * dr.z;
            const s11 = w * dr.y * dr.y;
            const s12 = w * dr.y * dr.z;
            const s22 = w * dr.z * dr.z;
            const bj = 3 * j;

            // Off-diagonal (i, j) and (j, i): -S
            h[(bi + 0) * dim + (bj + 0)] = -s00;
            h[(bi + 0) * dim + (bj + 1)] = -s01;
            h[(bi + 0) * dim + (bj + 2)] = -s02;
            h[(bi + 1) * dim + (bj + 0)] = -s01;
            h[(bi + 1) * dim + (bj + 1)] = -s11;
            h[(bi + 1) * dim + (bj + 2)] = -s12;
            h[(bi + 2) * dim + (bj + 0)] = -s02;
            h[(bi + 2) * dim + (bj + 1)] = -s12;
            h[(bi + 2) * dim + (bj + 2)] = -s22;

            h[(bj + 0) * dim + (bi + 0)] = -s00;
            h[(bj + 0) * dim + (bi + 1)] = -s01;
            h[(bj + 0) * dim + (bi + 2)] = -s02;
            h[(bj + 1) * dim + (bi + 0)] = -s01;
            h[(bj + 1) * dim + (bi + 1)] = -s11;
            h[(bj + 1) * dim + (bi + 2)] = -s12;
            h[(bj + 2) * dim + (bi + 0)] = -s02;
            h[(bj + 2) * dim + (bi + 1)] = -s12;
            h[(bj + 2) * dim + (bi + 2)] = -s22;

            // Diagonal blocks (i, i) and (j, j): +S
            h[(bi + 0) * dim + (bi + 0)] += s00;
            h[(bi + 0) * dim + (bi + 1)] += s01;
            h[(bi + 0) * dim + (bi + 2)] += s02;
            h[(bi + 1) * dim + (bi + 0)] += s01;
            h[(bi + 1) * dim + (bi + 1)] += s11;
            h[(bi + 1) * dim + (bi + 2)] += s12;
            h[(bi + 2) * dim + (bi + 0)] += s02;
            h[(bi + 2) * dim + (bi + 1)] += s12;
            h[(bi + 2) * dim + (bi + 2)] += s22;

            h[(bj + 0) * dim + (bj + 0)] += s00;
            h[(bj + 0) * dim + (bj + 1)] += s01;
            h[(bj + 0) * dim + (bj + 2)] += s02;
            h[(bj + 1) * dim + (bj + 0)] += s01;
            h[(bj + 1) * dim + (bj + 1)] += s11;
            h[(bj + 1) * dim + (bj + 2)] += s12;
            h[(bj + 2) * dim + (bj + 0)] += s02;
            h[(bj + 2) * dim + (bj + 1)] += s12;
            h[(bj + 2) * dim + (bj + 2)] += s22;
        }
    }
    return h;
}

/// Build sparse CSR `3N x 3N` ANM or pfANM Hessian matrix.
pub fn buildAnmSparse(
    allocator: Allocator,
    coords: []const Vec3,
    cutoff: f64,
    gamma: f64,
    pfanm: bool,
) Error!linalg.SparseSym {
    const n = coords.len;
    if (n < 2) return error.TooFewNodes;
    const dim = 3 * n;
    const cutoff_sq = if (cutoff > 0.0) cutoff * cutoff else 0.0;

    var triplets: std.ArrayList(linalg.Triplet) = .empty;
    defer triplets.deinit(allocator);

    // Accumulate diagonal 3x3 blocks separately to keep triplet count minimal.
    const diag_blocks = try allocator.alloc(f64, n * 9);
    defer allocator.free(diag_blocks);
    @memset(diag_blocks, 0.0);

    for (0..n) |i| {
        const pi = coords[i];
        const bi = 3 * i;
        for (i + 1..n) |j| {
            const dr = coords[j].sub(pi);
            const r2 = dr.normSq();
            const w = anmPairPrefactor(r2, cutoff_sq, gamma, pfanm) orelse continue;

            const s = [3][3]f64{
                .{ w * dr.x * dr.x, w * dr.x * dr.y, w * dr.x * dr.z },
                .{ w * dr.x * dr.y, w * dr.y * dr.y, w * dr.y * dr.z },
                .{ w * dr.x * dr.z, w * dr.y * dr.z, w * dr.z * dr.z },
            };
            const bj = 3 * j;

            inline for (0..3) |a| {
                inline for (0..3) |b| {
                    const val = s[a][b];
                    if (val != 0.0) {
                        try triplets.append(allocator, .{ .row = bi + a, .col = bj + b, .val = -val });
                        try triplets.append(allocator, .{ .row = bj + a, .col = bi + b, .val = -val });
                    }
                    diag_blocks[i * 9 + a * 3 + b] += val;
                    diag_blocks[j * 9 + a * 3 + b] += val;
                }
            }
        }
    }

    for (0..n) |i| {
        const bi = 3 * i;
        inline for (0..3) |a| {
            inline for (0..3) |b| {
                const val = diag_blocks[i * 9 + a * 3 + b];
                if (val != 0.0 or a == b) {
                    try triplets.append(allocator, .{ .row = bi + a, .col = bi + b, .val = val });
                }
            }
        }
    }

    return linalg.SparseSym.fromTriplets(allocator, dim, triplets.items);
}

/// Build dense `N x N` GNM Kirchhoff matrix (row-major).
pub fn buildGnmDense(
    allocator: Allocator,
    coords: []const Vec3,
    cutoff: f64,
    gamma: f64,
) Error![]f64 {
    const n = coords.len;
    if (n < 2) return error.TooFewNodes;
    if (cutoff <= 0.0) return error.InvalidCutoff;
    const cutoff_sq = cutoff * cutoff;

    const g = try allocator.alloc(f64, n * n);
    @memset(g, 0.0);

    for (0..n) |i| {
        const pi = coords[i];
        for (i + 1..n) |j| {
            const r2 = coords[j].distSq(pi);
            if (r2 <= 1e-12 or r2 > cutoff_sq) continue;
            g[i * n + j] = -gamma;
            g[j * n + i] = -gamma;
            g[i * n + i] += gamma;
            g[j * n + j] += gamma;
        }
    }
    return g;
}

/// Build sparse CSR `N x N` GNM Kirchhoff matrix.
pub fn buildGnmSparse(
    allocator: Allocator,
    coords: []const Vec3,
    cutoff: f64,
    gamma: f64,
) Error!linalg.SparseSym {
    const n = coords.len;
    if (n < 2) return error.TooFewNodes;
    if (cutoff <= 0.0) return error.InvalidCutoff;
    const cutoff_sq = cutoff * cutoff;

    var triplets: std.ArrayList(linalg.Triplet) = .empty;
    defer triplets.deinit(allocator);
    const diag = try allocator.alloc(f64, n);
    defer allocator.free(diag);
    @memset(diag, 0.0);

    for (0..n) |i| {
        const pi = coords[i];
        for (i + 1..n) |j| {
            const r2 = coords[j].distSq(pi);
            if (r2 <= 1e-12 or r2 > cutoff_sq) continue;
            try triplets.append(allocator, .{ .row = i, .col = j, .val = -gamma });
            try triplets.append(allocator, .{ .row = j, .col = i, .val = -gamma });
            diag[i] += gamma;
            diag[j] += gamma;
        }
    }
    for (0..n) |i| {
        try triplets.append(allocator, .{ .row = i, .col = i, .val = diag[i] });
    }
    return linalg.SparseSym.fromTriplets(allocator, n, triplets.items);
}

// ============================================================================
// RTB (Rotations-Translations of Blocks)
// ============================================================================

/// Block-diagonal orthogonal projection matrix `P` mapping reduced block
/// coordinates (length `reduced_dim <= 6 * n_blocks`) to full Cartesian
/// displacements (length `3 * n_nodes`).
pub const RtbBasis = struct {
    allocator: Allocator,
    n_nodes: usize,
    block_size: usize,
    n_blocks: usize,
    reduced_dim: usize,
    /// Block assignment for each node `i` (`0..n_blocks`).
    block_of: []usize,
    /// Starting offset in reduced space for each block `b`.
    block_col_offset: []usize,
    /// Number of orthonormal rigid-body DOFs in each block `b` (3..6).
    block_dof: []usize,
    /// For each node `i`, stores the local `3 x block_dof[block_of[i]]` block
    /// of `P` in row-major order inside a fixed `[3 * 6]f64` stride (`18 * n_nodes`).
    node_proj: []f64,

    pub fn deinit(self: *RtbBasis) void {
        self.allocator.free(self.block_of);
        self.allocator.free(self.block_col_offset);
        self.allocator.free(self.block_dof);
        self.allocator.free(self.node_proj);
        self.* = undefined;
    }

    /// Lift reduced eigenvectors (`k * reduced_dim`) to full Cartesian space (`k * 3N`).
    pub fn liftVectors(self: *const RtbBasis, allocator: Allocator, reduced_vecs: []const f64, n_modes: usize) Error![]f64 {
        const full_dim = 3 * self.n_nodes;
        const out = try allocator.alloc(f64, n_modes * full_dim);
        @memset(out, 0.0);

        for (0..n_modes) |m| {
            const rv = reduced_vecs[m * self.reduced_dim .. (m + 1) * self.reduced_dim];
            const fv = out[m * full_dim .. (m + 1) * full_dim];
            for (0..self.n_nodes) |i| {
                const b = self.block_of[i];
                const col0 = self.block_col_offset[b];
                const dof = self.block_dof[b];
                const p_i = self.node_proj[i * 18 .. (i + 1) * 18];
                inline for (0..3) |a| {
                    var sum: f64 = 0.0;
                    for (0..dof) |d| {
                        sum += p_i[a * 6 + d] * rv[col0 + d];
                    }
                    fv[3 * i + a] = sum;
                }
            }
        }
        return out;
    }

    /// Project a full Cartesian vector (`3N`) into reduced block space (`reduced_dim`).
    pub fn projectVector(self: *const RtbBasis, full_vec: []const f64, reduced_out: []f64) void {
        @memset(reduced_out, 0.0);
        for (0..self.n_nodes) |i| {
            const b = self.block_of[i];
            const col0 = self.block_col_offset[b];
            const dof = self.block_dof[b];
            const p_i = self.node_proj[i * 18 .. (i + 1) * 18];
            for (0..dof) |d| {
                var sum: f64 = 0.0;
                inline for (0..3) |a| {
                    sum += p_i[a * 6 + d] * full_vec[3 * i + a];
                }
                reduced_out[col0 + d] += sum;
            }
        }
    }
};

/// Build contiguous RTB blocks of `block_size` residues with orthonormal
/// local rigid-body projection columns (rank-revealing MGS handles 1- and
/// 2-residue tail blocks cleanly).
pub fn buildRtbBasis(allocator: Allocator, coords: []const Vec3, block_size: usize) Error!RtbBasis {
    const n = coords.len;
    if (n < 2) return error.TooFewNodes;
    if (block_size == 0) return error.InvalidBlockSize;

    const n_blocks = (n + block_size - 1) / block_size;
    const block_of = try allocator.alloc(usize, n);
    errdefer allocator.free(block_of);
    const block_col_offset = try allocator.alloc(usize, n_blocks);
    errdefer allocator.free(block_col_offset);
    const block_dof = try allocator.alloc(usize, n_blocks);
    errdefer allocator.free(block_dof);
    const node_proj = try allocator.alloc(f64, n * 18);
    errdefer allocator.free(node_proj);
    @memset(node_proj, 0.0);

    var reduced_dim: usize = 0;
    for (0..n_blocks) |b| {
        const start = b * block_size;
        const end = @min(start + block_size, n);
        const b_len = end - start;
        const b_dim = 3 * b_len;
        for (start..end) |i| block_of[i] = b;

        const c = commons.geom.centroid(coords[start..end]);
        const local_q = try allocator.alloc(f64, 6 * b_dim);
        defer allocator.free(local_q);
        @memset(local_q, 0.0);

        for (0..b_len) |li| {
            const p = coords[start + li];
            const dx = p.x - c.x;
            const dy = p.y - c.y;
            const dz = p.z - c.z;
            // Translations
            local_q[0 * b_dim + 3 * li + 0] = 1.0;
            local_q[1 * b_dim + 3 * li + 1] = 1.0;
            local_q[2 * b_dim + 3 * li + 2] = 1.0;
            // Infinitesimal rotations around block centroid
            local_q[3 * b_dim + 3 * li + 1] = -dz;
            local_q[3 * b_dim + 3 * li + 2] = dy;
            local_q[4 * b_dim + 3 * li + 0] = dz;
            local_q[4 * b_dim + 3 * li + 2] = -dx;
            local_q[5 * b_dim + 3 * li + 0] = -dy;
            local_q[5 * b_dim + 3 * li + 1] = dx;
        }

        const kept = linalg.orthonormalizeRows(local_q, 6, b_dim, 1e-10);
        block_col_offset[b] = reduced_dim;
        block_dof[b] = kept;
        reduced_dim += kept;

        for (0..b_len) |li| {
            const i = start + li;
            const dst = node_proj[i * 18 .. (i + 1) * 18];
            for (0..kept) |d| {
                inline for (0..3) |a| {
                    dst[a * 6 + d] = local_q[d * b_dim + 3 * li + a];
                }
            }
        }
    }

    return .{
        .allocator = allocator,
        .n_nodes = n,
        .block_size = block_size,
        .n_blocks = n_blocks,
        .reduced_dim = reduced_dim,
        .block_of = block_of,
        .block_col_offset = block_col_offset,
        .block_dof = block_dof,
        .node_proj = node_proj,
    };
}

/// Directly assemble the dense Galerkin-projected RTB Hessian `H_b = P^T H P`
/// (dimension `rtb.reduced_dim x rtb.reduced_dim`) without ever allocating the
/// full `3N x 3N` Hessian. Intra-block springs cancel identically and are skipped.
pub fn buildRtbHessianDense(
    allocator: Allocator,
    coords: []const Vec3,
    rtb: *const RtbBasis,
    cutoff: f64,
    gamma: f64,
    pfanm: bool,
) Error![]f64 {
    const m = rtb.reduced_dim;
    const cutoff_sq = if (cutoff > 0.0) cutoff * cutoff else 0.0;
    const hb = try allocator.alloc(f64, m * m);
    @memset(hb, 0.0);

    for (0..coords.len) |i| {
        const bi = rtb.block_of[i];
        const ci = rtb.block_col_offset[bi];
        const di = rtb.block_dof[bi];
        const pi_mat = rtb.node_proj[i * 18 .. (i + 1) * 18];
        const pos_i = coords[i];

        for (i + 1..coords.len) |j| {
            const bj = rtb.block_of[j];
            // Rigid block preserves all intra-block distances identically.
            if (bi == bj) continue;

            const dr = coords[j].sub(pos_i);
            const r2 = dr.normSq();
            const w = anmPairPrefactor(r2, cutoff_sq, gamma, pfanm) orelse continue;

            // Spring outer product is rank-1: S = w * (dr outer dr)!
            // Therefore P_i^T S P_j = w * (P_i^T dr) outer (P_j^T dr)!
            const cj = rtb.block_col_offset[bj];
            const dj = rtb.block_dof[bj];
            const pj_mat = rtb.node_proj[j * 18 .. (j + 1) * 18];

            var ui: [6]f64 = undefined;
            var uj: [6]f64 = undefined;
            for (0..di) |d| {
                ui[d] = pi_mat[0 * 6 + d] * dr.x + pi_mat[1 * 6 + d] * dr.y + pi_mat[2 * 6 + d] * dr.z;
            }
            for (0..dj) |d| {
                uj[d] = pj_mat[0 * 6 + d] * dr.x + pj_mat[1 * 6 + d] * dr.y + pj_mat[2 * 6 + d] * dr.z;
            }

            // Diagonal block (bi, bi) += w * (ui outer ui)
            for (0..di) |a| {
                const wua = w * ui[a];
                for (0..di) |b| {
                    hb[(ci + a) * m + (ci + b)] += wua * ui[b];
                }
            }
            // Diagonal block (bj, bj) += w * (uj outer uj)
            for (0..dj) |a| {
                const wua = w * uj[a];
                for (0..dj) |b| {
                    hb[(cj + a) * m + (cj + b)] += wua * uj[b];
                }
            }
            // Off-diagonal blocks (bi, bj) and (bj, bi) -= w * (ui outer uj)
            for (0..di) |a| {
                const wua = w * ui[a];
                for (0..dj) |b| {
                    const val = wua * uj[b];
                    hb[(ci + a) * m + (cj + b)] -= val;
                    hb[(cj + b) * m + (ci + a)] -= val;
                }
            }
        }
    }
    return hb;
}

// ============================================================================
// High-Level Solvers
// ============================================================================

pub const SolveOptions = struct {
    model: ModelKind = .anm,
    solver: SolverKind = .dense,
    device: DeviceKind = .auto,
    n_modes: usize = 20,
    cutoff: f64 = -1.0, // <0 uses model default
    gamma: f64 = 1.0,
    block_size: usize = 5,
    lanczos_shift: f64 = 0.0,
    lanczos_tol: f64 = 1e-9,
};

pub fn solve(allocator: Allocator, coords: []const Vec3, opts: SolveOptions) Error!NmaResult {
    const n = coords.len;
    if (n < 2) return error.TooFewNodes;

    const cutoff = if (opts.cutoff < 0.0) opts.model.defaultCutoff() else opts.cutoff;
    const n_components = try countComponents(allocator, coords, cutoff);
    const is_scalar = opts.model.isScalar();
    const dof_per_node: usize = if (is_scalar) 1 else 3;
    const dim = n * dof_per_node;
    const expected_zero: usize = if (is_scalar) 1 else @min(6, dim - 1);

    if (opts.model == .rtb) {
        return solveRtb(allocator, coords, cutoff, n_components, opts);
    }

    var zero_eigs: [6]f64 = @splat(0.0);

    switch (opts.solver) {
        .dense => {
            var device_used: DeviceKind = .cpu;
            const mat = switch (opts.model) {
                .gnm => try buildGnmDense(allocator, coords, cutoff, opts.gamma),
                .anm, .pfanm => blk: {
                    const is_pfanm = opts.model == .pfanm;
                    const want_metal = switch (opts.device) {
                        .cpu, .cuda => false,
                        .metal => metal.enabled,
                        .auto => metal.enabled and n >= metal.auto_hessian_min_nodes,
                    };
                    const want_cuda = switch (opts.device) {
                        .cpu, .metal => false,
                        .cuda => cuda.enabled,
                        .auto => !want_metal and cuda.enabled and n >= metal.auto_hessian_min_nodes,
                    };
                    if (want_metal) {
                        var diag: metal.Diag = .{};
                        if (metal.getSharedContext(&diag)) |ctx| {
                            const h_gpu = try allocator.alloc(f64, dim * dim);
                            if (ctx.buildAnmHessian(coords, cutoff, opts.gamma, is_pfanm, h_gpu, &diag)) |_| {
                                device_used = .metal;
                                break :blk h_gpu;
                            } else |_| {
                                allocator.free(h_gpu);
                            }
                        }
                    } else if (want_cuda) {
                        var diag: cuda.Diag = .{};
                        if (cuda.getSharedContext(&diag)) |ctx| {
                            const h_gpu = try allocator.alloc(f64, dim * dim);
                            if (ctx.buildAnmHessian(coords, cutoff, opts.gamma, is_pfanm, h_gpu, &diag)) |_| {
                                device_used = .cuda;
                                break :blk h_gpu;
                            } else |_| {
                                allocator.free(h_gpu);
                            }
                        }
                    }
                    break :blk try buildAnmDense(allocator, coords, cutoff, opts.gamma, is_pfanm);
                },
                .rtb => unreachable,
            };
            defer allocator.free(mat);

            var eig = try linalg.eigh(allocator, mat, dim);
            defer eig.deinit();

            const skip = @min(expected_zero, eig.n_modes);
            for (0..skip) |i| zero_eigs[i] = eig.values[i];

            const avail = eig.n_modes - skip;
            const k = if (opts.n_modes == 0) avail else @min(opts.n_modes, avail);

            const vals = try allocator.alloc(f64, k);
            errdefer allocator.free(vals);
            const vecs = try allocator.alloc(f64, k * dim);
            errdefer allocator.free(vecs);

            for (0..k) |i| {
                vals[i] = eig.values[skip + i];
                @memcpy(vecs[i * dim .. (i + 1) * dim], eig.mode(skip + i));
            }

            return .{
                .allocator = allocator,
                .model = opts.model,
                .solver = .dense,
                .device_used = device_used,
                .n_nodes = n,
                .dof_per_node = dof_per_node,
                .dim = dim,
                .reduced_dim = dim,
                .zero_modes_skipped = skip,
                .zero_eigenvalues = zero_eigs,
                .n_modes = k,
                .cutoff = cutoff,
                .gamma = opts.gamma,
                .block_size = 0,
                .n_blocks = 0,
                .n_components = n_components,
                .eigenvalues = vals,
                .eigenvectors = vecs,
            };
        },
        .lanczos => {
            var sp = switch (opts.model) {
                .gnm => try buildGnmSparse(allocator, coords, cutoff, opts.gamma),
                .anm => try buildAnmSparse(allocator, coords, cutoff, opts.gamma, false),
                .pfanm => try buildAnmSparse(allocator, coords, cutoff, opts.gamma, true),
                .rtb => unreachable,
            };
            defer sp.deinit();

            var null_buf: []f64 = undefined;
            var n_null: usize = 0;
            if (is_scalar) {
                null_buf = try buildGnmNullBasis(allocator, n);
                n_null = 1;
            } else {
                const rb = try buildRigidBodyBasis(allocator, coords);
                null_buf = rb.basis;
                n_null = rb.n_kept;
            }
            defer allocator.free(null_buf);

            var device_used: DeviceKind = .cpu;
            var gpu_spmv_opt: ?linalg.GpuSpMv = null;
            defer if (gpu_spmv_opt) |*gs| gs.deinit();
            var gpu_dense_opt: ?linalg.GpuDenseSymv = null;
            defer if (gpu_dense_opt) |*gd| gd.deinit(allocator);

            var diag: metal.Diag = .{};
            if (opts.model == .pfanm) {
                const want_dense_metal = switch (opts.device) {
                    .cpu, .cuda => false,
                    .metal => metal.enabled,
                    .auto => metal.enabled and dim >= metal.auto_symv_min_dim,
                };
                const want_dense_cuda = switch (opts.device) {
                    .cpu, .metal => false,
                    .cuda => cuda.enabled,
                    .auto => !want_dense_metal and cuda.enabled and dim >= metal.auto_symv_min_dim,
                };
                if (want_dense_metal) {
                    if (metal.getSharedContext(&diag)) |ctx| {
                        if (ctx.buildAnmHessianBufferF32(coords, cutoff, opts.gamma, true, &diag)) |b_mat| {
                            if (linalg.GpuDenseSymv.initFromOwnedHessianBuf(allocator, ctx, b_mat, dim, &diag)) |gd| {
                                gpu_dense_opt = gd;
                                device_used = .metal;
                            } else |_| {
                                b_mat.deinit();
                            }
                        } else |_| {}
                    }
                } else if (want_dense_cuda) {
                    if (cuda.getSharedContext(&diag)) |ctx| {
                        if (ctx.buildAnmHessianBufferF32(coords, cutoff, opts.gamma, true, &diag)) |b_mat| {
                            if (linalg.GpuDenseSymv.initFromOwnedCudaHessianBuf(allocator, ctx, b_mat, dim, &diag)) |gd| {
                                gpu_dense_opt = gd;
                                device_used = .cuda;
                            } else |_| {
                                b_mat.deinit();
                            }
                        } else |_| {}
                    }
                }
            }
            if (gpu_dense_opt == null) {
                const want_spmv_metal = switch (opts.device) {
                    .cpu, .cuda => false,
                    .metal => metal.enabled,
                    .auto => metal.enabled and sp.nnz() >= metal.auto_spmv_min_nnz,
                };
                const want_spmv_cuda = switch (opts.device) {
                    .cpu, .metal => false,
                    .cuda => cuda.enabled,
                    .auto => !want_spmv_metal and cuda.enabled and sp.nnz() >= metal.auto_spmv_min_nnz,
                };
                if (want_spmv_metal) {
                    if (metal.getSharedContext(&diag)) |ctx| {
                        if (linalg.GpuSpMv.init(ctx, &sp, &diag)) |gs| {
                            gpu_spmv_opt = gs;
                            device_used = .metal;
                        } else |_| {}
                    }
                } else if (want_spmv_cuda) {
                    if (cuda.getSharedContext(&diag)) |ctx| {
                        if (linalg.GpuSpMv.initCuda(ctx, &sp, &diag)) |gs| {
                            gpu_spmv_opt = gs;
                            device_used = .cuda;
                        } else |_| {}
                    }
                }
            }

            const k_req = if (opts.n_modes == 0) dim - n_null else @min(opts.n_modes, dim - n_null);
            var eig = try linalg.lanczosLowestModes(allocator, &sp, null_buf, n_null, .{
                .n_modes = k_req,
                .shift = opts.lanczos_shift,
                .tol = opts.lanczos_tol,
                .gpu_spmv = if (gpu_spmv_opt) |*gs| gs else null,
                .gpu_dense = if (gpu_dense_opt) |*gd| gd else null,
            });
            errdefer eig.deinit();

            const out_vals = eig.values;
            const out_vecs = eig.vectors;
            return .{
                .allocator = allocator,
                .model = opts.model,
                .solver = .lanczos,
                .device_used = device_used,
                .n_nodes = n,
                .dof_per_node = dof_per_node,
                .dim = dim,
                .reduced_dim = dim,
                .zero_modes_skipped = n_null,
                .zero_eigenvalues = zero_eigs,
                .n_modes = eig.n_modes,
                .cutoff = cutoff,
                .gamma = opts.gamma,
                .block_size = 0,
                .n_blocks = 0,
                .n_components = n_components,
                .eigenvalues = out_vals,
                .eigenvectors = out_vecs,
            };
        },
    }
}

fn solveRtb(allocator: Allocator, coords: []const Vec3, cutoff: f64, n_components: usize, opts: SolveOptions) Error!NmaResult {
    const n = coords.len;
    const full_dim = 3 * n;

    var rtb = try buildRtbBasis(allocator, coords, opts.block_size);
    defer rtb.deinit();

    const hb = try buildRtbHessianDense(allocator, coords, &rtb, cutoff, opts.gamma, false);
    defer allocator.free(hb);

    var zero_eigs: [6]f64 = @splat(0.0);

    if (opts.solver == .dense or rtb.reduced_dim <= 24) {
        var eig = try linalg.eigh(allocator, hb, rtb.reduced_dim);
        defer eig.deinit();

        const skip = @min(6, eig.n_modes - 1);
        for (0..skip) |i| zero_eigs[i] = eig.values[i];

        const avail = eig.n_modes - skip;
        const k = if (opts.n_modes == 0) avail else @min(opts.n_modes, avail);

        const vals = try allocator.alloc(f64, k);
        errdefer allocator.free(vals);
        const red_vecs = try allocator.alloc(f64, k * rtb.reduced_dim);
        defer allocator.free(red_vecs);

        for (0..k) |i| {
            vals[i] = eig.values[skip + i];
            @memcpy(red_vecs[i * rtb.reduced_dim .. (i + 1) * rtb.reduced_dim], eig.mode(skip + i));
        }

        const lifted = try rtb.liftVectors(allocator, red_vecs, k);
        for (0..k) |i| linalg.canonicalizeSign(lifted[i * full_dim .. (i + 1) * full_dim]);

        return .{
            .allocator = allocator,
            .model = .rtb,
            .solver = .dense,
            .n_nodes = n,
            .dof_per_node = 3,
            .dim = full_dim,
            .reduced_dim = rtb.reduced_dim,
            .zero_modes_skipped = skip,
            .zero_eigenvalues = zero_eigs,
            .n_modes = k,
            .cutoff = cutoff,
            .gamma = opts.gamma,
            .block_size = rtb.block_size,
            .n_blocks = rtb.n_blocks,
            .n_components = n_components,
            .eigenvalues = vals,
            .eigenvectors = lifted,
        };
    }

    // Lanczos on reduced RTB Hessian with projected global rigid-body basis.
    var sp = try linalg.SparseSym.fromDense(allocator, hb, rtb.reduced_dim, 1e-14);
    defer sp.deinit();

    const rb_full = try buildRigidBodyBasis(allocator, coords);
    defer allocator.free(rb_full.basis);

    const rb_red = try allocator.alloc(f64, rb_full.n_kept * rtb.reduced_dim);
    defer allocator.free(rb_red);
    for (0..rb_full.n_kept) |i| {
        rtb.projectVector(rb_full.basis[i * full_dim .. (i + 1) * full_dim], rb_red[i * rtb.reduced_dim .. (i + 1) * rtb.reduced_dim]);
    }
    const n_null = linalg.orthonormalizeRows(rb_red, rb_full.n_kept, rtb.reduced_dim, 1e-10);

    var device_used: DeviceKind = .cpu;
    var gpu_spmv_opt: ?linalg.GpuSpMv = null;
    defer if (gpu_spmv_opt) |*gs| gs.deinit();
    const want_spmv_metal = switch (opts.device) {
        .cpu, .cuda => false,
        .metal => metal.enabled,
        .auto => metal.enabled and sp.nnz() >= metal.auto_spmv_min_nnz,
    };
    const want_spmv_cuda = switch (opts.device) {
        .cpu, .metal => false,
        .cuda => cuda.enabled,
        .auto => !want_spmv_metal and cuda.enabled and sp.nnz() >= metal.auto_spmv_min_nnz,
    };
    if (want_spmv_metal) {
        var diag: metal.Diag = .{};
        if (metal.getSharedContext(&diag)) |ctx| {
            if (linalg.GpuSpMv.init(ctx, &sp, &diag)) |gs| {
                gpu_spmv_opt = gs;
                device_used = .metal;
            } else |_| {}
        }
    } else if (want_spmv_cuda) {
        var diag: cuda.Diag = .{};
        if (cuda.getSharedContext(&diag)) |ctx| {
            if (linalg.GpuSpMv.initCuda(ctx, &sp, &diag)) |gs| {
                gpu_spmv_opt = gs;
                device_used = .cuda;
            } else |_| {}
        }
    }

    const k_req = if (opts.n_modes == 0) rtb.reduced_dim - n_null else @min(opts.n_modes, rtb.reduced_dim - n_null);
    var eig = try linalg.lanczosLowestModes(allocator, &sp, rb_red[0 .. n_null * rtb.reduced_dim], n_null, .{
        .n_modes = k_req,
        .shift = opts.lanczos_shift,
        .tol = opts.lanczos_tol,
        .gpu_spmv = if (gpu_spmv_opt) |*gs| gs else null,
    });
    defer eig.deinit();

    const vals = try allocator.dupe(f64, eig.values);
    errdefer allocator.free(vals);
    const lifted = try rtb.liftVectors(allocator, eig.vectors, eig.n_modes);
    for (0..eig.n_modes) |i| linalg.canonicalizeSign(lifted[i * full_dim .. (i + 1) * full_dim]);

    return .{
        .allocator = allocator,
        .model = .rtb,
        .solver = .lanczos,
        .device_used = device_used,
        .n_nodes = n,
        .dof_per_node = 3,
        .dim = full_dim,
        .reduced_dim = rtb.reduced_dim,
        .zero_modes_skipped = n_null,
        .zero_eigenvalues = zero_eigs,
        .n_modes = eig.n_modes,
        .cutoff = cutoff,
        .gamma = opts.gamma,
        .block_size = rtb.block_size,
        .n_blocks = rtb.n_blocks,
        .n_components = n_components,
        .eigenvalues = vals,
        .eigenvectors = lifted,
    };
}

// ============================================================================
// Unit Tests
// ============================================================================

fn makeSyntheticHelix(allocator: Allocator, n: usize) ![]Vec3 {
    const pts = try allocator.alloc(Vec3, n);
    for (0..n) |i| {
        const t = @as(f64, @floatFromInt(i));
        pts[i] = Vec3.init(
            2.3 * @cos(t * 1.745),
            2.3 * @sin(t * 1.745),
            1.5 * t,
        );
    }
    return pts;
}

test "ANM/pfANM have 6 exact zero modes and positive non-trivial modes; Lanczos matches dense" {
    const alloc = std.testing.allocator;
    const coords = try makeSyntheticHelix(alloc, 20);
    defer alloc.free(coords);

    var d_anm = try solve(alloc, coords, .{ .model = .anm, .solver = .dense, .n_modes = 8, .cutoff = 15.0 });
    defer d_anm.deinit();

    try std.testing.expectEqual(@as(usize, 6), d_anm.zero_modes_skipped);
    for (d_anm.zero_eigenvalues) |z| try std.testing.expect(@abs(z) < 1e-11);
    for (d_anm.eigenvalues) |lam| try std.testing.expect(lam > 1e-6);

    var l_anm = try solve(alloc, coords, .{ .model = .anm, .solver = .lanczos, .n_modes = 8, .cutoff = 15.0 });
    defer l_anm.deinit();

    for (0..8) |k| {
        try std.testing.expectApproxEqAbs(d_anm.eigenvalues[k], l_anm.eigenvalues[k], 1e-7);
    }

    var pf = try solve(alloc, coords, .{ .model = .pfanm, .solver = .dense, .n_modes = 6 });
    defer pf.deinit();
    for (pf.zero_eigenvalues) |z| try std.testing.expect(@abs(z) < 1e-12);
    for (pf.eigenvalues) |lam| try std.testing.expect(lam > 0.0);
}

test "GNM has 1 exact zero mode and Lanczos matches dense" {
    const alloc = std.testing.allocator;
    const coords = try makeSyntheticHelix(alloc, 24);
    defer alloc.free(coords);

    var d_gnm = try solve(alloc, coords, .{ .model = .gnm, .solver = .dense, .n_modes = 6, .cutoff = 10.0 });
    defer d_gnm.deinit();

    try std.testing.expectEqual(@as(usize, 1), d_gnm.zero_modes_skipped);
    try std.testing.expect(@abs(d_gnm.zero_eigenvalues[0]) < 1e-12);
    for (d_gnm.eigenvalues) |lam| try std.testing.expect(lam > 1e-6);

    var l_gnm = try solve(alloc, coords, .{ .model = .gnm, .solver = .lanczos, .n_modes = 6, .cutoff = 10.0 });
    defer l_gnm.deinit();
    for (0..6) |k| {
        try std.testing.expectApproxEqAbs(d_gnm.eigenvalues[k], l_gnm.eigenvalues[k], 1e-7);
        const ov = @abs(linalg.dot(d_gnm.mode(k), l_gnm.mode(k)));
        try std.testing.expect(ov > 0.99999);
    }
}

test "RTB Galerkin projection preserves 6 zero modes, PSD, and lifted orthonormality" {
    const alloc = std.testing.allocator;
    const coords = try makeSyntheticHelix(alloc, 25);
    defer alloc.free(coords);

    var rtb = try solve(alloc, coords, .{ .model = .rtb, .solver = .dense, .n_modes = 8, .cutoff = 15.0, .block_size = 5 });
    defer rtb.deinit();

    try std.testing.expectEqual(@as(usize, 5), rtb.n_blocks);
    try std.testing.expectEqual(@as(usize, 30), rtb.reduced_dim);
    for (rtb.zero_eigenvalues) |z| try std.testing.expect(@abs(z) < 1e-11);
    for (rtb.eigenvalues) |lam| try std.testing.expect(lam > 1e-6);

    // Lifted eigenvectors must remain orthonormal in full 3N space.
    for (0..rtb.n_modes) |a| {
        for (0..rtb.n_modes) |b| {
            const expected: f64 = if (a == b) 1.0 else 0.0;
            try std.testing.expectApproxEqAbs(expected, linalg.dot(rtb.mode(a), rtb.mode(b)), 1e-11);
        }
    }
}
