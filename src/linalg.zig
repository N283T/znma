//! Linear algebra kernels for Normal Mode Analysis:
//! - Dense real symmetric eigensolver (`eigh`): Householder tridiagonalization
//!   (`tred2`) followed by implicit-shift symmetric QL (`tql2`, Wilkinson shift).
//! - CSR symmetric sparse matrix (`SparseSym`).
//! - Shift-Invert Lanczos with full DGKS reorthogonalization, thick restart,
//!   and Eckart-projected Jacobi-PCG linear solves for the lowest `K`
//!   non-trivial modes of a positive semidefinite Hessian.

const std = @import("std");
const Allocator = std.mem.Allocator;
const metal = @import("metal.zig");
const cuda = @import("cuda.zig");

pub const Error = error{
    DimensionMismatch,
    EmptyMatrix,
    NotConverged,
    InvalidParameter,
} || Allocator.Error;

/// Eigenpairs of a real symmetric matrix sorted in ascending order of eigenvalue.
/// Eigenvectors are stored contiguously per mode: `mode(k)` is
/// `vectors[k * dim .. (k + 1) * dim]`.
pub const EigenResult = struct {
    allocator: Allocator,
    dim: usize,
    n_modes: usize,
    values: []f64,
    vectors: []f64,

    pub fn deinit(self: *EigenResult) void {
        self.allocator.free(self.values);
        self.allocator.free(self.vectors);
        self.* = undefined;
    }

    pub inline fn mode(self: *const EigenResult, k: usize) []const f64 {
        return self.vectors[k * self.dim .. (k + 1) * self.dim];
    }

    pub inline fn modeMut(self: *EigenResult, k: usize) []f64 {
        return self.vectors[k * self.dim .. (k + 1) * self.dim];
    }
};

/// Solve the full symmetric eigenproblem `A v = lambda v` for an `n x n`
/// row-major symmetric matrix `a` (reads the lower triangle `i >= j`).
/// Returns all `n` eigenpairs sorted ascending by eigenvalue with orthonormal
/// eigenvectors (`V V^T = I`).
pub fn eigh(allocator: Allocator, a: []const f64, n: usize) Error!EigenResult {
    if (n == 0) return error.EmptyMatrix;
    if (a.len != n * n) return error.DimensionMismatch;

    const z = try allocator.alloc(f64, n * n);
    defer allocator.free(z);
    @memcpy(z, a);

    const d = try allocator.alloc(f64, n);
    errdefer allocator.free(d);
    const e = try allocator.alloc(f64, n);
    defer allocator.free(e);

    if (n == 1) {
        d[0] = z[0];
        const vecs = try allocator.alloc(f64, 1);
        vecs[0] = 1.0;
        return .{
            .allocator = allocator,
            .dim = 1,
            .n_modes = 1,
            .values = d,
            .vectors = vecs,
        };
    }

    tred2(z, d, e, n);
    try tql2(z, d, e, n);

    // Sort eigenvalues ascending and reorder columns of z (which hold eigenvectors).
    const order = try allocator.alloc(usize, n);
    defer allocator.free(order);
    for (order, 0..) |*idx, i| idx.* = i;

    const SortCtx = struct {
        vals: []const f64,
        pub fn lessThan(ctx: @This(), i: usize, j: usize) bool {
            return ctx.vals[i] < ctx.vals[j];
        }
    };
    std.mem.sort(usize, order, SortCtx{ .vals = d }, SortCtx.lessThan);

    const sorted_vals = try allocator.alloc(f64, n);
    errdefer allocator.free(sorted_vals);
    const vecs = try allocator.alloc(f64, n * n);
    errdefer allocator.free(vecs);

    for (order, 0..) |src_col, dst_mode| {
        sorted_vals[dst_mode] = d[src_col];
        const dst = vecs[dst_mode * n .. (dst_mode + 1) * n];
        for (0..n) |row| {
            dst[row] = z[row * n + src_col];
        }
        canonicalizeSign(dst);
    }

    allocator.free(d);

    return .{
        .allocator = allocator,
        .dim = n,
        .n_modes = n,
        .values = sorted_vals,
        .vectors = vecs,
    };
}

/// Deterministic eigenvector sign: make the largest-magnitude component positive.
pub fn canonicalizeSign(v: []f64) void {
    var best_idx: usize = 0;
    var best_abs: f64 = 0.0;
    for (v, 0..) |x, i| {
        const ax = @abs(x);
        if (ax > best_abs) {
            best_abs = ax;
            best_idx = i;
        }
    }
    if (best_abs > 0.0 and v[best_idx] < 0.0) {
        for (v) |*x| x.* = -x.*;
    }
}

/// Householder reduction of a real symmetric `n x n` matrix (row-major `z`,
/// lower triangle read) to tridiagonal form `(d, e)`. On exit, `z` contains the
/// orthogonal transformation matrix `Q` whose columns map tridiagonal
/// eigenvectors back to the original basis (EISPACK `tred2` / Golub-Van Loan).
fn tred2(z: []f64, d: []f64, e: []f64, n: usize) void {
    // Symmetrize lower triangle from input (guarantees consistency).
    for (0..n) |i| {
        for (0..i) |j| {
            z[i * n + j] = 0.5 * (z[i * n + j] + z[j * n + i]);
        }
    }

    var i: usize = n - 1;
    while (i > 0) : (i -= 1) {
        const l = i - 1;
        var h: f64 = 0.0;
        var scale: f64 = 0.0;

        if (l > 0) {
            for (0..l + 1) |k| {
                scale += @abs(z[i * n + k]);
            }
            if (scale == 0.0) {
                e[i] = z[i * n + l];
            } else {
                const inv_scale = 1.0 / scale;
                for (0..l + 1) |k| {
                    z[i * n + k] *= inv_scale;
                    h += z[i * n + k] * z[i * n + k];
                }
                var f = z[i * n + l];
                const g = if (f >= 0.0) -@sqrt(h) else @sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                z[i * n + l] = f - g;
                f = 0.0;

                for (0..l + 1) |j| {
                    // Store u / H in upper triangle column j (row j, col i).
                    z[j * n + i] = z[i * n + j] / h;
                    var g_acc: f64 = 0.0;
                    // Form element of A * u using symmetry of lower triangle.
                    for (0..j + 1) |k| {
                        g_acc += z[j * n + k] * z[i * n + k];
                    }
                    for (j + 1..l + 1) |k| {
                        g_acc += z[k * n + j] * z[i * n + k];
                    }
                    e[j] = g_acc / h;
                    f += e[j] * z[i * n + j];
                }
                const hh = f / (h + h);
                for (0..l + 1) |j| {
                    f = z[i * n + j];
                    const gj = e[j] - hh * f;
                    e[j] = gj;
                    for (0..j + 1) |k| {
                        z[j * n + k] -= f * e[k] + gj * z[i * n + k];
                    }
                }
            }
        } else {
            e[i] = z[i * n + l];
        }
        d[i] = h;
    }

    d[0] = 0.0;
    e[0] = 0.0;

    // Accumulate orthogonal transformation matrices Q in z.
    for (0..n) |row| {
        const l = row;
        if (d[row] != 0.0) {
            for (0..l) |j| {
                var g: f64 = 0.0;
                for (0..l) |k| {
                    g += z[row * n + k] * z[k * n + j];
                }
                for (0..l) |k| {
                    z[k * n + j] -= g * z[k * n + row];
                }
            }
        }
        d[row] = z[row * n + row];
        z[row * n + row] = 1.0;
        for (0..l) |j| {
            z[row * n + j] = 0.0;
            z[j * n + row] = 0.0;
        }
    }
}

/// Implicit-shift symmetric QL algorithm (`tql2`) with Wilkinson shift.
/// Diagonal `d[0..n]`, subdiagonal `e[1..n]` (`e[0]` ignored; shifted internally).
/// Updates orthogonal eigenvector matrix `z` (columns = eigenvectors).
fn tql2(z: []f64, d: []f64, e: []f64, n: usize) Error!void {
    for (1..n) |i| {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    const eps = std.math.floatEps(f64);
    var f: f64 = 0.0;
    var tst1: f64 = 0.0;

    for (0..n) |l| {
        tst1 = @max(tst1, @abs(d[l]) + @abs(e[l]));
        var m = l;
        while (m < n) : (m += 1) {
            if (@abs(e[m]) <= eps * tst1) break;
        }

        if (m > l) {
            var iter: usize = 0;
            const max_iter: usize = 60 * n;
            while (true) {
                iter += 1;
                if (iter > max_iter) return error.NotConverged;

                // Compute implicit Wilkinson shift.
                var g = d[l];
                var p = (d[l + 1] - g) / (2.0 * e[l]);
                var r = std.math.hypot(p, 1.0);
                if (p < 0.0) r = -r;
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                const dl1 = d[l + 1];
                var h = g - d[l];
                for (l + 2..n) |i| {
                    d[i] -= h;
                }
                f += h;

                // Implicit QL transformation chasing the bulge.
                p = d[m];
                var c: f64 = 1.0;
                var c2: f64 = 1.0;
                var c3: f64 = 1.0;
                const el1 = e[l + 1];
                var s: f64 = 0.0;
                var s2: f64 = 0.0;

                var i: usize = m;
                while (i > l) {
                    i -= 1;
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = std.math.hypot(p, e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);

                    // Accumulate Givens rotation in eigenvector columns.
                    for (0..n) |k| {
                        const zki1 = z[k * n + (i + 1)];
                        const zki = z[k * n + i];
                        z[k * n + (i + 1)] = s * zki + c * zki1;
                        z[k * n + i] = c * zki - s * zki1;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;

                if (@abs(e[l]) <= eps * tst1) break;
            }
        }
        d[l] += f;
        e[l] = 0.0;
    }
}

// ============================================================================
// CSR Sparse Symmetric Matrix
// ============================================================================

pub const Triplet = struct {
    row: usize,
    col: usize,
    val: f64,
};

/// Full-storage CSR representation of a real symmetric `n x n` matrix.
/// Both `(i, j)` and `(j, i)` are stored so SpMV is a conflict-free sequential scan.
pub const SparseSym = struct {
    allocator: Allocator,
    n: usize,
    row_ptr: []usize,
    col_idx: []usize,
    values: []f64,
    diag: []f64,

    pub fn deinit(self: *SparseSym) void {
        self.allocator.free(self.row_ptr);
        self.allocator.free(self.col_idx);
        self.allocator.free(self.values);
        self.allocator.free(self.diag);
        self.* = undefined;
    }

    pub inline fn nnz(self: *const SparseSym) usize {
        return self.values.len;
    }

    /// Build a symmetric CSR matrix by summing duplicate `(row, col)` triplets.
    /// Caller provides all entries (both upper and lower triangles for full CSR).
    pub fn fromTriplets(allocator: Allocator, n: usize, raw_triplets: []const Triplet) Error!SparseSym {
        if (n == 0) return error.EmptyMatrix;

        const row_counts = try allocator.alloc(usize, n);
        defer allocator.free(row_counts);
        @memset(row_counts, 0);

        for (raw_triplets) |t| {
            if (t.row >= n or t.col >= n) return error.DimensionMismatch;
            row_counts[t.row] += 1;
        }

        const tmp_ptr = try allocator.alloc(usize, n + 1);
        defer allocator.free(tmp_ptr);
        tmp_ptr[0] = 0;
        for (0..n) |i| tmp_ptr[i + 1] = tmp_ptr[i] + row_counts[i];

        const total_raw = tmp_ptr[n];
        const tmp_col = try allocator.alloc(usize, total_raw);
        defer allocator.free(tmp_col);
        const tmp_val = try allocator.alloc(f64, total_raw);
        defer allocator.free(tmp_val);

        const cursor = try allocator.alloc(usize, n);
        defer allocator.free(cursor);
        @memcpy(cursor, tmp_ptr[0..n]);

        for (raw_triplets) |t| {
            const p = cursor[t.row];
            tmp_col[p] = t.col;
            tmp_val[p] = t.val;
            cursor[t.row] = p + 1;
        }

        // Sort each row by column index and deduplicate (summing duplicates).
        const Pair = struct { col: usize, val: f64 };
        var row_pairs: std.ArrayList(Pair) = .empty;
        defer row_pairs.deinit(allocator);

        var out_row_ptr = try allocator.alloc(usize, n + 1);
        errdefer allocator.free(out_row_ptr);
        var out_col: std.ArrayList(usize) = .empty;
        errdefer out_col.deinit(allocator);
        var out_val: std.ArrayList(f64) = .empty;
        errdefer out_val.deinit(allocator);
        var diag = try allocator.alloc(f64, n);
        errdefer allocator.free(diag);
        @memset(diag, 0.0);

        out_row_ptr[0] = 0;
        for (0..n) |r| {
            const start = tmp_ptr[r];
            const end = tmp_ptr[r + 1];
            row_pairs.clearRetainingCapacity();
            try row_pairs.ensureTotalCapacity(allocator, end - start);
            for (start..end) |k| {
                row_pairs.appendAssumeCapacity(.{ .col = tmp_col[k], .val = tmp_val[k] });
            }
            const S = struct {
                fn lt(_: void, lhs: Pair, rhs: Pair) bool {
                    return lhs.col < rhs.col;
                }
            };
            std.mem.sort(Pair, row_pairs.items, {}, S.lt);

            var k: usize = 0;
            while (k < row_pairs.items.len) {
                const c = row_pairs.items[k].col;
                var sum = row_pairs.items[k].val;
                k += 1;
                while (k < row_pairs.items.len and row_pairs.items[k].col == c) : (k += 1) {
                    sum += row_pairs.items[k].val;
                }
                if (c == r) diag[r] = sum;
                if (sum != 0.0 or c == r) {
                    try out_col.append(allocator, c);
                    try out_val.append(allocator, sum);
                }
            }
            out_row_ptr[r + 1] = out_col.items.len;
        }

        const col_owned = try out_col.toOwnedSlice(allocator);
        errdefer allocator.free(col_owned);
        const val_owned = try out_val.toOwnedSlice(allocator);

        return .{
            .allocator = allocator,
            .n = n,
            .row_ptr = out_row_ptr,
            .col_idx = col_owned,
            .values = val_owned,
            .diag = diag,
        };
    }

    /// Build a full symmetric CSR matrix from a dense row-major matrix.
    pub fn fromDense(allocator: Allocator, a: []const f64, n: usize, drop_tol: f64) Error!SparseSym {
        if (a.len != n * n) return error.DimensionMismatch;
        var triplets: std.ArrayList(Triplet) = .empty;
        defer triplets.deinit(allocator);
        for (0..n) |i| {
            for (0..n) |j| {
                const v = a[i * n + j];
                if (i == j or @abs(v) > drop_tol) {
                    try triplets.append(allocator, .{ .row = i, .col = j, .val = v });
                }
            }
        }
        return fromTriplets(allocator, n, triplets.items);
    }

    /// Sparse matrix-vector multiply: `y = A * x`.
    pub fn spmv(self: *const SparseSym, x: []const f64, y: []f64) void {
        const n = self.n;
        for (0..n) |r| {
            const start = self.row_ptr[r];
            const end = self.row_ptr[r + 1];
            var acc: f64 = 0.0;
            for (start..end) |k| {
                acc += self.values[k] * x[self.col_idx[k]];
            }
            y[r] = acc;
        }
    }

    /// Sparse matrix-vector multiply with shift: `y = (A + sigma * I) * x`.
    pub fn spmvShifted(self: *const SparseSym, sigma: f64, x: []const f64, y: []f64) void {
        const n = self.n;
        for (0..n) |r| {
            const start = self.row_ptr[r];
            const end = self.row_ptr[r + 1];
            var acc: f64 = sigma * x[r];
            for (start..end) |k| {
                acc += self.values[k] * x[self.col_idx[k]];
            }
            y[r] = acc;
        }
    }

    pub fn meanDiag(self: *const SparseSym) f64 {
        var sum: f64 = 0.0;
        for (self.diag) |d| sum += d;
        return sum / @as(f64, @floatFromInt(self.n));
    }

    pub fn frobeniusNorm(self: *const SparseSym) f64 {
        var sum: f64 = 0.0;
        for (self.values) |v| sum += v * v;
        return @sqrt(sum);
    }

    pub fn toDense(self: *const SparseSym, allocator: Allocator) Error![]f64 {
        const mat = try allocator.alloc(f64, self.n * self.n);
        @memset(mat, 0.0);
        for (0..self.n) |r| {
            for (self.row_ptr[r]..self.row_ptr[r + 1]) |k| {
                mat[r * self.n + self.col_idx[k]] = self.values[k];
            }
        }
        return mat;
    }
};

// ============================================================================
// Vector & Basis Helpers
// ============================================================================

pub inline fn dot(a: []const f64, b: []const f64) f64 {
    var acc: f64 = 0.0;
    for (a, b) |x, y| acc += x * y;
    return acc;
}

pub inline fn norm2(a: []const f64) f64 {
    return @sqrt(dot(a, a));
}

pub fn scaleInPlace(a: []f64, s: f64) void {
    for (a) |*x| x.* *= s;
}

pub fn axpy(y: []f64, alpha: f64, x: []const f64) void {
    for (y, x) |*yi, xi| yi.* += alpha * xi;
}

/// Project out an orthonormal basis `basis` (flat `n_basis * n` row-major) from `v`
/// using two passes of Classical Gram-Schmidt (DGKS) for machine-precision orthogonality.
pub fn projectOutBasis(v: []f64, basis: []const f64, n_basis: usize, dim: usize) void {
    if (n_basis == 0) return;
    for (0..2) |_| {
        for (0..n_basis) |k| {
            const b = basis[k * dim .. (k + 1) * dim];
            const coeff = dot(b, v);
            axpy(v, -coeff, b);
        }
    }
}

/// Orthonormalize `k_in` candidate row vectors in-place (`vecs` is `k_in * dim`).
/// Returns the number of linearly independent vectors kept (packed at the front).
pub fn orthonormalizeRows(vecs: []f64, k_in: usize, dim: usize, tol: f64) usize {
    var kept: usize = 0;
    for (0..k_in) |i| {
        const src = vecs[i * dim .. (i + 1) * dim];
        const dst = vecs[kept * dim .. (kept + 1) * dim];
        if (kept != i) @memcpy(dst, src);
        // Double Modified Gram-Schmidt.
        for (0..2) |_| {
            for (0..kept) |j| {
                const q = vecs[j * dim .. (j + 1) * dim];
                const coeff = dot(q, dst);
                axpy(dst, -coeff, q);
            }
        }
        const nrm = norm2(dst);
        if (nrm > tol) {
            scaleInPlace(dst, 1.0 / nrm);
            kept += 1;
        }
    }
    return kept;
}

// ============================================================================
// Shift-Invert Lanczos with Eckart Projection & Full Reorthogonalization
// ============================================================================

pub const GpuSpMv = union(enum) {
    metal: MetalSpMv,
    cuda: CudaSpMv,

    pub const MetalSpMv = struct {
        ctx: *metal.NmaContext,
        n: usize,
        nnz: usize,
        b_row_ptr: metal.Buffer,
        b_col_idx: metal.Buffer,
        b_vals: metal.Buffer,
        b_x: metal.Buffer,
        b_y: metal.Buffer,
    };

    pub const CudaSpMv = struct {
        ctx: *cuda.NmaContext,
        n: usize,
        nnz: usize,
        b_row_ptr: cuda.Buffer,
        b_col_idx: cuda.Buffer,
        b_vals: cuda.Buffer,
        b_x: cuda.Buffer,
        b_y: cuda.Buffer,
        h_x: []f32,
        h_y: []f32,
    };

    pub fn init(ctx: *metal.NmaContext, h: *const SparseSym, diag: *metal.Diag) metal.Error!GpuSpMv {
        const n = h.n;
        const nnz = h.nnz();
        const b_rp = try ctx.dev.bufferUninit((n + 1) * @sizeOf(u32), diag);
        errdefer b_rp.deinit();
        const rp_dst = b_rp.slice(u32);
        for (h.row_ptr, 0..) |v, i| rp_dst[i] = @intCast(v);

        const b_ci = try ctx.dev.bufferUninit(@max(nnz, 1) * @sizeOf(u32), diag);
        errdefer b_ci.deinit();
        const ci_dst = b_ci.slice(u32);
        for (h.col_idx, 0..) |v, i| ci_dst[i] = @intCast(v);

        const b_vals = try ctx.dev.bufferUninit(@max(nnz, 1) * @sizeOf(f32), diag);
        errdefer b_vals.deinit();
        const v_dst = b_vals.slice(f32);
        for (h.values, 0..) |v, i| v_dst[i] = @floatCast(v);

        const b_x = try ctx.dev.bufferUninit(n * @sizeOf(f32), diag);
        errdefer b_x.deinit();
        const b_y = try ctx.dev.bufferUninit(n * @sizeOf(f32), diag);

        return .{ .metal = .{
            .ctx = ctx,
            .n = n,
            .nnz = nnz,
            .b_row_ptr = b_rp,
            .b_col_idx = b_ci,
            .b_vals = b_vals,
            .b_x = b_x,
            .b_y = b_y,
        } };
    }

    pub fn initCuda(ctx: *cuda.NmaContext, h: *const SparseSym, diag: *cuda.Diag) cuda.Error!GpuSpMv {
        const n = h.n;
        const nnz = h.nnz();
        const gpa = std.heap.smp_allocator;
        try ctx.makeCurrent(diag);

        const h_rp = gpa.alloc(u32, n + 1) catch return error.GpuOutOfMemory;
        defer gpa.free(h_rp);
        for (h.row_ptr, 0..) |v, i| h_rp[i] = @intCast(v);

        const h_ci = gpa.alloc(u32, @max(nnz, 1)) catch return error.GpuOutOfMemory;
        defer gpa.free(h_ci);
        for (h.col_idx, 0..) |v, i| h_ci[i] = @intCast(v);

        const h_vals = gpa.alloc(f32, @max(nnz, 1)) catch return error.GpuOutOfMemory;
        defer gpa.free(h_vals);
        for (h.values, 0..) |v, i| h_vals[i] = @floatCast(v);

        const b_rp = try ctx.allocBuffer((n + 1) * @sizeOf(u32), diag);
        errdefer b_rp.deinit();
        const b_ci = try ctx.allocBuffer(@max(nnz, 1) * @sizeOf(u32), diag);
        errdefer b_ci.deinit();
        const b_vals = try ctx.allocBuffer(@max(nnz, 1) * @sizeOf(f32), diag);
        errdefer b_vals.deinit();
        const b_x = try ctx.allocBuffer(n * @sizeOf(f32), diag);
        errdefer b_x.deinit();
        const b_y = try ctx.allocBuffer(n * @sizeOf(f32), diag);
        errdefer b_y.deinit();

        try ctx.uploadBytes(b_rp, std.mem.sliceAsBytes(h_rp), diag);
        if (nnz > 0) {
            try ctx.uploadBytes(b_ci, std.mem.sliceAsBytes(h_ci[0..nnz]), diag);
            try ctx.uploadBytes(b_vals, std.mem.sliceAsBytes(h_vals[0..nnz]), diag);
        }
        try ctx.sync(diag);

        const h_x = gpa.alloc(f32, n) catch return error.GpuOutOfMemory;
        errdefer gpa.free(h_x);
        const h_y = gpa.alloc(f32, n) catch return error.GpuOutOfMemory;

        return .{ .cuda = .{
            .ctx = ctx,
            .n = n,
            .nnz = nnz,
            .b_row_ptr = b_rp,
            .b_col_idx = b_ci,
            .b_vals = b_vals,
            .b_x = b_x,
            .b_y = b_y,
            .h_x = h_x,
            .h_y = h_y,
        } };
    }

    pub fn deinit(self: *GpuSpMv) void {
        switch (self.*) {
            .metal => |*m| {
                m.b_y.deinit();
                m.b_x.deinit();
                m.b_vals.deinit();
                m.b_col_idx.deinit();
                m.b_row_ptr.deinit();
            },
            .cuda => |*c| {
                const gpa = std.heap.smp_allocator;
                gpa.free(c.h_y);
                gpa.free(c.h_x);
                c.b_y.deinit();
                c.b_x.deinit();
                c.b_vals.deinit();
                c.b_col_idx.deinit();
                c.b_row_ptr.deinit();
            },
        }
        self.* = undefined;
    }

    pub fn spmvShifted(self: *GpuSpMv, sigma: f64, x: []const f64, y: []f64) (metal.Error || cuda.Error)!void {
        switch (self.*) {
            .metal => |*m| {
                const xs = m.b_x.slice(f32);
                for (x, 0..) |v, i| xs[i] = @floatCast(v);
                var diag: metal.Diag = .{};
                try m.ctx.csrSpmvBuf(m.b_row_ptr, m.b_col_idx, m.b_vals, m.b_x, m.b_y, m.n, m.nnz, sigma, &diag);
                const ys = m.b_y.slice(f32);
                for (y, 0..) |*dst, i| dst.* = @floatCast(ys[i]);
            },
            .cuda => |*c| {
                for (x, 0..) |v, i| c.h_x[i] = @floatCast(v);
                var diag: cuda.Diag = .{};
                try c.ctx.makeCurrent(&diag);
                try c.ctx.uploadBytes(c.b_x, std.mem.sliceAsBytes(c.h_x), &diag);
                try c.ctx.csrSpmvBuf(c.b_row_ptr, c.b_col_idx, c.b_vals, c.b_x, c.b_y, c.n, c.nnz, sigma, &diag);
                try c.ctx.downloadBytes(std.mem.sliceAsBytes(c.h_y), c.b_y, &diag);
                try c.ctx.sync(&diag);
                for (y, 0..) |*dst, i| dst.* = @floatCast(c.h_y[i]);
            },
        }
    }
};

pub const GpuDenseSymv = struct {
    backend: Backend,
    dim: usize,
    diag_vals: []f64,
    frob_norm: f64,
    mean_diag: f64,

    pub const Backend = union(enum) {
        metal: struct {
            ctx: *metal.NmaContext,
            b_mat: metal.Buffer,
            b_x: metal.Buffer,
            b_y: metal.Buffer,
        },
        cuda: struct {
            ctx: *cuda.NmaContext,
            b_mat: cuda.Buffer,
            b_x: cuda.Buffer,
            b_y: cuda.Buffer,
            h_x: []f32,
            h_y: []f32,
        },
    };

    pub fn initFromOwnedHessianBuf(allocator: Allocator, ctx: *metal.NmaContext, b_mat: metal.Buffer, dim: usize, diag: *metal.Diag) Error!GpuDenseSymv {
        const b_x = ctx.dev.bufferUninit(dim * @sizeOf(f32), diag) catch return error.OutOfMemory;
        errdefer b_x.deinit();
        const b_y = ctx.dev.bufferUninit(dim * @sizeOf(f32), diag) catch return error.OutOfMemory;
        errdefer b_y.deinit();
        const dvals = try allocator.alloc(f64, dim);
        const ms = b_mat.slice(f32);
        var sum_d: f64 = 0.0;
        var sum_sq: f64 = 0.0;
        for (0..dim) |r| {
            const d: f64 = @floatCast(ms[r * dim + r]);
            dvals[r] = d;
            sum_d += d;
            for (0..dim) |c| {
                const v: f64 = @floatCast(ms[r * dim + c]);
                sum_sq += v * v;
            }
        }
        return .{
            .backend = .{ .metal = .{
                .ctx = ctx,
                .b_mat = b_mat,
                .b_x = b_x,
                .b_y = b_y,
            } },
            .dim = dim,
            .diag_vals = dvals,
            .frob_norm = @sqrt(sum_sq),
            .mean_diag = sum_d / @as(f64, @floatFromInt(dim)),
        };
    }

    pub fn initFromOwnedCudaHessianBuf(allocator: Allocator, ctx: *cuda.NmaContext, b_mat: cuda.Buffer, dim: usize, diag: *cuda.Diag) Error!GpuDenseSymv {
        const b_x = ctx.allocBuffer(dim * @sizeOf(f32), diag) catch return error.OutOfMemory;
        errdefer b_x.deinit();
        const b_y = ctx.allocBuffer(dim * @sizeOf(f32), diag) catch return error.OutOfMemory;
        errdefer b_y.deinit();
        const h_x = try allocator.alloc(f32, dim);
        errdefer allocator.free(h_x);
        const h_y = try allocator.alloc(f32, dim);
        errdefer allocator.free(h_y);
        const h_mat = try allocator.alloc(f32, dim * dim);
        defer allocator.free(h_mat);
        ctx.downloadBytes(std.mem.sliceAsBytes(h_mat), b_mat, diag) catch return error.OutOfMemory;
        ctx.sync(diag) catch return error.OutOfMemory;

        const dvals = try allocator.alloc(f64, dim);
        var sum_d: f64 = 0.0;
        var sum_sq: f64 = 0.0;
        for (0..dim) |r| {
            const d: f64 = @floatCast(h_mat[r * dim + r]);
            dvals[r] = d;
            sum_d += d;
            for (0..dim) |c| {
                const v: f64 = @floatCast(h_mat[r * dim + c]);
                sum_sq += v * v;
            }
        }
        return .{
            .backend = .{ .cuda = .{
                .ctx = ctx,
                .b_mat = b_mat,
                .b_x = b_x,
                .b_y = b_y,
                .h_x = h_x,
                .h_y = h_y,
            } },
            .dim = dim,
            .diag_vals = dvals,
            .frob_norm = @sqrt(sum_sq),
            .mean_diag = sum_d / @as(f64, @floatFromInt(dim)),
        };
    }

    pub fn deinit(self: *GpuDenseSymv, allocator: Allocator) void {
        allocator.free(self.diag_vals);
        switch (self.backend) {
            .metal => |*m| {
                m.b_y.deinit();
                m.b_x.deinit();
                m.b_mat.deinit();
            },
            .cuda => |*c| {
                allocator.free(c.h_y);
                allocator.free(c.h_x);
                c.b_y.deinit();
                c.b_x.deinit();
                c.b_mat.deinit();
            },
        }
        self.* = undefined;
    }

    pub fn spmvShifted(self: *GpuDenseSymv, sigma: f64, x: []const f64, y: []f64) (metal.Error || cuda.Error)!void {
        switch (self.backend) {
            .metal => |*m| {
                const xs = m.b_x.slice(f32);
                for (x, 0..) |v, i| xs[i] = @floatCast(v);
                var diag: metal.Diag = .{};
                try m.ctx.denseSymvBuf(m.b_mat, m.b_x, m.b_y, self.dim, sigma, &diag);
                const ys = m.b_y.slice(f32);
                for (y, 0..) |*dst, i| dst.* = @floatCast(ys[i]);
            },
            .cuda => |*c| {
                for (x, 0..) |v, i| c.h_x[i] = @floatCast(v);
                var diag: cuda.Diag = .{};
                try c.ctx.makeCurrent(&diag);
                try c.ctx.uploadBytes(c.b_x, std.mem.sliceAsBytes(c.h_x), &diag);
                try c.ctx.denseSymvBuf(c.b_mat, c.b_x, c.b_y, self.dim, sigma, &diag);
                try c.ctx.downloadBytes(std.mem.sliceAsBytes(c.h_y), c.b_y, &diag);
                try c.ctx.sync(&diag);
                for (y, 0..) |*dst, i| dst.* = @floatCast(c.h_y[i]);
            },
        }
    }
};

pub const LanczosOptions = struct {
    /// Number of lowest non-trivial eigenpairs requested.
    n_modes: usize,
    /// Optional positive shift `sigma` for `(H + sigma * I)^{-1}`.
    /// If `<= 0`, defaults to `1e-3 * max(1.0, mean_diag)`.
    shift: f64 = 0.0,
    /// Relative residual convergence tolerance for `||H v - lambda v|| / max(1, |lambda|)`.
    tol: f64 = 1e-9,
    /// Maximum Krylov subspace dimension per restart.
    max_krylov: usize = 0,
    /// Maximum number of thick restarts.
    max_restarts: usize = 12,
    /// Maximum PCG iterations per shift-invert solve.
    cg_max_iter: usize = 2500,
    /// PCG relative residual tolerance.
    cg_tol: f64 = 1e-12,
    /// Optional Metal GPU SpMV accelerator for PCG iterations (FP32 matvec with FP64 outer Krylov).
    gpu_spmv: ?*GpuSpMv = null,
    /// Optional Metal GPU dense symmetric matvec accelerator for pfANM Lanczos.
    gpu_dense: ?*GpuDenseSymv = null,
};

/// Compute the lowest `opts.n_modes` non-trivial eigenpairs of a symmetric PSD
/// sparse matrix `h` orthogonal to an orthonormal null-space basis `null_basis`
/// (`n_null * h.n`, e.g., 6 Eckart rigid-body modes for ANM/RTB or 1 constant
/// vector for GNM).
///
/// Uses Shift-Invert Lanczos applied to `M = P_perp (H + sigma I)^{-1} P_perp`
/// with full DGKS reorthogonalization, projected Jacobi-PCG linear solves,
/// thick restarts, and final Rayleigh-Ritz extraction on `H` itself to remove
/// any shift bias.
pub fn lanczosLowestModes(
    allocator: Allocator,
    h: *const SparseSym,
    null_basis: []const f64,
    n_null: usize,
    opts: LanczosOptions,
) Error!EigenResult {
    const n = h.n;
    if (n_null > 0 and null_basis.len != n_null * n) return error.DimensionMismatch;
    if (n <= n_null) return error.InvalidParameter;
    const n_eff = n - n_null;
    const k_want = @min(opts.n_modes, n_eff);
    if (k_want == 0) return error.InvalidParameter;

    const has_gpu_matvec = opts.gpu_spmv != null or opts.gpu_dense != null;
    const eff_cg_tol = if (has_gpu_matvec) @max(opts.cg_tol, 2e-5) else opts.cg_tol;

    const mean_d = @max(h.meanDiag(), 1e-12);
    const sigma = if (opts.shift > 0.0) opts.shift else 1e-3 * mean_d;

    const m_default = @max(2 * k_want + 18, 42);
    const m = @min(if (opts.max_krylov > k_want) opts.max_krylov else m_default, n_eff);

    // Preconditioner inverse diagonal: 1 / (diag(H) + sigma).
    const inv_diag = try allocator.alloc(f64, n);
    defer allocator.free(inv_diag);
    for (0..n) |i| {
        const d = h.diag[i] + sigma;
        inv_diag[i] = if (@abs(d) > 1e-15) 1.0 / d else 1.0;
    }

    // Lanczos basis V (m * n) and scratch vectors.
    const v_basis = try allocator.alloc(f64, m * n);
    defer allocator.free(v_basis);
    const w = try allocator.alloc(f64, n);
    defer allocator.free(w);
    const hv = try allocator.alloc(f64, n);
    defer allocator.free(hv);

    // PCG workspace.
    const cg_r = try allocator.alloc(f64, n);
    defer allocator.free(cg_r);
    const cg_z = try allocator.alloc(f64, n);
    defer allocator.free(cg_z);
    const cg_p = try allocator.alloc(f64, n);
    defer allocator.free(cg_p);
    const cg_ap = try allocator.alloc(f64, n);
    defer allocator.free(cg_ap);

    // Small projected matrix T (m x m) for thick-restart Rayleigh-Ritz on M.
    const t_mat = try allocator.alloc(f64, m * m);
    defer allocator.free(t_mat);
    const ritz_vecs = try allocator.alloc(f64, m * n);
    defer allocator.free(ritz_vecs);

    // Deterministic starting vector orthogonal to null_basis.
    var prng = std.Random.DefaultPrng.init(0x5EED_CAFE_1234_5678);
    const rng = prng.random();
    {
        const v0 = v_basis[0..n];
        for (v0) |*x| x.* = rng.float(f64) - 0.5;
        projectOutBasis(v0, null_basis, n_null, n);
        const nrm = norm2(v0);
        if (nrm < 1e-14) return error.InvalidParameter;
        scaleInPlace(v0, 1.0 / nrm);
    }

    const r_keep = @min(k_want + 6, if (m > 2) m - 2 else m);
    var start_j: usize = 0;
    var restart: usize = 0;
    var alpha_keep = try allocator.alloc(f64, r_keep);
    defer allocator.free(alpha_keep);
    var beta_keep = try allocator.alloc(f64, r_keep);
    defer allocator.free(beta_keep);

    var best_vals = try allocator.alloc(f64, k_want);
    errdefer allocator.free(best_vals);
    var best_vecs = try allocator.alloc(f64, k_want * n);
    errdefer allocator.free(best_vecs);
    @memset(best_vals, 0.0);
    @memset(best_vecs, 0.0);

    const h_norm = @max(h.frobeniusNorm(), 1.0);

    while (restart <= opts.max_restarts) : (restart += 1) {
        @memset(t_mat, 0.0);
        if (start_j > 0) {
            // Thick-restart arrow structure from previous Ritz values.
            for (0..start_j) |i| {
                t_mat[i * m + i] = alpha_keep[i];
                t_mat[i * m + start_j] = beta_keep[i];
                t_mat[start_j * m + i] = beta_keep[i];
            }
        }

        var actual_m: usize = m;
        var j: usize = start_j;
        while (j < m) : (j += 1) {
            const vj = v_basis[j * n .. (j + 1) * n];

            // Shift-invert apply: w = P_perp (H + sigma I)^{-1} P_perp vj
            try solveShiftedPcg(
                h,
                sigma,
                inv_diag,
                null_basis,
                n_null,
                vj,
                w,
                cg_r,
                cg_z,
                cg_p,
                cg_ap,
                eff_cg_tol,
                opts.cg_max_iter,
                opts.gpu_spmv,
                opts.gpu_dense,
            );
            projectOutBasis(w, null_basis, n_null, n);

            // Reorthogonalize w against all V[0..j+1] (DGKS double CGS) and extract T column.
            for (0..j + 1) |i| {
                const vi = v_basis[i * n .. (i + 1) * n];
                const proj = dot(vi, w);
                t_mat[i * m + j] = proj;
                t_mat[j * m + i] = proj;
                axpy(w, -proj, vi);
            }
            // Second pass cleans roundoff orthogonality loss.
            for (0..j + 1) |i| {
                const vi = v_basis[i * n .. (i + 1) * n];
                const corr = dot(vi, w);
                axpy(w, -corr, vi);
                if (i == j) t_mat[j * m + j] += corr;
            }
            projectOutBasis(w, null_basis, n_null, n);

            const beta = norm2(w);
            if (j + 1 < m) {
                if (beta < 1e-13 * @max(1.0, norm2(v_basis[0..n]))) {
                    // Check if we hit an invariant subspace; try a fresh orthogonal vector.
                    if (j + 1 >= k_want) {
                        actual_m = j + 1;
                        break;
                    }
                    for (w) |*x| x.* = rng.float(f64) - 0.5;
                    projectOutBasis(w, null_basis, n_null, n);
                    projectOutBasis(w, v_basis, j + 1, n);
                    const rnrm = norm2(w);
                    if (rnrm < 1e-13) {
                        actual_m = j + 1;
                        break;
                    }
                    scaleInPlace(w, 1.0 / rnrm);
                    @memcpy(v_basis[(j + 1) * n .. (j + 2) * n], w);
                } else {
                    t_mat[j * m + (j + 1)] = beta;
                    t_mat[(j + 1) * m + j] = beta;
                    const vnext = v_basis[(j + 1) * n .. (j + 2) * n];
                    for (vnext, w) |*dst, src| dst.* = src / beta;
                }
            } else {
                // Save residual vector for thick restart.
                if (beta > 1e-15) {
                    scaleInPlace(w, 1.0 / beta);
                }
            }
        }

        // Pack compact actual_m x actual_m submatrix of T.
        const t_sub = try allocator.alloc(f64, actual_m * actual_m);
        defer allocator.free(t_sub);
        for (0..actual_m) |row| {
            @memcpy(t_sub[row * actual_m .. (row + 1) * actual_m], t_mat[row * m .. row * m + actual_m]);
        }

        var t_eig = try eigh(allocator, t_sub, actual_m);
        defer t_eig.deinit();

        // Largest eigenvalues mu of M = (H + sigma I)^{-1} correspond to lowest lambda of H.
        // Reverse ordering so index 0 is largest mu (lowest lambda).
        const n_ritz = actual_m;
        for (0..n_ritz) |idx| {
            const src_mode = actual_m - 1 - idx;
            const coeff = t_eig.mode(src_mode);
            const rvec = ritz_vecs[idx * n .. (idx + 1) * n];
            @memset(rvec, 0.0);
            for (0..actual_m) |col| {
                axpy(rvec, coeff[col], v_basis[col * n .. (col + 1) * n]);
            }
            projectOutBasis(rvec, null_basis, n_null, n);
            const rnrm = norm2(rvec);
            if (rnrm > 1e-15) scaleInPlace(rvec, 1.0 / rnrm);
        }

        // Exact Rayleigh-Ritz on H over the top r_eval Ritz vectors to remove shift bias.
        const r_eval = @min(k_want + 4, n_ritz);
        const hr = try allocator.alloc(f64, r_eval * r_eval);
        defer allocator.free(hr);
        @memset(hr, 0.0);

        for (0..r_eval) |a_idx| {
            const va = ritz_vecs[a_idx * n .. (a_idx + 1) * n];
            h.spmv(va, hv);
            for (a_idx..r_eval) |b_idx| {
                const vb = ritz_vecs[b_idx * n .. (b_idx + 1) * n];
                const val = dot(vb, hv);
                hr[a_idx * r_eval + b_idx] = val;
                hr[b_idx * r_eval + a_idx] = val;
            }
        }

        var h_eig = try eigh(allocator, hr, r_eval);
        defer h_eig.deinit();

        var max_res: f64 = 0.0;
        for (0..k_want) |mode_i| {
            const coeff = h_eig.mode(mode_i);
            const out_v = best_vecs[mode_i * n .. (mode_i + 1) * n];
            @memset(out_v, 0.0);
            for (0..r_eval) |c_idx| {
                axpy(out_v, coeff[c_idx], ritz_vecs[c_idx * n .. (c_idx + 1) * n]);
            }
            projectOutBasis(out_v, null_basis, n_null, n);
            const vnrm = norm2(out_v);
            if (vnrm > 1e-15) scaleInPlace(out_v, 1.0 / vnrm);
            canonicalizeSign(out_v);

            h.spmv(out_v, hv);
            const lam = dot(out_v, hv);
            best_vals[mode_i] = lam;

            var res_sq: f64 = 0.0;
            for (0..n) |i| {
                const diff = hv[i] - lam * out_v[i];
                res_sq += diff * diff;
            }
            const res = @sqrt(res_sq) / @max(@abs(lam), h_norm * 1e-4);
            if (res > max_res) max_res = res;
        }

        if (max_res <= opts.tol or actual_m < m or restart == opts.max_restarts) {
            break;
        }

        // Prepare thick restart keeping the top `keep` Ritz vectors of M.
        const keep = @min(r_keep, actual_m - 1);
        const last_row = actual_m - 1;
        const beta_last = norm2(w);
        for (0..keep) |idx| {
            const src_mode = actual_m - 1 - idx;
            alpha_keep[idx] = t_eig.values[src_mode];
            beta_keep[idx] = beta_last * t_eig.mode(src_mode)[last_row];
            @memcpy(v_basis[idx * n .. (idx + 1) * n], ritz_vecs[idx * n .. (idx + 1) * n]);
        }
        const w_slot = v_basis[keep * n .. (keep + 1) * n];
        @memcpy(w_slot, w);
        projectOutBasis(w_slot, null_basis, n_null, n);
        projectOutBasis(w_slot, v_basis, keep, n);
        const wnrm = norm2(w_slot);
        if (wnrm > 1e-14) {
            scaleInPlace(w_slot, 1.0 / wnrm);
        } else {
            break;
        }
        start_j = keep;
    }

    // Final sort ascending by exact Rayleigh quotient and orthonormal polish.
    const order = try allocator.alloc(usize, k_want);
    defer allocator.free(order);
    for (order, 0..) |*idx, i| idx.* = i;
    const S = struct {
        vals: []const f64,
        pub fn lt(ctx: @This(), a: usize, b: usize) bool {
            return ctx.vals[a] < ctx.vals[b];
        }
    };
    std.mem.sort(usize, order, S{ .vals = best_vals }, S.lt);

    const out_vals = try allocator.alloc(f64, k_want);
    errdefer allocator.free(out_vals);
    const out_vecs = try allocator.alloc(f64, k_want * n);
    errdefer allocator.free(out_vecs);

    for (order, 0..) |src, dst| {
        out_vals[dst] = best_vals[src];
        @memcpy(out_vecs[dst * n .. (dst + 1) * n], best_vecs[src * n .. (src + 1) * n]);
    }
    _ = orthonormalizeRows(out_vecs, k_want, n, 1e-12);
    for (0..k_want) |i| {
        const vi = out_vecs[i * n .. (i + 1) * n];
        canonicalizeSign(vi);
        h.spmv(vi, hv);
        out_vals[i] = dot(vi, hv);
    }

    allocator.free(best_vals);
    allocator.free(best_vecs);

    return .{
        .allocator = allocator,
        .dim = n,
        .n_modes = k_want,
        .values = out_vals,
        .vectors = out_vecs,
    };
}

/// Jacobi-preconditioned Conjugate Gradient solver for `(H + sigma * I) x = b`
/// with Eckart rigid-body projection keeping iterates strictly in `null_basis^perp`.
fn solveShiftedPcg(
    h: *const SparseSym,
    sigma: f64,
    inv_diag: []const f64,
    null_basis: []const f64,
    n_null: usize,
    b: []const f64,
    x: []f64,
    r: []f64,
    z: []f64,
    p: []f64,
    ap: []f64,
    tol: f64,
    max_iter: usize,
    gpu_spmv: ?*GpuSpMv,
    gpu_dense: ?*GpuDenseSymv,
) Error!void {
    const n = h.n;
    @memset(x, 0.0);
    @memcpy(r, b);
    projectOutBasis(r, null_basis, n_null, n);

    const b_norm = norm2(r);
    if (b_norm < 1e-15) return;

    for (0..n) |i| z[i] = inv_diag[i] * r[i];
    projectOutBasis(z, null_basis, n_null, n);
    @memcpy(p, z);
    var rz_old = dot(r, z);

    const abs_tol = tol * b_norm;
    for (0..max_iter) |_| {
        if (gpu_dense) |gd| {
            gd.spmvShifted(sigma, p, ap) catch h.spmvShifted(sigma, p, ap);
        } else if (gpu_spmv) |gs| {
            gs.spmvShifted(sigma, p, ap) catch h.spmvShifted(sigma, p, ap);
        } else {
            h.spmvShifted(sigma, p, ap);
        }
        projectOutBasis(ap, null_basis, n_null, n);
        const pap = dot(p, ap);
        if (pap <= 1e-30) break;

        const alpha = rz_old / pap;
        axpy(x, alpha, p);
        axpy(r, -alpha, ap);

        const r_norm = norm2(r);
        if (r_norm <= abs_tol) break;

        for (0..n) |i| z[i] = inv_diag[i] * r[i];
        projectOutBasis(z, null_basis, n_null, n);
        const rz_new = dot(r, z);
        if (@abs(rz_old) <= 1e-30) break;

        const beta = rz_new / rz_old;
        for (0..n) |i| p[i] = z[i] + beta * p[i];
        rz_old = rz_new;
    }
    projectOutBasis(x, null_basis, n_null, n);
}

// ============================================================================
// Unit Tests
// ============================================================================

test "eigh solves known symmetric matrices including degenerate eigenvalues" {
    const alloc = std.testing.allocator;

    // 1x1 edge case
    var r1 = try eigh(alloc, &[_]f64{3.5}, 1);
    defer r1.deinit();
    try std.testing.expectApproxEqAbs(@as(f64, 3.5), r1.values[0], 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), r1.mode(0)[0], 1e-14);

    // 4x4 symmetric matrix with repeated eigenvalue 2.0
    const mat = [_]f64{
        4,  1, -2, 2,
        1,  2, 0,  1,
        -2, 0, 3,  -2,
        2,  1, -2, -1,
    };
    var eig = try eigh(alloc, &mat, 4);
    defer eig.deinit();

    // Check residual ||A v - lambda v|| and orthonormality
    for (0..4) |m| {
        const v = eig.mode(m);
        const lam = eig.values[m];
        var av: [4]f64 = undefined;
        for (0..4) |i| {
            var s: f64 = 0;
            for (0..4) |j| s += mat[i * 4 + j] * v[j];
            av[i] = s;
        }
        var err_sq: f64 = 0;
        for (0..4) |i| {
            const d = av[i] - lam * v[i];
            err_sq += d * d;
        }
        try std.testing.expect(@sqrt(err_sq) < 1e-12);

        for (0..4) |m2| {
            const expected: f64 = if (m == m2) 1.0 else 0.0;
            try std.testing.expectApproxEqAbs(expected, dot(v, eig.mode(m2)), 1e-12);
        }
    }
    // Check sorted ascending
    for (0..3) |i| try std.testing.expect(eig.values[i] <= eig.values[i + 1]);
}

test "SparseSym deduplicates triplets and matches dense SpMV" {
    const alloc = std.testing.allocator;
    const triplets = [_]Triplet{
        .{ .row = 0, .col = 0, .val = 1.0 },
        .{ .row = 0, .col = 0, .val = 1.5 }, // duplicate summed -> 2.5
        .{ .row = 0, .col = 1, .val = -1.0 },
        .{ .row = 1, .col = 0, .val = -1.0 },
        .{ .row = 1, .col = 1, .val = 2.0 },
        .{ .row = 1, .col = 2, .val = -1.0 },
        .{ .row = 2, .col = 1, .val = -1.0 },
        .{ .row = 2, .col = 2, .val = 1.0 },
    };
    var sp = try SparseSym.fromTriplets(alloc, 3, &triplets);
    defer sp.deinit();

    try std.testing.expectApproxEqAbs(@as(f64, 2.5), sp.diag[0], 1e-14);
    const x = [_]f64{ 1.0, 2.0, -3.0 };
    var y: [3]f64 = undefined;
    sp.spmv(&x, &y);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), y[0], 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, 6.0), y[1], 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, -5.0), y[2], 1e-14);
}

test "lanczosLowestModes matches dense eigh on 1D chain Laplacian with null mode" {
    const alloc = std.testing.allocator;
    const n: usize = 32;
    var triplets: std.ArrayList(Triplet) = .empty;
    defer triplets.deinit(alloc);
    for (0..n) |i| {
        var d: f64 = 0.0;
        if (i > 0) {
            try triplets.append(alloc, .{ .row = i, .col = i - 1, .val = -1.0 });
            d += 1.0;
        }
        if (i + 1 < n) {
            try triplets.append(alloc, .{ .row = i, .col = i + 1, .val = -1.0 });
            d += 1.0;
        }
        try triplets.append(alloc, .{ .row = i, .col = i, .val = d });
    }
    var sp = try SparseSym.fromTriplets(alloc, n, triplets.items);
    defer sp.deinit();

    const dense = try sp.toDense(alloc);
    defer alloc.free(dense);
    var d_eig = try eigh(alloc, dense, n);
    defer d_eig.deinit();

    // Null basis: constant vector 1/sqrt(n).
    const null_b = try alloc.alloc(f64, n);
    defer alloc.free(null_b);
    for (null_b) |*x| x.* = 1.0 / @sqrt(@as(f64, @floatFromInt(n)));

    var l_eig = try lanczosLowestModes(alloc, &sp, null_b, 1, .{ .n_modes = 8 });
    defer l_eig.deinit();

    for (0..8) |k| {
        try std.testing.expectApproxEqAbs(d_eig.values[k + 1], l_eig.values[k], 1e-8);
        const ov = @abs(dot(d_eig.mode(k + 1), l_eig.mode(k)));
        try std.testing.expect(ov > 0.999999);
    }
}
