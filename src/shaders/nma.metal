#include <metal_stdlib>
using namespace metal;

struct HessianParams {
    uint n;
    float cutoff_sq; // 0.0 = all pairs (no hard cutoff)
    float gamma;
    uint pfanm;      // 1 = pfANM (gamma / r^4 prefactor), 0 = ANM (gamma / r^2)
};

struct SymvParams {
    uint dim;
    float sigma;
};

struct SpMvParams {
    uint n;
    float sigma;
};

struct DccmParams {
    uint n;
    uint k;
    uint dof; // 1 for GNM, 3 for ANM/pfANM/RTB
    uint dim; // n * dof
};

inline void kahan_add(thread float &sum, thread float &comp, float val) {
    float y = val - comp;
    float t = sum + y;
    comp = (t - sum) - y;
    sum = t;
}

/// Parallel O(N^2) off-diagonal 3x3 block construction for ANM / pfANM Hessians.
/// Each thread handles one node pair (i, j) with i != j and writes the 3x3
/// block H_{ij} = -w * (dr outer dr) into row-major H of size (3N) x (3N).
/// Diagonal blocks H_{ii} are filled by `pfanm_hessian_diag`.
kernel void pfanm_hessian(
    device const float4 *coords [[buffer(0)]],
    device float *hessian [[buffer(1)]],
    constant HessianParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint j = gid.x;
    uint i = gid.y;
    uint n = p.n;
    if (i >= n || j >= n || i == j) return;

    uint dim = 3u * n;
    uint bi = 3u * i;
    uint bj = 3u * j;

    float3 dr = coords[j].xyz - coords[i].xyz;
    float r2 = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;

    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f;
    float s11 = 0.0f, s12 = 0.0f, s22 = 0.0f;

    if (r2 > 1e-12f && (p.cutoff_sq <= 0.0f || r2 <= p.cutoff_sq)) {
        float w = (p.pfanm != 0u) ? (p.gamma / (r2 * r2)) : (p.gamma / r2);
        s00 = -w * dr.x * dr.x;
        s01 = -w * dr.x * dr.y;
        s02 = -w * dr.x * dr.z;
        s11 = -w * dr.y * dr.y;
        s12 = -w * dr.y * dr.z;
        s22 = -w * dr.z * dr.z;
    }

    uint r0 = (bi + 0u) * dim + bj;
    uint r1 = (bi + 1u) * dim + bj;
    uint r2_idx = (bi + 2u) * dim + bj;

    hessian[r0 + 0u] = s00;
    hessian[r0 + 1u] = s01;
    hessian[r0 + 2u] = s02;
    hessian[r1 + 0u] = s01;
    hessian[r1 + 1u] = s11;
    hessian[r1 + 2u] = s12;
    hessian[r2_idx + 0u] = s02;
    hessian[r2_idx + 1u] = s12;
    hessian[r2_idx + 2u] = s22;
}

/// Diagonal 3x3 blocks H_{ii} = sum_{j != i} w_ij * (dr outer dr) using Kahan
/// compensated summation so row sums cancel tightly in FP32.
kernel void pfanm_hessian_diag(
    device const float4 *coords [[buffer(0)]],
    device float *hessian [[buffer(1)]],
    constant HessianParams &p [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    uint n = p.n;
    if (i >= n) return;

    float3 pi = coords[i].xyz;
    float s00 = 0.0f, c00 = 0.0f;
    float s01 = 0.0f, c01 = 0.0f;
    float s02 = 0.0f, c02 = 0.0f;
    float s11 = 0.0f, c11 = 0.0f;
    float s12 = 0.0f, c12 = 0.0f;
    float s22 = 0.0f, c22 = 0.0f;

    for (uint j = 0u; j < n; ++j) {
        if (j == i) continue;
        float3 dr = coords[j].xyz - pi;
        float r2 = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
        if (r2 > 1e-12f && (p.cutoff_sq <= 0.0f || r2 <= p.cutoff_sq)) {
            float w = (p.pfanm != 0u) ? (p.gamma / (r2 * r2)) : (p.gamma / r2);
            kahan_add(s00, c00, w * dr.x * dr.x);
            kahan_add(s01, c01, w * dr.x * dr.y);
            kahan_add(s02, c02, w * dr.x * dr.z);
            kahan_add(s11, c11, w * dr.y * dr.y);
            kahan_add(s12, c12, w * dr.y * dr.z);
            kahan_add(s22, c22, w * dr.z * dr.z);
        }
    }

    uint dim = 3u * n;
    uint bi = 3u * i;
    uint r0 = (bi + 0u) * dim + bi;
    uint r1 = (bi + 1u) * dim + bi;
    uint r2_idx = (bi + 2u) * dim + bi;

    hessian[r0 + 0u] = s00 - c00;
    hessian[r0 + 1u] = s01 - c01;
    hessian[r0 + 2u] = s02 - c02;
    hessian[r1 + 0u] = s01 - c01;
    hessian[r1 + 1u] = s11 - c11;
    hessian[r1 + 2u] = s12 - c12;
    hessian[r2_idx + 0u] = s02 - c02;
    hessian[r2_idx + 1u] = s12 - c12;
    hessian[r2_idx + 2u] = s22 - c22;
}

/// Tiled dense symmetric matrix-vector multiply: y = (H + sigma * I) * x.
/// Uses 8 simdgroups (256 threads) per threadgroup, one simdgroup per row,
/// with threadgroup-tiled `x` and coalesced row reads of `H`, plus Kahan
/// accumulation per lane reduced with `simd_sum`.
kernel void dense_symv(
    device const float *mat [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant SymvParams &p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint TILE = 256u;
    constexpr uint ROWS_PER_TG = 8u;
    threadgroup float x_tile[TILE];

    uint row = tgid * ROWS_PER_TG + sgid;
    uint dim = p.dim;
    bool active = row < dim;
    uint row_off = active ? (row * dim) : 0u;

    float sum = 0.0f;
    float comp = 0.0f;

    for (uint base = 0u; base < dim; base += TILE) {
        uint x_idx = base + tid;
        x_tile[tid] = (x_idx < dim) ? x[x_idx] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            uint limit = min(TILE, dim - base);
            for (uint k = lane; k < limit; k += 32u) {
                kahan_add(sum, comp, mat[row_off + base + k] * x_tile[k]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        float row_sum = simd_sum(sum) - simd_sum(comp);
        if (lane == 0u) {
            y[row] = (p.sigma != 0.0f) ? (p.sigma * x[row] + row_sum) : row_sum;
        }
    }
}

/// Sparse CSR matrix-vector multiply (1 thread per row, best for short rows such
/// as GNM with ~15 nonzeros/row): y = (A + sigma * I) * x.
kernel void csr_spmv(
    device const uint *row_ptr [[buffer(0)]],
    device const uint *col_idx [[buffer(1)]],
    device const float *values [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant SpMvParams &p [[buffer(5)]],
    uint r [[thread_position_in_grid]])
{
    if (r >= p.n) return;
    uint start = row_ptr[r];
    uint end = row_ptr[r + 1u];
    float sum = (p.sigma != 0.0f) ? (p.sigma * x[r]) : 0.0f;
    float comp = 0.0f;
    for (uint k = start; k < end; ++k) {
        kahan_add(sum, comp, values[k] * x[col_idx[k]]);
    }
    y[r] = sum;
}

/// Sparse CSR matrix-vector multiply (1 simdgroup of 32 threads per row, best
/// for denser ANM rows with >= ~24 nonzeros/row): y = (A + sigma * I) * x.
kernel void csr_spmv_simd(
    device const uint *row_ptr [[buffer(0)]],
    device const uint *col_idx [[buffer(1)]],
    device const float *values [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant SpMvParams &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint ROWS_PER_TG = 8u;
    uint r = tgid * ROWS_PER_TG + sgid;
    if (r >= p.n) return;

    uint start = row_ptr[r];
    uint end = row_ptr[r + 1u];
    float sum = 0.0f;
    float comp = 0.0f;
    for (uint k = start + lane; k < end; k += 32u) {
        kahan_add(sum, comp, values[k] * x[col_idx[k]]);
    }
    float row_sum = simd_sum(sum) - simd_sum(comp);
    if (lane == 0u) {
        y[r] = (p.sigma != 0.0f) ? (p.sigma * x[r] + row_sum) : row_sum;
    }
}

/// Parallel N x N raw covariance accumulation for Dynamic Cross-Correlation
/// Matrix (DCCM): cov[i, j] = sum_m weights[m] * dot(v_{m,i}, v_{m,j}).
/// Computes the upper triangle j >= i and mirrors into the lower triangle.
/// Normalization by sqrt(cov[i,i] * cov[j,j]) is performed on CPU in FP64 so
/// the diagonal is exact 1.0 and values are cleanly clamped to [-1, 1].
kernel void dccm_accum(
    device const float *modes [[buffer(0)]],
    device const float *weights [[buffer(1)]],
    device float *cov [[buffer(2)]],
    constant DccmParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint j = gid.x;
    uint i = gid.y;
    uint n = p.n;
    if (i >= n || j >= n || j < i) return;

    float sum = 0.0f;
    float comp = 0.0f;
    uint k = p.k;
    uint dim = p.dim;

    if (p.dof == 1u) {
        for (uint m = 0u; m < k; ++m) {
            uint base = m * dim;
            float val = weights[m] * modes[base + i] * modes[base + j];
            kahan_add(sum, comp, val);
        }
    } else {
        uint bi = 3u * i;
        uint bj = 3u * j;
        for (uint m = 0u; m < k; ++m) {
            uint base = m * dim;
            float dot3 =
                modes[base + bi + 0u] * modes[base + bj + 0u] +
                modes[base + bi + 1u] * modes[base + bj + 1u] +
                modes[base + bi + 2u] * modes[base + bj + 2u];
            kahan_add(sum, comp, weights[m] * dot3);
        }
    }

    float total = sum - comp;
    cov[i * n + j] = total;
    if (i != j) {
        cov[j * n + i] = total;
    }
}
