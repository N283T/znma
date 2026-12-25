// Normal Mode Analysis (ANM / pfANM Hessian, dense SYMV, sparse CSR SpMV, DCCM) CUDA kernels.
// Ported 1:1 from src/shaders/nma.metal.

struct HessianParams {
    unsigned int n;
    float cutoff_sq;
    float gamma;
    unsigned int pfanm;
};

struct SymvParams {
    unsigned int dim;
    float sigma;
};

struct SpMvParams {
    unsigned int n;
    float sigma;
};

struct DccmParams {
    unsigned int n;
    unsigned int k;
    unsigned int dof;
    unsigned int dim;
};

static __device__ __forceinline__ void kahan_add(float &sum, float &comp, float val) {
    float y = val - comp;
    float t = sum + y;
    comp = (t - sum) - y;
    sum = t;
}

static __device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

extern "C" __global__ void pfanm_hessian(
    const float4 *__restrict__ coords,
    float        *__restrict__ hessian,
    HessianParams p
) {
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
    const unsigned int n = p.n;
    if (i >= n || j >= n || i == j) return;

    const unsigned long long dim = 3ull * (unsigned long long)n;
    const unsigned long long bi = 3ull * (unsigned long long)i;
    const unsigned long long bj = 3ull * (unsigned long long)j;

    const float4 ci = coords[i];
    const float4 cj = coords[j];
    const float dx = cj.x - ci.x;
    const float dy = cj.y - ci.y;
    const float dz = cj.z - ci.z;
    const float r2 = dx * dx + dy * dy + dz * dz;

    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f;
    float s11 = 0.0f, s12 = 0.0f, s22 = 0.0f;

    if (r2 > 1e-12f && (p.cutoff_sq <= 0.0f || r2 <= p.cutoff_sq)) {
        const float w = (p.pfanm != 0u) ? (p.gamma / (r2 * r2)) : (p.gamma / r2);
        s00 = -w * dx * dx;
        s01 = -w * dx * dy;
        s02 = -w * dx * dz;
        s11 = -w * dy * dy;
        s12 = -w * dy * dz;
        s22 = -w * dz * dz;
    }

    const unsigned long long r0 = (bi + 0ull) * dim + bj;
    const unsigned long long r1 = (bi + 1ull) * dim + bj;
    const unsigned long long r2_idx = (bi + 2ull) * dim + bj;

    hessian[r0 + 0ull] = s00;
    hessian[r0 + 1ull] = s01;
    hessian[r0 + 2ull] = s02;
    hessian[r1 + 0ull] = s01;
    hessian[r1 + 1ull] = s11;
    hessian[r1 + 2ull] = s12;
    hessian[r2_idx + 0ull] = s02;
    hessian[r2_idx + 1ull] = s12;
    hessian[r2_idx + 2ull] = s22;
}

extern "C" __global__ void pfanm_hessian_diag(
    const float4 *__restrict__ coords,
    float        *__restrict__ hessian,
    HessianParams p
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int n = p.n;
    if (i >= n) return;

    const float4 pi = coords[i];
    float s00 = 0.0f, c00 = 0.0f;
    float s01 = 0.0f, c01 = 0.0f;
    float s02 = 0.0f, c02 = 0.0f;
    float s11 = 0.0f, c11 = 0.0f;
    float s12 = 0.0f, c12 = 0.0f;
    float s22 = 0.0f, c22 = 0.0f;

    for (unsigned int j = 0u; j < n; ++j) {
        if (j == i) continue;
        const float4 pj = coords[j];
        const float dx = pj.x - pi.x;
        const float dy = pj.y - pi.y;
        const float dz = pj.z - pi.z;
        const float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > 1e-12f && (p.cutoff_sq <= 0.0f || r2 <= p.cutoff_sq)) {
            const float w = (p.pfanm != 0u) ? (p.gamma / (r2 * r2)) : (p.gamma / r2);
            kahan_add(s00, c00, w * dx * dx);
            kahan_add(s01, c01, w * dx * dy);
            kahan_add(s02, c02, w * dx * dz);
            kahan_add(s11, c11, w * dy * dy);
            kahan_add(s12, c12, w * dy * dz);
            kahan_add(s22, c22, w * dz * dz);
        }
    }

    const unsigned long long dim = 3ull * (unsigned long long)n;
    const unsigned long long bi = 3ull * (unsigned long long)i;
    const unsigned long long r0 = (bi + 0ull) * dim + bi;
    const unsigned long long r1 = (bi + 1ull) * dim + bi;
    const unsigned long long r2_idx = (bi + 2ull) * dim + bi;

    hessian[r0 + 0ull] = s00 - c00;
    hessian[r0 + 1ull] = s01 - c01;
    hessian[r0 + 2ull] = s02 - c02;
    hessian[r1 + 0ull] = s01 - c01;
    hessian[r1 + 1ull] = s11 - c11;
    hessian[r1 + 2ull] = s12 - c12;
    hessian[r2_idx + 0ull] = s02 - c02;
    hessian[r2_idx + 1ull] = s12 - c12;
    hessian[r2_idx + 2ull] = s22 - c22;
}

extern "C" __global__ void dense_symv(
    const float *__restrict__ mat,
    const float *__restrict__ x,
    float       *__restrict__ y,
    SymvParams p
) {
    const unsigned int TILE = 256u;
    const unsigned int ROWS_PER_TG = 8u;
    __shared__ float x_tile[256];

    const unsigned int tid = threadIdx.x;
    const unsigned int sgid = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int row = blockIdx.x * ROWS_PER_TG + sgid;
    const unsigned int dim = p.dim;
    const bool active = row < dim;
    const unsigned long long row_off = active ? ((unsigned long long)row * (unsigned long long)dim) : 0ull;

    float sum = 0.0f;
    float comp = 0.0f;

    for (unsigned int base = 0u; base < dim; base += TILE) {
        const unsigned int x_idx = base + tid;
        x_tile[tid] = (x_idx < dim) ? x[x_idx] : 0.0f;
        __syncthreads();

        if (active) {
            const unsigned int rem = dim - base;
            const unsigned int limit = (rem < TILE) ? rem : TILE;
            for (unsigned int k = lane; k < limit; k += 32u) {
                kahan_add(sum, comp, mat[row_off + base + k] * x_tile[k]);
            }
        }
        __syncthreads();
    }

    if (active) {
        const float w_sum = warp_sum(sum);
        const float w_comp = warp_sum(comp);
        if (lane == 0u) {
            const float row_sum = w_sum - w_comp;
            y[row] = (p.sigma != 0.0f) ? (p.sigma * x[row] + row_sum) : row_sum;
        }
    }
}

extern "C" __global__ void csr_spmv(
    const unsigned int *__restrict__ row_ptr,
    const unsigned int *__restrict__ col_idx,
    const float        *__restrict__ values,
    const float        *__restrict__ x,
    float              *__restrict__ y,
    SpMvParams p
) {
    const unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= p.n) return;
    const unsigned int start = row_ptr[r];
    const unsigned int end = row_ptr[r + 1u];
    float sum = (p.sigma != 0.0f) ? (p.sigma * x[r]) : 0.0f;
    float comp = 0.0f;
    for (unsigned int k = start; k < end; ++k) {
        kahan_add(sum, comp, values[k] * x[col_idx[k]]);
    }
    y[r] = sum;
}

extern "C" __global__ void csr_spmv_simd(
    const unsigned int *__restrict__ row_ptr,
    const unsigned int *__restrict__ col_idx,
    const float        *__restrict__ values,
    const float        *__restrict__ x,
    float              *__restrict__ y,
    SpMvParams p
) {
    const unsigned int ROWS_PER_TG = 8u;
    const unsigned int tid = threadIdx.x;
    const unsigned int sgid = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int r = blockIdx.x * ROWS_PER_TG + sgid;
    if (r >= p.n) return;

    const unsigned int start = row_ptr[r];
    const unsigned int end = row_ptr[r + 1u];
    float sum = 0.0f;
    float comp = 0.0f;
    for (unsigned int k = start + lane; k < end; k += 32u) {
        kahan_add(sum, comp, values[k] * x[col_idx[k]]);
    }
    const float w_sum = warp_sum(sum);
    const float w_comp = warp_sum(comp);
    if (lane == 0u) {
        const float row_sum = w_sum - w_comp;
        y[r] = (p.sigma != 0.0f) ? (p.sigma * x[r] + row_sum) : row_sum;
    }
}

extern "C" __global__ void dccm_accum(
    const float *__restrict__ modes,
    const float *__restrict__ weights,
    float       *__restrict__ cov,
    DccmParams p
) {
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
    const unsigned int n = p.n;
    if (i >= n || j >= n || j < i) return;

    float sum = 0.0f;
    float comp = 0.0f;
    const unsigned int k = p.k;
    const unsigned long long dim = p.dim;

    if (p.dof == 1u) {
        for (unsigned int m = 0u; m < k; ++m) {
            const unsigned long long base = (unsigned long long)m * dim;
            kahan_add(sum, comp, weights[m] * modes[base + i] * modes[base + j]);
        }
    } else {
        const unsigned long long bi = 3ull * (unsigned long long)i;
        const unsigned long long bj = 3ull * (unsigned long long)j;
        for (unsigned int m = 0u; m < k; ++m) {
            const unsigned long long base = (unsigned long long)m * dim;
            const float dot3 =
                modes[base + bi + 0ull] * modes[base + bj + 0ull] +
                modes[base + bi + 1ull] * modes[base + bj + 1ull] +
                modes[base + bi + 2ull] * modes[base + bj + 2ull];
            kahan_add(sum, comp, weights[m] * dot3);
        }
    }

    const float total = sum - comp;
    cov[(unsigned long long)i * (unsigned long long)n + j] = total;
    if (i != j) {
        cov[(unsigned long long)j * (unsigned long long)n + i] = total;
    }
}
