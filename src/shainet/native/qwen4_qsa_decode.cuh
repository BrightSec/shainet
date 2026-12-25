#pragma once

extern "C++" {
#include <cub/block/block_scan.cuh>

// Match QSA.norm_rope!: ordered double sum, round to float before NeoX rotation,
// and use the host's double sin/cos (shared across heads and attention layers).
template<bool Pool>
__global__ void qwen4_qsa_norm_kernel(float* q, const float* gamma, const double* angles,
                                      int heads, int dim, int rot, float eps,
                                      const float* raw = nullptr, int pool = 0) {
    __shared__ double squares[256], inv;
    float* x = q + blockIdx.x * dim;
    const int i = threadIdx.x;
    float value = 0.f;
    if (i < dim) {
        if (Pool) {
            const float* src = raw + blockIdx.x * pool * dim + i;
            for (int m = 0; m < pool; ++m) value += src[m * dim];
            value /= pool;
        } else {
            value = x[i];
        }
    }
    const double v = value;
    squares[i] = v * v;
    __syncthreads();
    if (i == 0) {
        double sum = 0.0;
        for (int j = 0; j < dim; ++j) sum += squares[j];
        inv = 1.0 / sqrt(sum / dim + eps);
    }
    __syncthreads();
    // Crystal's Float32 * Float64 rounds the product back to Float32.
    if (i < dim) x[i] = __double2float_rn(v * inv) * gamma[i];
    __syncthreads();
    const int half_dim = rot / 2;
    if (i < half_dim) {
        const double* cs = angles + (blockIdx.x / heads) * rot;
        const double c = cs[i], s = cs[i + half_dim];
        const double a = x[i], b = x[i + half_dim];
        x[i] = (float)(__dmul_rn(a, c) - __dmul_rn(b, s));
        x[i + half_dim] = (float)(__dmul_rn(b, c) + __dmul_rn(a, s));
    }
}

// One CTA per row. Scores are scaled sums of ReLUs, so unsigned float bits
// have the score order. Find the kth score a byte at a time, not a full sort.
__global__ void qwen4_qsa_select_kernel(const float* scores, int* cells, int* counts,
                                        int stride, int start, int pool, int k, int ld) {
    using Scan = cub::BlockScan<int, 256>;
    using PairScan = cub::BlockScan<unsigned long long, 256>;
    __shared__ union {
        Scan::TempStorage digits;
        PairScan::TempStorage ranks;
    } tmp;
    __shared__ int hist[256], remaining;
    __shared__ unsigned threshold;
    const int tid = threadIdx.x, row = blockIdx.x, end = start + row + 1;
    const int visible = end / pool, tail = end % pool;
    scores += (long long)row * stride;
    cells += (long long)row * ld;
    if (tid == 0) {
        threshold = 0;
        remaining = k;
        counts[row] = k * pool + tail;
    }
    __syncthreads();
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        const unsigned prefix = threshold;
        const int rank = remaining;
        __syncthreads();
        for (int j = tid; j < visible; j += 256) {
            const unsigned bits = __float_as_uint(scores[j]);
            if ((bits & mask) == prefix) atomicAdd(&hist[(bits >> shift) & 255], 1);
        }
        __syncthreads();
        const int bin = 255 - tid, freq = hist[bin];
        int above;
        Scan(tmp.digits).ExclusiveSum(freq, above);
        if (above < rank && rank <= above + freq) {
            threshold = prefix | ((unsigned)bin << shift);
            remaining = rank - above;
        }
        mask |= 255u << shift;
        __syncthreads();
    }

    // Stable compaction by block index. Scan (above, equal) packed into
    // two counters; only the earliest `remaining` ties consume output slots.
    const unsigned kth = threshold, ties = remaining;
    unsigned long long base = 0;
    for (int tile = 0; tile < visible; tile += 256) {
        const int j = tile + tid;
        const unsigned bits = j < visible ? __float_as_uint(scores[j]) : 0;
        const bool gt = j < visible && bits > kth, eq = j < visible && bits == kth;
        const unsigned long long flags = ((unsigned long long)gt << 32) | eq;
        unsigned long long offset, total;
        PairScan(tmp.ranks).ExclusiveSum(flags, offset, total);
        offset += base;
        base += total;
        const unsigned equal_before = (unsigned)offset;
        if (gt || (eq && equal_before < ties)) {
            const int dst = (int)(offset >> 32) + min(equal_before, ties);
            for (int m = 0; m < pool; ++m) cells[dst * pool + m] = j * pool + m;
        }
        __syncthreads();
    }
    for (int m = tid; m < tail; m += 256) cells[k * pool + m] = end - 1 - m;
}
} // extern "C++"

// Older builds only accept verify windows. Query before mutating the queries in place.
extern "C" int qwen4_qsa_max_rows() { return 4096; }

extern "C" int qwen4_qsa_norm(float* q, const float* gamma, const double* angles,
                               int rows, int heads, int dim, int rot, float eps) {
    if (rows < 1 || rows > qwen4_qsa_max_rows() || heads <= 0 || dim <= 0 || dim > 256 ||
        rot < 0 || rot > dim || rot % 2) return 0;
    qwen4_qsa_norm_kernel<false><<<rows * heads, 256>>>(q, gamma, angles, heads, dim, rot, eps);
    return cudaGetLastError() == cudaSuccess;
}

extern "C" int qwen4_qsa_pool(const float* raw, float* dst, const float* gamma, const double* angles,
                               int groups, int pool, int dim, int rot, float eps) {
    if (groups < 1 || groups > 8 || pool < 1 || dim <= 0 || dim > 256 ||
        rot < 0 || rot > dim || rot % 2) return 0;
    qwen4_qsa_norm_kernel<true><<<groups, 256>>>(dst, gamma, angles, 1, dim, rot, eps, raw, pool);
    return cudaGetLastError() == cudaSuccess;
}

extern "C" int qwen4_qsa_select(const float* scores, int* cells, int* counts, int stride,
                                 int rows, int start, int pool, int k, int ld) {
    if (rows < 1 || rows > qwen4_qsa_max_rows() || start < 0 || pool < 1 || k < 1 ||
        (start + 1) / pool < k || (start + rows) / pool > stride ||
        ld < (long long)k * pool + pool - 1) return 0;
    qwen4_qsa_select_kernel<<<rows, 256>>>(scores, cells, counts, stride, start, pool, k, ld);
    return cudaGetLastError() == cudaSuccess;
}
