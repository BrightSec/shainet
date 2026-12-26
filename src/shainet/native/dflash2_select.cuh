#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace dflash2 {

constexpr int k = 16, rank = 256, tile = 2048, max_shortlist = 20;
constexpr unsigned mask = 0xffffffffu;

struct Candidate {
    unsigned key;
    int id;
};

// Monotone float keys let SM80+ use native warp reductions. Reserve zero
// below -inf for padding, rank NaNs first and treat both zeros as equal.
__device__ __forceinline__ unsigned key(float x) {
    if (isnan(x)) return mask;
    if (x == 0.0f) return 0x80000000u;
    unsigned bits = __float_as_uint(x);
    return bits ^ ((bits >> 31) ? mask : 0x80000000u);
}

// Target verification skips all non-finite values, unlike the draft walk.
__device__ __forceinline__ unsigned finite_key(float x) {
    const unsigned bits = __float_as_uint(x);
    const unsigned magnitude = bits & 0x7fffffffu;
    if (magnitude >= 0x7f800000u) return 0;
    if (!magnitude) return 0x80000000u;
    return bits ^ ((bits >> 31) ? mask : 0x80000000u);
}

__device__ __forceinline__ unsigned warp_max(unsigned value) {
#if __CUDA_ARCH__ >= 800
    return __reduce_max_sync(mask, value);
#else
    for (int d = 16; d; d >>= 1) value = max(value, __shfl_xor_sync(mask, value, d));
    return value;
#endif
}

__device__ __forceinline__ int warp_min(int value) {
#if __CUDA_ARCH__ >= 800
    return __reduce_min_sync(mask, value);
#else
    for (int d = 16; d; d >>= 1) value = min(value, __shfl_xor_sync(mask, value, d));
    return value;
#endif
}

template<int N>
__device__ __forceinline__ Candidate warp_top(Candidate (&items)[N], int count) {
    const int lane = threadIdx.x % 32;
    Candidate result = {};
    #pragma unroll 1
    for (int i = 0; i < count; ++i) {
        unsigned best = 0;
        #pragma unroll
        for (int j = 0; j < N; ++j) best = max(best, items[j].key);
        best = warp_max(best);
        int id = 0x7fffffff;
        #pragma unroll
        for (int j = 0; j < N; ++j)
            if (items[j].key == best) id = min(id, items[j].id);
        id = warp_min(id);
        if (lane == i) result = {best, id};
        #pragma unroll
        for (int j = 0; j < N; ++j)
            if (items[j].id == id) items[j].key = 0;
    }
    return result;
}

// Each discarded entry already has count better competitors in its tile.
// The draft always selects 16; verification can request up to 20 per row.
template<bool Verify, int N = 8>
__global__ void tile_top(const float* logits, const Candidate* lists, Candidate* dst, int width,
                         int requested = k, float* out = nullptr, int vocab = 0) {
    constexpr int capacity = Verify ? max_shortlist : k;
    const int count = Verify ? requested : k;
    __shared__ Candidate partial[8 * capacity];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    Candidate items[N];
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const int id = blockIdx.x * (N * 256) + tid + j * 256;
        const int offset = blockIdx.y * width + id;
        if (id >= width) items[j] = {};
        else if (lists) items[j] = lists[offset];
        else items[j] = {Verify ? finite_key(logits[offset]) : key(logits[offset]), id};
    }
    const Candidate local = warp_top(items, count);
    if (lane < capacity) partial[warp * capacity + lane] = local;
    __syncthreads();
    if (warp == 0) {
        Candidate merge[capacity / 4];
        #pragma unroll
        for (int j = 0; j < capacity / 4; ++j) merge[j] = partial[tid + j * 32];
        const Candidate best = warp_top(merge, count);
        if (lane < count) {
            const int index = (blockIdx.y * gridDim.x + blockIdx.x) * count + lane;
            if (Verify && out) {
                out[index] = best.key ? logits[blockIdx.y * vocab + best.id] : -CUDART_INF_F;
                reinterpret_cast<int*>(out + gridDim.y * count)[index] = best.key ? best.id : 0;
            } else {
                dst[index] = best;
            }
        }
    }
}

__device__ __forceinline__ float transition(const float* logits, const float* hidden,
                                             const __nv_bfloat16* pred, const __nv_bfloat16* succ,
                                             int row, int from, int id, int vocab) {
    const int lane = threadIdx.x % 32;
    float dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < rank; j += 32) {
        const int col = j + lane;
        const float p = __bfloat162float(pred[from * rank + col]);
        const float s = __bfloat162float(succ[id * rank + col]);
        dot = fmaf(p * hidden[row * rank + col], s, dot);
    }
    for (int d = 16; d; d >>= 1) dot += __shfl_down_sync(mask, dot, d);
    return logits[row * vocab + id] + dot;
}

// Pack the candidate IDs followed by one score vector for the anchor
// and one for each possible predecessor at each subsequent position.
// This lets the host sample the whole conditional path in one readback.
__global__ void transitions(const float* logits, const float* hidden, const __nv_bfloat16* pred,
                            const __nv_bfloat16* succ, const Candidate* candidates, int* out,
                            int anchor, int vocab, int rows) {
    const int vector = blockIdx.x, row = (vector + k - 1) / k;
    const int from = vector ? candidates[vector - 1].id : anchor;
    const int warp = threadIdx.x / 32;
    const int id = candidates[row * k + warp].id;
    const float score = transition(logits, hidden, pred, succ, row, from, id, vocab);
    if (threadIdx.x % 32 == 0) {
        if (vector == row * k) out[row * k + warp] = id;
        out[(rows + vector) * k + warp] = __float_as_int(score);
    }
}

// One warp per candidate. Only the chosen predecessor crosses row boundaries.
template<bool Adaptive>
__global__ void walk(const float* logits, const float* hidden, const __nv_bfloat16* pred,
                     const __nv_bfloat16* succ, const Candidate* candidates, int* out,
                     int anchor, int vocab, int rows) {
    __shared__ float scores[k];
    __shared__ int ids[k], previous;
    float mass = 1.0f;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    for (int row = 0; row < rows; ++row) {
        const int from = row == 0 ? anchor : previous;
        const int id = candidates[row * k + warp].id;
        const float value = transition(logits, hidden, pred, succ, row, from, id, vocab);
        if (lane == 0) {
            ids[warp] = id;
            scores[warp] = value;
        }
        __syncthreads();
        if (warp == 0) {
            const unsigned score = lane < k ? key(scores[lane]) : 0;
            const unsigned best = warp_max(score);
            const int first = __ffs(__ballot_sync(mask, score == best)) - 1;
            if (lane == 0) previous = out[row] = ids[first];
            if (Adaptive && row < 2) {
                // Inverse probability of the chosen transition within the
                // shortlist. The product estimates whether row two will be used.
                float sum = lane < k ? __expf(scores[lane] - scores[first]) : 0.0f;
                for (int d = k / 2; d; d >>= 1) sum += __shfl_down_sync(mask, sum, d);
                if (!lane) {
                    mass *= sum;
                    if (row == 1) out[3] = mass > 2.0f ? 1 : 3;
                }
            }
        }
        __syncthreads();
    }
}

} // namespace dflash2

extern "C" int dflash2_shortlist(const float* logits, void* scratch, float* out,
                                 int vocab, int rows, int count) {
    using namespace dflash2;
    if (!logits || !scratch || !out || rows < 1 || rows > 8 || vocab < 20 || vocab > 248320 ||
        count < 1 || count > max_shortlist) return 0;
    const int tiles = (vocab + tile - 1) / tile;
    auto lists = static_cast<Candidate*>(scratch);
    tile_top<true><<<dim3(tiles, rows), 256>>>(logits, nullptr, lists, vocab, count,
                                               tiles == 1 ? out : nullptr, vocab);
    if (cudaGetLastError() != cudaSuccess) return 0;
    if (tiles == 1) return 1;
    // 122 lists of 20 candidates fit in one 256-thread block with 10 items per thread.
    tile_top<true, 10><<<dim3(1, rows), 256>>>(logits, lists, nullptr, tiles * count, count, out, vocab);
    return cudaGetLastError() == cudaSuccess;
}

template<bool Adaptive, bool Sample = false>
static int dflash2_select_impl(const float* logits, const float* hidden, const void* pred,
                               const void* succ, void* scratch, int* out, int anchor,
                               int vocab, int rows) {
    using namespace dflash2;
    if (!logits || !hidden || !pred || !succ || !scratch || !out || rows < 1 || rows > 7 ||
        vocab < k || vocab > 248320 || anchor < 0 || anchor >= vocab) return 0;
    const int tiles = (vocab + tile - 1) / tile;
    auto lists = static_cast<Candidate*>(scratch);
    tile_top<false><<<dim3(tiles, rows), 256>>>(logits, nullptr, lists, vocab);
    if (cudaGetLastError() != cudaSuccess) return 0;
    if (tiles > 1) {
        auto merged = lists + rows * tiles * k;
        tile_top<false><<<dim3(1, rows), 256>>>(nullptr, lists, merged, tiles * k);
        if (cudaGetLastError() != cudaSuccess) return 0;
        lists = merged;
    }
    auto p = static_cast<const __nv_bfloat16*>(pred);
    auto s = static_cast<const __nv_bfloat16*>(succ);
    if (Sample)
        transitions<<<1 + (rows - 1) * k, k * 32>>>(logits, hidden, p, s, lists, out, anchor, vocab, rows);
    else
        walk<Adaptive><<<1, k * 32>>>(logits, hidden, p, s, lists, out, anchor, vocab, rows);
    return cudaGetLastError() == cudaSuccess;
}

extern "C" int dflash2_scores(const float* logits, const float* hidden, const void* pred,
                              const void* succ, void* scratch, int* out, int anchor, int vocab, int rows) {
    return dflash2_select_impl<false, true>(logits, hidden, pred, succ, scratch, out, anchor, vocab, rows);
}

extern "C" int dflash2_select(const float* logits, const float* hidden, const void* pred,
                              const void* succ, void* scratch, int* out, int anchor, int vocab, int rows) {
    return dflash2_select_impl<false>(logits, hidden, pred, succ, scratch, out, anchor, vocab, rows);
}

// Three draft IDs followed by the count to verify. Never extend the fixed-output ABI.
extern "C" int dflash2_select_adaptive(const float* logits, const float* hidden, const void* pred,
                                       const void* succ, void* scratch, int* out, int anchor, int vocab, int rows) {
    return rows == 3 && dflash2_select_impl<true>(logits, hidden, pred, succ, scratch, out, anchor, vocab, rows);
}
