#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace dflash2 {

constexpr int k = 16, rank = 256, tile = 2048;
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
__device__ __forceinline__ void warp_top16(Candidate (&items)[N], Candidate* dst) {
    const int lane = threadIdx.x % 32;
    Candidate result = {};
    #pragma unroll 1
    for (int i = 0; i < k; ++i) {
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
    if (lane < k) dst[lane] = result;
}

// A tile's discarded entries already have 16 better competitors. At maximum
// vocabulary the 122 tile lists fit in one more tile per row (1952 entries).
__global__ void top16(const float* logits, const Candidate* lists, Candidate* dst, int width) {
    __shared__ Candidate partial[8 * k];
    const int tid = threadIdx.x, warp = tid / 32;
    Candidate items[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int id = blockIdx.x * tile + tid + j * 256;
        const int offset = blockIdx.y * width + id;
        if (id >= width) items[j] = {};
        else if (lists) items[j] = lists[offset];
        else items[j] = {key(logits[offset]), id};
    }
    warp_top16(items, partial + warp * k);
    __syncthreads();
    if (warp == 0) {
        Candidate merge[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) merge[j] = partial[tid + j * 32];
        warp_top16(merge, dst + (blockIdx.y * gridDim.x + blockIdx.x) * k);
    }
}

// One warp per candidate. Only the chosen predecessor crosses row boundaries.
__global__ void walk(const float* logits, const float* hidden, const __nv_bfloat16* pred,
                     const __nv_bfloat16* succ, const Candidate* candidates, int* out,
                     int anchor, int vocab, int rows) {
    __shared__ unsigned scores[k];
    __shared__ int ids[k], previous;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    for (int row = 0; row < rows; ++row) {
        const int from = row == 0 ? anchor : previous;
        const int id = candidates[row * k + warp].id;
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < rank; j += 32) {
            const int col = j + lane;
            const float p = __bfloat162float(pred[from * rank + col]);
            const float s = __bfloat162float(succ[id * rank + col]);
            dot = fmaf(p * hidden[row * rank + col], s, dot);
        }
        for (int d = 16; d; d >>= 1) dot += __shfl_down_sync(mask, dot, d);
        if (lane == 0) {
            ids[warp] = id;
            scores[warp] = key(logits[row * vocab + id] + dot);
        }
        __syncthreads();
        if (warp == 0) {
            const unsigned score = lane < k ? scores[lane] : 0;
            const unsigned best = warp_max(score);
            const int first = __ffs(__ballot_sync(mask, score == best)) - 1;
            if (lane == 0) previous = out[row] = ids[first];
        }
        __syncthreads();
    }
}

} // namespace dflash2

extern "C" int dflash2_select(const float* logits, const float* hidden, const void* pred,
                              const void* succ, void* scratch, int* out, int anchor,
                              int vocab, int rows) {
    using namespace dflash2;
    if (!logits || !hidden || !pred || !succ || !scratch || !out || rows < 1 || rows > 7 ||
        vocab < k || vocab > 248320 || anchor < 0 || anchor >= vocab) return 0;
    const int tiles = (vocab + tile - 1) / tile;
    auto lists = static_cast<Candidate*>(scratch);
    top16<<<dim3(tiles, rows), 256>>>(logits, nullptr, lists, vocab);
    if (cudaGetLastError() != cudaSuccess) return 0;
    if (tiles > 1) {
        auto merged = lists + rows * tiles * k;
        top16<<<dim3(1, rows), 256>>>(nullptr, lists, merged, tiles * k);
        if (cudaGetLastError() != cudaSuccess) return 0;
        lists = merged;
    }
    walk<<<1, k * 32>>>(logits, hidden, static_cast<const __nv_bfloat16*>(pred),
                        static_cast<const __nv_bfloat16*>(succ), lists, out, anchor, vocab, rows);
    return cudaGetLastError() == cudaSuccess;
}
