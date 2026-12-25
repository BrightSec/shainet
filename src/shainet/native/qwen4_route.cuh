#pragma once
#include <math_constants.h>

// One warp per row. Use the existing cuBLAS logits, and keep the host router's
// lower-index tie break, ordered double-precision softmax and row-major order.
struct Qwen4ExpertPools {
    unsigned char* device[3];
    const unsigned char* host[3];
    int bytes[3];
    bool reuse;
    bool indirect;
};

using RouteWord = unsigned long long;

// Prefill still builds expert runs on the host. Return only the eight winning
// logits and indices per token, in host order, for the original Float64 softmax.
__global__ void qwen4_prefill_top8_kernel(const float* logits, float* out, int rows, int ne) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    const float* x = logits + row * ne;
    dflash2::Candidate items[8];
    bool invalid = false;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int id = lane + 32 * j;
        const unsigned key = id < ne ? dflash2::finite_key(x[id]) : 0;
        invalid |= id < ne && !key;
        items[j] = {key, id};
    }
    // Preserve the host route for non-finite inputs rather than silently dropping them.
    if (__any_sync(0xffffffffu, invalid)) {
        if (lane == 0) reinterpret_cast<int*>(out)[row * 16] = -1;
        return;
    }
    const auto pick = dflash2::warp_top(items, 8);
    if (lane < 8) {
        reinterpret_cast<int*>(out)[row * 16 + lane] = pick.id;
        out[row * 16 + lane + 8] = x[pick.id];
    }
}

extern "C" int qwen4_prefill_top8(const float* logits, float* out, int rows, int ne) {
    if (rows < 1 || ne < 8 || ne > 256) return 0;
    qwen4_prefill_top8_kernel<<<(rows + 7) / 8, 256>>>(logits, out, rows, ne);
    return cudaGetLastError() == cudaSuccess;
}

__global__ void qwen4_route_kernel(const float* logits, int* meta, RouteWord* state,
                                   int rows, int ne, int slots, Qwen4ExpertPools pools) {
    constexpr unsigned mask = 0xffffffffu;
    const int tid = threadIdx.x, lane = tid % 32, row = tid / 32;
    const int np = rows * 8;
    float* weights = reinterpret_cast<float*>(meta + 2 * np);
    auto ptrs = reinterpret_cast<unsigned char**>(meta + 3 * np);
    int* copies = reinterpret_cast<int*>(ptrs + 3 * np);
    __shared__ int selected[64], slot_of[256], owner[256];
    __shared__ unsigned needed[8];
    __shared__ RouteWord stamp[256];
    if (tid < 8) needed[tid] = 0;
    if (tid < ne) slot_of[tid] = -1;
    __syncthreads();
    if (tid < slots) {
        owner[tid] = (int)state[3 + tid];
        if (owner[tid] < ne) slot_of[owner[tid]] = tid;
        stamp[tid] = state[3 + slots + tid];
    }
    if (row < rows) {
        const float* scores = logits + row * ne;
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int e = lane + 32 * j;
            v[j] = e < ne && !isnan(scores[e]) ? scores[e] : -CUDART_INF_F;
        }
        unsigned used = 0;
        int pick = 0;
        double w = 0.0;
        float peak = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float best = -CUDART_INF_F;
            int id = 256;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int e = lane + 32 * j;
                if (e < ne && !(used & (1u << j)) && (id == 256 || v[j] > best)) {
                    best = v[j];
                    id = e;
                }
            }
            for (int off = 16; off; off >>= 1) {
                const float other = __shfl_xor_sync(mask, best, off);
                const int e = __shfl_xor_sync(mask, id, off);
                if (e != 256 && (id == 256 || other > best || (other == best && e < id))) {
                    best = other;
                    id = e;
                }
            }
            if (lane == id % 32) used |= 1u << (id / 32);
            if (k == 0) peak = best;
            if (lane == k) {
                pick = id;
                selected[row * 8 + k] = id;
                w = exp((double)best - (double)peak);
            }
        }
        double sum = 0.0;
        for (int k = 0; k < 8; ++k) sum += __shfl_sync(mask, w, k);
        if (lane < 8) {
            if (pools.reuse) atomicOr(needed + pick / 32, 1u << (pick % 32));
            const int p = row * 8 + lane;
            meta[p] = row;
            meta[np + p] = p;
            weights[p] = (float)(w / sum);
        }
    }
    __syncthreads();

    // Protect all selections before the first eviction. This also avoids
    // copying a resident expert that happens to occur late in this window.
    if (tid < 32) {
        const RouteWord clock = state[0];
        int ncopy = 0;
        for (int p = 0; p < np; ++p) {
            const int e = selected[p];
            int s = slot_of[e];
            const bool missed = s < 0;
            if (s < 0) {
                RouteWord age = ~0ull;
                int victim = 256;
                for (int j = lane; j < slots; j += 32) {
                    const int id = owner[j];
                    if (pools.reuse && id < ne && (needed[id / 32] & (1u << (id % 32)))) continue;
                    if (stamp[j] < age) {
                        age = stamp[j];
                        victim = j;
                    }
                }
                for (int off = 16; off; off >>= 1) {
                    const RouteWord other = __shfl_xor_sync(mask, age, off);
                    const int j = __shfl_xor_sync(mask, victim, off);
                    if (other < age || (other == age && j < victim)) {
                        age = other;
                        victim = j;
                    }
                }
                s = victim;
                if (lane == 0) {
                    if (owner[s] < ne) slot_of[owner[s]] = -1;
                    owner[s] = e;
                    slot_of[e] = s;
                    copies[1 + ncopy] = (p << 8) | e;
                }
                ++ncopy;
            }
            // A first touch may be a rejected draft. Admit it behind recent
            // hits, but promote it immediately on reuse. At most np <= slots
            // distinct IDs are protected; a victim exists on every miss.
            if (lane == 0) {
                RouteWord now = clock + p + 1;
                const RouteWord probation = 3 * slots;
                if (pools.reuse && missed && now > probation) now -= probation;
                stamp[s] = now;
            }
            if (!pools.indirect && lane < 3) ptrs[np * lane + p] = pools.device[lane] + (long long)s * pools.bytes[lane];
            __syncwarp();
        }
        if (lane == 0) {
            state[0] = clock + np;
            state[1] += np - ncopy;
            state[2] += ncopy;
            copies[0] = ncopy;
        }
    }
    __syncthreads();
    // Borrowed slots are no longer contiguous. The reuse policy protects
    // every selected ID until all three projections have consumed it.
    if (pools.indirect && tid < 3 * np) {
        const int s = slot_of[selected[tid % np]];
        ptrs[tid] = reinterpret_cast<unsigned char*>(state[3 + 2 * slots + 3 * s + tid / np]);
    }
    if (tid < slots) {
        state[3 + tid] = owner[tid];
        state[3 + slots + tid] = stamp[tid];
    }
}

// Read only missing experts through mapped pinned memory. No host round trip
// for the count or addresses. Consumers wait for the fill before taking a slot.
__global__ void qwen4_fill_kernel(int* meta, int np, Qwen4ExpertPools pools) {
    auto ptrs = reinterpret_cast<unsigned char**>(meta + 3 * np);
    const int* copies = reinterpret_cast<const int*>(ptrs + 3 * np);
    const int part = blockIdx.y;
    const int n = pools.bytes[part] / 16;
    for (int j = 0; j < copies[0]; ++j) {
        const int job = copies[j + 1];
        const uint4* src = reinterpret_cast<const uint4*>(pools.host[part]) + (long long)(job & 255) * n;
        uint4* dst = reinterpret_cast<uint4*>(ptrs[part * np + (job >> 8)]);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
            dst[i] = src[i];
    }
}

extern "C" int qwen4_route_available() {
    int dev, uva, mapped;
    return cudaGetDevice(&dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&uva, cudaDevAttrUnifiedAddressing, dev) == cudaSuccess && uva &&
           cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, dev) == cudaSuccess && mapped;
}

static int qwen4_plan(const float* logits, int* meta, RouteWord* state,
                      int rows, int ne, int slots, unsigned char* gate, unsigned char* up,
                      unsigned char* down, const unsigned char* backing, int bg, int bu, int bd,
                      bool reuse, cudaStream_t stream, bool indirect = false) {
    if (rows < 1 || rows > 8 || slots < rows * 8 || slots > ne || ne > 256 ||
        bg <= 0 || bu <= 0 || bd <= 0 || ((bg | bu | bd) & 15) || (!backing && slots < ne)) return 0;
    Qwen4ExpertPools pools = {{gate, up, down}, {backing, nullptr, nullptr}, {bg, bu, bd}, reuse, indirect};
    if (backing) {
        pools.host[1] = backing + (long long)ne * bg;
        pools.host[2] = pools.host[1] + (long long)ne * bu;
    }
    qwen4_route_kernel<<<1, 256, 0, stream>>>(logits, meta, state, rows, ne, slots, pools);
    if (cudaGetLastError() != cudaSuccess) return 0;
    // A smaller grid can still saturate the host link while leaving SMs for
    // the independent shared expert on the default stream.
    if (slots < ne) qwen4_fill_kernel<<<dim3(stream ? 32 : 128, 3), 256, 0, stream>>>(meta, rows * 8, pools);
    return cudaGetLastError() == cudaSuccess;
}

extern "C" int qwen4_route(const float* logits, int* meta, RouteWord* state,
                            int rows, int ne, int slots, unsigned char* gate, unsigned char* up,
                            unsigned char* down, const unsigned char* backing, int bg, int bu, int bd) {
    return qwen4_plan(logits, meta, state, rows, ne, slots, gate, up, down, backing, bg, bu, bd, false, nullptr);
}

extern "C" int qwen4_route_reuse(const float* logits, int* meta, RouteWord* state,
                                  int rows, int ne, int slots, unsigned char* gate, unsigned char* up,
                                  unsigned char* down, const unsigned char* backing, int bg, int bu, int bd,
                                  cudaStream_t stream) {
    return qwen4_plan(logits, meta, state, rows, ne, slots, gate, up, down, backing, bg, bu, bd, true, stream);
}

extern "C" int qwen4_route_slots(const float* logits, int* meta, RouteWord* state,
                                 int rows, int ne, int slots, unsigned char* gate, unsigned char* up,
                                 unsigned char* down, const unsigned char* backing, int bg, int bu, int bd,
                                 cudaStream_t stream) {
    return qwen4_plan(logits, meta, state, rows, ne, slots, gate, up, down, backing, bg, bu, bd, true, stream, true);
}
