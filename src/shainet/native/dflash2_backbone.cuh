// RadixArk Qwen4-35B-A3B DFlash2. Include once, outside extern "C".
#ifndef SHAINET_DFLASH2_BACKBONE_CUH
#define SHAINET_DFLASH2_BACKBONE_CUH

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <climits>
#include <cstdint>

namespace shainet_dflash2 {

using BF = __nv_bfloat16;
constexpr int Layers = 5, Width = 2048, Features = 10240, Intermediate = 6144;
constexpr int Block = 8, Window = 2048, MaxRows = 256, Rank = 256;
constexpr int Dim = 128, Heads = Width / Dim, KVHeads = 2, KV = KVHeads * Dim;
constexpr int Group = 16, Groups = Width / Group, Coeffs = 4 * Groups;
constexpr int Plane = Window * KV;

// Lexicographic safetensors order: selector (3 tensors), fc, hidden_norm,
// five identical sets of layer weights, then the final RMSNorm.
enum LayerIndex {
    AttnBase, AttnKernel, InputNorm, Down, Gate, Up, MlpBase, MlpKernel,
    PostNorm, KNorm, KProj, OProj, QNorm, QProj, VProj, LayerStride
};
constexpr int FirstLayer = 5, FinalNorm = FirstLayer + Layers * LayerStride;

struct CommitScratch {
    BF taps[MaxRows * Features], context[MaxRows * Width];
    BF k[MaxRows * KV], v[MaxRows * KV];
    float2 angles[MaxRows * Dim / 2];
};

struct PredictScratch {
    BF residual[Block * Width], norm[Block * Width], input[Block * Width];
    BF delta[Block * Coeffs], projected[Block * Width], attention[Block * Width];
    BF q[Block * Width], k[Block * KV], v[Block * KV];
    BF gate[Block * Intermediate], up[Block * Intermediate], selector[(Block - 1) * Rank];
    float2 angles[Block * Dim / 2];
    float query[Block * Width], key[Block * KV], value[Block * KV];
    int position;
};

constexpr size_t DataBytes = 8u << 20, BlasBytes = 24u << 20;
static_assert(sizeof(CommitScratch) <= DataBytes && sizeof(PredictScratch) <= DataBytes,
              "DFlash2 scratch overlaps cuBLAS workspace");

inline const BF* bf(const void* p) { return static_cast<const BF*>(p); }

// Borrow a default-stream, host-pointer-mode handle with its standard workspace.
// Reset the workspace even on a failed projection: scratch belongs to the caller.
struct Blas {
    cublasHandle_t handle;
    bool ready;

    Blas(void* raw, void* scratch) : handle(static_cast<cublasHandle_t>(raw)) {
        cudaStream_t stream;
        cublasPointerMode_t mode;
        ready = handle && scratch && (reinterpret_cast<uintptr_t>(scratch) & 255) == 0 &&
                cublasGetStream(handle, &stream) == CUBLAS_STATUS_SUCCESS && !stream &&
                cublasGetPointerMode(handle, &mode) == CUBLAS_STATUS_SUCCESS &&
                mode == CUBLAS_POINTER_MODE_HOST &&
                cublasSetWorkspace(handle, static_cast<char*>(scratch) + DataBytes, BlasBytes)
                    == CUBLAS_STATUS_SUCCESS;
    }

    ~Blas() {
        if (ready) cublasSetStream(handle, nullptr);
    }

    // W[out, in] and X[rows, in] are row major. Compute (X W^T)^T.
    bool linear(const void* w, const BF* x, BF* y, int rows, int in, int out) const {
        const float one = 1.f, zero = 0.f;
        return cudaGetLastError() == cudaSuccess &&
               cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in,
                            &one, w, CUDA_R_16BF, in, x, CUDA_R_16BF, in,
                            &zero, y, CUDA_R_16BF, out, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
    }
};

__device__ inline float fp(BF x) { return __bfloat162float(x); }
__device__ inline BF round_bf(float x) { return __float2bfloat16_rn(x); }

template<bool Max = false>
__device__ inline float warp_reduce(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        float y = __shfl_xor_sync(0xffffffffu, x, d);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}

template<bool Max = false>
__device__ inline float block_reduce(float x) {
    __shared__ float sums[32];
    int lane = threadIdx.x & 31;
    x = warp_reduce<Max>(x);
    if (!lane) sums[threadIdx.x / 32] = x;
    __syncthreads();
    x = lane < blockDim.x / 32 ? sums[lane] : (Max ? -CUDART_INF_F : 0.f);
    return warp_reduce<Max>(x);
}

__global__ void pack(const float* x, BF* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = round_bf(x[i]);
}

// Coefficients for both sides are projected once from the normalized input.
// Tap 1 never reaches into a previous block, even when pos is nonzero.
template<int Side>
__device__ inline BF convolve(const BF* x, const BF* base, const BF* delta,
                              int row, int col) {
    const int i = row * Width + col;
    base += Side * 2 * Width + col;
    delta += row * Coeffs + Side * 2 * Groups + col / Group;
    float y = (fp(base[0]) + fp(delta[0])) * fp(x[i]);
    if (row) y += (fp(base[Width]) + fp(delta[Groups])) * fp(x[i - Width]);
    return round_bf(y);
}

__global__ void prepare(const BF* x, const BF* base, const BF* delta, BF* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = convolve<0>(x, base, delta, i / Width, i % Width);
}

// Fold output convolution and residual addition into the next RMSNorm.
template<bool Finish>
__global__ void normalize(const BF* x, const BF* weight, BF* out,
                          BF* residual = nullptr, const BF* base = nullptr,
                          const BF* delta = nullptr) {
    constexpr int Threads = 256;
    int row = blockIdx.x;
    float values[Width / Threads], sum = 0.f;
    #pragma unroll
    for (int j = 0; j < Width / Threads; ++j) {
        int col = threadIdx.x + j * Threads, i = row * Width + col;
        float v;
        if (Finish) {
            v = fp(residual[i]) + fp(convolve<1>(x, base, delta, row, col));
            residual[i] = round_bf(v);
        } else {
            v = fp(x[i]);
        }
        values[j] = v;
        sum += v * v;
    }
    float scale = rsqrtf(block_reduce(sum) / Width + 1.e-6f);
    #pragma unroll
    for (int j = 0; j < Width / Threads; ++j) {
        int col = threadIdx.x + j * Threads;
        out[row * Width + col] = round_bf(values[j] * scale * fp(weight[col]));
    }
}

__global__ void rotary_table(float2* table, int start, int* position = nullptr) {
    const int i = threadIdx.x;
    if (position && !blockIdx.x && !i) *position = start;
    const float freq = 1.f / powf(10000000.f, i * (2.f / Dim));
    float s, c;
    sincosf(float(start + blockIdx.x) * freq, &s, &c);
    table[blockIdx.x * (Dim / 2) + i] = make_float2(c, s);
}

// A warp owns a full head. Commit scatters into the ring, whereas speculative
// K/V always land in linear, private scratch alongside the rotated queries.
template<bool Commit>
__global__ void rotate(const BF* k, const BF* v, const BF* kn, const float2* table,
                       float* key, float* value, int start, const BF* q = nullptr,
                       const BF* qn = nullptr, float* query = nullptr) {
    int row = blockIdx.y, head = blockIdx.x, lane = threadIdx.x;
    bool is_k = head < KVHeads;
    int slot = Commit ? (start + row) % Window : row;
    int src = row * KV + head * Dim, dst = slot * KV + head * Dim;
    int qi = row * Width + (head - KVHeads) * Dim;
    const BF* x = is_k ? k + src : q + qi;
    const BF* norm = is_k ? kn : qn;
    float* out = is_k ? key + dst : query + qi;
    float a[4], ss = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = lane + 32 * j;
        a[j] = fp(x[i]);
        ss += a[j] * a[j];
        if (is_k) value[dst + i] = fp(v[src + i]);
    }
    float scale = rsqrtf(warp_reduce(ss) / Dim + 1.e-6f);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int i = lane + 32 * j;
        float2 cs = table[row * (Dim / 2) + i];
        float lo = fp(round_bf(a[j] * scale * fp(norm[i])));
        float hi = fp(round_bf(a[j + 2] * scale * fp(norm[i + Dim / 2])));
        out[i] = fp(round_bf(lo * cs.x - hi * cs.y));
        out[i + Dim / 2] = fp(round_bf(hi * cs.x + lo * cs.y));
    }
}

__device__ inline float4 load_head(const float* ring, const float* draft,
                                   int t, int pos, int offset) {
    const float* p = t < pos ? ring + (t % Window) * KV : draft + (t - pos) * KV;
    return *reinterpret_cast<const float4*>(p + offset);
}

// One block per query head; the 2048-token window includes this query.
// Warp lanes span the head in float4s. Scores never go to global memory.
__global__ void attend(const float* ring, const float* query, const float* key,
                       const float* value, const int* position, BF* out) {
    const int pos = *position;
    __shared__ float scores[Window];
    __shared__ __align__(16) float partial[32][Dim];
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, warps = blockDim.x / 32;
    int end = pos + blockIdx.x / Heads + 1;
    int count = min(end, Window), first = end - count;
    int offset = (blockIdx.x % Heads) / (Heads / KVHeads) * Dim + lane * 4;
    int base = blockIdx.x * Dim;
    float4 q = reinterpret_cast<const float4*>(query + base)[lane];
    float peak = -CUDART_INF_F;
    for (int i = warp; i < count; i += warps) {
        float4 k = load_head(ring, key, first + i, pos, offset);
        float dot = q.x * k.x + q.y * k.y + q.z * k.z + q.w * k.w;
        float score = warp_reduce(dot) * 0.08838834764831844f; // 1/sqrt(128)
        if (!lane) scores[i] = score;
        peak = fmaxf(peak, score);
    }
    peak = block_reduce<true>(peak);
    float mass = 0.f;
    for (int i = tid; i < count; i += blockDim.x) {
        float p = __expf(scores[i] - peak);
        scores[i] = p;
        mass += p;
    }
    float inv = 1.f / block_reduce(mass);
    float4 acc = {};
    for (int i = warp; i < count; i += warps) {
        float4 v = load_head(ring + Plane, value, first + i, pos, offset);
        float p = scores[i];
        acc.x += p * v.x;
        acc.y += p * v.y;
        acc.z += p * v.z;
        acc.w += p * v.w;
    }
    reinterpret_cast<float4*>(partial[warp])[lane] = acc;
    __syncthreads();
    if (tid < Dim) {
        float sum = 0.f;
        for (int w = 0; w < warps; ++w) sum += partial[w][tid];
        out[base + tid] = round_bf(sum * inv);
    }
}

__global__ void swiglu(BF* gate, const BF* up) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = fp(gate[i]);
    gate[i] = round_bf((x / (1.f + __expf(-x))) * fp(up[i]));
}

__global__ void unpack(const BF* norm, const BF* projected, float* hidden, float* selector) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    hidden[i] = fp(norm[Width + i]);
    if (i < (Block - 1) * Rank) selector[i] = fp(projected[i]);
}

} // namespace shainet_dflash2

extern "C" int dflash2_commit(void* blas, const void* const* weights, const float* taps,
                   float* kv, void* scratch, int start, int rows) {
    using namespace shainet_dflash2;
    if (!weights || !weights[3] || !weights[4] || !taps || !kv ||
        rows < 1 || rows > MaxRows || start < 0 || start > INT_MAX - rows) return 0;
    for (int l = 0; l < Layers; ++l) {
        auto w = weights + FirstLayer + l * LayerStride;
        if (!w[KNorm] || !w[KProj] || !w[VProj]) return 0;
    }
    Blas mm(blas, scratch);
    if (!mm.ready) return 0;
    auto s = static_cast<CommitScratch*>(scratch);
    pack<<<rows * Features / 256, 256>>>(taps, s->taps);
    if (!mm.linear(weights[3], s->taps, s->context, rows, Features, Width)) return 0;
    normalize<false><<<rows, 256>>>(s->context, bf(weights[4]), s->context);
    rotary_table<<<rows, Dim / 2>>>(s->angles, start);
    for (int l = 0; l < Layers; ++l) {
        auto w = weights + FirstLayer + l * LayerStride;
        if (!mm.linear(w[KProj], s->context, s->k, rows, Width, KV) ||
            !mm.linear(w[VProj], s->context, s->v, rows, Width, KV)) return 0;
        float* ring = kv + l * 2 * Plane;
        rotate<true><<<dim3(KVHeads, rows), 32>>>(
            s->k, s->v, bf(w[KNorm]), s->angles, ring, ring + Plane, start);
    }
    return cudaGetLastError() == cudaSuccess;
}

namespace shainet_dflash2 {
static bool prediction_inputs(const void* const* weights, const float* emb, const float* kv,
                              float* hidden, float* selector) {
    if (!weights || !weights[0] || !emb || !kv || !hidden || !selector) return false;
    for (int i = FirstLayer; i <= FinalNorm; ++i) if (!weights[i]) return false;
    return true;
}

static int predict(Blas& mm, const void* const* weights, const float* emb, const float* kv,
                   PredictScratch* s, float* hidden, float* selector, int threads, cudaStream_t stream) {
    pack<<<Block * Width / 256, 256, 0, stream>>>(emb, s->residual);
    normalize<false><<<Block, 256, 0, stream>>>(s->residual, bf(weights[FirstLayer + InputNorm]), s->norm);
    for (int l = 0; l < Layers; ++l) {
        auto w = weights + FirstLayer + l * LayerStride;
        if (!mm.linear(w[AttnKernel], s->norm, s->delta, Block, Width, Coeffs)) return 0;
        prepare<<<Block * Width / 256, 256, 0, stream>>>(s->norm, bf(w[AttnBase]), s->delta, s->input);
        if (!mm.linear(w[QProj], s->input, s->q, Block, Width, Width) ||
            !mm.linear(w[KProj], s->input, s->k, Block, Width, KV) ||
            !mm.linear(w[VProj], s->input, s->v, Block, Width, KV)) return 0;
        rotate<false><<<dim3(KVHeads + Heads, Block), 32, 0, stream>>>(
            s->k, s->v, bf(w[KNorm]), s->angles, s->key, s->value, 0,
            s->q, bf(w[QNorm]), s->query);
        attend<<<Block * Heads, threads, 0, stream>>>(kv + l * 2 * Plane, s->query, s->key,
                                                     s->value, &s->position, s->attention);
        if (!mm.linear(w[OProj], s->attention, s->projected, Block, Width, Width)) return 0;
        normalize<true><<<Block, 256, 0, stream>>>(s->projected, bf(w[PostNorm]), s->norm,
                                        s->residual, bf(w[AttnBase]), s->delta);

        if (!mm.linear(w[MlpKernel], s->norm, s->delta, Block, Width, Coeffs)) return 0;
        prepare<<<Block * Width / 256, 256, 0, stream>>>(s->norm, bf(w[MlpBase]), s->delta, s->input);
        if (!mm.linear(w[Gate], s->input, s->gate, Block, Width, Intermediate) ||
            !mm.linear(w[Up], s->input, s->up, Block, Width, Intermediate)) return 0;
        swiglu<<<Block * Intermediate / 256, 256, 0, stream>>>(s->gate, s->up);
        if (!mm.linear(w[Down], s->gate, s->projected, Block, Intermediate, Width)) return 0;
        const BF* next = bf(l + 1 == Layers ? weights[FinalNorm] : w[LayerStride + InputNorm]);
        normalize<true><<<Block, 256, 0, stream>>>(s->projected, next, s->norm, s->residual,
                                        bf(w[MlpBase]), s->delta);
    }
    if (!mm.linear(weights[0], s->norm + Width, s->selector, Block - 1, Width, Rank)) return 0;
    unpack<<<(Block - 1) * Width / 256, 256, 0, stream>>>(s->norm, s->selector, hidden, selector);
    return cudaGetLastError() == cudaSuccess;
}
} // namespace shainet_dflash2

extern "C" int dflash2_predict(void* blas, const void* const* weights, const float* emb,
                    const float* kv, void* scratch, float* hidden, float* selector, int pos) {
    using namespace shainet_dflash2;
    if (pos < 0 || pos > INT_MAX - Block || !prediction_inputs(weights, emb, kv, hidden, selector)) return 0;
    Blas mm(blas, scratch);
    if (!mm.ready) return 0;
    auto s = static_cast<PredictScratch*>(scratch);
    int threads = pos + Block <= 256 ? 128 : pos + Block <= 512 ? 256 :
                  pos + Block <= 1024 ? 512 : 1024;
    rotary_table<<<Block, Dim / 2>>>(s->angles, pos, &s->position);
    return predict(mm, weights, emb, kv, s, hidden, selector, threads, nullptr);
}

extern "C" cudaGraphExec_t dflash2_predict_capture(void* blas, const void* const* weights,
                    const float* emb, const float* kv, void* scratch, float* hidden, float* selector) {
    using namespace shainet_dflash2;
    if (!prediction_inputs(weights, emb, kv, hidden, selector)) return nullptr;
    return shainet_graph::capture([&](cudaStream_t stream) {
        Blas mm(blas, scratch);
        if (!mm.ready) return false;
        // Setting the cuBLAS stream resets its workspace. Rebind our own
        // scratch so the graph never refers to a borrowed handle's pool.
        if (cublasSetStream(mm.handle, stream) != CUBLAS_STATUS_SUCCESS ||
            cublasSetWorkspace(mm.handle, static_cast<char*>(scratch) + DataBytes, BlasBytes)
                != CUBLAS_STATUS_SUCCESS) return false;
        return predict(mm, weights, emb, kv, static_cast<PredictScratch*>(scratch),
                       hidden, selector, 1024, stream) != 0;
    });
}

extern "C" int dflash2_predict_replay(cudaGraphExec_t exec, void* scratch, int pos) {
    using namespace shainet_dflash2;
    if (!exec || !scratch || pos <= 1024 - Block || pos > INT_MAX - Block) return 0;
    auto s = static_cast<PredictScratch*>(scratch);
    // Refresh both dynamic inputs before launching the position-independent graph.
    rotary_table<<<Block, Dim / 2>>>(s->angles, pos, &s->position);
    return cudaGetLastError() == cudaSuccess && shainet_graph_launch(exec);
}

#endif // SHAINET_DFLASH2_BACKBONE_CUH
