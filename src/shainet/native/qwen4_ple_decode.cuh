#pragma once

// Match Qwen4Stack#stream_norm and #ple_forward: reduce in column order
// in double, round each inverse and gate to float before applying it.
namespace shainet_ple {
constexpr int MaxDim = 2048;

// The Qwen4 IQ4_NL table has eight bigram and eight trigram heads. For
// mapped RAM the small lookup plan fits in the launch arguments. With
// mmap backing, only the selected compressed rows are staged by the host.
struct Lookup {
    int tokens[10], eos;
    uint64_t multiplier[3], offset[16], size[16];
};

template<bool Mapped>
__global__ void lookup(const unsigned char* table, float* emb, Lookup plan) {
    const int h = blockIdx.x % 16, r = blockIdx.x / 16;
    uint64_t row = blockIdx.x;
    if (Mapped) {
        const int a = plan.tokens[r + 2], b = plan.tokens[r + 1], c = plan.tokens[r];
        const int prev = b < 0 ? plan.eos : b;
        const int older = prev == plan.eos || c < 0 ? plan.eos : c;
        uint64_t mixed = a * plan.multiplier[0] ^ prev * plan.multiplier[1];
        if (h >= 8) mixed ^= older * plan.multiplier[2];
        row = plan.offset[h] + mixed % plan.size[h];
    }
    const int tid = threadIdx.x;
    const unsigned char* block = table + row * 72 + (tid / 32) * 18;
    const float d = __half2float(*reinterpret_cast<const __half*>(block));
    const int q = block[2 + (tid & 15)] >> ((tid & 16) ? 4 : 0);
    emb[blockIdx.x * 128 + tid] = d * iq4nl_val(q & 15);
}

__device__ inline double ordered_sum(const double* terms, int d) {
    double sum = 0.0;
    for (int i = 0; i < d; ++i) sum += terms[i];
    return sum;
}

__global__ void inject(const float* key, const float* value, const float* res, float* gated,
                       float* normalized, const float* nk, const float* nq, const float* nc,
                       int hc, int d, float eps) {
    __shared__ double terms[2][MaxDim];
    __shared__ float inv[2], gate;
    const int tid = threadIdx.x, rs = blockIdx.x, base = rs * d, gamma = (rs % hc) * d;
    for (int i = tid; i < d; i += blockDim.x) {
        double k = key[base + i], q = res[base + i];
        terms[0][i] = k * k;
        terms[1][i] = q * q;
    }
    __syncthreads();
    if (tid < 2) inv[tid] = (float)(1.0 / sqrt(ordered_sum(terms[tid], d) / d + eps));
    __syncthreads();
    for (int i = tid; i < d; i += blockDim.x) {
        const float k = key[base + i] * inv[0] * nk[gamma + i];
        const float q = res[base + i] * inv[1] * nq[gamma + i];
        terms[0][i] = (double)k * q;
    }
    __syncthreads();
    if (!tid) {
        const double sc = ordered_sum(terms[0], d) * (1.0 / sqrt((double)d));
        const double sign = sc > 0 ? 1.0 : (sc < 0 ? -1.0 : 0.0);
        gate = (float)(1.0 / (1.0 + exp(-sign * sqrt(fmax(fabs(sc), 1.e-6)))));
    }
    __syncthreads();
    for (int i = tid; i < d; i += blockDim.x) {
        float v = value[(rs / hc) * d + i] * gate;
        gated[base + i] = v;
        terms[0][i] = (double)v * v;
    }
    __syncthreads();
    if (!tid) inv[0] = (float)(1.0 / sqrt(ordered_sum(terms[0], d) / d + eps));
    __syncthreads();
    for (int i = tid; i < d; i += blockDim.x)
        normalized[base + i] = gated[base + i] * inv[0] * nc[gamma + i];
}

__global__ void convolve(const float* padded, const float* cw, const float* gated, float* res,
                         int width, int kernel, int dilation) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (c >= width) return;
    float acc = 0.f;
    for (int k = 0; k < kernel; ++k)
        acc = __fadd_rn(acc, __fmul_rn(cw[c * kernel + k], padded[(r + k * dilation) * width + c]));
    const float sigmoid = (float)(1.0 / (1.0 + exp(-(double)acc)));
    const int i = r * width + c;
    res[i] += __fadd_rn(gated[i], __fmul_rn(acc, sigmoid));
}

// Each thread owns one channel, so a forward shift is safe even for keep=1.
__global__ void commit(float* padded, int keep, int history, int width) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    for (int i = 0; i < history; ++i) padded[i * width + c] = padded[(i + keep) * width + c];
}
} // namespace shainet_ple

extern "C" int qwen4_ple_iq4(const unsigned char* table, float* emb, int rows, const int* tokens,
                              int prefix, int eos, const uint64_t* multiplier, const uint64_t* offset,
                              const uint64_t* size, uint64_t bytes) {
    using namespace shainet_ple;
    if (rows < 1 || rows > 8 || prefix < 0 || prefix > 2) return 0;
    Lookup plan = {};
    if (tokens) {
        plan.eos = eos;
        for (int i = 0; i < 2 - prefix; ++i) plan.tokens[i] = eos;
        for (int i = 0; i < prefix + rows; ++i) plan.tokens[2 - prefix + i] = tokens[i];
        for (int i = 0; i < 3; ++i) plan.multiplier[i] = multiplier[i];
        for (int i = 0; i < 16; ++i) {
            if (!size[i] || offset[i] >= bytes / 72 || size[i] > bytes / 72 - offset[i]) return 0;
            plan.offset[i] = offset[i];
            plan.size[i] = size[i];
        }
        lookup<true><<<rows * 16, 128>>>(table, emb, plan);
    } else {
        lookup<false><<<rows * 16, 128>>>(table, emb, plan);
    }
    return cudaGetLastError() == cudaSuccess;
}

extern "C" int qwen4_ple_ordered(const float* key, const float* value, float* res, float* gated,
                                  float* padded, const float* nk, const float* nq, const float* nc,
                                  const float* cw, int rows, int hc, int d, int kernel, int dilation, float eps) {
    if (rows < 1 || rows > 8 || hc < 1 || d < 1 || d > shainet_ple::MaxDim || kernel <= 1 || dilation < 1) return 0;
    const int width = hc * d, history = (kernel - 1) * dilation;
    shainet_ple::inject<<<rows * hc, 256>>>(key, value, res, gated, padded + history * width, nk, nq, nc, hc, d, eps);
    if (cudaGetLastError() != cudaSuccess) return 0;
    shainet_ple::convolve<<<dim3((width + 255) / 256, rows), 256>>>(padded, cw, gated, res, width, kernel, dilation);
    return cudaGetLastError() == cudaSuccess;
}

extern "C" int qwen4_ple_commit(float* padded, int keep, int history, int width) {
    if (keep < 1 || keep > 8 || history < 1 || width < 1) return 0;
    shainet_ple::commit<<<(width + 255) / 256, 256>>>(padded, keep, history, width);
    return cudaGetLastError() == cudaSuccess;
}
