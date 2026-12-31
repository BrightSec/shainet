#pragma once

namespace dory {
// GGUF NVFP4 stores four UE4M3 scales followed by 32 bytes. The low
// nibbles in each eight-byte group precede its eight high nibbles.
__device__ __forceinline__ float scale4(unsigned s) {
    if (s == 127) return 0.f;
    int e = (s >> 3) & 15;
    return e ? __uint_as_float(((e + 119) << 23) | ((s & 7) << 20)) : (s & 7) / 1024.f;
}

__device__ __forceinline__ float fp4(unsigned code, float d) {
    int v = (0xc8643210u >> (4 * (code & 7))) & 15;
    return (code & 8 ? -v : v) * d;
}

__device__ __forceinline__ float sum(float v) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) v += __shfl_xor_sync(0xffffffffu, v, i);
    return v;
}

template<int Type>
__device__ __forceinline__ float dense(const unsigned char *w, size_t i) {
    if (Type == 30) return __uint_as_float(unsigned(reinterpret_cast<const unsigned short *>(w)[i]) << 16);
    if (Type == 1) return __half2float(reinterpret_cast<const __half *>(w)[i]);
    return reinterpret_cast<const float *>(w)[i];
}

template<int Type>
__global__ void project(const unsigned char *w, const float *x, float *y, int n, int k, float scale) {
    const int lane = threadIdx.x % 32;
    const int col = blockIdx.x * 8 + threadIdx.x / 32;
    if (col >= n) return;
    x += size_t(blockIdx.y) * k;
    float acc = 0.f;
    if (Type == 40) {
        const unsigned char *row = w + size_t(col) * (k / 64) * 36;
        int j = (lane / 8) * 16 + lane % 8;
        for (int i = 0; i < k; i += 64, row += 36) {
            float d = scale4(row[lane / 8]);
            unsigned pair = row[4 + lane];
            acc += x[i + j] * fp4(pair, d);
            acc += x[i + j + 8] * fp4(pair >> 4, d);
        }
    } else {
        for (int i = lane; i < k; i += 32) acc += x[i] * dense<Type>(w, size_t(col) * k + i);
    }
    acc = sum(acc);
    if (!lane) y[size_t(blockIdx.y) * n + col] = acc * scale;
}

template<int Type>
__global__ void unpack(const unsigned char *w, float *dst, int count, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (Type == 40) {
        if (i >= count / 2) return;
        const unsigned char *block = w + (i / 32) * 36;
        const float d = scale4(block[(i / 8) % 4]);
        unsigned pair = block[4 + i % 32];
        int j = (i / 8) * 16 + i % 8;
        dst[j] = fp4(pair, d) * scale;
        dst[j + 8] = fp4(pair >> 4, d) * scale;
    } else if (i < count) {
        dst[i] = dense<Type>(w, i);
    }
}

template<int Type>
int launch(const unsigned char *w, const float *x, float *y, int m, int n, int k, float scale) {
    if (x) {
        project<Type><<<dim3((n + 7) / 8, m), 256>>>(w, x, y, n, k, scale);
    } else {
        int count = n * k / (Type == 40 ? 2 : 1);
        unpack<Type><<<(count + 255) / 256, 256>>>(w, y, n * k, scale);
    }
    return cudaGetLastError() == cudaSuccess;
}

// Optional column-wise modulation and residual, or squared ReLU for the MLP.
__global__ void transform(float *x, const float *scale, const float *shift, const float *res,
                          const float *mix, int size, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    int j = i % cols;
    float v = x[i];
    if (!scale && !shift && !res) {
        v = fmaxf(0.f, v);
        v *= v;
    } else {
        if (scale) v *= scale[j];
        if (shift) v += shift[j];
        if (res) v += mix ? res[i] * mix[j] : res[i];
    }
    x[i] = v;
}

__global__ void blend(float *state, const float *candidate, const float *logits, const float *bias,
                      const float *alpha, const float *gate, int size, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    int j = i % cols;
    float beta = alpha[j] * gate[j] / (1.f + expf(-logits[i] - bias[j]));
    state[i] += beta * (candidate[i] - state[i]);
}

// One thread owns a channel and its rolling history. Taps are already
// reversed at load time; the first one multiplies the current token.
__global__ void conv(float *out, float *history, const float *weights, const float *v, const float *k,
                     const float *q, int rows, int vd, int kd, int qd, int kernel) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int channels = vd + kd + qd;
    if (col >= channels) return;
    int stride = col < vd ? vd : col < vd + kd ? kd : qd;
    const float *src = col < vd ? v + col : col < vd + kd ? k + (col - vd) : q + (col - vd - kd);
    history += col * (kernel - 1);
    weights += col * kernel;
    for (int t = 0; t < rows; ++t) {
        float val = 0.f;
        for (int j = 0; j < kernel; ++j) {
            int r = t - j;
            val += weights[j] * (r >= 0 ? src[r * stride] : history[kernel - 1 + r]);
        }
        out[t * channels + col] = val / (1.f + expf(-val));
    }
    for (int i = 0; i < kernel - 1; ++i) {
        int r = rows - (kernel - 1) + i;
        history[i] = r >= 0 ? src[r * stride] : history[rows + i];
    }
}

__global__ void normalize(float *mixed, int rows, int channels, int offset, int groups, int sk, int writes) {
    int vec = blockIdx.x * 8 + threadIdx.x / 32;
    int count = groups * (writes + 1);
    if (vec >= count * rows) return;
    float *x = mixed + (vec / count) * channels + offset + (vec % count) * sk;
    float ss = 0.f;
    for (int j = threadIdx.x % 32; j < sk; j += 32) ss += x[j] * x[j];
    float inv = rsqrtf(sum(ss) + 1e-6f);
    for (int j = threadIdx.x % 32; j < sk; j += 32) x[j] *= inv;
}

// A warp owns a value channel. Keep its complete key-axis state in
// registers across the sequence, writing back in the CPU snapshot layout.
__global__ void product(float *dst, float *state, const float *mixed, const float *z, const float *alpha,
                        const float *beta, const float *a, const float *dt, int rows, int heads,
                        int groups, int sk, int sv, int writes) {
    int col = blockIdx.x * 4 + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int inner = heads * sv;
    if (col >= inner) return;
    int h = col / sv, group = h / (heads / groups);
    int kd = groups * sk, stride = writes * inner + (writes + 1) * kd;
    float *s = state + h * sk * sv + col % sv;
    float lo = lane < sk ? s[lane * sv] : 0.f;
    float hi = lane + 32 < sk ? s[(lane + 32) * sv] : 0.f;
    for (int t = 0; t < rows; ++t) {
        float in = alpha[t * heads + h] + dt[h];
        float decay = expf(a[h] * (fmaxf(in, 0.f) + log1pf(expf(-fabsf(in)))));
        lo *= decay;
        hi *= decay;
        const float *v = mixed + t * stride;
        const float *key = v + writes * inner + group * sk;
        for (int j = 0; j < writes; ++j, key += kd) {
            float k0 = lane < sk ? key[lane] : 0.f;
            float k1 = lane + 32 < sk ? key[lane + 32] : 0.f;
            float dot = sum(lo * k0 + hi * k1);
            float delta = (v[j * inner + col] - dot) / (1.f + expf(-beta[(t * writes + j) * heads + h]));
            lo += k0 * delta;
            hi += k1 * delta;
        }
        float val = sum(lo * (lane < sk ? key[lane] : 0.f) + hi * (lane + 32 < sk ? key[lane + 32] : 0.f));
        if (!lane) {
            float gate = z[t * inner + col];
            dst[t * inner + col] = val * rsqrtf(float(sk)) * (gate / (1.f + expf(-gate)));
        }
    }
    if (lane < sk) s[lane * sv] = lo;
    if (lane + 32 < sk) s[(lane + 32) * sv] = hi;
}

__global__ void group_norm(float *x, const float *gamma, int width, int groups, float eps) {
    __shared__ float partial[8];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    x += blockIdx.x * width;
    gamma += (blockIdx.x % groups) * width;
    float ss = 0.f;
    for (int j = threadIdx.x; j < width; j += blockDim.x) ss += x[j] * x[j];
    ss = sum(ss);
    if (!lane) partial[warp] = ss;
    __syncthreads();
    float inv = rsqrtf(sum(lane < 8 ? partial[lane] : 0.f) / width + eps);
    for (int j = threadIdx.x; j < width; j += blockDim.x) x[j] *= inv * gamma[j];
}
} // namespace dory

extern "C" int dory_project(const unsigned char *w, const float *x, float *y, int type,
                            int m, int n, int k, float scale) {
    if (n <= 0 || k <= 0 || m <= 0 || (x && m > 65535)) return 0;
    switch (type) {
        case 0: return dory::launch<0>(w, x, y, m, n, k, scale);
        case 1: return dory::launch<1>(w, x, y, m, n, k, scale);
        case 30: return dory::launch<30>(w, x, y, m, n, k, scale);
        case 40: return k % 64 == 0 && dory::launch<40>(w, x, y, m, n, k, scale);
        default: return 0;
    }
}

extern "C" int dory_transform(float *x, const float *scale, const float *shift, const float *res,
                              const float *mix, int rows, int cols) {
    dory::transform<<<(rows * cols + 255) / 256, 256>>>(x, scale, shift, res, mix, rows * cols, cols);
    return cudaGetLastError() == cudaSuccess;
}

extern "C" int dory_blend(float *state, const float *candidate, const float *logits, const float *bias,
                          const float *alpha, const float *gate, int rows, int cols) {
    dory::blend<<<(rows * cols + 255) / 256, 256>>>(state, candidate, logits, bias, alpha, gate, rows * cols, cols);
    return cudaGetLastError() == cudaSuccess;
}

extern "C" int dory_gdp(float *out, float *state, float *history, float *mixed, const float *weights,
                        const float *v, const float *k, const float *q, const float *z, const float *alpha,
                        const float *beta, const float *a, const float *dt, const float *gamma,
                        int rows, int heads, int groups, int sk, int sv, int writes, int kernel, float eps) {
    if (rows < 1 || heads < 1 || groups < 1 || heads % groups || sk < 1 || sk > 64 ||
        sv < 1 || writes < 1 || kernel < 2) return 0;
    int inner = heads * sv, kd = groups * sk;
    int channels = inner * writes + kd * (writes + 1);
    dory::conv<<<(channels + 255) / 256, 256>>>(mixed, history, weights, v, k, q, rows, inner * writes, kd * writes, kd, kernel);
    dory::normalize<<<(rows * groups * (writes + 1) + 7) / 8, 256>>>(mixed, rows, channels, inner * writes, groups, sk, writes);
    dory::product<<<(inner + 3) / 4, 128>>>(out, state, mixed, z, alpha, beta, a, dt, rows, heads, groups, sk, sv, writes);
    dory::group_norm<<<rows * groups, 256>>>(out, gamma, inner / groups, groups, eps);
    return cudaGetLastError() == cudaSuccess;
}
