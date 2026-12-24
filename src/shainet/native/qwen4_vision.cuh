// Qwen4's decoder interleaves time, height and width frequencies (11, 11, 10).
// first is the patch offset within this image, not the physical KV offset.
__global__ void qwen4_image_rope_kernel(float* x, const float* freq, int base, int first,
                                         int width, int heads, int dim, int rot) {
    int row = blockIdx.y, patch = first + row;
    float* p = x + (row * heads + blockIdx.x) * dim;
    for (int i = threadIdx.x; i < rot / 2; i += blockDim.x) {
        int pos = base + (i % 3 == 1 ? patch / width : i % 3 == 2 ? patch % width : 0);
        float c = cosf(pos * freq[i]), s = sinf(pos * freq[i]);
        float a = p[i], b = p[i + rot / 2];
        p[i] = a * c - b * s;
        p[i + rot / 2] = b * c + a * s;
    }
}

extern "C" int qwen4_image_rope(float* x, const float* freq, int base, int first, int width,
                                 int rows, int heads, int dim, int rot) {
    qwen4_image_rope_kernel<<<dim3(heads, rows), 32>>>(x, freq, base, first, width, heads, dim, rot);
    return cudaGetLastError();
}

// The encoder sees four adjacent 16x16 patches per output tile, in TL, TR, BL, BR order.
// Rotate Q and K in the packed [patches, 3, heads, dim] projection, leaving V alone.
__global__ void qwen4_patch_rope_kernel(float* qkv, int width, int heads, int dim) {
    int row = blockIdx.y, tile = row / 4;
    float* p = qkv + (row * 3 * heads + blockIdx.x) * dim;
    int y = 2 * (tile / width) + (row / 2) % 2;
    int x = 2 * (tile % width) + row % 2;
    int i = threadIdx.x;
    float angle = (i < dim / 4 ? y : x) * powf(10000.f, -(i % (dim / 4)) * 4.f / dim);
    float c = cosf(angle), s = sinf(angle);
    float a = p[i], b = p[i + dim / 2];
    p[i] = a * c - b * s;
    p[i + dim / 2] = b * c + a * s;
}

extern "C" int qwen4_patch_rope(float* qkv, int width, int rows, int heads, int dim) {
    qwen4_patch_rope_kernel<<<dim3(2 * heads, rows), dim / 2>>>(qkv, width, heads, dim);
    return cudaGetLastError();
}

__device__ inline float vision_warp_sum(float v) {
    for (int d = 16; d; d /= 2) v += __shfl_xor_sync(0xffffffff, v, d);
    return v;
}

// One warp per patch, full LayerNorm (not the decoder's RMSNorm).
__global__ void qwen4_vision_norm_kernel(float* out, const float* x, const float* w,
                                         const float* b, int cols, float eps) {
    x += blockIdx.x * cols;
    out += blockIdx.x * cols;
    float sum = 0.f;
    for (int i = threadIdx.x; i < cols; i += 32) sum += x[i];
    float mean = vision_warp_sum(sum) / cols;
    float ss = 0.f;
    for (int i = threadIdx.x; i < cols; i += 32) ss += (x[i] - mean) * (x[i] - mean);
    float inv = rsqrtf(vision_warp_sum(ss) / cols + eps);
    for (int i = threadIdx.x; i < cols; i += 32) out[i] = (x[i] - mean) * inv * w[i] + b[i];
}

extern "C" int qwen4_vision_norm(float* out, const float* x, const float* w, const float* b,
                                  int rows, int cols, float eps) {
    qwen4_vision_norm_kernel<<<rows, 32>>>(out, x, w, b, cols, eps);
    return cudaGetLastError();
}

__global__ void qwen4_vision_softmax_kernel(float* scores, int n, float scale) {
    float* row = scores + blockIdx.x * n;
    float peak = -INFINITY;
    for (int i = threadIdx.x; i < n; i += 32) peak = fmaxf(peak, row[i]);
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += 32) {
        row[i] = expf((row[i] - peak) * scale);
        sum += row[i];
    }
    float inv = 1.f / vision_warp_sum(sum);
    for (int i = threadIdx.x; i < n; i += 32) row[i] *= inv;
}

extern "C" int qwen4_vision_softmax(float* scores, int n, float scale) {
    qwen4_vision_softmax_kernel<<<n, 32>>>(scores, n, scale);
    return cudaGetLastError();
}

__global__ void qwen4_vision_gelu_kernel(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    x[i] = 0.5f * v * (1.f + tanhf(0.79788456f * v * (1.f + 0.044715f * v * v)));
}

extern "C" int qwen4_vision_gelu(float* x, int n) {
    qwen4_vision_gelu_kernel<<<(n + 255) / 256, 256>>>(x, n);
    return cudaGetLastError();
}
