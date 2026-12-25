#pragma once

namespace shainet_graph {
// The verify graph always has 32 gate heads and full 128-element chunks.
// Unroll the contiguous weight loads but keep the eager kernel's sum order.
__global__ void gate_partials(const float* x, const float* wa, const float* wb, float* partial) {
    const int c = blockIdx.x, z = blockIdx.y, row = blockIdx.z, h = threadIdx.x;
    const float* w = (z ? wb : wa) + c * GDN_AB_KCHUNK * 32 + h;
    x += row * 2048 + c * GDN_AB_KCHUNK;
    float sum = 0.0f;
    #pragma unroll 32
    for (int i = 0; i < GDN_AB_KCHUNK; ++i) sum += w[i * 32] * x[i];
    partial[((row * 2 + z) * gridDim.x + c) * 32 + h] = sum;
}

__global__ void finish_gates(const float* partial, float* alpha, float* beta, const float* a_log, const float* bias) {
    constexpr int chunks = 2048 / GDN_AB_KCHUNK;
    const int h = threadIdx.x, row = blockIdx.x;
    partial += row * 2 * chunks * 32 + h;
    float a = 0.0f, b = 0.0f;
    #pragma unroll
    for (int c = 0; c < chunks; ++c) {
        a += partial[c * 32];
        b += partial[(chunks + c) * 32];
    }
    gdn_gate(alpha[row * 32 + h], beta[row * 32 + h], a, b, a_log[h], bias[h]);
}

// Capture on an isolated stream, but replay on the ordinary inference stream:
// earlier writes and later consumers need no extra events or synchronization.
template<class Record>
cudaGraphExec_t capture(Record record) {
    cudaStream_t stream;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (cudaPeekAtLastError() != cudaSuccess) return nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
        const bool ok = record(stream);
        // End even an invalidated capture before returning to eager launches.
        if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && ok && graph) {
            if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) exec = nullptr;
        }
    }
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    if (!exec) cudaGetLastError();
    return exec;
}

} // namespace shainet_graph

extern "C" void shainet_graph_destroy(cudaGraphExec_t exec) {
    if (exec) cudaGraphExecDestroy(exec);
}

extern "C" int shainet_graph_launch(cudaGraphExec_t exec) {
    return cudaGraphLaunch(exec, nullptr) == cudaSuccess;
}

// GatedDeltaNetBlock's Qwen4 Q5_K verify path. The accepted-prefix update is
// deliberately outside the graph. Keep all its inputs in the block's own buffers.
extern "C" cudaGraphExec_t qwen4_gdn_capture(const uint64_t* p, int count, int rows, float eps) {
    enum { X, WQ, WK, WV, WG, WO, WA, WB, SQ, SK, SV, CQ, CK, CV, ALog, Bias, Gamma,
           State, Q, K, V, Gate, QC, KC, VC, Alpha, Beta, Out, Result, Count };
    if (!p || count != Count || (rows != 2 && rows != 4 && rows != 8)) return nullptr;
    for (int i = 0; i < Count; ++i) if (!p[i]) return nullptr;
    auto f = [&](int i) { return reinterpret_cast<float*>(p[i]); };
    constexpr int width = 2048, heads = 32, dim = 128, kd = 2048, vd = heads * dim;
    constexpr int chunks = width / GDN_AB_KCHUNK;
    static_assert(2 * chunks * heads <= vd, "gate scratch must fit before recurrence");
    return shainet_graph::capture([&](cudaStream_t s) {
        auto project = [&](int x, int w, int y, int n, int k) {
            auto weight = reinterpret_cast<const unsigned char*>(p[w]);
            if (rows == 2)
                gemv_q5k_kernel<2><<<n / 4, 128, 0, s>>>(f(x), weight, f(y), rows, n, k);
            else
                gemv_q5k_kernel<4><<<dim3(n / 4, rows / 4), 128, 0, s>>>(f(x), weight, f(y), rows, n, k);
        };
        if (gdn_q5_enabled()) {
            auto w = [&](int i) { return reinterpret_cast<const unsigned char*>(p[i]); };
            gdn_q5_launch(f(X), {{w(WQ), w(WK), w(WV), w(WG)}, {f(Q), f(K), f(V), f(Gate)}}, rows, s);
        } else {
            project(X, WQ, Q, kd, width);
            project(X, WK, K, kd, width);
            project(X, WV, V, vd, width);
            project(X, WG, Gate, vd, width);
        }
        short_conv_silu3_kernel<<<dim3((2 * kd + vd) / 256, rows), 256, 0, s>>>(
            f(QC), f(Q), f(SQ), f(CQ), f(KC), f(K), f(SK), f(CK), f(VC), f(V), f(SV), f(CV),
            rows, kd, kd, vd, 4, 1);
        // The ordinary gate launcher grows a global scratch buffer. Borrow
        // the not-yet-written recurrence output instead of capturing its address.
        float* partial = f(Out);
        shainet_graph::gate_partials<<<dim3(chunks, 2, rows), heads, 0, s>>>(f(X), f(WA), f(WB), partial);
        shainet_graph::finish_gates<<<rows, heads, 0, s>>>(partial, f(Alpha), f(Beta), f(ALog), f(Bias));
        gated_delta_rule_cols_kernel<<<dim3(heads, dim / GDR_COLS), 128, 0, s>>>(
            f(QC), f(KC), f(VC), f(Alpha), f(Beta), f(State), f(Out), rows, heads, kd / dim,
            dim, dim, heads / (kd / dim), 0.08838834764831844f, 1, 0);
        head_rmsnorm_rows_kernel<<<dim3(heads, rows), 128, 128 * sizeof(float), s>>>(f(Out), f(Gamma), rows, heads, dim, eps, f(Gate));
        project(Out, WO, Result, width, vd);
        return cudaGetLastError() == cudaSuccess;
    });
}
