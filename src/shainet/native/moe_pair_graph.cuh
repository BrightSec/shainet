// Capture only the fixed-shape products. The routing table is populated on
// the default stream before every replay and read indirectly by the kernels.
cudaGraphExec_t moe_graph_create(const float* x, const int* meta, float* g, float* u, float* h,
                                 float* down, float* out, int t, int k, int d, int ff,
                                 int gt, int ut, int dt) {
    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    const int np = t * k;
    const float* weights = reinterpret_cast<const float*>(meta + 2 * np);
    const auto w = reinterpret_cast<const unsigned char* const*>(meta + ((3 * np + 1) & ~1));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
        bool ok = moe_pairs_on(stream, gt, x, meta, w, g, np, ff, d) &&
                  moe_pairs_on(stream, ut, x, meta, w + np, u, np, ff, d);
        if (ok) {
            swiglu_forward_kernel<<<(np * ff + 255) / 256, 256, 0, stream>>>(h, g, u, np * ff);
            ok = cudaGetLastError() == cudaSuccess &&
                 moe_pairs_on(stream, dt, h, meta + np, w + 2 * np, down, np, d, ff);
        }
        if (ok) {
            moe_pairs_combine_kernel<<<(t * d + 255) / 256, 256, 0, stream>>>(out, down, weights, t, k, d);
            ok = cudaGetLastError() == cudaSuccess;
        }
        if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && ok && graph) {
            if (cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess) exec = nullptr;
        }
    }
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    if (!exec) cudaGetLastError();
    return exec;
}

int moe_graph_launch(cudaGraphExec_t exec) {
    return (int)cudaGraphLaunch(exec, nullptr);
}

void moe_graph_destroy(cudaGraphExec_t exec) {
    cudaGraphExecDestroy(exec);
}
