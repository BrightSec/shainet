require "./spec_helper"

# bits: 32 keeps a block's weights fp32 but behind the QuantizedWeight interface, so the block takes
# the device-chained path instead of the host-staged one. The claim is both: the path is taken, and
# its output matches the host fp32 block it replaces.
private def dense_net(gpu : Bool) : SHAInet::Network
  d = 64
  net = SHAInet::Network.new
  net.add_layer(:input, d)
  2.times { net.add_layer(:llama, d, num_heads: 4, ff_hidden: 128, num_kv_heads: 2, head_dim: 16, allocate: false) }
  net.add_layer(:output, 1, activation_function: SHAInet.identity)
  net.fully_connect
  fill = ->(r : Int32, c : Int32, seed : Float64) do
    m = SHAInet::SimpleMatrix.new(r, c)
    r.times { |i| c.times { |j| m[i, j] = Math.sin(seed + i * 0.31 + j * 0.13) * 0.3 } }
    m
  end
  net.transformer_layers.each_with_index do |l, li|
    b = l.as(SHAInet::LlamaBlock)
    b.w_q = fill.call(d, 64, 1.0 + li)
    b.w_k = fill.call(d, 32, 2.0 + li)
    b.w_v = fill.call(d, 32, 3.0 + li)
    b.w_o = fill.call(64, d, 4.0 + li)
    ffn = b.ffn.as(SHAInet::SwiGLUFF)
    ffn.gate_proj = fill.call(d, 128, 5.0 + li)
    ffn.up_proj = fill.call(d, 128, 6.0 + li)
    ffn.down_proj = fill.call(128, d, 7.0 + li)
    b.to_gpu!(quantize: true, bits: 32) if gpu
  end
  res = net.output_layers.first
  res.weights = SHAInet::SimpleMatrix.new(d, 1)
  res.biases = SHAInet::SimpleMatrix.new(1, 1)
  net.use_kv_cache = true
  net.hidden_only = true
  net
end

private def rows_of(d : Int32, n : Int32, seed : Float64) : SHAInet::SimpleMatrix
  m = SHAInet::SimpleMatrix.new(n, d)
  n.times { |i| d.times { |j| m[i, j] = Math.cos(seed + i * 0.7 + j * 0.11) } }
  m
end

describe SHAInet::DenseCudaWeight do
  it "puts an fp32 block on the device path and matches the host block" do
    pending! "CUDA with the block kernels not available" unless SHAInet::CUDA.fully_available? &&
                                                                SHAInet::CUDA.block_device_kernels_available? &&
                                                                SHAInet::CUDA.swiglu_kernel_available?
    host = dense_net(gpu: false)
    dev = dense_net(gpu: true)
    dev.transformer_layers.each { |l| l.as(SHAInet::LlamaBlock).block_device_capable?.should be_true }
    l0 = dev.transformer_layers.first.as(SHAInet::LlamaBlock)
    l0.w_q.should be_a(SHAInet::DenseCudaWeight)
    l0.ffn.as(SHAInet::SwiGLUFF).down_proj.should be_a(SHAInet::DenseCudaWeight)

    # A 5-row prefill, then three single-row decode steps through the cache.
    inputs = [rows_of(64, 5, 0.0), rows_of(64, 1, 1.0), rows_of(64, 1, 2.0), rows_of(64, 1, 3.0)]
    inputs.each do |x|
      a = host.run(x, stealth: true).as(SHAInet::SimpleMatrix)
      b = dev.run(x, stealth: true).as(SHAInet::SimpleMatrix)
      a.rows.should eq(b.rows)
      worst = 0.0
      a.rows.times { |r| a.cols.times { |c| worst = Math.max(worst, (a[r, c] - b[r, c]).abs) } }
      worst.should be < 1e-3
    end
  end

  it "rejects offload and other widths" do
    pending! "CUDA not available" unless SHAInet::CUDA.fully_available?
    ffn = SHAInet::SwiGLUFF.new(8, 16)
    expect_raises(ArgumentError) { ffn.to_gpu!(quantize: true, bits: 16) }
  end
end
