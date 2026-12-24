require "./spec_helper"

describe "MoE pair graph replay" do
  it "reads new routes on replay and never reuses captured pointers after an input or shape change" do
    pending! "no CUDA graph kernels" unless SHAInet::CUDA.moe_pairs_available? && SHAInet::CUDA.pair_graph?
    d = 256
    moe = SHAInet::MoEFF.new(d, d, 3, 1, true)
    router = SHAInet::SimpleMatrix.new(d, 3)
    3.times { |e| router[e, e] = 1_f32 }
    moe.router = router.to_cuda
    moe.experts.each_with_index do |ex, e|
      # Constant Q4_K rows, one block per row. k=1 also exercises the
      # padding before the pointers in an odd-sized routing table.
      data = Bytes.new(d * 144)
      d.times do |i|
        b = data[i * 144, 144]
        b[1] = 0x30_u8
        b[4, 4].fill(1_u8)
        b[12, 4].fill(1_u8)
        b[16, 128].fill(((e + 1) * 0x11).to_u8)
      end
      w = SHAInet::GGUFMatrix.new(d, d, SHAInet::GGUF::GGMLType::Q4_K, data.to_unsafe, data.size)
      ex.gate_proj = ex.up_proj = ex.down_proj = w
    end
    run = ->(x : SHAInet::CudaMatrix, expert : Int32) do
      x.raw_data.fill(0_f32)
      x.rows.times { |r| x.raw_data[r * d + expert] = 1_f32 }
      x.mark_host_modified!
      moe.forward_device_pairs(x).not_nil!.to_flat_array
    end
    prev = SHAInet::MoEFF.pair_graphs?
    begin
      SHAInet::MoEFF.pair_graphs = false
      input = SHAInet::CudaMatrix.new(1, d)
      expected = Array.new(3) { |e| run.call(input, e) }
      SHAInet::MoEFF.pair_graphs = true
      run.call(input, 0).should eq(expected[0])
      run.call(input, 1).should eq(expected[1])
      run.call(input, 2).should eq(expected[2])
      moe.pair_graph_launches.should eq(2)
      other = SHAInet::CudaMatrix.new(1, d)
      run.call(other, 0).should eq(expected[0])
      moe.pair_graph_launches.should eq(2)
      window = SHAInet::CudaMatrix.new(2, d)
      run.call(window, 1).should eq(expected[1] * 2)
      run.call(window, 0).should eq(expected[0] * 2)
      moe.pair_graph_launches.should eq(3)
    ensure
      SHAInet::MoEFF.pair_graphs = prev
    end
  end
end
