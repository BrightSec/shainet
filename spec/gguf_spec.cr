require "./spec_helper"

# Build a minimal valid GGUF v3 file in memory and verify the parser reads it back.
private def write_gguf_string(io : IO, s : String)
  io.write_bytes(s.bytesize.to_u64, IO::ByteFormat::LittleEndian)
  io.write(s.to_slice)
end

# A two-layer hybrid with a real GDN split and a gated attention split.
# Zero residual branches make the expected logits independent of the kernels.
private def write_hybrid_gguf(path : String, tied : Bool)
  meta = {
    "embedding_length" => 4, "block_count" => 2, "feed_forward_length" => 4,
    "attention.head_count" => 1, "attention.head_count_kv" => 1,
    "full_attention_interval" => 2, "ssm.time_step_rank" => 1,
    "ssm.state_size" => 4, "ssm.inner_size" => 4, "ssm.group_count" => 1,
  }
  tensors = {} of String => {Array(Int32), Array(Float32)}
  emb = [1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0].map(&.to_f32)
  tensors["token_embd.weight"] = {[4, 3], emb}
  tensors["output.weight"] = {[4, 3], emb.map { |v| -v }} unless tied
  tensors["output_norm.weight"] = {[4], [1_f32] * 4}
  2.times do |i|
    %w[attn_norm post_attention_norm].each { |name| tensors["blk.#{i}.#{name}.weight"] = {[4], [1_f32] * 4} }
    %w[ffn_gate ffn_up ffn_down].each { |name| tensors["blk.#{i}.#{name}.weight"] = {[4, 4], [0_f32] * 16} }
  end
  tensors["blk.0.ssm_a"] = {[1], [-1_f32]}
  tensors["blk.0.ssm_dt.bias"] = {[1], [0_f32]}
  tensors["blk.0.ssm_norm.weight"] = {[4], [1_f32] * 4}
  {"attn_qkv" => 12, "attn_gate" => 4, "ssm_out" => 4, "ssm_alpha" => 1, "ssm_beta" => 1, "ssm_conv1d" => 12}.each do |name, n|
    tensors["blk.0.#{name}.weight"] = {[4, n], [0_f32] * (4 * n)}
  end
  %w[q k v output].each do |name|
    n = name == "q" ? 8 : 4
    tensors["blk.1.attn_#{name}.weight"] = {[4, n], [0_f32] * (4 * n)}
  end
  %w[q k].each { |name| tensors["blk.1.attn_#{name}_norm.weight"] = {[4], [1_f32] * 4} }
  write_float_gguf(path, "qwen35", meta, tensors)
end

private def write_float_gguf(path, arch, meta, tensors)
  File.open(path, "w") do |f|
    write = ->(x : UInt32 | UInt64 | Float32) { f.write_bytes(x, IO::ByteFormat::LittleEndian) }
    write.call(0x46554747_u32)
    write.call(3_u32)
    write.call(tensors.size.to_u64)
    write.call(meta.size.to_u64 + 1)
    write_gguf_string(f, "general.architecture")
    write.call(8_u32)
    write_gguf_string(f, arch)
    meta.each do |name, value|
      write_gguf_string(f, "#{arch}.#{name}")
      case value
      when Bool
        write.call(7_u32)
        f.write_byte(value ? 1_u8 : 0_u8)
      when String
        write.call(8_u32)
        write_gguf_string(f, value)
      when Float32
        write.call(6_u32)
        write.call(value)
      else
        write.call(4_u32)
        write.call(value.to_u32)
      end
    end
    offset = 0_u64
    tensors.each do |name, (shape, data)|
      write_gguf_string(f, name)
      write.call(shape.size.to_u32)
      shape.each { |dim| write.call(dim.to_u64) }
      write.call(0_u32)
      write.call(offset)
      offset += ((data.size * 4 + 31) // 32 * 32).to_u64
    end
    tensors.each_value do |(_, data)|
      f.write(Bytes.new((32 - f.pos % 32) % 32))
      data.each { |v| write.call(v) }
    end
  end
end

private def qwen2_fixture(path, tied, *, yarn = false, omit_bias = false)
  meta = {
    "embedding_length" => 4, "block_count" => 1, "feed_forward_length" => 8, "context_length" => 8,
    "attention.head_count" => 2, "attention.head_count_kv" => 1, "rope.freq_base" => 1_000_000_f32,
    "rope.scaling.type" => yarn ? "yarn" : "none", "rope.scaling.factor" => 4_f32,
    "rope.scaling.original_context_length" => 32768,
  }
  emb = [1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0].map(&.to_f32)
  tensors = {
    "token_embd.weight"        => {[4, 3], emb},
    "output_norm.weight"       => {[4], [1_f32] * 4},
    "blk.0.attn_norm.weight"   => {[4], [1_f32] * 4},
    "blk.0.ffn_norm.weight"    => {[4], [1_f32] * 4},
    "blk.0.attn_output.weight" => {[4, 4], Array.new(16) { |i| i % 5 == 0 ? 1_f32 : 0_f32 }},
    "blk.0.ffn_gate.weight"    => {[4, 8], [0_f32] * 32},
    "blk.0.ffn_up.weight"      => {[4, 8], [0_f32] * 32},
    "blk.0.ffn_down.weight"    => {[8, 4], [0_f32] * 32},
  }
  tensors["output.weight"] = {[4, 3], emb.map { |v| -v }} unless tied
  %w[q k v].each do |name|
    width = name == "q" ? 4 : 2
    tensors["blk.0.attn_#{name}.weight"] = {[4, width], Array.new(4 * width) { |i| i % 5 == 0 ? 1_f32 : 0_f32 }}
    tensors["blk.0.attn_#{name}.bias"] = {[width], [0.5_f32] * width} unless omit_bias && name == "k"
  end
  write_float_gguf(path, "qwen2", meta, tensors)
end

private def dory_fixture(path)
  meta = {
    "embedding_length" => 4, "block_count" => 4, "feed_forward_length" => 6, "context_length" => 8,
    "attention.head_count" => 2, "attention.head_count_kv" => 1, "attention.layer_norm_rms_epsilon" => 1e-5_f32,
    "attention.key_length" => 2, "attention.value_length" => 2,
    "ssm.time_step_rank" => 2, "ssm.state_size" => 3, "ssm.inner_size" => 4,
    "ssm.group_count" => 1, "ssm.conv_kernel" => 3, "ssm.householder_count" => 3,
    "layer_pattern" => "-M*-", "input_layer_count" => 1, "recurrent_layer_count" => 2,
    "output_layer_count" => 1, "num_loops" => 2, "recurrent_kv_cache_mode" => "per_loop",
    "loop_conditioning.hidden_size" => 2, "loop_conditioning.max_loops" => 4,
    "loop_adapter_rank" => 2, "loop_input_mixing" => true,
  }
  shapes = {
    "token_embd.weight" => [4, 5], "output.weight" => [4, 5], "output_norm.weight" => [4],
    "state_alpha.weight" => [4], "loop_entry_norm.weight" => [4],
    "blk.1.ssm_a" => [2], "blk.1.ssm_dt.bias" => [2], "blk.1.ssm_conv1d.weight" => [3, 24],
    "blk.1.ssm_norm.weight" => [4], "blk.1.ssm_out.weight" => [4, 4],
    "blk.2.attn_output.weight" => [4, 4],
  }
  linear = ->(name : String, k : Int32, n : Int32) do
    shapes["#{name}.weight"] = [k, n]
    shapes["#{name}.bias"] = [n]
  end
  linear.call("loop_cond_up", 4, 2)
  linear.call("loop_cond_down", 2, 2)
  linear.call("state_update", 4, 4)
  %w[entry_gamma entry_beta exit_gate input_mix].each { |s| linear.call("loop_#{s}", 2, 4) }
  4.times do |i|
    shapes["blk.#{i}.attn_norm.weight"] = [4]
    next if i.zero?
    %w[gamma beta gate].each { |s| linear.call("blk.#{i}.loop_#{s}", 2, 4) }
    linear.call("blk.#{i}.loop_adapter_gate", 2, 2)
    shapes["blk.#{i}.loop_adapter_down.weight"] = [4, 2]
    shapes["blk.#{i}.loop_adapter_up.weight"] = [2, 4]
  end
  {0, 3}.each do |i|
    shapes["blk.#{i}.ffn_up.weight"] = [4, 6]
    shapes["blk.#{i}.ffn_down.weight"] = [6, 4]
  end
  {"attn_q" => 3, "attn_k" => 9, "attn_v" => 12, "attn_gate" => 4, "ssm_alpha" => 2, "ssm_beta" => 6}.each do |name, n|
    shapes["blk.1.#{name}.weight"] = [4, n]
  end
  %w[q k v].each { |s| shapes["blk.2.attn_#{s}.weight"] = [4, s == "q" ? 4 : 2] }
  tensors = shapes.map do |name, shape|
    seed = name.bytes.sum(0)
    data = Array.new(shape.product) do |i|
      v = ((seed + i * 41 + i // 3 * 7) % 97 - 48) / 128_f32
      name.ends_with?("ssm_a") ? -0.5_f32 : name.ends_with?("norm.weight") ? 1_f32 + v : v
    end
    {name, {shape, data}}
  end.to_h
  write_float_gguf(path, "dory2", meta, tensors)
end

private def with_dory(loops, mode, dtype = "f32", *, device = false, &)
  old_loops = ENV["SHAINET_DORY_LOOPS"]?
  old_mode = ENV["SHAINET_DORY_KV"]?
  old_dtype = ENV["SHAINET_DORY_KV_DTYPE"]?
  old_device = ENV["SHAINET_DORY_DEVICE"]?
  path = File.tempname("dory", ".gguf")
  begin
    ENV["SHAINET_DORY_LOOPS"] = loops.to_s
    ENV["SHAINET_DORY_KV"] = mode
    ENV["SHAINET_DORY_KV_DTYPE"] = dtype
    ENV["SHAINET_DORY_DEVICE"] = device ? "1" : "0"
    dory_fixture(path)
    yield SHAInet::HFLoader.load(path)
  ensure
    ENV["SHAINET_DORY_LOOPS"] = old_loops
    ENV["SHAINET_DORY_KV"] = old_mode
    ENV["SHAINET_DORY_KV_DTYPE"] = old_dtype
    ENV["SHAINET_DORY_DEVICE"] = old_device
    File.delete?(path)
  end
end

private def dory_scores(net, ids)
  net.run(ids, return_matrix: true, stealth: true).as(SHAInet::SimpleMatrix).data
end

describe SHAInet::DoryWeight do
  it "matches host decode and prefill with odd output widths and NVFP4 scales", tags: "cuda" do
    pending! "no Dory CUDA kernels" unless SHAInet::CUDA.dory_available?
    k, n = 192, 11
    scratch = SHAInet::DoryWeight::Scratch.new
    {SHAInet::GGUF::GGMLType::NVFP4, SHAInet::GGUF::GGMLType::BF16}.each do |type|
      bytes = type.nvfp4? ? 36 * (k // 64) : k * 2
      packed = Bytes.new(n * bytes) do |i|
        if type.nvfp4?
          i % 36 < 4 ? (i * 11 % 127).to_u8 : (i * 29 + 3).to_u8!
        else
          i.odd? ? (60 + i % 5).to_u8 : (i * 17).to_u8!
        end
      end
      host = SHAInet::GGUFHostMatrix.new(k, n, type, packed.to_unsafe, packed.size.to_u64, packed, scale: type.nvfp4? ? 0.03125_f32 : 1_f32)
      dev = SHAInet::DoryWeight.new(host, scratch)
      {1, 3, 8, 17}.each do |m|
        x = SHAInet::SimpleMatrix.new(m, k)
        x.data.map_with_index! { |_, i| Math.sin(i * 0.019).to_f32 }
        want = host.gemv(x).data
        scale = want.max_of(&.abs)
        dev.gemv(x.to_cuda).to_simple.data.each_with_index { |v, i| v.should be_close(want[i], 1e-5 * scale) }
      end
    end
  end
end

describe SHAInet::DoryStack do
  it "rejects an explicit device request if the Dory kernels are unavailable" do
    pending! "Dory CUDA kernels available" if SHAInet::CUDA.dory_available?
    expect_raises(ArgumentError, /Dory2 kernels/) { with_dory(2, "last_loop", device: true) { } }
  end

  {"per_loop", "last_loop"}.each do |mode|
    it "keeps Dory2 #{mode} GDP, convolution and attention in sync through GPU rewind", tags: "cuda" do
      pending! "no Dory CUDA kernels" unless SHAInet::CUDA.dory_available?
      old = ENV["SHAINET_KV_DTYPE"]?
      begin
        ENV["SHAINET_KV_DTYPE"] = "f32"
        with_dory(3, mode) do |cpu|
          with_dory(3, mode, device: true) do |gpu|
            cpu.use_kv_cache = gpu.use_kv_cache = true
            cpu.all_logits = gpu.all_logits = true
            gpu.lm_head_q.should be_a(SHAInet::DoryWeight)
            first = dory_scores(cpu, [1, 2, 3])
            dory_scores(gpu, [1, 2, 3]).each_with_index { |v, i| v.should be_close(first[i], 1e-4) }
            gpu.save_cache!(3)
            saved = gpu.snapshot_cache
            cpu.restore_cache_snapshot!(saved).should be_false
            expected = dory_scores(cpu, [4])
            next_row = dory_scores(gpu, [4])
            next_row.each_with_index { |v, i| v.should be_close(expected[i], 1e-4) }
            gpu.restore_cache!.should eq(3)
            dory_scores(gpu, [4]).should eq(next_row)
            gpu.clear_cache!
            gpu.restore_cache_snapshot!(saved).should be_true
            dory_scores(gpu, [4]).should eq(next_row)
            gpu.dory.not_nil!.attention_blocks.each do |block|
              block.cached_length.should eq(4)
              block.host_kv_bytes.should eq(0)
            end
            gpu.clear_cache!
            dory_scores(gpu, [1, 2, 3]).each_with_index { |v, i| v.should be_close(first[i], 1e-4) }
            gpu.clear_cache!
            cpu.clear_cache!
            prompt = [1, 3, 2, 4, 3, 0, 1, 2]
            full = dory_scores(cpu, prompt)
            dory_scores(gpu, prompt).each_with_index { |v, i| v.should be_close(full[i], 1e-4) }
          end
        end
      ensure
        ENV["SHAINET_KV_DTYPE"] = old
      end
    end
  end

  it "shares only attention history, not convolution or product states, across four loops" do
    with_dory(4, "per_loop") do |per|
      with_dory(4, "last_loop") do |last|
        per.use_kv_cache = last.use_kv_cache = true
        per.dory.not_nil!.kv_bytes_per_token.should eq(4 * last.dory.not_nil!.kv_bytes_per_token)
        dory_scores(last, [1, 3]).should eq(dory_scores(per, [1, 3]))
        last.cached_positions.should eq(2)
        last.save_cache!(2)
        saved = last.snapshot_cache
        saved.dory.not_nil!.states.size.should eq(4)
        per.restore_cache_snapshot!(saved).should be_false
        expected = dory_scores(last, [2])
        expected.should_not eq(dory_scores(per, [2]))
        last.restore_cache!.should eq(2)
        dory_scores(last, [2]).should eq(expected)
        last.clear_cache!
        last.restore_cache_snapshot!(saved).should be_true
        dory_scores(last, [2]).should eq(expected)
        expect_raises(ArgumentError) { dory_scores(last, [1] * 6) }
        last.cached_positions.should eq(3)
      end
    end
  end

  it "keeps per-loop cached, chunked, and uncached output equivalent" do
    previous = SHAInet::Network.prefill_rows
    begin
      with_dory(3, "per_loop") do |net|
        net.all_logits = true
        full = dory_scores(net, [1, 2, 3])
        full.size.should eq(15)
        net.cached_positions.should eq(0)
        net.use_kv_cache = true
        SHAInet::Network.prefill_rows = 2
        dory_scores(net, [1, 2, 3]).each_with_index { |y, i| y.should be_close(full[i], 1e-5) }
        net.clear_cache!
        [1, 2, 3].flat_map { |id| dory_scores(net, [id]) }.each_with_index { |y, i| y.should be_close(full[i], 1e-5) }
      end
    ensure
      SHAInet::Network.prefill_rows = previous
    end
  end

  it "rejects unsupported cache policies and depths" do
    expect_raises(ArgumentError, /loop count/) { with_dory(5, "per_loop") { } }
    expect_raises(ArgumentError, /SHAINET_DORY_KV/) { with_dory(2, "shared") { } }
  end

  it "rewinds quantized history without storing an FP32 mirror" do
    with_dory(2, "last_loop", "q8") do |net|
      net.use_kv_cache = true
      dory_scores(net, [1, 3])
      snap = net.snapshot_cache
      snap.kv.first.host_k.first.should be_empty
      snap.kv.first.bytes.should eq(2 * net.dory.not_nil!.kv_bytes_per_token)
      net.save_cache!(2)
      expected = dory_scores(net, [2])
      net.restore_cache!.should eq(2)
      dory_scores(net, [2]).should eq(expected)
      net.clear_cache!
      net.restore_cache_snapshot!(snap).should be_true
      dory_scores(net, [2]).should eq(expected)
      with_dory(2, "last_loop") do |fp|
        fp.use_kv_cache = true
        fp.restore_cache_snapshot!(snap).should be_false
        dory_scores(fp, [1, 3])
        dory_scores(fp, [2]).each_with_index { |v, i| v.should be_close(expected[i], 0.01) }
      end
    end
  end

  # Three positions from the FP32 NumPy reference (NVIDIA) or the portable
  # CPU kernels (robit's Q4_K_M and Q8_0, with default activation quantization).
  {"BF16"   => {1, [1784, 1010, 1010], [16.264925, 7.279575, 12.648080]},
   "NVFP4"  => {2, [1049, 1046, 1010], [16.426472, 7.359218, 13.468845]},
   "Q4_K_M" => {2, [1049, 1046, 1010], [18.243792, 6.771968, 11.896307]},
   "Q8_0"   => {2, [1784, 1010, 1010], [16.720226, 7.797780, 13.512936]}}.each do |format, (loops, ids, maxima)|
    it "matches real Dory2 #{format} reference logits at #{loops} loop(s)", tags: "perf" do
      path = ENV["DORY_#{format}_GGUF"]?
      pending! "set DORY_#{format}_GGUF" unless path
      pending! "CPU checkpoint" if format.starts_with?("Q") && ENV["SHAINET_DORY_DEVICE"]? == "1"
      pending! "requires Q8 activations" if format == "Q4_K_M" && ENV["SHAINET_CPU_Q8"]?.try(&.starts_with?('0'))
      old_loops, old_dtype = ENV["SHAINET_DORY_LOOPS"]?, ENV["SHAINET_DORY_KV_DTYPE"]?
      begin
        ENV["SHAINET_DORY_LOOPS"] = loops.to_s
        ENV["SHAINET_DORY_KV_DTYPE"] = "f32"
        net = SHAInet::HFLoader.load(path)
        net.use_kv_cache = net.all_logits = true
        scores = net.run([1, 42, 17], return_matrix: true, stealth: true).as(SHAInet::SimpleMatrix)
        ids.each_with_index do |id, i|
          SHAInet::Sampler.greedy(scores, i).should eq(id)
          scores[i, id].should be_close(maxima[i], 0.005)
        end
        net.cached_positions.should eq(3)
      ensure
        ENV["SHAINET_DORY_LOOPS"] = old_loops
        ENV["SHAINET_DORY_KV_DTYPE"] = old_dtype
      end
    end
  end
end

describe SHAInet::HFLoader do
  [true, false].each do |tied|
    it "uses Qwen2 GQA biases and #{tied ? "tied" : "explicit"} output across prefill and decode" do
      path = File.tempname("qwen2", ".gguf")
      begin
        qwen2_fixture(path, tied, yarn: tied)
        net = SHAInet::HFLoader.load(path)
        net.use_kv_cache = net.all_logits = true
        net.lm_head_q.should be_a(SHAInet::GGUFHostMatrix)
        full = net.run([0, 1, 2], return_matrix: true, stealth: true).as(SHAInet::SimpleMatrix)
        # First token: [1,0,0,0] + two copies of V = [3.5,0.5,2.5,0.5].
        full[0, 0].should be_close((tied ? 3.5 : -3.5) / Math.sqrt(19.0 / 4), 1e-4)
        old_rows = SHAInet::Network.prefill_rows
        begin
          SHAInet::Network.prefill_rows = 2
          net.clear_cache!
          chunked = net.run([0, 1, 2], return_matrix: true, stealth: true).as(SHAInet::SimpleMatrix)
          chunked.data.should eq(full.data)
        ensure
          SHAInet::Network.prefill_rows = old_rows
        end
        net.clear_cache!
        net.run([0, 1], return_matrix: true, stealth: true)
        last = net.run([2], return_matrix: true, stealth: true).as(SHAInet::SimpleMatrix)
        last.data.should eq(full.data.last(3))
        expect_raises(ArgumentError, /Qwen2 context/) { net.run([0] * 6, return_matrix: true, stealth: true) }
        net.cached_positions.should eq(3)
      ensure
        File.delete?(path)
      end
    end
  end

  it "rejects incomplete Qwen2 projection biases at load time" do
    path = File.tempname("qwen2", ".gguf")
    begin
      qwen2_fixture(path, true, omit_bias: true)
      expect_raises(ArgumentError, /attn_k.bias/) { SHAInet::HFLoader.load(path) }
    ensure
      File.delete?(path)
    end
  end

  [true, false].each do |tied|
    it "prefills and decodes a CPU-only hybrid with #{tied ? "tied" : "explicit"} output weights" do
      pending! "CPU only" if SHAInet::CUDA.fully_available?
      path = File.tempname("hybrid", ".gguf")
      begin
        write_hybrid_gguf(path, tied)
        before = SHAInet::CudaMatrix.sync_stats[:matrix_creation_count]
        net = SHAInet::HFLoader.load(path)
        SHAInet::HFLoader.load_gguf_mtp(path).should be_nil
        net.lm_head_q.should be_a(SHAInet::GGUFHostMatrix)
        net.use_kv_cache = true
        net.all_logits = true
        sign = tied ? 1 : -1
        prefill = net.run([0, 1], return_matrix: true, stealth: true).as(SHAInet::SimpleMatrix)
        prefill.data.size.should eq(6)
        [2, 0, 2, 0, 2, 2].each_with_index { |v, i| prefill.data[i].should be_close(sign * v, 1e-4) }
        net.all_logits = false
        decode = net.run([2], return_matrix: true, stealth: true).as(SHAInet::SimpleMatrix)
        decode[0, 2].should be_close(sign * Math.sqrt(8), 1e-4)
        net.clear_cache!
        net.run([0, 1], return_matrix: true, stealth: true).as(SHAInet::SimpleMatrix).data.should eq(prefill.data.last(3))
        SHAInet::CudaMatrix.sync_stats[:matrix_creation_count].should eq(before)
      ensure
        File.delete?(path)
      end
    end
  end
end

private def build_test_gguf(path : String)
  File.open(path, "w") do |f|
    # Header: magic, version, tensor_count, kv_count
    f.write_bytes(0x46554747_u32, IO::ByteFormat::LittleEndian) # GGUF
    f.write_bytes(3_u32, IO::ByteFormat::LittleEndian)          # v3
    f.write_bytes(1_u64, IO::ByteFormat::LittleEndian)          # 1 tensor
    f.write_bytes(3_u64, IO::ByteFormat::LittleEndian)          # 3 KV pairs

    # KV 1: general.architecture = "llama" (string)
    write_gguf_string(f, "general.architecture")
    f.write_bytes(8_u32, IO::ByteFormat::LittleEndian) # STRING
    write_gguf_string(f, "llama")

    # KV 2: llama.block_count = 2 (uint32)
    write_gguf_string(f, "llama.block_count")
    f.write_bytes(4_u32, IO::ByteFormat::LittleEndian) # UINT32
    f.write_bytes(2_u32, IO::ByteFormat::LittleEndian)

    # KV 3: general.name = "test" (string)
    write_gguf_string(f, "general.name")
    f.write_bytes(8_u32, IO::ByteFormat::LittleEndian) # STRING
    write_gguf_string(f, "test")

    # Tensor info: "weight" shape [4, 2], type F32, offset 0
    write_gguf_string(f, "weight")
    f.write_bytes(2_u32, IO::ByteFormat::LittleEndian) # ndim
    f.write_bytes(4_u64, IO::ByteFormat::LittleEndian) # dim 0
    f.write_bytes(2_u64, IO::ByteFormat::LittleEndian) # dim 1
    f.write_bytes(0_u32, IO::ByteFormat::LittleEndian) # type F32
    f.write_bytes(0_u64, IO::ByteFormat::LittleEndian) # offset

    # Pad to alignment (32 bytes)
    pos = f.pos
    pad = (32 - (pos % 32)) % 32
    pad.to_i32.times { f.write_byte(0_u8) }

    # Tensor data: 8 float32 values
    8.times { |i| f.write_bytes((i + 1).to_f32, IO::ByteFormat::LittleEndian) }
  end
end

describe SHAInet::GGUF do
  test_path = File.tempname("test", ".gguf")

  before_each { build_test_gguf(test_path) }
  after_each { File.delete(test_path) if File.exists?(test_path) }

  it "parses the header and metadata" do
    gf = SHAInet::GGUF::File.open(test_path)
    gf.version.should eq 3_u32
    gf.metadata.size.should eq 3
    gf.meta_string("general.architecture").should eq "llama"
    gf.meta_u32("llama.block_count").should eq 2_u32
    gf.meta_string("general.name").should eq "test"
    gf.close
  end

  it "reads tensor info" do
    gf = SHAInet::GGUF::File.open(test_path)
    gf.tensors.size.should eq 1
    ti = gf.tensors["weight"]
    ti.shape.should eq [4_u64, 2_u64]
    ti.type.should eq SHAInet::GGUF::GGMLType::F32
    ti.element_count.should eq 8_u64
    ti.byte_size.should eq 32_u64 # 8 * 4
    gf.close
  end

  it "reads tensor data" do
    gf = SHAInet::GGUF::File.open(test_path)
    ti = gf.tensors["weight"]
    buf = Bytes.new(ti.byte_size.to_i32)
    gf.read_tensor_data(ti, buf)
    # First value should be 1.0f32
    v = IO::ByteFormat::LittleEndian.decode(Float32, buf[0, 4])
    v.should be_close(1.0, 1e-6)
    # Last value should be 8.0f32
    v = IO::ByteFormat::LittleEndian.decode(Float32, buf[28, 4])
    v.should be_close(8.0, 1e-6)
    gf.close
  end

  it "computes Q4_K byte size correctly" do
    # 256 values per block, 144 bytes per block
    info = SHAInet::GGUF::TensorInfo.new("test", [512_u64, 256_u64], SHAInet::GGUF::GGMLType::Q4_K, 0_u64)
    # 131072 elements / 256 per block = 512 blocks * 144 = 73728
    info.byte_size.should eq 73728_u64
  end

  it "computes Q6_K byte size correctly" do
    info = SHAInet::GGUF::TensorInfo.new("test", [256_u64], SHAInet::GGUF::GGMLType::Q6_K, 0_u64)
    # 256 / 256 = 1 block * 210 = 210
    info.byte_size.should eq 210_u64
  end
end
