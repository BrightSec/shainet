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

  File.open(path, "w") do |f|
    write = ->(x : UInt32 | UInt64 | Float32) { f.write_bytes(x, IO::ByteFormat::LittleEndian) }
    write.call(0x46554747_u32)
    write.call(3_u32)
    write.call(tensors.size.to_u64)
    write.call(meta.size.to_u64 + 1)
    write_gguf_string(f, "general.architecture")
    write.call(8_u32)
    write_gguf_string(f, "qwen35")
    meta.each do |name, value|
      write_gguf_string(f, "qwen35.#{name}")
      write.call(4_u32)
      write.call(value.to_u32)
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

describe SHAInet::HFLoader do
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
