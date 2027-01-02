require "./spec_helper"

# A small qwen4exp GGUF: three Gated DeltaNet layers and one QSA attention layer, PLE on layer 1,
# four hyper-connection streams, a top-2 of 8 MoE. All tensors are F32 so the host path runs
# without quantized kernels. Wide enough that the CPU pool splits the GDN heads and the experts.
private def q4_string(io : IO, s : String)
  io.write_bytes(s.bytesize.to_u64, IO::ByteFormat::LittleEndian)
  io.write(s.to_slice)
end

private alias Q4Meta = Int32 | Float32 | Bool | Array(Bool) | Array(Int32) | Array(UInt64)

private def write_qwen4_gguf(path : String)
  d, hc, lo, vocab = 128, 4, 16, 64
  w = hc * d
  k_heads, v_heads, state = 2, 8, 32
  k_dim, v_dim = k_heads * state, v_heads * state
  n_exp, ff = 8, 64
  meta = {
    "embedding_length" => d, "block_count" => 4, "attention.head_count" => 2, "attention.head_count_kv" => 1,
    "attention.key_length" => 32, "attention.value_length" => 32, "rope.dimension_count" => 16,
    "attention.layer_norm_rms_epsilon" => 1e-6_f32, "rope.freq_base" => 10000_f32,
    "expert_count" => n_exp, "expert_used_count" => 2, "expert_feed_forward_length" => ff,
    "expert_shared_feed_forward_length" => ff, "ssm.conv_kernel" => 4, "ssm.state_size" => state,
    "ssm.group_count" => k_heads, "ssm.time_step_rank" => v_heads, "ssm.inner_size" => v_dim,
    "hyper_connection.count" => hc, "hyper_connection.low_rank" => lo,
    "attention.recurrent_layers" => [true, true, true, false], "full_attention_interval" => 4,
    "attention.compress_ratios" => [0, 0, 0, 4], "attention.indexer.head_count" => 1,
    "attention.indexer.key_length" => 16, "attention.indexer.top_k" => 4,
    "ple.layers" => [1], "ple.ngram_size" => 3, "ple.heads_per_ngram" => 2, "ple.conv_kernel" => 2,
    "ple.eos_token_id" => vocab - 1, "ple.layer_multipliers" => [7919_u64, 104729_u64, 1299709_u64],
    "ple.head_offsets" => [0_u64, 13_u64, 26_u64, 39_u64], "ple.head_vocab_sizes" => [13_u64] * 4,
  } of String => Q4Meta
  shapes = {
    "token_embd.weight" => [d, vocab], "output.weight" => [d, vocab],
    "output_hc_norm.weight" => [w], "output_hc_down.weight" => [w, lo], "output_hc_up.weight" => [lo, w],
    "per_layer_token_embd.weight" => [16, 52],
  }
  4.times do |i|
    p = "blk.#{i}"
    %w[attn ffn].each do |s|
      shapes["#{p}.hc_#{s}_norm.weight"] = [w]
      shapes["#{p}.hc_#{s}_down_inject.weight"] = [w, lo + hc]
      shapes["#{p}.hc_#{s}_up.weight"] = [lo, w]
    end
    shapes["#{p}.ffn_gate_inp.weight"] = [d, n_exp]
    shapes["#{p}.ffn_gate_inp_shexp.weight"] = [d]
    shapes["#{p}.ffn_gate_exps.weight"] = [d, ff, n_exp]
    shapes["#{p}.ffn_up_exps.weight"] = [d, ff, n_exp]
    shapes["#{p}.ffn_down_exps.weight"] = [ff, d, n_exp]
    shapes["#{p}.ffn_gate_shexp.weight"] = [d, ff]
    shapes["#{p}.ffn_up_shexp.weight"] = [d, ff]
    shapes["#{p}.ffn_down_shexp.weight"] = [ff, d]
    if i < 3
      shapes["#{p}.attn_qkv_gate.weight"] = [d, 2 * k_dim + 2 * v_dim]
      shapes["#{p}.ssm_out.weight"] = [v_dim, d]
      shapes["#{p}.ssm_beta_alpha.weight"] = [d, 2 * v_heads]
      shapes["#{p}.ssm_a"] = [v_heads]
      shapes["#{p}.ssm_dt.bias"] = [v_heads]
      shapes["#{p}.ssm_conv1d.weight"] = [4, 2 * k_dim + v_dim]
      shapes["#{p}.ssm_norm.weight"] = [state]
    else
      shapes["#{p}.attn_q.weight"] = [d, 128]
      shapes["#{p}.attn_k.weight"] = [d, 32]
      shapes["#{p}.attn_v.weight"] = [d, 32]
      shapes["#{p}.attn_output.weight"] = [64, d]
      shapes["#{p}.attn_q_norm.weight"] = [32]
      shapes["#{p}.attn_k_norm.weight"] = [32]
      shapes["#{p}.indexer.q_proj.weight"] = [d, 16]
      shapes["#{p}.indexer.k_proj.weight"] = [d, 16]
      shapes["#{p}.indexer.q_norm.weight"] = [16]
      shapes["#{p}.indexer.k_norm.weight"] = [16]
    end
  end
  shapes["blk.1.ple_key.weight"] = [64, w]
  shapes["blk.1.ple_value.weight"] = [64, d]
  %w[key query conv].each { |s| shapes["blk.1.ple_norm_#{s}.weight"] = [w] }
  shapes["blk.1.ple_conv1d.weight"] = [2, w]

  File.open(path, "w") do |f|
    le = IO::ByteFormat::LittleEndian
    f.write_bytes(0x46554747_u32, le)
    f.write_bytes(3_u32, le)
    f.write_bytes(shapes.size.to_u64, le)
    f.write_bytes(meta.size.to_u64 + 1, le)
    q4_string(f, "general.architecture")
    f.write_bytes(8_u32, le)
    q4_string(f, "qwen4exp")
    meta.each do |name, value|
      q4_string(f, "qwen4exp.#{name}")
      case value
      when Bool
        f.write_bytes(7_u32, le)
        f.write_byte(value ? 1_u8 : 0_u8)
      when Float32
        f.write_bytes(6_u32, le)
        f.write_bytes(value, le)
      when Int32
        f.write_bytes(4_u32, le)
        f.write_bytes(value.to_u32, le)
      when Array(Bool)
        f.write_bytes(9_u32, le)
        f.write_bytes(7_u32, le)
        f.write_bytes(value.size.to_u64, le)
        value.each { |v| f.write_byte(v ? 1_u8 : 0_u8) }
      when Array(Int32)
        f.write_bytes(9_u32, le)
        f.write_bytes(4_u32, le)
        f.write_bytes(value.size.to_u64, le)
        value.each { |v| f.write_bytes(v.to_u32, le) }
      when Array(UInt64)
        f.write_bytes(9_u32, le)
        f.write_bytes(10_u32, le)
        f.write_bytes(value.size.to_u64, le)
        value.each { |v| f.write_bytes(v, le) }
      end
    end
    offset = 0_u64
    shapes.each do |name, shape|
      q4_string(f, name)
      f.write_bytes(shape.size.to_u32, le)
      shape.each { |dim| f.write_bytes(dim.to_u64, le) }
      f.write_bytes(0_u32, le)
      f.write_bytes(offset, le)
      offset += ((shape.product * 4 + 31) // 32 * 32).to_u64
    end
    shapes.each do |name, shape|
      f.write(Bytes.new((32 - f.pos % 32) % 32))
      seed = name.bytes.sum(0)
      shape.product.times do |i|
        v = ((seed + i * 41 + i // 3 * 7) % 97 - 48) / 192_f32
        # One strongly decaying head per GDN layer, as Qwen4 has (its alpha reaches ~1e-78).
        v = if name.ends_with?("ssm_a")
              i.zero? ? -0.5_f32 : -400_f32
            elsif name.includes?("norm")
              1_f32 + v / 4
            else
              v
            end
        f.write_bytes(v, le)
      end
    end
  end
end

private def with_qwen4(&)
  path = File.tempname("qwen4", ".gguf")
  old = ENV["SHAINET_MAX_CONTEXT"]?
  begin
    ENV["SHAINET_MAX_CONTEXT"] = "256"
    write_qwen4_gguf(path)
    net = SHAInet::HFLoader.load(path)
    net.use_kv_cache = true
    yield net
  ensure
    ENV["SHAINET_MAX_CONTEXT"] = old
    File.delete?(path)
  end
end

private def last_row(m : SHAInet::SimpleMatrix) : Array(Float64)
  Array.new(m.cols) { |c| m[m.rows - 1, c] }
end

describe "Qwen4 on the CPU" do
  it "decodes finite logits after a prefill, as a full pass does" do
    pending! "host path only" if SHAInet::CUDA.fully_available?
    with_qwen4 do |net|
      prompt = [3, 17, 5, 39, 8, 22, 11, 1, 30, 14, 2, 27]
      logits = net.run(prompt, stealth: true, return_matrix: true).as(SHAInet::SimpleMatrix)
      last_row(logits).all?(&.finite?).should be_true
      net.save_cache!(prompt.size)
      seq = prompt.dup
      4.times do
        row = last_row(logits)
        id = row.index!(row.max)
        seq << id
        logits = net.run([id], stealth: true, return_matrix: true).as(SHAInet::SimpleMatrix)
        last_row(logits).all?(&.finite?).should be_true
      end
      net.clear_cache!
      full = net.run(seq, stealth: true, return_matrix: true).as(SHAInet::SimpleMatrix)
      want = last_row(full)
      got = last_row(logits)
      got.each_with_index { |v, i| v.should be_close(want[i], 1e-4 * (1 + want[i].abs)) }
    end
  end

  it "gives the same bits on the CPU pool as on one thread" do
    pending! "host path only" if SHAInet::CUDA.fully_available?
    with_qwen4 do |net|
      prompt = Array.new(80) { |i| (i * 37 + 11) % 63 }
      pass = -> do
        net.clear_cache!
        a = last_row(net.run(prompt, stealth: true, return_matrix: true).as(SHAInet::SimpleMatrix))
        b = last_row(net.run([5], stealth: true, return_matrix: true).as(SHAInet::SimpleMatrix))
        a + b
      end
      pooled = pass.call
      # Split every loop, however small, as a Qwen4-size prefill does.
      split = begin
        SHAInet::CPUKernels.min_cost = 1_i64
        pass.call
      ensure
        SHAInet::CPUKernels.min_cost = 131072_i64
      end
      # A job on the pool runs every nested parallel call inline, so this is the one-thread reference.
      serial = [] of Float64
      SHAInet::CPUKernels.parallel(2, 1_i64 << 30) { |first, _| serial = pass.call if first == 0 }
      pooled.all?(&.finite?).should be_true
      pooled.should eq(serial)
      split.should eq(serial)
    end
  end
end
