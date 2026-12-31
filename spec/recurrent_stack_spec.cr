require "./spec_helper"

private def with_recurrent_model(huginn : Bool, width = 4, *, threshold = 1.0, exit_step : Int32? = nil, std = 0.0, steps = 3, &)
  dir = File.tempname("recurrent")
  Dir.mkdir(dir)
  begin
    shapes = {"lm_head.weight" => [5, width]}
    if huginn
      config = {
        model_type: "huginn_raven", n_embd: width, intermediate_size: width, n_heads: 1, head_dim: width,
        norm_eps: 1e-6, rope_base: 10000.0, n_layers: 3, mean_recurrence: steps, padded_vocab_size: 5,
        n_layers_in_prelude: 1, n_layers_in_recurrent_block: 1, n_layers_in_coda: 1, block_size: 8,
        qk_bias: true, init_values: {std: std},
      }.to_json
      shapes["transformer.wte.weight"] = [5, width]
      shapes["transformer.adapter.weight"] = [width, width * 2]
      shapes["transformer.ln_f.weight"] = [width]
      %w[prelude core_block coda].each do |group|
        p = "transformer.#{group}.0"
        shapes["#{p}.attn.Wqkv.weight"] = [3 * width, width]
        shapes["#{p}.attn.qk_bias"] = [2, 1, 1, width]
        shapes["#{p}.attn.proj.weight"] = [width, width]
        shapes["#{p}.mlp.fc.weight"] = [2 * width, width]
        shapes["#{p}.mlp.proj.weight"] = [width, width]
        (1..4).each { |i| shapes["#{p}.norm_#{i}.weight"] = [width] }
      end
    else
      config = {
        model_type: "ouro", hidden_size: width, intermediate_size: width, num_attention_heads: 1, head_dim: width,
        num_hidden_layers: 2, total_ut_steps: steps, rms_norm_eps: 1e-6, rope_theta: 10000.0, vocab_size: 5,
        max_position_embeddings: 8, early_exit_threshold: threshold, early_exit_step: exit_step,
      }.to_json
      shapes["model.embed_tokens.weight"] = [5, width]
      shapes["model.norm.weight"] = [width]
      shapes["model.early_exit_gate.weight"] = [1, width]
      shapes["model.early_exit_gate.bias"] = [1]
      2.times do |i|
        p = "model.layers.#{i}"
        %w[q k v o].each { |w| shapes["#{p}.self_attn.#{w}_proj.weight"] = [width, width] }
        %w[gate up down].each { |w| shapes["#{p}.mlp.#{w}_proj.weight"] = [width, width] }
        %w[input_layernorm input_layernorm_2 post_attention_layernorm post_attention_layernorm_2].each do |name|
          shapes["#{p}.#{name}.weight"] = [width]
        end
      end
    end
    File.write(File.join(dir, "config.json"), config)
    data = IO::Memory.new
    header = shapes.map do |name, shape|
      offset = data.size
      seed = name.bytes.sum(0)
      shape.product.times do |i|
        value = ((i * 37 + i // 3 * 11 + seed * 17) % 101 - 50) / 128.0
        value += 1.0 if shape.size == 1 && shape[0] > 1
        data.write_bytes(value.to_f32, IO::ByteFormat::LittleEndian)
      end
      {name, {dtype: "F32", shape: shape, data_offsets: [offset, data.size]}}
    end.to_h.to_json
    File.open(File.join(dir, "model.safetensors"), "wb") do |f|
      f.write_bytes(header.bytesize.to_u64, IO::ByteFormat::LittleEndian)
      f << header
      f.write(data.to_slice)
    end
    yield dir
  ensure
    File.delete?(File.join(dir, "model.safetensors"))
    File.delete?(File.join(dir, "config.json"))
    Dir.delete(dir)
  end
end

private def recurrent_logits(net, ids)
  net.run(ids, return_matrix: true, stealth: true).as(SHAInet::SimpleMatrix)
end

private def recurrent_reference(dir)
  net = SHAInet::HFLoader.load(dir)
  # FP32 golden values are not a tolerance for lossy device KV storage.
  net.recurrent_stack.not_nil!.attention_blocks.each(&.force_cpu_attention=(true))
  net
end

describe SHAInet::RecurrentStack do
  {false, true}.each do |huginn|
    name = huginn ? "Huginn" : "Ouro"
    it "shares #{name} weights, but rewinds every logical KV cache independently" do
      with_recurrent_model(huginn, std: 0.1) do |dir|
        net = recurrent_reference(dir)
        blocks = net.recurrent_stack.not_nil!.attention_blocks
        blocks.size.should eq(huginn ? 5 : 6)
        unless SHAInet::CUDA.fully_available?
          net.recurrent_stack.not_nil!.kv_bytes_per_token.should eq(blocks.size * 2 * 4 * 4)
        end
        first = blocks[huginn ? 1 : 0]
        first.should_not be(blocks[2])
        first.w_q.as(SHAInet::SimpleMatrix).should be(blocks[2].w_q.as(SHAInet::SimpleMatrix))
        first.ffn.should be(blocks[2].ffn)
        expected = recurrent_logits(net, [1, 3, 2]).data
        net.cached_positions.should eq(0)
        net.use_kv_cache = true
        recurrent_logits(net, [1, 3])
        blocks.map(&.cached_length).uniq!.should eq([2])
        net.save_cache!(2)
        snapshot = net.snapshot_cache
        recurrent_logits(net, [2]).data.each_with_index { |v, i| v.should be_close(expected[i], 1e-5) }
        net.restore_cache!.should eq(2)
        net.verify([2, 1]).rows.should eq(2)
        net.commit_verify!(2, [2, 1], 1)
        blocks.map(&.cached_length).uniq!.should eq([3])
        net.clear_cache!
        net.restore_cache_snapshot!(snapshot).should be_true
        recurrent_logits(net, [2]).data.each_with_index { |v, i| v.should be_close(expected[i], 1e-5) }
        expect_raises(ArgumentError) { recurrent_logits(net, [1] * 6) }
        blocks.map(&.cached_length).uniq!.should eq([3])
      end
    end

    it "matches independent FP32 #{name} logits with and without chunking" do
      # NumPy reference: full causal attention, with adjacent RoPE pairs
      # for Huginn and zero initial latents (std=0) to eliminate RNG drift.
      expected = huginn ? [0.44855326, 0.19149788, -0.2834742, 0.38112065, 0.12406518] : [-0.04077087, -0.4875184, -0.19087619, 0.08684576, -0.35990173]
      previous = SHAInet::Network.prefill_rows
      begin
        with_recurrent_model(huginn) do |dir|
          net = recurrent_reference(dir)
          [false, true].each do |cached|
            net.use_kv_cache = cached
            SHAInet::Network.prefill_rows = 2
            out = recurrent_logits(net, [1, 3, 2])
            out.rows.should eq(1)
            expected.each_with_index { |v, i| out[0, i].should be_close(v, 1e-5) }
          end
        end
      ensure
        SHAInet::Network.prefill_rows = previous
      end
    end
  end

  it "selects different Ouro passes per token while filling all KV histories" do
    previous = SHAInet::Network.prefill_rows
    SHAInet::Network.prefill_rows = 2
    with_recurrent_model(false, threshold: 0.34) do |dir|
      net = recurrent_reference(dir)
      net.use_kv_cache = true
      net.all_logits = true
      logits = recurrent_logits(net, [1, 3, 2])
      # First-step CDFs: 0.321, 0.358, 0.300. Rows 0 and 2 exit on pass two.
      [-0.15824425, 0.8721601, 0.04816347].each_with_index { |v, i| logits[i, 0].should be_close(v, 1e-5) }
      net.recurrent_stack.not_nil!.attention_blocks.map(&.cached_length).uniq!.should eq([3])
    end
  ensure
    SHAInet::Network.prefill_rows = previous if previous
  end

  it "gives an explicit zero-based Ouro exit step precedence over the threshold" do
    with_recurrent_model(false, threshold: 0.34, exit_step: 0) do |dir|
      net = recurrent_reference(dir)
      recurrent_logits(net, [1, 3, 2])[0, 0].should be_close(-0.38479915, 1e-5)
    end
  end

  {false, true}.each do |huginn|
    it "keeps #{huginn ? "Huginn" : "Ouro"} Q8 passes on device through prefill and decode", tags: "cuda" do
      pending! "no CUDA" unless SHAInet::CUDA.fully_available? && SHAInet::CUDA.prefill_attn_kernels_available?
      with_recurrent_model(huginn, huginn ? 96 : 128) do |dir|
        net = SHAInet::HFLoader.load(dir, quantize: true, bits: 8)
        blocks = net.recurrent_stack.not_nil!.attention_blocks
        first = blocks[huginn ? 1 : 0]
        first.w_q.as(SHAInet::QuantizedCudaMatrix).should be(blocks[2].w_q.as(SHAInet::QuantizedCudaMatrix))
        first.kv_dtype.q4?.should be_false if huginn
        net.use_kv_cache = true
        expected = recurrent_logits(net, [1, 3, 2]).data
        net.clear_cache!
        recurrent_logits(net, [1, 3])
        actual = recurrent_logits(net, [2]).data
        blocks.each do |b|
          b.host_kv_bytes.should eq(0)
          b.cached_length.should eq(3)
        end
        scale = expected.max_of(&.abs)
        scale.should be > 0
        actual.each_with_index { |v, i| v.should be_close(expected[i], scale * 0.01) }
      end
    end
  end

  it "rejects a malformed loop schedule rather than falling back to a single pass" do
    with_recurrent_model(false, steps: 0) do |dir|
      expect_raises(ArgumentError, /recurrent depth/) { SHAInet::HFLoader.load(dir) }
    end
  end

  it "matches the independent Ouro-1.4B greedy IDs at all three prompt positions", tags: "perf" do
    path = ENV["OURO_14B_DIR"]?
    pending! "set OURO_14B_DIR to the ByteDance/Ouro-1.4B SafeTensors directory" unless path
    net = SHAInet::HFLoader.load(path, quantize: SHAInet::CUDA.fully_available?, bits: 8)
    net.use_kv_cache = true
    net.all_logits = true
    scores = recurrent_logits(net, [1, 3, 2])
    Array.new(3) { |i| SHAInet::Sampler.greedy(scores, i) }.should eq([15659, 198, 198])
    net.recurrent_stack.not_nil!.attention_blocks.map(&.cached_length).should eq([3] * 96)
  end
end
