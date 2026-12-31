module SHAInet::HFLoader
  private def self.load_recurrent(dir : String, json : JSON::Any, quantize : Bool, bits : Int32) : Network
    sf = open_safetensors(dir)
    begin
      RecurrentLoader.new(sf, json, quantize && CUDA.fully_available?, bits).load
    ensure
      sf.close
    end
  end

  private class RecurrentLoader
    @offload : Bool
    @huginn : Bool
    @d : Int32
    @ff : Int32
    @heads : Int32
    @kv : Int32
    @hd : Int32
    @eps : Float64
    @theta : Float64
    @steps : Int32
    @context : Int32
    @total : Int32
    @loaded = 0

    def initialize(@sf : SafeTensors::File | SafeTensors::ShardedFile, @config : JSON::Any, @quantize : Bool, @bits : Int32)
      @huginn = @config["model_type"].as_s == "huginn_raven"
      @d = positive(@huginn ? "n_embd" : "hidden_size")
      @ff = positive("intermediate_size")
      @heads = positive(@huginn ? "n_heads" : "num_attention_heads")
      @kv = @config["num_key_value_heads"]?.try(&.as_i) || @heads
      @hd = @config["head_dim"]?.try(&.as_i) || @d // @heads
      @eps = @config[@huginn ? "norm_eps" : "rms_norm_eps"].as_f
      @theta = @config[@huginn ? "rope_base" : "rope_theta"].as_f
      @total = positive(@huginn ? "n_layers" : "num_hidden_layers")
      @steps = @huginn ? positive("mean_recurrence") : (@config["total_ut_steps"]?.try(&.as_i) || 4)
      @context = positive(@huginn ? "block_size" : "max_position_embeddings")
      {"SHAINET_MAX_CONTEXT", "SHAINET_KV_MAX_CONTEXT"}.each do |key|
        if cap = ENV[key]?.try(&.to_i?)
          @context = Math.min(@context, cap) if cap > 0
        end
      end
      unless @steps > 0 && @kv > 0 && @heads % @kv == 0 && @hd > 0 && @hd.even? && @eps > 0 && @theta > 0
        raise ArgumentError.new("invalid recurrent depth, attention dimensions or normalization parameters")
      end
      @offload = ENV["SHAINET_DENSE_OFFLOAD"]? == "1"
      raise ArgumentError.new("dense offload requires CUDA Q4") if @offload && !(@quantize && @bits == 4)
    end

    private def positive(key)
      value = @config[key].as_i
      raise ArgumentError.new("#{key} must be positive") unless value > 0
      value
    end

    def load : Network
      vocab = positive(@huginn ? "padded_vocab_size" : "vocab_size")
      embedding = @huginn ? "transformer.wte.weight" : "model.embed_tokens.weight"
      tied = @config[@huginn ? "tie_embeddings" : "tie_word_embeddings"]?.try(&.as_bool) || false
      head = tied && !@sf.has_tensor?("lm_head.weight") ? embedding : "lm_head.weight"
      net = Network.new
      net.add_layer(:input, 1)
      net.add_layer(:embedding, @d, vocab_size: 1)
      emb = net.embedding_layer.not_nil!
      validate(embedding, [vocab, @d])
      emb.embeddings = @sf.read_matrix(embedding)
      emb.to_host!
      stack = @huginn ? huginn : ouro
      if (reserved = ENV["SHAINET_KV_MAX_CONTEXT"]?.try(&.to_i?)) && reserved > @context
        stack.attention_blocks.each(&.kv_max_context=(@context))
      end
      net.add_recurrent_stack(stack)
      net.add_layer(:output, vocab, activation_function: SHAInet.identity)
      out = net.output_layers.first
      out.biases = SimpleMatrix.new(1, vocab)
      out.weights = projection(head, @d, vocab)
      if @quantize
        net.quantize!(@bits, offload: @offload)
        out.weights = SimpleMatrix.new(0, 0)
      end
      Log.info { "recurrent: #{@steps} passes, #{stack.attention_blocks.size} logical layers, #{stack.kv_bytes_per_token} KV bytes/token" }
      net
    end

    private def validate(name, shape)
      info = @sf.tensors[name]? || raise ArgumentError.new("missing recurrent weight #{name}")
      unless info.shape == shape && info.data_offset_end - info.data_offset_start == shape.product(1_i64) * info.dtype.byte_size
        raise ArgumentError.new("invalid #{name}: expected #{shape}, got #{info.shape}")
      end
    end

    private def projection(name, k, n)
      validate(name, [n, k])
      @sf.read_matrix_transposed(name)
    end

    private def norm(name)
      validate(name, [@d])
      result = RMSNorm.new(@d, @eps)
      result.gamma = @sf.read_matrix(name)
      result
    end

    private def layer(prefix, steps)
      block = LlamaBlock.new(@d, @heads, @ff, @eps, @theta, @kv, @hd, allocate: false)
      ffn = block.ffn.as(SwiGLUFF)
      if @huginn
        huginn_attention(block, prefix)
        fc = projection("#{prefix}.mlp.fc.weight", @d, 2 * @ff)
        ffn.gate_proj = fc.slice_cols(0, @ff)
        ffn.up_proj = fc.slice_cols(@ff, @ff)
        ffn.down_proj = projection("#{prefix}.mlp.proj.weight", @ff, @d)
        names = %w[norm_1 norm_2 norm_3 norm_4]
      else
        block.w_q = projection("#{prefix}.self_attn.q_proj.weight", @d, @heads * @hd)
        block.w_k = projection("#{prefix}.self_attn.k_proj.weight", @d, @kv * @hd)
        block.w_v = projection("#{prefix}.self_attn.v_proj.weight", @d, @kv * @hd)
        block.w_o = projection("#{prefix}.self_attn.o_proj.weight", @heads * @hd, @d)
        ffn.gate_proj = projection("#{prefix}.mlp.gate_proj.weight", @d, @ff)
        ffn.up_proj = projection("#{prefix}.mlp.up_proj.weight", @d, @ff)
        ffn.down_proj = projection("#{prefix}.mlp.down_proj.weight", @ff, @d)
        names = %w[input_layernorm input_layernorm_2 post_attention_layernorm post_attention_layernorm_2]
      end
      n1, n2, n3, n4 = names.map { |name| norm("#{prefix}.#{name}.weight") }
      block.norm1.gamma = n1.gamma
      block.norm2.gamma = n3.gamma
      result = RecurrentStack::Layer.new(block, n2, n4, steps)
      result.quantize!(@bits, @offload) if @quantize
      @loaded += 1
      HFLoader.progress.try &.call(@loaded, @total)
      result
    end

    private def ouro
      types = @config["layer_types"]?.try(&.as_a?)
      if (types && (types.size != @total || types.any? { |t| t.as_s != "full_attention" })) ||
         @config["use_sliding_window"]?.try(&.as_bool?) || @config["rope_scaling"]?.try(&.raw) ||
         (@config["hidden_act"]?.try(&.as_s) || "silu") != "silu"
        raise ArgumentError.new("Ouro requires full attention, unscaled RoPE and SiLU")
      end
      step = @config["early_exit_step"]?.try(&.as_i?)
      threshold = @config["early_exit_threshold"]?.try(&.raw.as?(Number)).try(&.to_f64) || 1.0
      raise ArgumentError.new("invalid early_exit_step") if step && !step.in?(0...@steps)
      raise ArgumentError.new("invalid early_exit_threshold") unless threshold.in?(0.0..1.0)
      if !step && threshold < 1.0
        validate("model.early_exit_gate.weight", [1, @d])
        validate("model.early_exit_gate.bias", [1])
        gate = RecurrentStack::ExitGate.new(@sf.read_f32("model.early_exit_gate.weight"),
          @sf.read_f32("model.early_exit_gate.bias").first, threshold)
      end
      core = Array.new(@total) { |i| layer("model.layers.#{i}", @steps) }
      RecurrentStack.new(core, norm("model.norm.weight"), @steps, @context, step, gate)
    end

    private def huginn
      before = @config["n_layers_in_prelude"].as_i
      repeated = positive("n_layers_in_recurrent_block")
      after = @config["n_layers_in_coda"].as_i
      unless before >= 0 && after >= 0 && before + repeated + after == @total && @heads * @hd == @d &&
             @heads == @kv && !@config["bias"]?.try(&.as_bool?) && (@config["injection_type"]?.try(&.as_s) || "linear") == "linear"
        raise ArgumentError.new("unsupported Huginn layout")
      end
      prelude = Array.new(before) { |i| layer("transformer.prelude.#{i}", 1) }
      core = Array.new(repeated) { |i| layer("transformer.core_block.#{i}", @steps) }
      coda = Array.new(after) { |i| layer("transformer.coda.#{i}", 1) }
      adapter = projection("transformer.adapter.weight", 2 * @d, @d)
      scale = Math.sqrt(@d.to_f64)
      std = @config["init_values"]?.try(&.["std"]?).try(&.as_f) || Math.sqrt(2.0 / (5 * @d))
      RecurrentStack.new(core, norm("transformer.ln_f.weight"), @steps, @context,
        prelude: prelude, coda: coda, adapter: adapter, embed_scale: scale, init_std: std)
    end

    # Huginn rotates adjacent pairs. Permute only Q/K output channels and
    # biases once at load so both backends can use their half-split RoPE.
    private def huginn_attention(block, prefix)
      qkv = projection("#{prefix}.attn.Wqkv.weight", @d, 3 * @d)
      permutation = Array.new(@d) do |j|
        head, pos = j.divmod(@hd)
        half, i = pos.divmod(@hd // 2)
        head * @hd + 2 * i + half
      end
      q = SimpleMatrix.new(@d, @d)
      k = SimpleMatrix.new(@d, @d)
      @d.times do |r|
        permutation.each_with_index do |src, j|
          q[r, j] = qkv[r, src]
          k[r, j] = qkv[r, @d + src]
        end
      end
      block.w_q, block.w_k = q, k
      block.w_v = qkv.slice_cols(2 * @d, @d)
      block.w_o = projection("#{prefix}.attn.proj.weight", @d, @d)
      if @config["qk_bias"]?.try(&.as_bool?)
        name = "#{prefix}.attn.qk_bias"
        validate(name, [2, 1, @heads, @hd])
        bias = @sf.read_f32(name)
        block.b_q = permutation.map { |j| bias[j] }
        block.b_k = permutation.map { |j| bias[@d + j] }
      end
    end
  end
end
