module SHAInet::HFLoader
  private def self.qwen2_rope(gf, width, theta)
    freqs = Array.new(width // 2) { |i| (theta ** (-2.0 * i / width)).to_f32 }
    case scaling = gf.meta_string("qwen2.rope.scaling.type")
    when nil, "none"
      return freqs, 1.0
    when "yarn"
      factor = gf.meta_f32("qwen2.rope.scaling.factor").try(&.to_f64) || raise ArgumentError.new("missing YaRN factor")
      original = gf.meta_u32("qwen2.rope.scaling.original_context_length") || raise ArgumentError.new("missing YaRN context")
      raise ArgumentError.new("invalid YaRN parameters") unless factor.finite? && factor >= 1 && original > 0
      # Interpolate low frequencies only, with a linear transition from
      # 32 rotations to one rotation in the original context.
      edge = ->(turns : Int32) { width * Math.log(original / (turns * 2 * Math::PI)) / (2 * Math.log(theta)) }
      low = Math.max(0.0, edge.call(32).floor)
      high = Math.min(width - 1, edge.call(1).ceil)
      freqs.map_with_index! do |freq, i|
        ramp = ((i - low) / Math.max(0.001, high - low)).clamp(0.0, 1.0)
        (freq * (1 - ramp + ramp / factor)).to_f32
      end
      {freqs, (1 + 0.1 * Math.log(factor)) ** 2}
    else
      raise ArgumentError.new("unsupported Qwen2 RoPE scaling: #{scaling}")
    end
  end

  private def self.load_gguf_qwen2(gf : GGUF::File) : Network
    number = ->(key : String) do
      value = gf.meta_u32("qwen2.#{key}").try(&.to_i32) || 0
      raise ArgumentError.new("missing or invalid qwen2.#{key}") unless value.positive?
      value
    end
    d = number.call("embedding_length")
    ff = number.call("feed_forward_length")
    layers = number.call("block_count")
    heads = number.call("attention.head_count")
    kv = number.call("attention.head_count_kv")
    width = d // heads
    eps = (gf.meta_f32("qwen2.attention.layer_norm_rms_epsilon") || 1e-6_f32).to_f64
    theta = (gf.meta_f32("qwen2.rope.freq_base") || 1_000_000_f32).to_f64
    unless d % heads == 0 && heads % kv == 0 && width.even? && theta.finite? && theta > 1 && eps.finite? && eps > 0 &&
           (gf.meta_u32("qwen2.rope.dimension_count") || width) == width &&
           (gf.meta_u32("qwen2.attention.key_length") || width) == width &&
           (gf.meta_u32("qwen2.attention.value_length") || width) == width &&
           (gf.meta_u32("qwen2.attention.sliding_window") || 0) == 0
      raise ArgumentError.new("unsupported Qwen2 attention layout")
    end
    freqs, score_scale = qwen2_rope(gf, width, theta)
    context = number.call("context_length")
    %w[SHAINET_MAX_CONTEXT SHAINET_KV_MAX_CONTEXT].each do |key|
      if cap = ENV[key]?.try(&.to_i?)
        context = Math.min(context, cap) if cap > 0
      end
    end
    tensor = ->(name : String, shape : Array(Int32)) do
      t = gf.tensors[name]? || raise ArgumentError.new("missing Qwen2 tensor #{name}")
      unless t.shape == shape && CPUKernels.supported?(t.type) && shape.first % GGUF::BLOCK_SIZE[t.type][1] == 0
        raise ArgumentError.new("invalid Qwen2 tensor #{name}: #{t.shape} #{t.type}, expected #{shape}")
      end
      t
    end
    weight = ->(name : String, k : Int32, n : Int32) { load_gguf_weight(gf, tensor.call("#{name}.weight", [k, n]), false) }
    norm = ->(name : String) { read_gguf_f32_matrix(gf, tensor.call("#{name}.weight", [d]), 1, d) }
    bias = ->(name : String, n : Int32) { read_gguf_f32_tensor(gf, tensor.call("#{name}.bias", [n])) }
    vocab = gf.tensors["token_embd.weight"]?.try(&.shape[1]?).try(&.to_i32) || 0
    raise ArgumentError.new("invalid Qwen2 vocabulary") unless vocab > 0
    emb = tensor.call("token_embd.weight", [d, vocab])
    net = Network.new
    hammer = !!gf.meta_string("tokenizer.chat_template").try(&.includes?("[BEGIN OF AVAILABLE_TOOLS]"))
    net.qwen2 = Network::Qwen2Config.new(context, hammer)
    net.add_layer(:input, 1)
    net.add_layer(:embedding, d, vocab_size: 1)
    load_gguf_embedding(gf, emb, net.embedding_layer.not_nil!, d)
    @@progress.try &.call(0, layers)
    layers.times do |i|
      prefix = "blk.#{i}"
      net.add_layer(:llama, d, allocate: false, num_heads: heads, num_kv_heads: kv, head_dim: width, ff_hidden: ff, eps: eps)
      block = net.hidden_layers.last.as(LlamaBlock)
      block.force_cpu_attention = true
      block.kv_max_context = nil
      block.rope_theta = theta
      block.rope_freqs = freqs
      block.rope_score_scale = score_scale
      block.norm1.gamma = norm.call("#{prefix}.attn_norm")
      block.norm2.gamma = norm.call("#{prefix}.ffn_norm")
      block.w_q = weight.call("#{prefix}.attn_q", d, d)
      block.w_k = weight.call("#{prefix}.attn_k", d, kv * width)
      block.w_v = weight.call("#{prefix}.attn_v", d, kv * width)
      block.w_o = weight.call("#{prefix}.attn_output", d, d)
      block.b_q = bias.call("#{prefix}.attn_q", d)
      block.b_k = bias.call("#{prefix}.attn_k", kv * width)
      block.b_v = bias.call("#{prefix}.attn_v", kv * width)
      ffn = block.ffn.as(SwiGLUFF)
      ffn.gate_proj = weight.call("#{prefix}.ffn_gate", d, ff)
      ffn.up_proj = weight.call("#{prefix}.ffn_up", d, ff)
      ffn.down_proj = weight.call("#{prefix}.ffn_down", ff, d)
      @@progress.try &.call(i + 1, layers)
    end
    net.add_layer(:output, vocab, activation_function: SHAInet.identity)
    net.output_layers.first.biases = SimpleMatrix.new(1, vocab)
    final_norm = RMSNorm.new(d, eps)
    final_norm.gamma = norm.call("output_norm")
    net.final_norm = final_norm
    net.lm_head_q = weight.call(gf.tensors.has_key?("output.weight") ? "output" : "token_embd", d, vocab)
    net.quantize_weights = true
    gf.normal_access!
    net
  rescue ex
    gf.close
    raise ex
  end
end
