module SHAInet::HFLoader
  # GGUF projections remain memory mapped. Loop conditioning depends on
  # depth alone, so evaluate it once rather than on every generated token.
  private class DoryLoader
    alias GDP = GatedDeltaProduct
    alias Stack = DoryStack

    @d : Int32
    @ff : Int32
    @heads : Int32
    @kv : Int32
    @hd : Int32
    @eps : Float32
    @groups : Int32
    @sk : Int32
    @hv : Int32
    @inner : Int32
    @writes : Int32
    @kernel : Int32
    @cond : Int32
    @rank : Int32
    @max_loops : Int32
    @loops : Int32
    @last_loop : Bool
    @q8 : Bool
    @device : DoryDevice?
    @mix : Bool
    @pattern : String
    @input : Int32
    @core : Int32
    @output : Int32
    @weights = {} of String => GGUFHostMatrix
    @products = {} of Int32 => GDP::Weights
    @shared = {} of Int32 => LlamaBlock

    def initialize(@file : GGUF::File)
      @d = number("embedding_length")
      @ff = number("feed_forward_length")
      @heads = number("attention.head_count")
      @kv = number("attention.head_count_kv")
      @hd = number("attention.key_length")
      @eps = @file.meta_f32("dory2.attention.layer_norm_rms_epsilon") || raise "missing RMS epsilon"
      @groups = number("ssm.group_count")
      @sk = number("ssm.state_size")
      @hv = number("ssm.time_step_rank")
      @inner = number("ssm.inner_size")
      @writes = number("ssm.householder_count")
      @kernel = number("ssm.conv_kernel")
      @cond = number("loop_conditioning.hidden_size")
      @rank = number("loop_adapter_rank")
      @max_loops = number("loop_conditioning.max_loops")
      @mix = @file.metadata["dory2.loop_input_mixing"].as(Bool)
      @pattern = text("layer_pattern")
      @input = number("input_layer_count")
      @core = number("recurrent_layer_count")
      @output = number("output_layer_count")
      @loops = ENV["SHAINET_DORY_LOOPS"]?.try(&.to_i) || number("num_loops")
      mode = ENV["SHAINET_DORY_KV"]? || text("recurrent_kv_cache_mode")
      raise ArgumentError.new("SHAINET_DORY_KV must be per_loop or last_loop") unless mode.in?("per_loop", "last_loop")
      @last_loop = mode == "last_loop"
      dtype = ENV.fetch("SHAINET_DORY_KV_DTYPE", "f32")
      raise ArgumentError.new("SHAINET_DORY_KV_DTYPE must be f32 or q8") unless dtype.in?("f32", "q8")
      @q8 = dtype == "q8"
      unless @max_loops.in?(1..4) && @loops.in?(1..@max_loops)
        raise ArgumentError.new("Dory2 loop count must be in 1..#{@max_loops} (at most 4)")
      end
      unless @pattern.size == number("block_count") && @pattern.size == @input + @core + @output &&
             @core > 0 && @pattern.matches?(/\A[M*-]+\z/) && @pattern.includes?('*') &&
             {@d, @ff, @heads, @kv, @hd, @groups, @sk, @hv, @inner, @cond}.all?(&.positive?) &&
             @heads % @kv == 0 && @hd == number("attention.value_length") && @hd.even? &&
             @hv % @groups == 0 && @inner % @hv == 0 && @writes.in?(1..16) && @kernel >= 2 &&
             @cond.even? && @rank <= @d && @eps.finite? && @eps > 0
        raise ArgumentError.new("invalid Dory2 layout or attention dimensions")
      end
      if ENV["SHAINET_DORY_DEVICE"]? == "1"
        raise ArgumentError.new("Dory2 CUDA uses SHAINET_KV_DTYPE, not the CPU Q8 cache") if @q8
        raise ArgumentError.new("Dory2 CUDA supports GDP key widths up to 64") if @sk > 64
        @device = DoryDevice.new
      end
    end

    private def number(key)
      (@file.meta_u32("dory2.#{key}") || raise "missing dory2.#{key}").to_i32
    end

    private def text(key)
      @file.meta_string("dory2.#{key}") || raise "missing dory2.#{key}"
    end

    private def tensor(name, shape)
      t = @file.tensors[name]? || raise ArgumentError.new("missing Dory2 tensor #{name}")
      raise ArgumentError.new("expected #{name} #{shape}, got #{t.shape}") unless t.shape == shape
      t
    end

    private def values(name, shape)
      t = tensor(name, shape)
      raise ArgumentError.new("invalid Dory2 control tensor #{name}") unless t.type.f32? || t.type.bf16? || t.type.f16?
      HFLoader.read_gguf_f32_tensor_pub(@file, t)
    end

    private def weight(name : String, k : Int32, n : Int32, *, resident = true)
      @weights[name] ||= begin
        t = tensor("#{name}.weight", [k, n])
        scale = t.type.nvfp4? ? values("#{name}.scale", [1]).first : 1_f32
        raise ArgumentError.new("invalid Dory2 scale for #{name}") unless scale.finite? && scale > 0
        w = GGUFHostMatrix.new(k, n, t.type, @file.tensor_ptr(t).not_nil!, t.byte_size, scale: scale)
        @device.try(&.weight(w)) if resident
        w
      end
    end

    private def row(name, width)
      result = SimpleMatrix.new(1, width)
      result.data.to_unsafe.copy_from(values(name, [width]).to_unsafe, width)
      result
    end

    private def norm(name)
      result = RMSNorm.new(@d, @eps.to_f64)
      result.gamma = row("#{name}.weight", @d)
      result.to_gpu! if @device && name != "output_norm"
      result
    end

    private def linear(name, k, n)
      # Conditioning is precomputed on the host. Only state_update runs
      # again after loading.
      Stack::Linear.new(weight(name, k, n, resident: name == "state_update"), row("#{name}.bias", n))
    end

    private def condition(step)
      features = SimpleMatrix.new(1, 2 * @cond)
      half = @cond // 2
      {(step + 1) / @loops, @loops / @max_loops}.each_with_index do |v, j|
        half.times do |i|
          angle = 100_f32 * v.to_f32 * Math.exp(-Math.log(100_f32) / half * i)
          features[0, j * @cond + i] = Math.cos(angle)
          features[0, j * @cond + half + i] = Math.sin(angle)
        end
      end
      h = linear("loop_cond_up", 2 * @cond, @cond).call(features)
      h.data.map! { |v| v / (1_f32 + Math.exp(-v)) }
      linear("loop_cond_down", @cond, @cond).call(h)
    end

    private def vector(name, c, shift = 0_f32, width = @d)
      y = linear(name, @cond, width).call(c)
      y.data.map! { |v| v + shift }
      y
    end

    private def attention(p)
      b = LlamaBlock.new(@d, @heads, 1, @eps.to_f64, num_kv_heads: @kv, head_dim: @hd, allocate: false)
      b.force_cpu_attention = !@device
      b.enable_host_q8! if @q8
      b.kv_max_context = nil                    # Grow on demand, never reserve 256K on the first token.
      b.rope_freqs = Array.new(@hd // 2, 0_f32) # No positional rotation in Dory2.
      b.w_q = projection("#{p}.attn_q", @d, @heads * @hd)
      b.w_k = projection("#{p}.attn_k", @d, @kv * @hd)
      b.w_v = projection("#{p}.attn_v", @d, @kv * @hd)
      b.w_o = projection("#{p}.attn_output", @heads * @hd, @d)
      b
    end

    private def projection(name, k, n) : QuantizedWeight
      w = weight(name, k, n)
      @device.try(&.weight(w)) || w
    end

    private def product(p)
      kd = @groups * @sk
      channels = (@writes + 1) * kd + @writes * @inner
      conv = ShortConv.new(channels, @kernel)
      taps = values("#{p}.ssm_conv1d.weight", [@kernel, channels])
      channels.times { |i| @kernel.times { |j| conv.weight[i, j] = taps[(i + 1) * @kernel - 1 - j] } }
      GDP::Weights.new(weight("#{p}.attn_q", @d, kd), weight("#{p}.attn_k", @d, kd * @writes),
        weight("#{p}.attn_v", @d, @inner * @writes), weight("#{p}.attn_gate", @d, @inner),
        weight("#{p}.ssm_alpha", @d, @hv), weight("#{p}.ssm_beta", @d, @hv * @writes),
        weight("#{p}.ssm_out", @inner, @d), values("#{p}.ssm_a", [@hv]), values("#{p}.ssm_dt.bias", [@hv]),
        conv, values("#{p}.ssm_norm.weight", [@inner]))
    end

    private def layers(start, count, c : SimpleMatrix? = nil)
      Array.new(count) do |j|
        i = start + j
        p = "blk.#{i}"
        op = case @pattern[i]
             when '-' then Stack::MLP.new(weight("#{p}.ffn_up", @d, @ff), weight("#{p}.ffn_down", @ff, @d))
             when '*' then @last_loop ? (@shared[i] ||= attention(p)) : attention(p)
             else
               weights = @products[i] ||= product(p)
               GDP.new(weights, @groups, @eps)
             end
        if c
          if @rank > 0
            adapter = Stack::Adapter.new(weight("#{p}.loop_adapter_down", @d, @rank), weight("#{p}.loop_adapter_up", @rank, @d),
              vector("#{p}.loop_adapter_gate", c, width: @rank))
          end
          mod = Stack::Modulation.new(vector("#{p}.loop_gamma", c, 1_f32), vector("#{p}.loop_beta", c),
            vector("#{p}.loop_gate", c, 1_f32), adapter)
        end
        Stack::Layer.new(norm("#{p}.attn_norm"), op, mod)
      end
    end

    def load : Network
      context = number("context_length")
      {"SHAINET_MAX_CONTEXT", "SHAINET_KV_MAX_CONTEXT"}.each do |key|
        if cap = ENV[key]?.try(&.to_i?)
          context = Math.min(context, cap) if cap > 0
        end
      end
      emb = @file.tensors["token_embd.weight"]
      vocab = emb.shape[1].to_i32
      unless vocab > 0 && emb.shape == [@d, vocab] &&
             (emb.type.bf16? || emb.type.f16? || emb.type.f32? || emb.type.q4_k? || emb.type.q8_0?) &&
             @d % GGUF::BLOCK_SIZE[emb.type][1] == 0
        raise ArgumentError.new("invalid Dory2 embedding")
      end
      net = Network.new
      net.add_layer(:input, 1)
      net.add_layer(:embedding, @d, vocab_size: 1)
      net.embedding_layer.not_nil!.row_embedding = {@file.tensor_ptr(emb).not_nil!, emb.type, vocab, @d}
      input = layers(0, @input)
      conditions = Array.new(@loops) { |i| condition(i) }
      passes = conditions.map_with_index do |c, i|
        if i > 0
          mix = vector("loop_input_mix", c) if @mix
          entry = Stack::Entry.new(norm("loop_entry_norm"), vector("loop_entry_gamma", c, 1_f32), vector("loop_entry_beta", c), mix)
        end
        Stack::Pass.new(layers(@input, @core, c), entry, vector("loop_exit_gate", c, i.zero? ? 1_f32 : 0_f32))
      end
      alpha = values("state_alpha.weight", [@d]).map! { |x| Math.max(x, 0_f32) + Math.log1p(Math.exp(-x.abs)) }
      stack = Stack.new(input, passes, layers(@input + @core, @output, conditions.last),
        linear("state_update", @d, @d), alpha, context, @last_loop, @device)
      net.add_dory_stack(stack)
      net.add_layer(:output, vocab, activation_function: SHAInet.identity)
      net.output_layers.first.biases = SimpleMatrix.new(1, vocab)
      net.final_norm = norm("output_norm")
      net.lm_head_q = projection(@file.tensors.has_key?("output.weight") ? "output" : "token_embd", @d, vocab)
      net.quantize_weights = true
      @file.normal_access!
      Log.info { "gguf: Dory2 #{@device ? "CUDA" : "CPU"}, #{@loops} loops, #{stack.attention_blocks.size} KV caches, #{stack.kv_bytes_per_token} KV bytes/token" }
      net
    end
  end
end
