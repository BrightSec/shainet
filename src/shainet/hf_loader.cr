require "./safetensors"
require "json"

module SHAInet
  # Load supported models directly from HuggingFace SafeTensors files.
  # No Python, no PyTorch — pure Crystal.
  module HFLoader
    SUPPORTED_MODELS = ["llama", "mistral", "qwen2", "qwen3", "qwen3_moe", "qwen3_5", "ouro", "huginn_raven"]

    # Optional progress reporting for the layer loop. A 30B takes about nine minutes to
    # load and quantize, which is indistinguishable from a hang without this. Set to nil to
    # silence it again. Deliberately a class-level hook rather than a parameter threaded
    # through every architecture loader.
    #
    # The callback receives (layers_done, layers_total).
    @@progress : Proc(Int32, Int32, Nil)? = nil

    def self.progress=(callback : Proc(Int32, Int32, Nil)?)
      @@progress = callback
    end

    def self.progress : Proc(Int32, Int32, Nil)?
      @@progress
    end

    # Experts read between forced collections while loading an MoE layer. Bounds the
    # read/transpose garbage that would otherwise accumulate across a whole layer's
    # experts; 32 keeps the load-time cost small while capturing most of the peak
    # reduction. SHAINET_EXPERT_GC_INTERVAL overrides it; 0 disables the extra
    # collections and restores the old per-layer-only behaviour.
    EXPERT_GC_INTERVAL = begin
      raw = (ENV["SHAINET_EXPERT_GC_INTERVAL"]? || "32").to_i
      raw <= 0 ? Int32::MAX : raw
    end

    # Open a model's weights whether they're a single model.safetensors or
    # sharded (model.safetensors.index.json + model-0000k-of-0000N.safetensors).
    # Returns either a SafeTensors::File or ShardedFile — both expose the same
    # read_matrix / read_f32 / read_f64 / has_tensor? / tensor_names interface
    # used by the loaders.
    def self.open_safetensors(model_dir : String) : SafeTensors::File | SafeTensors::ShardedFile
      single = ::File.join(model_dir, "model.safetensors")
      index = ::File.join(model_dir, "model.safetensors.index.json")
      if ::File.exists?(single)
        SafeTensors::File.new(single)
      elsif ::File.exists?(index)
        SafeTensors::ShardedFile.new(model_dir, index)
      else
        raise "No model.safetensors or model.safetensors.index.json found in #{model_dir}"
      end
    end

    # Generic entry point — reads config.json and dispatches to the right loader.
    def self.load(model_dir : String, quantize : Bool = false, bits : Int32 = 8) : Network
      raise ArgumentError.new("unsupported quantization bits: #{bits} (expected 8 or 4)") unless bits == 8 || bits == 4

      # GGUF file: a single file (not a directory) -- load directly.
      if ::File.file?(model_dir)
        # Peek at the magic bytes to confirm it's GGUF
        magic = ::File.open(model_dir, "r") { |f| buf = Bytes.new(4); f.read_fully(buf); IO::ByteFormat::LittleEndian.decode(UInt32, buf) }
        if magic == GGUF::MAGIC
          return load_gguf_qwen4(model_dir) if gguf_qwen4?(model_dir)
          return load_gguf(model_dir)
        end
        raise "#{model_dir} is a file but not a GGUF (magic: #{magic.to_s(16)})"
      end

      config_path = ::File.join(model_dir, "config.json")
      if !::File.exists?(config_path) && (gguf = gguf_in_dir(model_dir))
        return load(gguf, quantize, bits)
      end
      raise "config.json not found in #{model_dir}" unless ::File.exists?(config_path)

      json = JSON.parse(::File.read(config_path))
      model_type = json["model_type"]?.try(&.as_s) || raise "No model_type in config.json"

      # If model_dir IS a .q4 cache directory (has manifest.json), load from it directly.
      # This lets the user point the agent at the cache after deleting the original bf16 files:
      #   ./agent ~/models/Qwen3.5-9B/.q4
      manifest_path = File.join(model_dir, "manifest.json")
      if File.exists?(manifest_path) && model_type == "qwen3_5"
        config = load_llama_config(config_path)
        types = config.layer_types || default_layer_types(config.num_hidden_layers)
        return load_qwen35_from_cache(model_dir, config, types, model_dir, manifest_path)
      end

      case model_type
      when "ouro", "huginn_raven"
        load_recurrent(model_dir, json, quantize, bits)
      when "llama", "mistral", "qwen2", "qwen3", "qwen3_moe"
        load_llama(model_dir, quantize: quantize, bits: bits)
      when "qwen3_5"
        # quantize/bits MUST be forwarded. Dropping them silently gave a caller that asked for Q4 a
        # full fp32 load instead: 33.9 GiB resident for a 9B, which the OOM killer ends on a 62 GB
        # machine. examples/agent.cr goes through this path.
        load_qwen35(model_dir, quantize: quantize, bits: bits)
      else
        raise "Unsupported model_type: '#{model_type}'. Supported: #{SUPPORTED_MODELS.join(", ")}"
      end
    end

    # LLaMA config
    record LlamaConfig,
      vocab_size : Int32,
      hidden_size : Int32,
      num_attention_heads : Int32,
      num_hidden_layers : Int32,
      intermediate_size : Int32,
      rms_norm_eps : Float64,
      rope_theta : Float64,
      num_key_value_heads : Int32,
      tie_word_embeddings : Bool,
      rope_scaling : JSON::Any?,
      # Fraction of head_dim that RoPE rotates. 1.0 (the default) is full rotary; Qwen3.5 ships
      # 0.25 nested under rope_parameters.
      partial_rotary_factor : Float64,
      head_dim : Int32? = nil,
      num_experts : Int32? = nil,
      num_experts_per_tok : Int32 = 8,
      norm_topk_prob : Bool = true,
      moe_intermediate_size : Int32? = nil,
      # Hybrid linear-attention fields, present on qwen3_5 (Qwen3.5 / Qwen3.6) and absent on
      # every other architecture here. nil layer_types means "every layer is full attention",
      # which is what all the older Qwen and LLaMA configs mean by saying nothing.
      layer_types : Array(String)? = nil,
      linear_conv_kernel_dim : Int32 = 4,
      linear_key_head_dim : Int32 = 128,
      linear_value_head_dim : Int32 = 128,
      linear_num_key_heads : Int32 = 16,
      linear_num_value_heads : Int32 = 32

    # Tensor-name prefixes in a qwen3_5 checkpoint that a TEXT-ONLY load must skip.
    #
    # These are real tensors, not junk: "mtp." is a multi-token-prediction head and the vision
    # entries are the image/video tower. Both are dead weight for text generation, and both
    # would otherwise look like unmapped tensors and mask a genuine mapping gap.
    QWEN35_SKIP_PREFIXES = ["mtp.", "model.visual.", "model.vision_tower.", "visual."]

    def self.qwen35_skip?(name : String) : Bool
      QWEN35_SKIP_PREFIXES.any? { |p| name.starts_with?(p) }
    end

    # The tensor names this loader expects for one qwen3_5 layer, given its type.
    #
    # Kept as data rather than buried in the load loop so it can be diffed against a real
    # checkpoint's index without touching a single weight -- which is how the layout was
    # established in the first place. Guessing these names risks loading the wrong tensor into a
    # correctly shaped slot, which produces fluent nonsense rather than an error.
    #
    # The prefix is "model.language_model." and NOT "model.", because the text backbone sits
    # beside a vision tower. Every other architecture here uses "model.".
    def self.qwen35_layer_tensors(index : Int32, layer_type : String) : Array(String)
      p = "model.language_model.layers.#{index}."
      common = [
        "#{p}input_layernorm.weight",
        "#{p}post_attention_layernorm.weight",
        "#{p}mlp.gate_proj.weight",
        "#{p}mlp.up_proj.weight",
        "#{p}mlp.down_proj.weight",
      ]
      case layer_type
      when "linear_attention"
        common + [
          # One fused projection carrying q, k and v: [q_dim + k_dim + v_dim, d_model].
          "#{p}linear_attn.in_proj_qkv.weight",
          # Alpha and beta, one row per VALUE head.
          "#{p}linear_attn.in_proj_a.weight",
          "#{p}linear_attn.in_proj_b.weight",
          # The output gate, which the paper calls a SiLU gate on the output path.
          "#{p}linear_attn.in_proj_z.weight",
          # One depthwise conv over ALL fused qkv channels: [q+k+v, 1, kernel].
          "#{p}linear_attn.conv1d.weight",
          # Mamba2's per-head decay parameters. Their presence is what confirms the gate
          # parameterization that the paper leaves unstated.
          "#{p}linear_attn.A_log",
          "#{p}linear_attn.dt_bias",
          # Per-head output norm, sized head_v rather than the concatenated v_dim.
          "#{p}linear_attn.norm.weight",
          "#{p}linear_attn.out_proj.weight",
        ]
      when "full_attention"
        common + [
          "#{p}self_attn.q_proj.weight",
          "#{p}self_attn.k_proj.weight",
          "#{p}self_attn.v_proj.weight",
          "#{p}self_attn.o_proj.weight",
          # Qwen3-style per-head QK norms, sized head_dim.
          "#{p}self_attn.q_norm.weight",
          "#{p}self_attn.k_norm.weight",
        ]
      else
        raise ArgumentError.new("unknown layer_type #{layer_type.inspect}")
      end
    end

    # Every text tensor a qwen3_5 load needs, in layer order, plus the embedding and head.
    def self.qwen35_tensor_plan(config : LlamaConfig) : Array(String)
      types = config.layer_types || default_layer_types(config.num_hidden_layers)
      names = ["model.language_model.embed_tokens.weight"]
      types.each_with_index { |t, i| names.concat(qwen35_layer_tensors(i, t)) }
      names << "model.language_model.norm.weight"
      names << "lm_head.weight" unless config.tie_word_embeddings
      names
    end

    # Load a qwen3_5 (Qwen3.5 / Qwen3.6) hybrid stack.
    #
    # Differs from load_llama in four ways, every one of them established by reading a real
    # Qwen3.5-9B checkpoint rather than inferred:
    #
    #   * tensors live under "model.language_model.", not "model.", because the text backbone
    #     sits beside a vision tower
    #   * the stack is hybrid, so each layer is built from layer_types
    #   * a linear layer's q/k/v arrive FUSED in one in_proj_qkv, and its three short-conv
    #     kernels arrive fused in one conv1d
    #   * the output norm is per-head, sized head_v
    #
    # Text-only: the vision tower and the multi-token-prediction head are skipped.
    #
    # max_layers truncates the stack, which exists for verification rather than for use. A full
    # fp32 host load of the 9B needs 33.4 GiB resident (embedding 3.79, lm_head 3.79, and 32
    # layers), which does not reliably fit 62 GiB of RAM alongside anything else -- the first
    # attempt was OOM-killed at 45 GiB. A truncated stack loads the same code paths against the
    # same tensors at a fraction of the memory, so the weight mapping can be exercised before
    # the GPU mixer exists. A truncated model does NOT produce meaningful text.
    # `quantize` quantizes each block INLINE, as soon as its weights are read, rather than after
    # the whole stack is resident. That ordering is the entire point: a Qwen3.5-9B needs 33.9 GiB
    # of fp32 host RAM, which OOM-killed three attempts on a 62 GiB machine, while quantizing per
    # block keeps the peak to one fp32 layer plus the quantized remainder. Q4 puts the same model
    # at roughly 5 GiB.
    def self.load_qwen35(model_dir : String, max_layers : Int32? = nil,
                         quantize : Bool = false, bits : Int32 = 4) : Network
      config_path = ::File.join(model_dir, "config.json")
      if !::File.exists?(config_path) && (gguf = gguf_in_dir(model_dir))
        return load(gguf, quantize, bits)
      end
      raise "config.json not found in #{model_dir}" unless ::File.exists?(config_path)
      config = load_llama_config(config_path)
      types = config.layer_types || default_layer_types(config.num_hidden_layers)
      types = types[0, max_layers] if max_layers && max_layers < types.size
      sf = open_safetensors(model_dir)

      begin
        d = config.hidden_size
        ff = config.intermediate_size
        eps = config.rms_norm_eps
        head_dim = config.head_dim || (d // config.num_attention_heads)
        do_quant = quantize && CUDA.fully_available?

        # Fast path: if a .q4 cache exists from a previous load, read the pre-packed Q4 weights
        # directly, skipping the bf16->fp32->Q4 pipeline that takes ~295 s on a 9B.
        cache_dir = File.join(model_dir, ".q4")
        cache_manifest_path = File.join(cache_dir, "manifest.json")
        if do_quant && bits == 4 && File.exists?(cache_manifest_path)
          return load_qwen35_from_cache(model_dir, config, types, cache_dir, cache_manifest_path)
        end
        Log.warn { "qwen3_5: quantize requested but CUDA kernels are unavailable, staying fp32 (a 9B needs 33.9 GiB of host RAM this way)" } if quantize && !do_quant
        dense_offload = ENV.fetch("SHAINET_DENSE_OFFLOAD", "0") == "1"
        if dense_offload && !(do_quant && bits == 4)
          raise ArgumentError.new("SHAINET_DENSE_OFFLOAD=1 requires 4-bit quantization on a CUDA build; got quantize=#{quantize} bits=#{bits}")
        end

        net = Network.new
        net.add_layer(:input, 1)
        net.add_layer(:embedding, d, vocab_size: config.vocab_size)
        emb_layer = net.hidden_layers.find(&.is_a?(EmbeddingLayer)).as(EmbeddingLayer)
        # Scoped so the read buffer is collectable immediately. Holding it for a tied-weights
        # check would pin 3.79 GiB across the entire load, and this architecture ships an
        # explicit lm_head anyway.
        begin
          embed = sf.read_matrix("model.language_model.embed_tokens.weight")
          config.vocab_size.times { |i| d.times { |j| emb_layer.embeddings[i, j] = embed[i, j] } }
        end
        GC.collect
        @@progress.try &.call(0, types.size)

        # Construct, load and quantize ONE layer at a time.
        #
        # Adding all 32 layers first and loading afterwards allocates every block's fp32 weights
        # up front: on Qwen3.5-9B that is ~32 GiB of zeroed matrices before a single tensor is
        # read, and it OOM-killed the process in 20 seconds at a 43.9 GiB peak with the log still
        # empty. Quantizing per layer cannot help if the allocation already happened, so the
        # construction has to be interleaved too. gated_deltanet layers are not in
        # @transformer_layers (see network_setup), so blocks are tracked through @hidden_layers.
        types.each_with_index do |t, idx|
          p = "model.language_model.layers.#{idx}."
          if t == "linear_attention"
            net.add_layer("gated_deltanet", d, num_heads: config.linear_num_value_heads,
              ff_hidden: ff, num_kv_heads: config.linear_num_key_heads,
              eps: eps, head_dim: config.linear_key_head_dim,
              linear_conv_kernel: config.linear_conv_kernel_dim)
          else
            net.add_layer(:llama, d, num_heads: config.num_attention_heads, ff_hidden: ff,
              num_kv_heads: config.num_key_value_heads, eps: eps, head_dim: config.head_dim)
          end
          just_added = net.hidden_layers.last

          if t == "linear_attention"
            load_qwen35_linear_layer(sf, just_added.as(GatedDeltaNetBlock), p, config)
          else
            block = just_added.as(LlamaBlock)
            block.rope_theta = config.rope_theta
            block.rope_freqs = compute_rope_freqs(config, head_dim)
            # Qwen3.5 rotates only partial_rotary_factor * head_dim leading dimensions (64 of 256
            # on the 9B). Left unset the block rotates all of head_dim, which produced healthy
            # activations and meaningless output.
            block.rotary_dim = (head_dim * config.partial_rotary_factor).round.to_i if config.partial_rotary_factor < 1.0
            # Qwen3.5's full-attention layers are GATED: q_proj packs q and the output gate
            # into one [2 * q_dim, d_model] tensor. Measured on Qwen3.5-9B, q_proj is
            # [8192, 4096] while num_attention_heads * head_dim is 4096.
            #
            # Assigning that straight to w_q silently produced a [4096, 8192] weight in a slot
            # the block believes is [4096, 4096] -- no error, just wrong output. Hence the
            # explicit split and the assertions below.
            q_dim = config.num_attention_heads * head_dim
            qp = sf.read_matrix_transposed("#{p}self_attn.q_proj.weight")
            case qp.cols
            when q_dim
              block.w_q = qp
            when 2 * q_dim
              # INTERLEAVED PER HEAD, not two contiguous halves.
              #
              # HF views q_proj as (num_heads, 2 * head_dim) and chunks on the last dimension, so
              # the outputs run head0_q head0_gate head1_q head1_gate ... A contiguous halving
              # yields two correctly SHAPED tensors each holding interleaved pieces of both, which
              # no shape check can catch and which leaves the model at chance.
              # INTERLEAVED per head, from the reference implementation:
              #
              #   query, gate = torch.chunk(
              #       self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1)
              #
              # The view is (heads, 2 * head_dim) and the chunk is on the LAST dim, so the outputs
              # run head0_q head0_gate head1_q head1_gate ...
              #
              # An earlier revision defaulted this to contiguous on the strength of an NLL sweep
              # (8.94 nats contiguous against 9.35 interleaved). That was reading noise as signal:
              # the spread was a few tenths of a nat on a model still 7 nats from the control, and
              # the reference settles it. Keep the measurement subordinate to the reference when the
              # reference exists.
              wq, wg = if ENV.fetch("SHAINET_Q35_QGATE_LAYOUT", "interleaved") == "contiguous"
                         split_contiguous_halves(qp)
                       else
                         split_head_interleaved(qp, config.num_attention_heads, head_dim)
                       end
              block.w_q = wq
              block.w_gate_attn = wg
            else
              raise "#{p}self_attn.q_proj.weight gives #{qp.cols} columns, expected #{q_dim} (ungated) or #{2 * q_dim} (gated)"
            end
            kv_dim = config.num_key_value_heads * head_dim
            wk = sf.read_matrix_transposed("#{p}self_attn.k_proj.weight")
            wv = sf.read_matrix_transposed("#{p}self_attn.v_proj.weight")
            raise "#{p}self_attn.k_proj.weight gives #{wk.cols} columns, expected #{kv_dim}" unless wk.cols == kv_dim
            raise "#{p}self_attn.v_proj.weight gives #{wv.cols} columns, expected #{kv_dim}" unless wv.cols == kv_dim
            block.w_k = wk
            block.w_v = wv
            wo = sf.read_matrix_transposed("#{p}self_attn.o_proj.weight")
            raise "#{p}self_attn.o_proj.weight gives #{wo.rows}x#{wo.cols}, expected #{q_dim}x#{d}" unless wo.rows == q_dim && wo.cols == d
            block.w_o = wo
            # q_norm / k_norm are standard Qwen3_5RMSNorm, so they carry the +1 offset too.
            attn_hd = config.head_dim || (d // config.num_attention_heads)
            qn = rms_gamma_offset(read_small(sf, cache_dir, idx, "q_norm.bin",
              "#{p}self_attn.q_norm.weight", 1, attn_hd))
            kn = rms_gamma_offset(read_small(sf, cache_dir, idx, "k_norm.bin",
              "#{p}self_attn.k_norm.weight", 1, attn_hd))
            block.q_norm = Array(Float32).new(qn.cols) { |i| qn[0, i].to_f32 }
            block.k_norm = Array(Float32).new(kn.cols) { |i| kn[0, i].to_f32 }
            ffn = block.ffn.as(SwiGLUFF)
            ffn.gate_proj = sf.read_matrix_transposed("#{p}mlp.gate_proj.weight")
            ffn.up_proj = sf.read_matrix_transposed("#{p}mlp.up_proj.weight")
            ffn.down_proj = sf.read_matrix_transposed("#{p}mlp.down_proj.weight")
            block.norm1.gamma = rms_gamma_offset(read_small(sf, cache_dir, idx, "norm1.bin",
              "#{p}input_layernorm.weight", 1, d))
            block.norm2.gamma = rms_gamma_offset(read_small(sf, cache_dir, idx, "norm2.bin",
              "#{p}post_attention_layernorm.weight", 1, d))
          end
          # Quantize BEFORE the next layer is read, so at most one layer's fp32 weights are
          # live at a time. Deferring to a post-load net.quantize! would need the whole fp32
          # stack resident first, which is the peak this exists to avoid.
          if do_quant
            case b = just_added
            when GatedDeltaNetBlock then b.to_gpu!(quantize: true, bits: bits, offload: dense_offload)
            when LlamaBlock         then b.to_gpu!(quantize: true, bits: bits, offload: dense_offload)
            end
          end
          # Collect EVERY layer: a 9B's resident fp32 footprint is 33.4 GiB, so a few hundred
          # MB of retained read transients per layer is the difference between fitting and being
          # OOM-killed. Measured twice on this machine before this was tightened.
          GC.collect
          # Use the same progress callback the agent's UI registers, so the loading bar renders
          # instead of raw Log.info lines.
          @@progress.try &.call(idx + 1, types.size)
        end

        net.add_layer(:output, config.vocab_size, activation_function: SHAInet.identity)
        net.fully_connect

        final_norm = RMSNorm.new(d, eps)
        final_norm.gamma = rms_gamma_offset(sf.read_matrix("model.language_model.norm.weight"))
        net.final_norm = final_norm

        output_layer = net.output_layers.first
        head_name = config.tie_word_embeddings ? "model.language_model.embed_tokens.weight" : "lm_head.weight"
        output_layer.biases = SimpleMatrix.new(1, config.vocab_size)

        # Quantize the lm_head IMMEDIATELY and drop the fp32, rather than assigning it to
        # output_layer.weights and quantizing later. On the 27B the head is 248320x5120 = 4.7 GiB
        # fp32; holding it alive through net.quantize! on top of the resident model was the peak
        # that OOM-killed a dense-offload load at layer 64. Quantizing in place here keeps the
        # transient to one matrix.
        if do_quant
          head_fp32 = sf.read_matrix_transposed(head_name)
          net.lm_head_q = if dense_offload
                            Q4HostMatrix.from_simple(head_fp32)
                          elsif bits == 8
                            QuantizedCudaMatrix.from_simple(head_fp32)
                          else
                            Q4CudaMatrix.from_simple(head_fp32)
                          end
          head_fp32.data.clear
          GC.collect
          # Quantize the blocks (already done inline) and set the flag. The lm_head is done above,
          # so quantize! only re-confirms the blocks; it does not re-materialize the head.
          net.quantize_weights = true
          # The embedding table is gather-only, so device residency costs vocab * d * 4 bytes of
          # VRAM (4.7 GiB here) and buys nothing.
          emb_layer.to_host! if ENV.fetch("SHAINET_EMBED_HOST", "1") != "0"
          GC.collect
          Log.info { "qwen3_5: quantized to #{bits}-bit#{dense_offload ? " (dense offload)" : ""}" }
          # To cache this quantization for fast future loads, run:
          #   crystal run examples/quantize_to_q4.cr --release -Denable_cuda -- <model-dir>
          # which streams the conversion one tensor at a time (cannot OOM) and writes a standalone
          # .q4 directory the agent loads directly.
        else
          # fp32 load: the head stays as a plain weight matrix.
          output_layer.weights = sf.read_matrix_transposed(head_name)
        end

        net
      ensure
        sf.close
      end
    end

    # One linear-attention layer's weights, unpacking the fused tensors.
    private def self.load_qwen35_linear_layer(sf, block : GatedDeltaNetBlock, p : String, config : LlamaConfig)
      k_dim = config.linear_num_key_heads * config.linear_key_head_dim
      v_dim = config.linear_num_value_heads * config.linear_value_head_dim

      # in_proj_qkv is INTERLEAVED PER KEY HEAD, not three contiguous blocks.
      #
      # HF views it as (num_k_heads, head_k + head_k + heads_per_k * head_v) and splits on the last
      # dimension, so the 8192 outputs run head0_q(128) head0_k(128) head0_v(256) head1_q(128) ...
      # The arithmetic is the proof: 128 + 128 + 2 * 128 = 512 per key head, times 16 key heads is
      # exactly 8192. Three contiguous blocks total the same, so the shapes match either way and
      # nothing downstream can distinguish them -- the model just sits at chance (measured 12.19
      # nats against 12.42 for a coin flip).
      qkv = sf.read_matrix_transposed("#{p}linear_attn.in_proj_qkv.weight")
      expected = 2 * k_dim + v_dim
      raise "#{p}linear_attn.in_proj_qkv.weight has #{qkv.cols} columns, expected #{expected}" unless qkv.cols == expected
      heads_per_k = config.linear_num_value_heads // config.linear_num_key_heads
      # CONTIGUOUS, from the reference implementation:
      #
      #   query, key, value = torch.split(mixed_qkv, [key_dim, key_dim, value_dim], dim=-1)
      #
      # A plain three-way split, NOT the per-key-head interleaving Qwen3-Next uses for its fused
      # in_proj_qkvz. This checkpoint keeps z in a separate tensor, and the split follows.
      wq, wk, wv = if ENV.fetch("SHAINET_Q35_QKV_LAYOUT", "contiguous") == "contiguous"
                     split_qkv_contiguous(qkv, k_dim, v_dim)
                   else
                     split_qkv_interleaved(qkv, config.linear_num_key_heads,
                       config.linear_key_head_dim, config.linear_value_head_dim, heads_per_k)
                   end
      block.w_q = wq
      block.w_k = wk
      block.w_v = wv

      # The conv runs over the SAME interleaved channel layout, so its rows are deinterleaved
      # identically. Its tap order is additionally REVERSED relative to ShortConv's: a PyTorch
      # causal Conv1d with left padding kernel-1 computes y[t] = sum_j w[j] * x[t-(kernel-1)+j], so
      # w[kernel-1] multiplies the CURRENT position, while ShortConv documents and tests
      # weight[c, j] as the tap j positions BACK, making j = 0 current.
      conv = sf.read_matrix("#{p}linear_attn.conv1d.weight") # [2*k_dim + v_dim, kernel]
      raise "#{p}linear_attn.conv1d.weight has #{conv.rows} rows, expected #{expected}" unless conv.rows == expected
      # Same layout as in_proj_qkv, since conv1d runs over those channels in that order.
      cq, ck, cv = if ENV.fetch("SHAINET_Q35_QKV_LAYOUT", "contiguous") == "contiguous"
                     split_qkv_contiguous_rows(conv, k_dim, v_dim)
                   else
                     split_qkv_interleaved_rows(conv, config.linear_num_key_heads,
                       config.linear_key_head_dim, config.linear_value_head_dim, heads_per_k)
                   end
      # SHAINET_CONV_TAPS=forward keeps PyTorch's order instead, which is how the direction is
      # A/B'd rather than argued from the padding convention alone.
      if ENV.fetch("SHAINET_CONV_TAPS", "reversed") == "forward"
        copy_same!(cq, block.conv_q.weight)
        copy_same!(ck, block.conv_k.weight)
        copy_same!(cv, block.conv_v.weight)
      else
        reverse_taps!(cq, block.conv_q.weight)
        reverse_taps!(ck, block.conv_k.weight)
        reverse_taps!(cv, block.conv_v.weight)
      end

      block.w_alpha = sf.read_matrix_transposed("#{p}linear_attn.in_proj_a.weight")
      block.w_beta = sf.read_matrix_transposed("#{p}linear_attn.in_proj_b.weight")
      block.w_gate = sf.read_matrix_transposed("#{p}linear_attn.in_proj_z.weight")
      block.w_o = sf.read_matrix_transposed("#{p}linear_attn.out_proj.weight")

      a_log = sf.read_matrix("#{p}linear_attn.A_log")
      dt_bias = sf.read_matrix("#{p}linear_attn.dt_bias")
      config.linear_num_value_heads.times do |h|
        block.a_log[h] = a_log[0, h].to_f64
        block.dt_bias[h] = dt_bias[0, h].to_f64
      end

      # out_norm is Qwen3_5RMSNormGated, which initializes to ONES and multiplies directly -- NOT
      # offset. The two conventions sit side by side in the same layer.
      block.out_norm.gamma = sf.read_matrix("#{p}linear_attn.norm.weight")
      block.norm1.gamma = rms_gamma_offset(sf.read_matrix("#{p}input_layernorm.weight"))
      block.norm2.gamma = rms_gamma_offset(sf.read_matrix("#{p}post_attention_layernorm.weight"))

      ffn = block.ffn
      ffn.gate_proj = sf.read_matrix_transposed("#{p}mlp.gate_proj.weight")
      ffn.up_proj = sf.read_matrix_transposed("#{p}mlp.up_proj.weight")
      ffn.down_proj = sf.read_matrix_transposed("#{p}mlp.down_proj.weight")
    end

    private def self.copy_cols(src : SimpleMatrix, dst : SimpleMatrix, offset : Int32, width : Int32)
      raise "copy_cols shape: dst #{dst.rows}x#{dst.cols}, src #{src.rows} rows, width #{width}" unless dst.rows == src.rows && dst.cols == width
      src.rows.times { |i| width.times { |j| dst[i, j] = src[i, offset + j] } }
    end

    # Copy a row range while reversing each row, translating a PyTorch conv kernel into
    # ShortConv's tap order. See the call site for why the two differ.
    # Split a [rows, heads * 2 * head_dim] tensor laid out per head as [first, second] into two
    # [rows, heads * head_dim] tensors -- HF's `view(*, heads, 2 * head_dim)` then `chunk(2, -1)`.
    # A contiguous halving produces two correctly SHAPED tensors each holding interleaved pieces of
    # both, so only the model's output can reveal the difference.
    # The contiguous alternatives to the two deinterleaving splits above.
    #
    # Both layouts produce identically SHAPED tensors from the same fused weight, so no assertion
    # can choose between them and only the model's own likelihood can. They are switchable
    # (SHAINET_Q35_QGATE_LAYOUT, SHAINET_Q35_QKV_LAYOUT) because that is how the A/B was taken
    # rather than argued: on a 26-token English sentence both layouts measured at chance
    # (contiguous 12.19 nats, interleaved 12.50, against ln(248320) = 12.42), which says the
    # dominant fault is elsewhere and neither choice is yet evidence-backed.
    # Qwen3.5 stores every STANDARD RMSNorm weight as an offset from one.
    #
    #   class Qwen3_5RMSNorm:
    #       self.weight = nn.Parameter(torch.zeros(dim))     # zeros, not ones
    #       output = self._norm(x) * (1.0 + self.weight)
    #
    # So a checkpoint gamma near 0 means "leave the normalized value alone", and reading it as a
    # plain multiplier scales the whole residual stream toward zero. Measured on Qwen3.5-9B against
    # the real transformers implementation: input_layernorm output rms 0.116 read plainly against
    # 1.090 with the offset applied -- a factor of 9.4 at the FIRST norm of the FIRST layer, which
    # then compounds through 32 layers and 5 norms each.
    #
    # Qwen3_5RMSNormGated is the exception: it initializes to ONES and applies `weight * x`
    # directly, so linear_attn.norm must NOT be offset. That difference is visible in the
    # checkpoint itself -- the gated norm ships as F32 while the layernorms ship as BF16.
    private def self.rms_gamma_offset(m : SimpleMatrix) : SimpleMatrix
      m.rows.times { |i| m.cols.times { |j| m[i, j] = m[i, j].to_f64 + 1.0 } }
      m
    end

    # Load from a .q4 cache: build the same network structure, but read pre-packed Q4 bytes
    # instead of going through bf16 -> fp32 -> Q4. The embedding and 1-D weights (norms, biases,
    # a_log, dt_bias, conv kernels) still come from the original safetensors since they are tiny
    # and not quantized.
    private def self.load_qwen35_from_cache(model_dir : String, config : LlamaConfig,
                                            types : Array(String), cache_dir : String,
                                            manifest_path : String) : Network
      manifest = Hash(String, JSON::Any).from_json(File.read(manifest_path))
      # Dense offload keeps the Q4 weights in host RAM, streamed on demand -- needed when the
      # quantized weights alone would fill VRAM (the 27B's ~14 GB against a 16 GB card).
      cache_offload = ENV.fetch("SHAINET_DENSE_OFFLOAD", "0") == "1"
      # If the cache has config.json, it is standalone and we can load without the safetensors.
      # Otherwise fall back to the originals for the small weights.
      standalone = File.exists?(File.join(cache_dir, "config.json"))
      sf = standalone ? nil : open_safetensors(model_dir)
      begin
        d = config.hidden_size
        ff = config.intermediate_size
        eps = config.rms_norm_eps
        head_dim = config.head_dim || (d // config.num_attention_heads)

        net = Network.new
        net.add_layer(:input, 1)
        net.add_layer(:embedding, d, vocab_size: config.vocab_size)
        emb_layer = net.hidden_layers.find(&.is_a?(EmbeddingLayer)).as(EmbeddingLayer)
        emb_bin = File.join(cache_dir, "embedding.bin")
        if File.exists?(emb_bin)
          # Read into a host SimpleMatrix in chunks: vocab*d*4 overflows Int32 for the 27B (5 GB),
          # and the embedding may be a CudaMatrix that must be replaced with the host copy.
          host_emb = SimpleMatrix.new(config.vocab_size, d)
          ptr = host_emb.data.to_unsafe.as(Pointer(UInt8))
          byte_total = config.vocab_size.to_i64 * d.to_i64 * 4
          File.open(emb_bin, "r") do |f|
            read = 0_i64
            while read < byte_total
              n = Math.min(byte_total - read, 1_073_741_824_i64).to_i32
              f.read_fully(Slice.new(ptr + read, n))
              read += n
            end
          end
          emb_layer.embeddings = host_emb
        elsif sf
          embed = sf.read_matrix("model.language_model.embed_tokens.weight")
          config.vocab_size.times { |i| d.times { |j| emb_layer.embeddings[i, j] = embed[i, j] } }
        else
          raise "standalone Q4 cache missing #{emb_bin}"
        end
        GC.collect
        @@progress.try &.call(0, types.size)

        types.each_with_index do |t, idx|
          p = "model.language_model.layers.#{idx}."
          if t == "linear_attention"
            net.add_layer("gated_deltanet", d, num_heads: config.linear_num_value_heads,
              ff_hidden: ff, num_kv_heads: config.linear_num_key_heads,
              eps: eps, head_dim: config.linear_key_head_dim,
              linear_conv_kernel: config.linear_conv_kernel_dim)
            block = net.hidden_layers.last.as(GatedDeltaNetBlock)
            # Q4 weights from cache
            block.w_q = load_q4_cached(cache_dir, "layer.#{idx}.w_q", manifest, cache_offload).not_nil!
            block.w_k = load_q4_cached(cache_dir, "layer.#{idx}.w_k", manifest, cache_offload).not_nil!
            block.w_v = load_q4_cached(cache_dir, "layer.#{idx}.w_v", manifest, cache_offload).not_nil!
            block.w_o = load_q4_cached(cache_dir, "layer.#{idx}.w_o", manifest, cache_offload).not_nil!
            block.w_gate = load_q4_cached(cache_dir, "layer.#{idx}.w_gate", manifest, cache_offload).not_nil!
            # Small fp32 weights from the checkpoint
            block.w_alpha = read_small_transposed(sf, cache_dir, idx, "w_alpha.bin",
              "#{p}linear_attn.in_proj_a.weight", d, config.linear_num_value_heads)
            block.w_beta = read_small_transposed(sf, cache_dir, idx, "w_beta.bin",
              "#{p}linear_attn.in_proj_b.weight", d, config.linear_num_value_heads)
            block.w_alpha = block.w_alpha.as(SimpleMatrix).to_cuda if CUDA.fully_available?
            block.w_beta = block.w_beta.as(SimpleMatrix).to_cuda if CUDA.fully_available?
            a_log = read_small(sf, cache_dir, idx, "a_log.bin", "#{p}linear_attn.A_log", 1, config.linear_num_value_heads)
            dt_bias = read_small(sf, cache_dir, idx, "dt_bias.bin", "#{p}linear_attn.dt_bias", 1, config.linear_num_value_heads)
            config.linear_num_value_heads.times do |h|
              block.a_log[h] = a_log[0, h].to_f64
              block.dt_bias[h] = dt_bias[0, h].to_f64
            end
            # Conv kernels (tiny, not quantized)
            k_dim = config.linear_num_key_heads * config.linear_key_head_dim
            v_dim = config.linear_num_value_heads * config.linear_value_head_dim
            conv = read_small(sf, cache_dir, idx, "conv.bin", "#{p}linear_attn.conv1d.weight",
              2 * k_dim + v_dim, config.linear_conv_kernel_dim)
            cq, ck, cv = split_qkv_contiguous_rows(conv, k_dim, v_dim)
            reverse_taps!(cq, block.conv_q.weight)
            reverse_taps!(ck, block.conv_k.weight)
            reverse_taps!(cv, block.conv_v.weight)
            block.out_norm.gamma = read_small(sf, cache_dir, idx, "out_norm.bin",
              "#{p}linear_attn.norm.weight", 1, config.linear_value_head_dim)
            block.norm1.gamma = rms_gamma_offset(read_small(sf, cache_dir, idx, "norm1.bin",
              "#{p}input_layernorm.weight", 1, d))
            block.norm2.gamma = rms_gamma_offset(read_small(sf, cache_dir, idx, "norm2.bin",
              "#{p}post_attention_layernorm.weight", 1, d))
            block.norm1.to_gpu!
            block.norm2.to_gpu!
            block.out_norm.to_gpu!
            # FFN from cache. Assign the pre-quantized Q4 weights directly -- do NOT call
            # ffn.to_gpu!(true, 4) first: it would quantize the placeholder FFN weights the layer
            # was created with (a full Q4 pack of a 5120x17408 matrix, ~4.9 s/layer) only to have
            # them overwritten on the next three lines. That quantize-then-discard was the entire
            # cache-load bottleneck (~240 s of the ~290 s across 48 linear-attention layers).
            ffn = block.ffn
            ffn.gate_proj = load_q4_cached(cache_dir, "layer.#{idx}.ffn.gate", manifest, cache_offload).not_nil!
            ffn.up_proj = load_q4_cached(cache_dir, "layer.#{idx}.ffn.up", manifest, cache_offload).not_nil!
            ffn.down_proj = load_q4_cached(cache_dir, "layer.#{idx}.ffn.down", manifest, cache_offload).not_nil!
          else
            net.add_layer(:llama, d, num_heads: config.num_attention_heads, ff_hidden: ff,
              num_kv_heads: config.num_key_value_heads, eps: eps, head_dim: config.head_dim)
            block = net.hidden_layers.last.as(LlamaBlock)
            block.rope_theta = config.rope_theta
            block.rope_freqs = compute_rope_freqs(config, head_dim)
            block.rotary_dim = (head_dim * config.partial_rotary_factor).round.to_i if config.partial_rotary_factor < 1.0
            # Q4 weights from cache
            block.w_q = load_q4_cached(cache_dir, "layer.#{idx}.w_q", manifest, cache_offload).not_nil!
            block.w_k = load_q4_cached(cache_dir, "layer.#{idx}.w_k", manifest, cache_offload).not_nil!
            block.w_v = load_q4_cached(cache_dir, "layer.#{idx}.w_v", manifest, cache_offload).not_nil!
            block.w_o = load_q4_cached(cache_dir, "layer.#{idx}.w_o", manifest, cache_offload).not_nil!
            if cached_gate = load_q4_cached(cache_dir, "layer.#{idx}.w_gate_attn", manifest, cache_offload)
              block.w_gate_attn = cached_gate
            end
            # Small fp32 weights from the checkpoint
            attn_hd = config.head_dim || (d // config.num_attention_heads)
            qn = rms_gamma_offset(read_small(sf, cache_dir, idx, "q_norm.bin",
              "#{p}self_attn.q_norm.weight", 1, attn_hd))
            kn = rms_gamma_offset(read_small(sf, cache_dir, idx, "k_norm.bin",
              "#{p}self_attn.k_norm.weight", 1, attn_hd))
            block.q_norm = Array(Float32).new(qn.cols) { |i| qn[0, i].to_f32 }
            block.k_norm = Array(Float32).new(kn.cols) { |i| kn[0, i].to_f32 }
            block.norm1.gamma = rms_gamma_offset(read_small(sf, cache_dir, idx, "norm1.bin",
              "#{p}input_layernorm.weight", 1, d))
            block.norm2.gamma = rms_gamma_offset(read_small(sf, cache_dir, idx, "norm2.bin",
              "#{p}post_attention_layernorm.weight", 1, d))
            block.norm1.to_gpu!
            block.norm2.to_gpu!
            ffn = block.ffn.as(SwiGLUFF)
            ffn.gate_proj = load_q4_cached(cache_dir, "layer.#{idx}.ffn.gate", manifest, cache_offload).not_nil!
            ffn.up_proj = load_q4_cached(cache_dir, "layer.#{idx}.ffn.up", manifest, cache_offload).not_nil!
            ffn.down_proj = load_q4_cached(cache_dir, "layer.#{idx}.ffn.down", manifest, cache_offload).not_nil!
          end
          @@progress.try &.call(idx + 1, types.size)
        end

        net.add_layer(:output, config.vocab_size, activation_function: SHAInet.identity)
        net.fully_connect

        final_norm = RMSNorm.new(d, eps)
        fn_bin = File.join(cache_dir, "final_norm.bin")
        final_norm.gamma = if File.exists?(fn_bin)
                             rms_gamma_offset(load_vector(fn_bin, d))
                           elsif sf
                             rms_gamma_offset(sf.read_matrix("model.language_model.norm.weight"))
                           else
                             raise "standalone Q4 cache missing #{fn_bin}"
                           end
        net.final_norm = final_norm

        output_layer = net.output_layers.first
        output_layer.biases = SimpleMatrix.new(1, config.vocab_size)
        # lm_head from cache
        if cached_head = load_q4_cached(cache_dir, "lm_head", manifest, cache_offload)
          net.lm_head_q = cached_head
        else
          head_name = config.tie_word_embeddings ? "model.language_model.embed_tokens.weight" : "lm_head.weight"
          raise "standalone Q4 cache missing lm_head" unless sf
          output_layer.weights = sf.read_matrix_transposed(head_name)
          net.quantize!(4)
        end
        net.quantize_weights = true
        emb_layer.to_host! if ENV.fetch("SHAINET_EMBED_HOST", "1") != "0"
        Log.info { "qwen3_5: loaded from Q4 cache (#{cache_dir})" }
        net
      ensure
        sf.try(&.close)
      end
    end

    private def self.load_matrix(path : String, rows : Int32, cols : Int32) : SimpleMatrix
      m = SimpleMatrix.new(rows, cols)
      File.open(path, "r") { |f| f.read(m.data.to_unsafe.as(Pointer(UInt8)).to_slice(rows * cols * 4)) }
      m
    end

    private def self.load_vector(path : String, size : Int32) : SimpleMatrix
      load_matrix(path, 1, size)
    end

    # Read a small weight from the cache's binary files if standalone, otherwise from safetensors.
    private def self.read_small(sf, cache_dir : String, idx : Int32, fname : String,
                                hf_name : String, rows : Int32, cols : Int32) : SimpleMatrix
      bin = File.join(cache_dir, "layer_#{idx}", fname)
      if File.exists?(bin)
        load_matrix(bin, rows, cols)
      elsif sf
        sf.read_matrix(hf_name)
      else
        raise "standalone Q4 cache missing #{bin}"
      end
    end

    private def self.read_small_transposed(sf, cache_dir : String, idx : Int32, fname : String,
                                           hf_name : String, rows : Int32, cols : Int32) : SimpleMatrix
      bin = File.join(cache_dir, "layer_#{idx}", fname)
      if File.exists?(bin)
        load_matrix(bin, rows, cols)
      elsif sf
        sf.read_matrix_transposed(hf_name)
      else
        raise "standalone Q4 cache missing #{bin}"
      end
    end

    # Read a pre-quantized weight from the .q4 cache, returning nil if the cache does not have it.
    # The quantize_model.cr script writes these files, and this is the read side.
    def self.load_q4_cached(cache_dir : String, name : String, manifest : Hash(String, JSON::Any), offload : Bool = false) : QuantizedWeight?
      entry = manifest[name]?
      return unless entry
      rows = entry["rows"].as_i
      cols = entry["cols"].as_i
      base = name.gsub(".", "__")
      q_path = File.join(cache_dir, "#{base}.q")
      d_path = File.join(cache_dir, "#{base}.d")
      sub_path = File.join(cache_dir, "#{base}.sub")
      return unless File.exists?(q_path) && File.exists?(d_path) && File.exists?(sub_path)
      if offload
        Q4HostMatrix.from_files(rows, cols, q_path, d_path, sub_path)
      else
        Q4CudaMatrix.from_files(rows, cols, q_path, d_path, sub_path)
      end
    end

    def self.split_contiguous_halves(src : SimpleMatrix) : {SimpleMatrix, SimpleMatrix}
      raise "split_contiguous_halves: odd width #{src.cols}" unless src.cols.even?
      half = src.cols // 2
      a = SimpleMatrix.new(src.rows, half)
      b = SimpleMatrix.new(src.rows, half)
      src.rows.times { |r| half.times { |j| a[r, j] = src[r, j]; b[r, j] = src[r, half + j] } }
      {a, b}
    end

    def self.split_qkv_contiguous(src : SimpleMatrix, k_dim : Int32, v_dim : Int32) : {SimpleMatrix, SimpleMatrix, SimpleMatrix}
      raise "split_qkv_contiguous: #{src.cols} columns is not 2 * #{k_dim} + #{v_dim}" unless src.cols == 2 * k_dim + v_dim
      q = SimpleMatrix.new(src.rows, k_dim)
      k = SimpleMatrix.new(src.rows, k_dim)
      v = SimpleMatrix.new(src.rows, v_dim)
      src.rows.times do |r|
        k_dim.times { |j| q[r, j] = src[r, j]; k[r, j] = src[r, k_dim + j] }
        v_dim.times { |j| v[r, j] = src[r, 2 * k_dim + j] }
      end
      {q, k, v}
    end

    def self.split_qkv_contiguous_rows(src : SimpleMatrix, k_dim : Int32, v_dim : Int32) : {SimpleMatrix, SimpleMatrix, SimpleMatrix}
      raise "split_qkv_contiguous_rows: #{src.rows} rows is not 2 * #{k_dim} + #{v_dim}" unless src.rows == 2 * k_dim + v_dim
      cols = src.cols
      q = SimpleMatrix.new(k_dim, cols)
      k = SimpleMatrix.new(k_dim, cols)
      v = SimpleMatrix.new(v_dim, cols)
      k_dim.times { |i| cols.times { |c| q[i, c] = src[i, c]; k[i, c] = src[k_dim + i, c] } }
      v_dim.times { |i| cols.times { |c| v[i, c] = src[2 * k_dim + i, c] } }
      {q, k, v}
    end

    def self.split_head_interleaved(src : SimpleMatrix, heads : Int32, head_dim : Int32) : {SimpleMatrix, SimpleMatrix}
      raise "split_head_interleaved: #{src.cols} columns is not #{heads} * 2 * #{head_dim}" unless src.cols == heads * 2 * head_dim
      a = SimpleMatrix.new(src.rows, heads * head_dim)
      b = SimpleMatrix.new(src.rows, heads * head_dim)
      src.rows.times do |r|
        heads.times do |h|
          base = h * 2 * head_dim
          head_dim.times do |i|
            a[r, h * head_dim + i] = src[r, base + i]
            b[r, h * head_dim + i] = src[r, base + head_dim + i]
          end
        end
      end
      {a, b}
    end

    # Split a fused qkv projection interleaved per KEY head into q, k and v.
    #
    # Per key head the columns run q(head_k), k(head_k), v(heads_per_k * head_v). Value heads are
    # grouped over key heads as in grouped-query attention, so key head kh owns value heads
    # kh * heads_per_k through kh * heads_per_k + heads_per_k - 1, and this preserves that grouping
    # in the destination layout the mixer indexes with h // heads_per_k.
    def self.split_qkv_interleaved(src : SimpleMatrix, k_heads : Int32, head_k : Int32,
                                   head_v : Int32, heads_per_k : Int32) : {SimpleMatrix, SimpleMatrix, SimpleMatrix}
      stride = 2 * head_k + heads_per_k * head_v
      raise "split_qkv_interleaved: #{src.cols} columns is not #{k_heads} * #{stride}" unless src.cols == k_heads * stride
      q = SimpleMatrix.new(src.rows, k_heads * head_k)
      k = SimpleMatrix.new(src.rows, k_heads * head_k)
      v = SimpleMatrix.new(src.rows, k_heads * heads_per_k * head_v)
      src.rows.times do |r|
        k_heads.times do |kh|
          base = kh * stride
          head_k.times do |i|
            q[r, kh * head_k + i] = src[r, base + i]
            k[r, kh * head_k + i] = src[r, base + head_k + i]
          end
          (heads_per_k * head_v).times do |i|
            v[r, kh * heads_per_k * head_v + i] = src[r, base + 2 * head_k + i]
          end
        end
      end
      {q, k, v}
    end

    # The same deinterleaving over ROWS, for the depthwise conv whose channels follow the fused
    # qkv layout.
    def self.split_qkv_interleaved_rows(src : SimpleMatrix, k_heads : Int32, head_k : Int32,
                                        head_v : Int32, heads_per_k : Int32) : {SimpleMatrix, SimpleMatrix, SimpleMatrix}
      stride = 2 * head_k + heads_per_k * head_v
      raise "split_qkv_interleaved_rows: #{src.rows} rows is not #{k_heads} * #{stride}" unless src.rows == k_heads * stride
      cols = src.cols
      q = SimpleMatrix.new(k_heads * head_k, cols)
      k = SimpleMatrix.new(k_heads * head_k, cols)
      v = SimpleMatrix.new(k_heads * heads_per_k * head_v, cols)
      k_heads.times do |kh|
        base = kh * stride
        head_k.times do |i|
          cols.times do |c|
            q[kh * head_k + i, c] = src[base + i, c]
            k[kh * head_k + i, c] = src[base + head_k + i, c]
          end
        end
        (heads_per_k * head_v).times do |i|
          cols.times { |c| v[kh * heads_per_k * head_v + i, c] = src[base + 2 * head_k + i, c] }
        end
      end
      {q, k, v}
    end

    def self.copy_same!(src : SimpleMatrix, dst : SimpleMatrix)
      raise "copy_same!: dst #{dst.rows}x#{dst.cols} != src #{src.rows}x#{src.cols}" unless dst.rows == src.rows && dst.cols == src.cols
      src.rows.times { |i| src.cols.times { |j| dst[i, j] = src[i, j] } }
    end

    # Copy a conv kernel with its taps reversed, translating PyTorch's tap order into ShortConv's.
    def self.reverse_taps!(src : SimpleMatrix, dst : SimpleMatrix)
      raise "reverse_taps!: dst #{dst.rows}x#{dst.cols} != src #{src.rows}x#{src.cols}" unless dst.rows == src.rows && dst.cols == src.cols
      kk = src.cols
      src.rows.times { |i| kk.times { |j| dst[i, j] = src[i, kk - 1 - j] } }
    end

    private def self.copy_rows_reversed(src : SimpleMatrix, dst : SimpleMatrix, offset : Int32)
      raise "copy_rows_reversed shape: dst cols #{dst.cols} != src cols #{src.cols}" unless dst.cols == src.cols
      k = src.cols
      dst.rows.times { |i| k.times { |j| dst[i, j] = src[offset + i, k - 1 - j] } }
    end

    private def self.copy_rows(src : SimpleMatrix, dst : SimpleMatrix, offset : Int32)
      raise "copy_rows shape: dst cols #{dst.cols} != src cols #{src.cols}" unless dst.cols == src.cols
      dst.rows.times { |i| src.cols.times { |j| dst[i, j] = src[offset + i, j] } }
    end

    # Number of linear-attention layers per full-attention layer when a qwen3_5 config does not
    # spell out layer_types. Transformers generates the list from config values in that case,
    # and the published stack is 3:1 -- three Gated DeltaNet layers for every one Gated
    # Attention layer.
    HYBRID_LINEAR_PER_FULL = 3

    # Build the default 3:1 layer pattern, full attention every fourth layer.
    #
    # The LAST layer of each group is the full-attention one, matching the published design
    # where a group of linear layers is followed by an attention layer that can look back over
    # the whole context.
    def self.default_layer_types(num_layers : Int32) : Array(String)
      Array(String).new(num_layers) do |i|
        ((i + 1) % (HYBRID_LINEAR_PER_FULL + 1) == 0) ? "full_attention" : "linear_attention"
      end
    end

    def self.load_llama_config(path : String) : LlamaConfig
      root = JSON.parse(::File.read(path))
      # qwen3_5 is natively multimodal, so its text hyperparameters live under text_config with
      # a sibling vision_config, where every older architecture here puts them at the top
      # level. Read through the nesting when it is present rather than duplicating the parser.
      json = root["text_config"]? || root

      layer_types = json["layer_types"]?.try(&.as_a.map(&.as_s))
      # A qwen3_5 config with no explicit list still means a hybrid stack, so synthesize the
      # pattern rather than silently treating every layer as full attention.
      if layer_types.nil? && (root["model_type"]?.try(&.as_s) == "qwen3_5")
        layer_types = default_layer_types(json["num_hidden_layers"].as_i)
      end

      LlamaConfig.new(
        vocab_size: json["vocab_size"].as_i,
        hidden_size: json["hidden_size"].as_i,
        num_attention_heads: json["num_attention_heads"].as_i,
        num_hidden_layers: json["num_hidden_layers"].as_i,
        intermediate_size: json["intermediate_size"].as_i,
        rms_norm_eps: json["rms_norm_eps"].as_f,
        rope_theta: (json["rope_theta"]?.try(&.as_f) || json["rope_parameters"]?.try(&.as_h?).try(&.["rope_theta"]?).try(&.as_f?) || 10000.0),
        num_key_value_heads: (json["num_key_value_heads"]?.try(&.as_i) || json["num_attention_heads"].as_i),
        tie_word_embeddings: (json["tie_word_embeddings"]?.try(&.as_bool) || false),
        rope_scaling: json["rope_scaling"]?,
        # Nested lookups go through as_h?: a config may carry `rope_scaling: null` (LLaMA does),
        # and indexing a JSON null with []? raises rather than returning nil.
        partial_rotary_factor: (json["partial_rotary_factor"]?.try(&.as_f?) ||
                                json["rope_parameters"]?.try(&.as_h?).try(&.["partial_rotary_factor"]?).try(&.as_f?) ||
                                json["rope_scaling"]?.try(&.as_h?).try(&.["partial_rotary_factor"]?).try(&.as_f?) || 1.0),
        head_dim: json["head_dim"]?.try(&.as_i),
        num_experts: (json["num_experts"]?.try(&.as_i) || json["num_local_experts"]?.try(&.as_i)),
        num_experts_per_tok: (json["num_experts_per_tok"]?.try(&.as_i) || 8),
        norm_topk_prob: (json.as_h.has_key?("norm_topk_prob") ? json["norm_topk_prob"].as_bool : true),
        moe_intermediate_size: json["moe_intermediate_size"]?.try(&.as_i),
        layer_types: layer_types,
        linear_conv_kernel_dim: (json["linear_conv_kernel_dim"]?.try(&.as_i) || 4),
        linear_key_head_dim: (json["linear_key_head_dim"]?.try(&.as_i) || 128),
        linear_value_head_dim: (json["linear_value_head_dim"]?.try(&.as_i) || 128),
        linear_num_key_heads: (json["linear_num_key_heads"]?.try(&.as_i) || 16),
        linear_num_value_heads: (json["linear_num_value_heads"]?.try(&.as_i) || 32)
      )
    end

    # Compute inverse frequencies (size head_dim/2) for RoPE, applying
    # LLaMA 3 rope_scaling when present. Returns nil for the default case
    # (no scaling), letting the block use the plain theta^(-2i/d) formula.
    def self.compute_rope_freqs(config : LlamaConfig, head_dim : Int32) : Array(Float32)?
      scaling = config.rope_scaling
      return if scaling.nil? || scaling.raw.nil?

      stype = scaling["rope_type"]?.try(&.as_s) || scaling["type"]?.try(&.as_s)
      return unless stype == "llama3"

      theta = config.rope_theta
      factor = scaling["factor"].as_f
      low_freq_factor = scaling["low_freq_factor"].as_f
      high_freq_factor = scaling["high_freq_factor"].as_f
      old_ctx = scaling["original_max_position_embeddings"].as_i.to_f64

      low_freq_wavelen = old_ctx / low_freq_factor
      high_freq_wavelen = old_ctx / high_freq_factor

      half = head_dim // 2
      Array(Float32).new(half) do |i|
        inv = 1.0 / (theta ** (2.0 * i / head_dim))
        wavelen = 2.0 * Math::PI / inv
        new_inv = if wavelen < high_freq_wavelen
                    inv
                  elsif wavelen > low_freq_wavelen
                    inv / factor
                  else
                    smooth = (old_ctx / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
                    (1.0 - smooth) * inv / factor + smooth * inv
                  end
        new_inv.to_f32
      end
    end

    # Load LLaMA/Mistral/Qwen2 model from SafeTensors.
    #
    # When `quantize` is true (and CUDA is available) each transformer block is
    # quantized to the requested width (`bits`: 8 -> Q8, 4 -> Q4) *immediately
    # after its weights are read*, so the fp32 copies are freed before the next
    # layer loads. This keeps host memory
    # bounded (a few GB) instead of materializing the entire fp32 model at once
    # (~28 GB for a 7B), which lets large models load on modest-RAM machines.
    def self.load_llama(model_dir : String, quantize : Bool = false, bits : Int32 = 8) : Network
      config_path = ::File.join(model_dir, "config.json")
      if !::File.exists?(config_path) && (gguf = gguf_in_dir(model_dir))
        return load(gguf, quantize, bits)
      end
      raise "config.json not found in #{model_dir}" unless ::File.exists?(config_path)

      do_quant = quantize && CUDA.fully_available?
      config = load_llama_config(config_path)
      sf = open_safetensors(model_dir)

      begin
        d = config.hidden_size
        ff = config.intermediate_size
        n_heads = config.num_attention_heads
        eps = config.rms_norm_eps
        theta = config.rope_theta
        # Qwen3 sets head_dim explicitly (e.g. 128), independent of d/n_heads;
        # LLaMA/Qwen2 leave it nil and the block derives d/n_heads (and validates
        # divisibility). Use a concrete value only for the local RoPE-freq calc.
        head_dim = config.head_dim || (d // n_heads)
        rope_freqs = compute_rope_freqs(config, head_dim)

        net = Network.new
        net.add_layer(:input, 1)
        net.add_layer(:embedding, d, vocab_size: config.vocab_size)
        # Offload MoE experts to host RAM (streamed to GPU on demand) when
        # requested — lets large MoE models fit small GPUs. Q4 only.
        moe_offload = ENV.fetch("SHAINET_MOE_OFFLOAD", "0") == "1"
        # Offload the DENSE weights too (attention projections, dense FFN,
        # lm_head). This is what lifts the dense-model ceiling off VRAM; unlike
        # experts these are touched every token, so it costs PCIe bandwidth.
        dense_offload = ENV.fetch("SHAINET_DENSE_OFFLOAD", "0") == "1"
        if dense_offload && !(do_quant && bits == 4)
          raise ArgumentError.new("SHAINET_DENSE_OFFLOAD=1 requires 4-bit quantization (set SHAINET_Q4=1); got quantize=#{quantize} bits=#{bits}")
        end
        # Dense offload only reduces VRAM if the hot cache is BOUNDED. Left at its
        # default (70% of free VRAM) the cache promotes the dense weights straight
        # back onto the card, and because they are touched every token it keeps
        # them there: measured on Qwen3-0.6B the default budget gave a HIGHER peak
        # than not offloading at all (586 MB vs 483 MB attributable), while
        # SHAINET_EXPERT_CACHE_MB=0 gave 228 MB. Warn rather than silently
        # delivering a pessimization.
        if dense_offload && !ENV.has_key?("SHAINET_EXPERT_CACHE_MB")
          Log.warn { "SHAINET_DENSE_OFFLOAD=1 without SHAINET_EXPERT_CACHE_MB: the hot cache defaults to 70% of free VRAM and will promote the dense weights back onto the device, which can use MORE VRAM than not offloading. Set SHAINET_EXPERT_CACHE_MB (0 disables the cache) to get the capacity win." }
        end
        config.num_hidden_layers.times do
          net.add_layer(:llama, d, num_heads: n_heads, ff_hidden: ff, num_kv_heads: config.num_key_value_heads, eps: eps, head_dim: config.head_dim,
            moe_experts: config.num_experts, moe_top_k: config.num_experts_per_tok, moe_norm_topk: config.norm_topk_prob, moe_ff_hidden: config.moe_intermediate_size, moe_offload: moe_offload, allocate: false)
        end
        net.add_layer(:output, config.vocab_size, activation_function: SHAInet.identity)
        net.fully_connect

        # Load embeddings
        emb_layer = net.hidden_layers.find(&.is_a?(EmbeddingLayer)).as(EmbeddingLayer)
        embed = sf.read_matrix("model.embed_tokens.weight") # [vocab, d]
        config.vocab_size.times do |i|
          d.times { |j| emb_layer.embeddings[i, j] = embed[i, j] }
        end
        # Keep the embedding table in host RAM for quantized (inference) loads:
        # it is gather-only, so residency costs vocab * d * 4 bytes of VRAM
        # (~3.7 GB for a 150k-vocab 30B) and buys nothing. Opt out with
        # SHAINET_EMBED_HOST=0; set it to 1 to also skip the transient device
        # allocation during the load above.
        emb_layer.to_host! if do_quant && ENV.fetch("SHAINET_EMBED_HOST", "1") != "0"
        # Reclaim the embedding read transients before the layer loop begins
        # (the bf16->f32 conversion buffer is large for big-vocab models).
        GC.collect if do_quant

        # Load transformer blocks
        config.num_hidden_layers.times do |idx|
          block = net.transformer_layers[idx].as(LlamaBlock)
          block.rope_theta = theta
          block.rope_freqs = rope_freqs
          prefix = "model.layers.#{idx}"

          # Attention weights: HF is [out, in], matmul is x * W so need [in, out]
          block.w_q = sf.read_matrix("#{prefix}.self_attn.q_proj.weight").transpose
          block.w_k = sf.read_matrix("#{prefix}.self_attn.k_proj.weight").transpose
          block.w_v = sf.read_matrix("#{prefix}.self_attn.v_proj.weight").transpose
          block.w_o = sf.read_matrix("#{prefix}.self_attn.o_proj.weight").transpose

          # FFN — dense SwiGLU or Mixture-of-Experts, matching the block type.
          case ffn = block.ffn
          when SwiGLUFF
            ffn.gate_proj = sf.read_matrix("#{prefix}.mlp.gate_proj.weight").transpose
            ffn.up_proj = sf.read_matrix("#{prefix}.mlp.up_proj.weight").transpose
            ffn.down_proj = sf.read_matrix("#{prefix}.mlp.down_proj.weight").transpose
          when MoEFF
            # Router: HF [num_experts, hidden] -> [hidden, num_experts].
            ffn.router = sf.read_matrix("#{prefix}.mlp.gate.weight").transpose
            ffn.experts.each_with_index do |expert, e|
              eprefix = "#{prefix}.mlp.experts.#{e}"
              expert.gate_proj = sf.read_matrix("#{eprefix}.gate_proj.weight").transpose
              expert.up_proj = sf.read_matrix("#{eprefix}.up_proj.weight").transpose
              expert.down_proj = sf.read_matrix("#{eprefix}.down_proj.weight").transpose

              # The block-level collection below only fires once per LAYER, and a
              # 128-expert layer reads 384 tensors before reaching it. Each read
              # allocates a raw byte buffer and an fp32 matrix, and .transpose
              # allocates a second matrix it then discards, so the garbage from one
              # layer's experts reached several GB before anything reclaimed it.
              #
              # Measured on Qwen3-Coder-30B-A3B: the agent was OOM-killed at 42.3 GiB
              # of anonymous RSS during load on a 62 GB host, while the same load with
              # Boehm collecting harder (GC_FREE_SPACE_DIVISOR=8) peaked at 33.4 GiB.
              # This is that reclaim, without asking the user for an env var.
              GC.collect if do_quant && (e + 1) % EXPERT_GC_INTERVAL == 0
            end
          end

          # RMSNorm
          block.norm1.gamma = sf.read_matrix("#{prefix}.input_layernorm.weight")
          block.norm2.gamma = sf.read_matrix("#{prefix}.post_attention_layernorm.weight")

          # Optional Q/K/V projection biases — present in Qwen2-style models,
          # absent in LLaMA/Mistral. They always appear as a complete set.
          has_q = sf.has_tensor?("#{prefix}.self_attn.q_proj.bias")
          has_k = sf.has_tensor?("#{prefix}.self_attn.k_proj.bias")
          has_v = sf.has_tensor?("#{prefix}.self_attn.v_proj.bias")
          if has_q || has_k || has_v
            raise "Incomplete Q/K/V projection biases for #{prefix} (q=#{has_q} k=#{has_k} v=#{has_v})" unless has_q && has_k && has_v
            block.b_q = sf.read_f32("#{prefix}.self_attn.q_proj.bias")
            block.b_k = sf.read_f32("#{prefix}.self_attn.k_proj.bias")
            block.b_v = sf.read_f32("#{prefix}.self_attn.v_proj.bias")
          end

          # Optional Qwen3 QK-norm weights (per-head RMSNorm over head_dim),
          # applied to Q and K before RoPE. Present for qwen3/qwen3_moe, absent
          # for LLaMA/Qwen2. Always a complete pair.
          has_qn = sf.has_tensor?("#{prefix}.self_attn.q_norm.weight")
          has_kn = sf.has_tensor?("#{prefix}.self_attn.k_norm.weight")
          if has_qn || has_kn
            raise "Incomplete QK-norm weights for #{prefix} (q_norm=#{has_qn} k_norm=#{has_kn})" unless has_qn && has_kn
            block.q_norm = sf.read_f32("#{prefix}.self_attn.q_norm.weight")
            block.k_norm = sf.read_f32("#{prefix}.self_attn.k_norm.weight")
          end

          # Quantize this block now so its fp32 weights can be freed before the
          # next layer is read (bounds peak host memory for large models). Force
          # a collection so the just-replaced fp32 SimpleMatrices + read/transpose
          # transients are reclaimed before the next layer allocates — otherwise
          # GC lag lets ~28 layers of fp32 garbage pile up and OOM a big model.
          if do_quant
            block.to_gpu!(quantize: true, bits: bits, offload: dense_offload)
            GC.collect
          end
          @@progress.try &.call(idx + 1, config.num_hidden_layers)
        end

        # Output head
        output_layer = net.output_layers.first

        # Final RMSNorm (applied before output projection)
        final_norm = RMSNorm.new(d, eps)
        final_norm.gamma = sf.read_matrix("model.norm.weight")
        net.final_norm = final_norm

        if config.tie_word_embeddings
          output_layer.weights = embed.transpose # [d, vocab]
        else
          output_layer.weights = sf.read_matrix("lm_head.weight").transpose
        end
        output_layer.biases = SimpleMatrix.new(1, config.vocab_size)

        # Quantize the lm_head (and idempotently re-confirm the already-Q8
        # blocks) + set the quantized-weights flag. Blocks were quantized inline
        # above, so this only materializes the lm_head fp32 transiently.
        net.quantize!(bits, offload: dense_offload) if do_quant

        net
      ensure
        sf.close
      end
    end
  end
end
