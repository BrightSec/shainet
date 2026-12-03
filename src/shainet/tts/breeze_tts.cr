require "json"
require "./audio_nn"

module SHAInet
  # Breeze TTS 2 (BreezeBlue): text -> 16-group code frames for the same 12 Hz speech tokenizer as
  # Qwen3-TTS, so Qwen3TTSVocoder and Qwen3TTSSpeechEncoder serve it unchanged. A port of
  # BreezeForConditionalGeneration and FastBreezeStreamingRuntime's eager path
  # (github.com/breezeblue-ai/breeze-tts).
  #
  #   text encoder  T5Gemma2 (Gemma 3 style, 26 layers, 1152 wide, bidirectional, sliding window 512
  #                 on 5 of every 6 layers), run on the host once per request, one text segment at a
  #                 time; text_encoder_proj takes it to the backbone width
  #   backbone      Qwen3, 28 layers, 2048 wide. Input rows are projected text or audio frames (the 16
  #                 code embeddings summed); its lm_head predicts code group 0, or EOS (id 2051)
  #   depth decoder 12 layers, 1024 wide, llama3 RoPE over positions 0..16: [backbone hidden,
  #                 group 0] then one group at a time, a separate head per group
  #
  # Prompt templates (breeze_infer/templates.py), each text segment "[S0]..." with a BOS:
  #   plain       [S0]{text}
  #   design      [S0]<ins_bos>{instruction}<ins_eos>{text}         CFG negative: plain
  #   clone       [S0]{ref_text}, ref audio frames + audio EOS, [S0]{text}
  #   direction   clone with the instruction in the last segment    CFG negative: clone
  # Inline vocal events go in the text: (sigh), (laugh), (cough), (clears throat).
  #
  # Classifier-free guidance runs a second backbone and depth decoder over the negative prompt (they
  # share the first one's device weights) and mixes logits as uncond + scale * (cond - uncond).
  class BreezeTTS
    # Frames at most per request, and backbone context, as the reference runtime's defaults.
    MAX_NEW_FRAMES = 1500
    MAX_SEQ_LEN    = 2048

    alias Reader = SafeTensors::File | SafeTensors::ShardedFile

    # The T5Gemma2 text encoder, on the host.
    class TextEncoder
      class Layer
        getter? sliding : Bool
        @pre_attn : Array(Float32)
        @post_attn : Array(Float32)
        @pre_ff : Array(Float32)
        @post_ff : Array(Float32)
        @q_norm : Array(Float32)
        @k_norm : Array(Float32)
        @wq : SimpleMatrix
        @wk : SimpleMatrix
        @wv : SimpleMatrix
        @wo : SimpleMatrix
        @wg : SimpleMatrix
        @wu : SimpleMatrix
        @wd : SimpleMatrix

        def initialize(sf : Reader, p : String, @sliding : Bool)
          one = ->(n : String) { sf.read_f32(n).map { |w| 1.0_f32 + w } } # Gemma RMSNorm scales by 1 + w
          @pre_attn = one.call("#{p}.pre_self_attn_layernorm.weight")
          @post_attn = one.call("#{p}.post_self_attn_layernorm.weight")
          @pre_ff = one.call("#{p}.pre_feedforward_layernorm.weight")
          @post_ff = one.call("#{p}.post_feedforward_layernorm.weight")
          @q_norm = one.call("#{p}.self_attn.q_norm.weight")
          @k_norm = one.call("#{p}.self_attn.k_norm.weight")
          @wq = sf.read_matrix("#{p}.self_attn.q_proj.weight").transpose
          @wk = sf.read_matrix("#{p}.self_attn.k_proj.weight").transpose
          @wv = sf.read_matrix("#{p}.self_attn.v_proj.weight").transpose
          @wo = sf.read_matrix("#{p}.self_attn.o_proj.weight").transpose
          @wg = sf.read_matrix("#{p}.mlp.gate_proj.weight").transpose
          @wu = sf.read_matrix("#{p}.mlp.up_proj.weight").transpose
          @wd = sf.read_matrix("#{p}.mlp.down_proj.weight").transpose
        end

        def forward!(h : SimpleMatrix, te : TextEncoder) : Nil
          n = Qwen3TTSVocoder.rms_norm(h, @pre_attn, te.eps)
          q = AudioNN.linear(n, @wq)
          k = AudioNN.linear(n, @wk)
          v = AudioNN.linear(n, @wv)
          hd = te.head_dim
          BreezeTTS.head_norm!(q, @q_norm, hd, te.eps)
          BreezeTTS.head_norm!(k, @k_norm, hd, te.eps)
          cos, sin = te.rope(h.rows, @sliding)
          Qwen3TTSVocoder.rope!(q, q.cols // hd, hd, cos, sin)
          Qwen3TTSVocoder.rope!(k, k.cols // hd, hd, cos, sin)
          a = te.attention(q, k, v, @sliding)
          o = Qwen3TTSVocoder.rms_norm(AudioNN.linear(a, @wo), @post_attn, te.eps)
          Qwen3TTSVocoder.add!(h, o)
          n = Qwen3TTSVocoder.rms_norm(h, @pre_ff, te.eps)
          g = AudioNN.linear(n, @wg)
          u = AudioNN.linear(n, @wu)
          gd, ud = g.data, u.data
          gd.size.times do |i|
            x = gd[i].to_f64
            gd[i] = (0.5 * x * (1.0 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))) * ud[i]).to_f32
          end
          Qwen3TTSVocoder.add!(h, Qwen3TTSVocoder.rms_norm(AudioNN.linear(g, @wd), @post_ff, te.eps))
        end
      end

      getter eps : Float64
      getter head_dim : Int32
      getter hidden : Int32
      @layers : Array(Layer)
      @final_norm : Array(Float32)
      @heads : Int32
      @kv_heads : Int32
      @scale : Float64
      @window : Int32
      @inv_sliding : Array(Float64)
      @inv_full : Array(Float64)
      @eoi_id : Int32
      @eoi : Array(Float32)
      @sf : Reader

      def initialize(@sf : Reader, c : JSON::Any)
        @hidden = c["hidden_size"].as_i
        @heads = c["num_attention_heads"].as_i
        @kv_heads = c["num_key_value_heads"].as_i
        @head_dim = c["head_dim"].as_i
        @eps = c["rms_norm_eps"].as_f
        @scale = 1.0 / Math.sqrt(c["query_pre_attn_scalar"].as_f? || c["query_pre_attn_scalar"].as_i.to_f)
        @window = c["sliding_window"].as_i
        @eoi_id = c["eoi_token_index"]?.try(&.as_i) || 256000
        types = c["layer_types"].as_a.map(&.as_s)
        rp = c["rope_parameters"]
        @inv_sliding = TextEncoder.inv_freq(rp["sliding_attention"], @head_dim)
        @inv_full = TextEncoder.inv_freq(rp["full_attention"], @head_dim)
        @layers = types.map_with_index { |t, i| Layer.new(@sf, "text_encoder.layers.#{i}", t == "sliding_attention") }
        @final_norm = @sf.read_f32("text_encoder.norm.weight").map { |w| 1.0_f32 + w }
        @eoi = @sf.read_f32("text_encoder.embed_tokens.eoi_embedding")
      end

      def self.inv_freq(p : JSON::Any, dim : Int32) : Array(Float64)
        theta = p["rope_theta"].as_f? || p["rope_theta"].as_i.to_f
        factor = p["rope_type"]?.try(&.as_s?) == "linear" ? (p["factor"].as_f? || p["factor"].as_i.to_f) : 1.0
        (0...dim // 2).map { |i| 1.0 / (theta ** (2.0 * i / dim)) / factor }
      end

      # Hidden states [ids.size, hidden] for one text segment.
      def encode(ids : Array(Int32)) : SimpleMatrix
        h = @sf.read_rows("text_encoder.embed_tokens.weight", ids)
        # sqrt(hidden), but as the model holds it: a bf16 buffer, so 34.0 rather than 33.94 at 1152.
        scale = BreezeTTS.bf16_round(Math.sqrt(@hidden.to_f64).to_f32)
        h.data.map! { |v| v * scale }
        ids.each_with_index { |id, r| @hidden.times { |c| h.data[r * @hidden + c] = @eoi[c] } if id == @eoi_id }
        @layers.each(&.forward!(h, self))
        Qwen3TTSVocoder.rms_norm(h, @final_norm, @eps)
      end

      def rope(t : Int32, sliding : Bool) : {Array(Float32), Array(Float32)}
        inv = sliding ? @inv_sliding : @inv_full
        half = inv.size
        cos = Array(Float32).new(t * half, 0.0_f32)
        sin = Array(Float32).new(t * half, 0.0_f32)
        t.times do |p|
          half.times do |i|
            a = p * inv[i]
            cos[p * half + i] = Math.cos(a).to_f32
            sin[p * half + i] = Math.sin(a).to_f32
          end
        end
        {cos, sin}
      end

      # Bidirectional attention, grouped KV heads. Sliding layers see keys with
      # 0 <= q - k < (w + 1) / 2 or 0 < k - q < w / 2 + 1, as T5Gemma2's mask.
      def attention(q : SimpleMatrix, k : SimpleMatrix, v : SimpleMatrix, sliding : Bool) : SimpleMatrix
        t = q.rows
        hd = @head_dim
        group = @heads // @kv_heads
        left = (@window + 1) // 2
        right = @window // 2 + 1
        a = SimpleMatrix.new(t, @heads * hd)
        qw, kw = @heads * hd, @kv_heads * hd
        w = Array(Float64).new(t, 0.0)
        @heads.times do |hh|
          qo = hh * hd
          ko = (hh // group) * hd
          t.times do |i|
            lo = sliding ? Math.max(0, i - left + 1) : 0
            hi = sliding ? Math.min(t - 1, i + right - 1) : t - 1
            mx = -Float64::INFINITY
            (lo..hi).each do |j|
              s = 0.0
              hd.times { |c| s += q.data[i * qw + qo + c] * k.data[j * kw + ko + c] }
              s *= @scale
              w[j] = s
              mx = s if s > mx
            end
            sum = 0.0
            (lo..hi).each { |j| e = Math.exp(w[j] - mx); w[j] = e; sum += e }
            hd.times do |c|
              acc = 0.0
              (lo..hi).each { |j| acc += w[j] * v.data[j * kw + ko + c] }
              a.data[i * qw + qo + c] = (acc / sum).to_f32
            end
          end
        end
        a
      end
    end

    getter tokenizer : SPMBPETokenizer
    getter text_encoder : TextEncoder
    getter backbone : Network
    getter depth : Network
    getter num_groups : Int32
    getter vocab_size : Int32 # codes per group, plus the reserved ids
    getter hidden : Int32
    getter sample_rate : Int32 = 24000
    @dir : String
    @sf : Reader
    @bits : Int32
    @backbone_cfg : JSON::Any
    @depth_cfg : JSON::Any
    @codebook_size : Int32
    @eos_id : Int32
    @eos_code : Int32
    @pad_code : Int32
    @audio_emb : SimpleMatrix    # [num_groups * vocab_size, hidden], shared with the depth decoder
    @te_proj : SimpleMatrix      # [1152, hidden]
    @lm_head : SimpleMatrix      # [hidden, vocab_size + 1]
    @in_proj : SimpleMatrix      # depth inputs_embeds_projector, [hidden, depth hidden]
    @heads : Array(SimpleMatrix) # 15 x [depth hidden, vocab_size]
    @depth_freqs : Array(Float32)
    @vocoder : Qwen3TTSVocoder? = nil
    @speech_encoder : Qwen3TTSSpeechEncoder? = nil
    @cfg_backbone : Network? = nil
    @cfg_depth : Network? = nil

    def self.checkpoint?(dir : String) : Bool
      path = File.join(File.expand_path(dir, home: true), "config.json")
      return false unless File.file?(path)
      JSON.parse(File.read(path))["model_type"]?.try(&.as_s?) == "breeze"
    rescue JSON::ParseException
      false
    end

    # `bits` is the device weight width for the backbone and depth decoder: 32 (fp32, ~7 GB), 8 (Q8).
    def self.load(dir : String, bits : Int32 = 32) : BreezeTTS
      new(dir, bits)
    end

    def initialize(dir : String, @bits : Int32 = 32)
      @dir = File.expand_path(dir, home: true)
      cfg = JSON.parse(File.read(File.join(@dir, "config.json")))
      raise ArgumentError.new("#{dir} is not a Breeze TTS checkpoint") unless cfg["model_type"]?.try(&.as_s?) == "breeze"
      raise ArgumentError.new("text_encoder_proj_type #{cfg["text_encoder_proj_type"]?} is not supported (only linear)") unless cfg["text_encoder_proj_type"]?.try(&.as_s?) == "linear"
      @num_groups = cfg["num_codebooks"].as_i
      @vocab_size = cfg["vocab_size"].as_i
      @hidden = cfg["hidden_size"].as_i
      @eos_id = @vocab_size
      @eos_code = cfg["codebook_eos_token_id"].as_i
      @pad_code = cfg["codebook_pad_token_id"].as_i
      @codebook_size = cfg["codec_config"]["codebook_size"].as_i
      @backbone_cfg = cfg["backbone_config"]
      @depth_cfg = cfg["depth_decoder_config"]
      @tokenizer = SPMBPETokenizer.from_hf(File.join(@dir, "tokenizer.json"), File.join(@dir, "tokenizer_config.json"))
      index = File.join(@dir, "model.safetensors.index.json")
      sf = File.exists?(index) ? SafeTensors::ShardedFile.new(@dir, index) : SafeTensors::File.new(File.join(@dir, "model.safetensors"))
      @sf = sf
      @text_encoder = TextEncoder.new(sf, cfg["text_encoder_config"])
      @te_proj = sf.read_matrix("text_encoder_proj.weight").transpose
      @audio_emb = sf.read_matrix("depth_decoder.model.embed_tokens.weight")
      @lm_head = sf.read_matrix("lm_head.weight").transpose
      @in_proj = sf.read_matrix("depth_decoder.model.inputs_embeds_projector.weight").transpose
      dh = @depth_cfg["hidden_size"].as_i
      raw = sf.read_f32("depth_decoder.codebooks_head.weight") # [groups - 1, depth hidden, vocab]
      @heads = (0...@num_groups - 1).map do |g|
        m = SimpleMatrix.new(dh, @vocab_size)
        (m.data.to_unsafe).copy_from(raw.to_unsafe + g.to_i64 * dh * @vocab_size, dh * @vocab_size)
        m
      end
      @depth_freqs = BreezeTTS.llama3_freqs(@depth_cfg)
      @backbone = build_decoder("backbone_model", @backbone_cfg, MAX_SEQ_LEN, nil, nil)
      @depth = build_decoder("depth_decoder.model", @depth_cfg, 2 * @num_groups, @depth_freqs, nil)
    end

    def close
      @sf.close
    end

    def vocoder : Qwen3TTSVocoder
      @vocoder ||= Qwen3TTSVocoder.load(File.join(@dir, "audio_tokenizer"))
    end

    def vocoder=(v : Qwen3TTSVocoder)
      @vocoder = v
    end

    def speech_tokenizer_path : String
      File.join(@dir, "audio_tokenizer", "model.safetensors")
    end

    # Breeze bundles the Qwen3-TTS 12 Hz tokenizer, so it can share a vocoder with those models.
    def same_speech_tokenizer?(other) : Bool
      Qwen3TTS.same_weights_file?(speech_tokenizer_path, other.speech_tokenizer_path)
    end

    def speech_encoder : Qwen3TTSSpeechEncoder
      @speech_encoder ||= Qwen3TTSSpeechEncoder.new(File.join(@dir, "audio_tokenizer"))
    end

    # The second backbone / depth decoder for guidance: separate KV caches, the same device weights.
    private def cfg_backbone : Network
      @cfg_backbone ||= build_decoder("backbone_model", @backbone_cfg, MAX_SEQ_LEN, nil, @backbone)
    end

    private def cfg_depth : Network
      @cfg_depth ||= build_decoder("depth_decoder.model", @depth_cfg, 2 * @num_groups, @depth_freqs, @depth)
    end

    # A Qwen3/llama stack over input embeddings (hidden_only), weights on the device. With `share`,
    # the blocks take that network's (already device-resident) weights instead of reading them again.
    private def build_decoder(prefix : String, c : JSON::Any, max_context : Int32, freqs : Array(Float32)?,
                              share : Network?) : Network
      d = c["hidden_size"].as_i
      heads = c["num_attention_heads"].as_i
      head_dim = c["head_dim"]?.try(&.as_i) || d // heads
      eps = c["rms_norm_eps"].as_f
      theta = c["rope_theta"].as_f? || c["rope_theta"].as_i.to_f
      layers = c["num_hidden_layers"].as_i
      net = Network.new
      net.add_layer(:input, d)
      layers.times do
        net.add_layer(:llama, d, num_heads: heads, ff_hidden: c["intermediate_size"].as_i,
          num_kv_heads: c["num_key_value_heads"].as_i, eps: eps, head_dim: head_dim, allocate: false)
      end
      net.add_layer(:output, 1, activation_function: SHAInet.identity)
      net.fully_connect
      layers.times do |i|
        b = net.transformer_layers[i].as(LlamaBlock)
        b.rope_theta = theta
        b.rope_freqs = freqs if freqs
        ffn = b.ffn.as(SwiGLUFF)
        if src = share
          o = src.transformer_layers[i].as(LlamaBlock)
          of = o.ffn.as(SwiGLUFF)
          b.w_q, b.w_k, b.w_v, b.w_o = o.w_q, o.w_k, o.w_v, o.w_o
          b.q_norm, b.k_norm = o.q_norm, o.k_norm
          ffn.gate_proj, ffn.up_proj, ffn.down_proj = of.gate_proj, of.up_proj, of.down_proj
          b.norm1.gamma = o.norm1.gamma
          b.norm2.gamma = o.norm2.gamma
        else
          p = "#{prefix}.layers.#{i}"
          rd = ->(n : String) { @sf.read_matrix(n).transpose }
          b.w_q = rd.call("#{p}.self_attn.q_proj.weight")
          b.w_k = rd.call("#{p}.self_attn.k_proj.weight")
          b.w_v = rd.call("#{p}.self_attn.v_proj.weight")
          b.w_o = rd.call("#{p}.self_attn.o_proj.weight")
          if @sf.has_tensor?("#{p}.self_attn.q_norm.weight")
            b.q_norm = @sf.read_f32("#{p}.self_attn.q_norm.weight")
            b.k_norm = @sf.read_f32("#{p}.self_attn.k_norm.weight")
          end
          ffn.gate_proj = rd.call("#{p}.mlp.gate_proj.weight")
          ffn.up_proj = rd.call("#{p}.mlp.up_proj.weight")
          ffn.down_proj = rd.call("#{p}.mlp.down_proj.weight")
          b.norm1.gamma = @sf.read_matrix("#{p}.input_layernorm.weight")
          b.norm2.gamma = @sf.read_matrix("#{p}.post_attention_layernorm.weight")
        end
        b.to_gpu!(quantize: true, bits: @bits) if CUDA.fully_available?
        b.kv_max_context = max_context
      end
      fn = RMSNorm.new(d, eps)
      fn.gamma = share ? share.final_norm.not_nil!.gamma : @sf.read_matrix("#{prefix}.norm.weight")
      net.final_norm = fn
      res = net.output_layers.first
      res.weights = SimpleMatrix.new(d, 1)
      res.biases = SimpleMatrix.new(1, 1)
      net.use_kv_cache = true
      net.hidden_only = true
      GC.collect
      net
    end

    # llama3 rope_scaling inverse frequencies (HFLoader.compute_rope_freqs, from a plain JSON config).
    def self.llama3_freqs(c : JSON::Any) : Array(Float32)
      head_dim = c["head_dim"].as_i
      theta = c["rope_theta"].as_f? || c["rope_theta"].as_i.to_f
      s = c["rope_scaling"]?
      half = head_dim // 2
      return (0...half).map { |i| (1.0 / theta ** (2.0 * i / head_dim)).to_f32 } unless s && s["rope_type"]?.try(&.as_s?) == "llama3"
      f = ->(k : String) { s[k].as_f? || s[k].as_i.to_f }
      factor, low, high, old = f.call("factor"), f.call("low_freq_factor"), f.call("high_freq_factor"), f.call("original_max_position_embeddings")
      low_wl, high_wl = old / low, old / high
      (0...half).map do |i|
        inv = 1.0 / theta ** (2.0 * i / head_dim)
        wl = 2.0 * Math::PI / inv
        v = if wl < high_wl
              inv
            elsif wl > low_wl
              inv / factor
            else
              sm = (old / wl - low) / (high - low)
              (1.0 - sm) * inv / factor + sm * inv
            end
        v.to_f32
      end
    end

    # --- prompts ---

    # One prompt segment: text (encoded by the text encoder) or reference audio frames.
    alias Segment = String | Array(Array(Int32))

    # Segments for a request, following breeze_infer/templates.py. Returns {positive, negative}; the
    # negative is nil when the template has none (no instruction).
    def segments(text : String, instruction : String? = nil, ref_text : String? = nil,
                 ref_codes : Array(Array(Int32))? = nil, speaker : String = "S0") : {Array(Segment), Array(Segment)?}
      BreezeTTS.segments(text, instruction, ref_text, ref_codes, speaker)
    end

    def self.segments(text : String, instruction : String? = nil, ref_text : String? = nil,
                      ref_codes : Array(Array(Int32))? = nil, speaker : String = "S0") : {Array(Segment), Array(Segment)?}
      prefix = speaker.empty? ? "" : "[#{speaker}]"
      ins = instruction.presence.try(&.strip)
      body = ins ? "#{prefix}<ins_bos>#{ins}<ins_eos>#{text}" : "#{prefix}#{text}"
      plain = "#{prefix}#{text}"
      if (rt = ref_text.presence) && (rc = ref_codes) && !rc.empty?
        head = ["#{prefix}#{rt}", rc] of Segment
        {head + [body] of Segment, ins ? head + [plain] of Segment : nil}
      else
        {[body] of Segment, ins ? [plain] of Segment : nil}
      end
    end

    # Backbone input rows for segments: text through the text encoder and projection, audio frames as
    # summed code embeddings followed by the audio-EOS frame.
    def prompt_embeds(segs : Array(Segment)) : SimpleMatrix
      parts = segs.map do |s|
        case s
        in String
          ids = @tokenizer.encode(s, add_special_tokens: true)
          AudioNN.linear(@text_encoder.encode(ids), @te_proj)
        in Array(Array(Int32))
          Qwen3TTS.vcat([frame_rows(s), frame_rows([Array.new(@num_groups, @eos_code)])])
        end
      end
      Qwen3TTS.vcat(parts)
    end

    # Each frame's group embeddings summed: [frames, hidden].
    def frame_rows(frames : Array(Array(Int32))) : SimpleMatrix
      d = @hidden
      m = SimpleMatrix.new(frames.size, d)
      e = @audio_emb.data
      frames.each_with_index do |f, r|
        f.each_with_index do |code, g|
          src = (g * @vocab_size + code).to_i64 * d
          d.times { |c| m.data[r * d + c] += e[src + c] }
        end
      end
      m
    end

    # --- generation ---

    # Code frames for one request. `cfg_scale` != 1 needs an instruction (the guidance contrasts the
    # prompt with and without it). Stops at EOS or after `max_frames`.
    def generate(text : String, instruction : String? = nil, ref_text : String? = nil,
                 ref_codes : Array(Array(Int32))? = nil, sampling : Qwen3TTS::Sampling = BreezeTTS.default_sampling,
                 cfg_scale : Float64 = 1.0, max_frames : Int32 = MAX_NEW_FRAMES,
                 &on_frame : Array(Int32) ->) : Array(Array(Int32))
      pos, neg = segments(text, instruction, ref_text, ref_codes)
      guided = cfg_scale != 1.0 && !neg.nil?
      generate_from(prompt_embeds(pos), guided ? prompt_embeds(neg.not_nil!) : nil, sampling, cfg_scale, max_frames, &on_frame)
    end

    def self.default_sampling : Qwen3TTS::Sampling
      Qwen3TTS::Sampling.new(false, 0.9, 50, 1.0, 1.1)
    end

    def generate_from(prompt : SimpleMatrix, negative : SimpleMatrix?, sampling : Qwen3TTS::Sampling,
                      cfg_scale : Float64, max_frames : Int32, &on_frame : Array(Int32) ->) : Array(Array(Int32))
      rng = (s = sampling.seed) ? Random.new(s) : Random.new
      nets, hiddens, used = prefill(prompt, negative)
      history = [] of Int32
      frames = [] of Array(Int32)
      pick = Qwen3TTS::Sampling.new(sampling.greedy?, sampling.temperature, sampling.top_k, sampling.top_p, 1.0)
      max_frames.times do |step|
        break if used + step >= MAX_SEQ_LEN - 1
        c0 = Qwen3TTS.pick(group0_logits(hiddens, history, sampling.repetition_penalty, cfg_scale), pick, rng)
        break if c0 == @eos_id
        frame = depth_frame(hiddens, c0, pick, cfg_scale, rng)
        frames << frame
        on_frame.call(frame)
        history << c0
        row = frame_rows([frame])
        hiddens = nets.map { |n| BreezeTTS.last_row(n.run(row, stealth: true)) }
      end
      frames
    end

    # Feed known frames (teacher forcing) and count how often the greedy choice matches them:
    # {group-0 matches, groups 1-15 matches, frames}. Separates precision loss from a port bug, since
    # free-running decoding diverges after the first differing code.
    def agreement(prompt : SimpleMatrix, negative : SimpleMatrix?, frames : Array(Array(Int32)),
                  cfg_scale : Float64 = 1.0, repetition_penalty : Float64 = 1.1) : {Int32, Int32, Int32}
      greedy = Qwen3TTS::Sampling.new(greedy: true)
      rng = Random.new(0)
      nets, hiddens, _ = prefill(prompt, negative)
      history = [] of Int32
      g0 = rest = 0
      frames.each do |frame|
        g0 += 1 if Qwen3TTS.pick(group0_logits(hiddens, history, repetition_penalty, cfg_scale), greedy, rng) == frame[0]
        got = depth_frame(hiddens, frame[0], greedy, cfg_scale, rng, frame)
        (1...@num_groups).each { |g| rest += 1 if got[g] == frame[g] }
        history << frame[0]
        row = frame_rows([frame])
        hiddens = nets.map { |n| BreezeTTS.last_row(n.run(row, stealth: true)) }
      end
      {g0, rest, frames.size}
    end

    # Run the prompt (and the guidance negative) through fresh backbone caches.
    private def prefill(prompt : SimpleMatrix, negative : SimpleMatrix?) : {Array(Network), Array(SimpleMatrix), Int32}
      nets = [@backbone]
      prompts = [prompt]
      if neg = negative
        nets << cfg_backbone
        prompts << neg
      end
      hiddens = nets.map_with_index do |n, i|
        n.clear_cache!
        BreezeTTS.last_row(n.run(prompts[i], stealth: true))
      end
      {nets, hiddens, prompts.max_of(&.rows)}
    end

    # Group-0 logits: lm_head per branch, guidance mix, repetition penalty over the group-0 history,
    # reserved codes suppressed.
    private def group0_logits(hiddens : Array(SimpleMatrix), history : Array(Int32), penalty : Float64,
                              cfg_scale : Float64) : Array(Float32)
      logits = combine(hiddens.map { |h| Qwen3TTS.matmul(h, @lm_head).data }, cfg_scale)
      penalize!(logits, history, penalty)
      suppress!(logits)
      logits
    end

    # Groups 1..15 for one frame: [backbone hidden, group 0] as a 2-row prefill, then one group per
    # step, each through its own head. With guidance both depth decoders run and their logits mix.
    # `forced` feeds a known frame's codes (teacher forcing); the returned codes are still the picks.
    private def depth_frame(hiddens : Array(SimpleMatrix), c0 : Int32, s : Qwen3TTS::Sampling, cfg_scale : Float64,
                            rng : Random, forced : Array(Int32)? = nil) : Array(Int32)
      nets = hiddens.size == 2 ? [@depth, cfg_depth] : [@depth]
      nets.each(&.clear_cache!)
      first = frame_embed(0, c0)
      ins = hiddens.map { |h| AudioNN.linear(Qwen3TTS.vcat([h, first]), @in_proj) }
      codes = [c0]
      (@num_groups - 1).times do |g|
        outs = nets.map_with_index { |n, i| BreezeTTS.last_row(n.run(ins[i], stealth: true)) }
        logits = combine(outs.map { |o| Qwen3TTS.matmul(o, @heads[g]).data }, cfg_scale)
        suppress!(logits)
        code = Qwen3TTS.pick(logits, s, rng)
        codes << code
        break if g == @num_groups - 2
        e = AudioNN.linear(frame_embed(g + 1, forced ? forced[g + 1] : code), @in_proj)
        ins = nets.map { e }
      end
      codes
    end

    private def frame_embed(group : Int32, code : Int32) : SimpleMatrix
      Qwen3TTS.gather(@audio_emb, [group * @vocab_size + code])
    end

    private def combine(ls : Array(Array(Float32)), scale : Float64) : Array(Float32)
      return ls[0] if ls.size == 1
      c, u = ls[0], ls[1]
      s = scale.to_f32
      Array(Float32).new(c.size) { |i| u[i] + s * (c[i] - u[i]) }
    end

    # Reserved code ids (codebook size .. vocab size) never decode; EOS (index vocab_size) stays.
    private def suppress!(logits : Array(Float32)) : Nil
      (@codebook_size...@vocab_size).each { |i| logits[i] = -Float32::INFINITY if i < logits.size }
    end

    private def penalize!(logits : Array(Float32), history : Array(Int32), penalty : Float64) : Nil
      return if penalty == 1.0 || history.empty?
      p = penalty.to_f32
      history.uniq.each { |id| v = logits[id]; logits[id] = v > 0 ? v / p : v * p }
    end

    # Round to the nearest bfloat16 (ties to even), returned as Float32.
    def self.bf16_round(v : Float32) : Float32
      bits = v.unsafe_as(UInt32)
      bits = (bits + 0x7FFF_u32 + ((bits >> 16) & 1_u32)) & 0xFFFF0000_u32
      bits.unsafe_as(Float32)
    end

    def self.last_row(m : SimpleMatrix) : SimpleMatrix
      return m if m.rows == 1
      r = SimpleMatrix.new(1, m.cols)
      r.data.to_unsafe.copy_from(m.data.to_unsafe + (m.rows - 1).to_i64 * m.cols, m.cols)
      r
    end

    # RMSNorm over each head_dim slice of a [T, heads * head_dim] matrix, with precomputed scales.
    def self.head_norm!(x : SimpleMatrix, w : Array(Float32), head_dim : Int32, eps : Float64) : Nil
      d = x.data
      (x.rows * (x.cols // head_dim)).times do |h|
        base = h * head_dim
        ss = 0.0
        head_dim.times { |i| ss += d[base + i].to_f64 ** 2 }
        inv = 1.0 / Math.sqrt(ss / head_dim + eps)
        head_dim.times { |i| d[base + i] = (d[base + i] * inv).to_f32 * w[i] }
      end
    end

    # --- the speech-server surface it shares with Qwen3TTS ---

    def model_type : String
      "breeze"
    end

    def model_size : String
      ""
    end

    def voice_design? : Bool
      false
    end

    def base? : Bool
      false
    end

    def instruct_supported? : Bool
      true
    end

    def speakers : Hash(String, Int32)
      {} of String => Int32
    end

    # Breeze speaks English and Chinese and takes no language tag; these are accepted and ignored.
    def languages : Hash(String, Int32)
      {"english" => 0, "chinese" => 1}
    end

    # A saved voice for Breeze is the reference clip's codes and transcript (Qwen3TTS::Voice, so the
    # same files serve both; Breeze needs no speaker embedding).
    def clone_voice(samples : Array(Float32), ref_text : String?) : Qwen3TTS::Voice
      text = ref_text.presence || raise ArgumentError.new("Breeze clones from a clip and its exact transcript; 'text' is required")
      Qwen3TTS::Voice.new([] of Float32, text, speech_encoder.encode(samples))
    end

    # --- audio ---

    # Text to 24 kHz samples. A clone (ref_text + ref_codes) speaks in the reference voice; an
    # instruction designs or directs the voice. Inline events like (sigh) go in `text`.
    def synthesize(text : String, instruction : String? = nil, ref_text : String? = nil,
                   ref_codes : Array(Array(Int32))? = nil, sampling : Qwen3TTS::Sampling = BreezeTTS.default_sampling,
                   cfg_scale : Float64 = 1.0, max_frames : Int32 = MAX_NEW_FRAMES) : Array(Float32)
      frames = generate(text, instruction, ref_text, ref_codes, sampling, cfg_scale, max_frames) { }
      frames.reject!(&.all?(@pad_code))
      frames.empty? ? [] of Float32 : vocoder.decode(frames)
    end
  end
end
