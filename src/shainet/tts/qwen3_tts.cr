require "json"

module SHAInet
  # Qwen3-TTS (12 Hz tokenizer): text in, 16 audio codes per 80 ms frame res.
  #
  # Ported from Qwen's reference implementation (qwen_tts, modeling_qwen3_tts.py), CustomVoice
  # variant, non-streaming prompt:
  #
  #   talker     a Qwen3 decoder (q/k norm, GQA, SwiGLU) over input EMBEDDINGS, not token ids.
  #              Its codec_head predicts code group 0 of the next frame.
  #   predictor  a 5-layer Qwen3 decoder that fills in groups 1-15 for that frame, one group per
  #              step, from [talker hidden, embedding of group 0]. Its KV cache lives one frame.
  #
  # The talker's next input is the sum of the frame's 16 code embeddings plus the tts_pad text
  # embedding. Text never enters as ids: it goes through text_embedding (2048 wide) and
  # text_projection (an MLP down to the talker width), and is added to codec embeddings row by row.
  #
  # Positions are plain 1-D: the model card's interleaved M-RoPE uses the same position on all
  # three axes for text-and-audio sequences, which is ordinary RoPE.
  class Qwen3TTS
    struct Sampling
      property? greedy : Bool
      property temperature : Float64
      property top_k : Int32
      property top_p : Float64
      property repetition_penalty : Float64
      property seed : UInt64?

      def initialize(@greedy = false, @temperature = 0.9, @top_k = 50, @top_p = 1.0,
                     @repetition_penalty = 1.05, @seed = nil)
      end
    end

    getter talker : Network
    getter predictor : Network
    getter tokenizer : BPETokenizer
    getter speakers : Hash(String, Int32)
    getter languages : Hash(String, Int32)
    getter dialects : Hash(String, String)
    getter num_groups : Int32
    getter hidden : Int32

    # Talker codec vocabulary layout (config.talker_config).
    getter codec_eos : Int32
    @codec_bos : Int32
    @codec_pad : Int32
    @think : Int32
    @nothink : Int32
    @think_bos : Int32
    @think_eos : Int32
    @codec_vocab : Int32

    # Text-side special tokens (config root).
    @tts_bos : Int32
    @tts_eos : Int32
    @tts_pad : Int32

    @codec_emb : SimpleMatrix                  # [codec_vocab, hidden]
    @codec_head : SimpleMatrix                 # [hidden, codec_vocab]
    @cp_emb : Array(SimpleMatrix)              # 15 x [2048, hidden]
    @cp_heads : Array(SimpleMatrix)            # 15 x [cp_hidden, 2048]
    @cp_proj : {SimpleMatrix, Array(Float32)}? # talker width -> predictor width (1.7B)
    @fc1 : SimpleMatrix                        # text_projection, [2048, 2048]
    @b1 : Array(Float32)
    @fc2 : SimpleMatrix # [2048, hidden]
    @b2 : Array(Float32)
    @sf : SafeTensors::File
    @pad_embed : SimpleMatrix # text_projection(tts_pad), [1, hidden]

    @dir : String
    @vocoder : Qwen3TTSVocoder? = nil
    # config.tts_model_type ("custom_voice", "base", "voice_design") and tts_model_size ("0b6", "1b7").
    getter model_type : String
    getter model_size : String

    # True when `dir` holds a Qwen3-TTS checkpoint (config.json model_type "qwen3_tts").
    def self.checkpoint?(dir : String) : Bool
      path = File.join(File.expand_path(dir, home: true), "config.json")
      return false unless File.file?(path)
      JSON.parse(File.read(path))["model_type"]?.try(&.as_s?) == "qwen3_tts"
    rescue JSON::ParseException
      false
    end

    # The 0.6B CustomVoice model was not trained on style instructions; the reference drops them.
    def instruct_supported? : Bool
      @model_size != "0b6"
    end

    # A VoiceDesign model has no speakers: the voice comes from the instruction ("an old man with a
    # raspy voice..."), placed before the text as a user turn.
    def voice_design? : Bool
      @model_type == "voice_design"
    end

    ROLE_IDS = [151644, 77091, 198] # <|im_start|> assistant \n

    # The speech-tokenizer decoder from <dir>/speech_tokenizer, loaded on first use.
    def vocoder : Qwen3TTSVocoder
      @vocoder ||= Qwen3TTSVocoder.load(File.join(@dir, "speech_tokenizer"))
    end

    # Share one vocoder between models: every 12 Hz checkpoint ships the same speech tokenizer
    # (byte-identical across 0.6B CustomVoice, 1.7B VoiceDesign and 1.7B Base), and it is ~700 MB.
    def vocoder=(v : Qwen3TTSVocoder)
      @vocoder = v
    end

    # Path of the speech tokenizer weights, to tell whether two models can share a vocoder.
    def speech_tokenizer_path : String
      File.join(@dir, "speech_tokenizer", "model.safetensors")
    end

    # True when `other` ships the same speech tokenizer, so the two can share one vocoder. Compares
    # size and the first MiB, which holds the safetensors header with every tensor's name and offset.
    def same_speech_tokenizer?(other) : Bool
      Qwen3TTS.same_weights_file?(speech_tokenizer_path, other.speech_tokenizer_path)
    end

    def self.same_weights_file?(a : String, b : String) : Bool
      return true if File.realpath(a) == File.realpath(b)
      return false unless File.size(a) == File.size(b)
      n = Math.min(File.size(a), 1_i64 << 20).to_i
      head = ->(path : String) { File.open(path, "rb") { |f| Bytes.new(n).tap { |buf| f.read_fully(buf) } } }
      head.call(a) == head.call(b)
    end

    def sample_rate : Int32
      vocoder.sample_rate
    end

    # Text to mono float samples at `sample_rate`.
    def synthesize(text : String, speaker : String?, language : String = "auto",
                   sampling : Sampling = Sampling.new, max_frames : Int32 = 4096,
                   instruct : String? = nil) : Array(Float32)
      frames = generate(text, speaker, language, sampling, max_frames, instruct)
      frames.empty? ? [] of Float32 : vocoder.decode(frames)
    end

    # Weight storage on the GPU per decoder: 32 keeps fp32 (the default), 8 is Q8, 4 is Q4. Measured
    # on 0.6B-CustomVoice against the fp32 reference, teacher-forced greedy, groups 1-15: fp32 99.8%,
    # Q8 talker + fp32 predictor 96.5%, Q8 for both 93.3%, Q4 talker 54.1% (and it never emits EOS).
    # Group 0 stayed at 100% except under Q4. Ignored on a CPU-only build.
    def self.load(dir : String, talker_bits : Int32 = 32, predictor_bits : Int32 = 32,
                  max_context : Int32 = 8192) : Qwen3TTS
      new(dir, talker_bits, predictor_bits, max_context)
    end

    def initialize(dir : String, talker_bits : Int32, predictor_bits : Int32, max_context : Int32)
      dir = File.expand_path(dir, home: true)
      @dir = dir
      cfg = JSON.parse(File.read(File.join(dir, "config.json")))
      raise ArgumentError.new("#{dir} is not a Qwen3-TTS checkpoint") unless Qwen3TTS.checkpoint?(dir)
      @model_type = cfg["tts_model_type"]?.try(&.as_s?) || "custom_voice"
      @model_size = cfg["tts_model_size"]?.try(&.as_s?) || ""
      unless {"custom_voice", "voice_design", "base"}.includes?(@model_type)
        raise ArgumentError.new("#{dir} is a Qwen3-TTS #{@model_type} model; supported: custom_voice " \
                                "(built-in speakers), voice_design (voice from a description), base (voice cloning)")
      end
      t = cfg["talker_config"]
      cp = t["code_predictor_config"]
      @hidden = t["hidden_size"].as_i
      @num_groups = t["num_code_groups"].as_i
      @codec_vocab = t["vocab_size"].as_i
      @codec_eos = t["codec_eos_token_id"].as_i
      @codec_bos = t["codec_bos_id"].as_i
      @codec_pad = t["codec_pad_id"].as_i
      @think = t["codec_think_id"].as_i
      @nothink = t["codec_nothink_id"].as_i
      @think_bos = t["codec_think_bos_id"].as_i
      @think_eos = t["codec_think_eos_id"].as_i
      @tts_bos = cfg["tts_bos_token_id"].as_i
      @tts_eos = cfg["tts_eos_token_id"].as_i
      @tts_pad = cfg["tts_pad_token_id"].as_i
      @speakers = (t["spk_id"]?.try(&.as_h?) || {} of String => JSON::Any).transform_values(&.as_i)
      @languages = (t["codec_language_id"]?.try(&.as_h?) || {} of String => JSON::Any).transform_values(&.as_i)
      @dialects = {} of String => String
      t["spk_is_dialect"]?.try(&.as_h?).try &.each { |k, v| (s = v.as_s?) && (@dialects[k] = s) }

      @tokenizer = BPETokenizer.from_vocab_merges(File.join(dir, "vocab.json"), File.join(dir, "merges.txt"),
        File.join(dir, "tokenizer_config.json"))

      sf = SafeTensors::File.new(File.join(dir, "model.safetensors"))
      @sf = sf
      @talker = Qwen3TTS.build_decoder(sf, "talker.model", t, talker_bits, max_context)
      @predictor = Qwen3TTS.build_decoder(sf, "talker.code_predictor.model", cp, predictor_bits, 4 * @num_groups)

      @codec_emb = sf.read_matrix("talker.model.codec_embedding.weight")
      @codec_head = sf.read_matrix("talker.codec_head.weight").transpose
      @cp_emb = Array.new(@num_groups - 1) { |i| sf.read_matrix("talker.code_predictor.model.codec_embedding.#{i}.weight") }
      @cp_heads = Array.new(@num_groups - 1) { |i| sf.read_matrix("talker.code_predictor.lm_head.#{i}.weight").transpose }
      if sf.has_tensor?("talker.code_predictor.small_to_mtp_projection.weight")
        @cp_proj = {sf.read_matrix("talker.code_predictor.small_to_mtp_projection.weight").transpose,
                    sf.read_f32("talker.code_predictor.small_to_mtp_projection.bias")}
      end
      @fc1 = sf.read_matrix("talker.text_projection.linear_fc1.weight").transpose
      @b1 = sf.read_f32("talker.text_projection.linear_fc1.bias")
      @fc2 = sf.read_matrix("talker.text_projection.linear_fc2.weight").transpose
      @b2 = sf.read_f32("talker.text_projection.linear_fc2.bias")
      @pad_embed = text_embed([@tts_pad])
    end

    # One Qwen3 decoder stack under `prefix` as a Network over embeddings: no embedding layer, and
    # hidden_only so it returns the final-normed rows.
    protected def self.build_decoder(sf : SafeTensors::File, prefix : String, c : JSON::Any,
                                     bits : Int32, max_context : Int32) : Network
      d = c["hidden_size"].as_i
      heads = c["num_attention_heads"].as_i
      head_dim = c["head_dim"]?.try(&.as_i?) || d // heads
      eps = c["rms_norm_eps"]?.try(&.as_f?) || 1e-6
      theta = c["rope_theta"]?.try { |v| v.as_f? || v.as_i?.try(&.to_f) } || 10_000.0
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
        p = "#{prefix}.layers.#{i}"
        b.rope_theta = theta
        rd = ->(n : String) { sf.read_matrix(n).transpose }
        b.w_q = rd.call("#{p}.self_attn.q_proj.weight")
        b.w_k = rd.call("#{p}.self_attn.k_proj.weight")
        b.w_v = rd.call("#{p}.self_attn.v_proj.weight")
        b.w_o = rd.call("#{p}.self_attn.o_proj.weight")
        b.q_norm = sf.read_f32("#{p}.self_attn.q_norm.weight")
        b.k_norm = sf.read_f32("#{p}.self_attn.k_norm.weight")
        ffn = b.ffn.as(SwiGLUFF)
        ffn.gate_proj = rd.call("#{p}.mlp.gate_proj.weight")
        ffn.up_proj = rd.call("#{p}.mlp.up_proj.weight")
        ffn.down_proj = rd.call("#{p}.mlp.down_proj.weight")
        b.norm1.gamma = sf.read_matrix("#{p}.input_layernorm.weight")
        b.norm2.gamma = sf.read_matrix("#{p}.post_attention_layernorm.weight")
        b.to_gpu!(quantize: true, bits: bits) if CUDA.fully_available?
        b.kv_max_context = max_context
      end
      fn = RMSNorm.new(d, eps)
      fn.gamma = sf.read_matrix("#{prefix}.norm.weight")
      net.final_norm = fn
      res = net.output_layers.first
      res.weights = SimpleMatrix.new(d, 1)
      res.biases = SimpleMatrix.new(1, 1)
      net.use_kv_cache = true
      net.hidden_only = true
      GC.collect
      net
    end

    def close
      @sf.close
    end

    # text_projection(text_embedding(ids)): [ids.size, hidden].
    def text_embed(ids : Array(Int32)) : SimpleMatrix
      x = Qwen3TTS.matmul(@sf.read_rows("talker.model.text_embedding.weight", ids), @fc1)
      Qwen3TTS.add_bias!(x, @b1)
      x.data.map! { |v| v / (1.0_f32 + Math.exp(-v)) }
      y = Qwen3TTS.matmul(x, @fc2)
      Qwen3TTS.add_bias!(y, @b2)
      y
    end

    private def codec_rows(ids : Array(Int32)) : SimpleMatrix
      Qwen3TTS.gather(@codec_emb, ids)
    end

    # The talker's prefill, CustomVoice non-streaming layout (Qwen3TTSForConditionalGeneration#generate):
    #   role      text(<|im_start|>assistant\n)
    #   codec tag tts_pad x (n-2), tts_bos  +  codec[think, think_bos, lang, think_eos, speaker, pad]
    #   text      text(tokens), tts_eos     +  codec[pad] each
    #   start     tts_pad                   +  codec[bos]
    # `instruct_ids` (1.7B only) are prepended as text(<|im_start|>user\n...<|im_end|>\n).
    def prompt_embeds(text_ids : Array(Int32), speaker : String?, language : String,
                      instruct_ids : Array(Int32)? = nil) : SimpleMatrix
      lang = language.downcase
      lang_id = lang == "auto" ? nil : (@languages[lang]? || raise ArgumentError.new("unsupported language #{language}; supported: auto, #{@languages.keys.join(", ")}"))
      spk = speaker.try(&.downcase).presence
      if spk
        raise ArgumentError.new("unknown speaker #{speaker}; supported: #{@speakers.keys.join(", ")}") unless @speakers.has_key?(spk)
        if (lang == "chinese" || lang == "auto") && (dia = @dialects[spk]?)
          lang_id = @languages[dia]?
        end
      end
      tag = lang_id ? [@think, @think_bos, lang_id, @think_eos] : [@nothink, @think_bos, @think_eos]
      tag << @speakers[spk] if spk
      tag << @codec_pad
      tag << @codec_bos
      codec = codec_rows(tag)
      bos_eos_pad = text_embed([@tts_bos, @tts_eos, @tts_pad])
      d = @hidden

      parts = [] of SimpleMatrix
      parts << text_embed(instruct_ids) if instruct_ids && !instruct_ids.empty?
      parts << text_embed(ROLE_IDS)
      n = tag.size - 1
      head = SimpleMatrix.new(n, d)
      n.times do |r|
        src = r == n - 1 ? 0 : 2 # tts_bos on the last row, tts_pad before it
        d.times { |c| head.data[r * d + c] = bos_eos_pad.data[src * d + c] + codec.data[r * d + c] }
      end
      parts << head
      body = SimpleMatrix.new(text_ids.size + 1, d)
      txt = text_embed(text_ids)
      pad_row = codec_rows([@codec_pad])
      (text_ids.size + 1).times do |r|
        d.times do |c|
          t = r < text_ids.size ? txt.data[r * d + c] : bos_eos_pad.data[d + c]
          body.data[r * d + c] = t + pad_row.data[c]
        end
      end
      parts << body
      start = SimpleMatrix.new(1, d)
      d.times { |c| start.data[c] = bos_eos_pad.data[2 * d + c] + codec.data[n * d + c] }
      parts << start
      Qwen3TTS.vcat(parts)
    end

    # Generate the code frames for `text`: each frame is num_groups codes, stopping at codec EOS.
    # `on_frame` sees each frame as it is made (for streaming).
    def generate(text : String, speaker : String?, language : String = "auto",
                 sampling : Sampling = Sampling.new, max_frames : Int32 = 4096,
                 instruct : String? = nil, &on_frame : Array(Int32) ->) : Array(Array(Int32))
      ids = @tokenizer.encode(text)
      instruct = nil unless instruct_supported?
      ins = instruct.presence.try { |s| instruct_ids(s) }
      generate_ids(ids, speaker, language, sampling, max_frames, ins, &on_frame)
    end

    # Token ids of the instruction turn `<|im_start|>user\n{instruct}<|im_end|>\n`.
    def instruct_ids(instruct : String) : Array(Int32)
      [151644] + @tokenizer.encode("user\n#{instruct}") + [151645] + @tokenizer.encode("\n")
    end

    def generate(text : String, speaker : String?, language : String = "auto",
                 sampling : Sampling = Sampling.new, max_frames : Int32 = 4096,
                 instruct : String? = nil) : Array(Array(Int32))
      generate(text, speaker, language, sampling, max_frames, instruct) { }
    end

    def generate_ids(text_ids : Array(Int32), speaker : String?, language : String, sampling : Sampling,
                     max_frames : Int32, instruct_ids : Array(Int32)? = nil,
                     &on_frame : Array(Int32) ->) : Array(Array(Int32))
      generate_from(prompt_embeds(text_ids, speaker, language, instruct_ids), nil, sampling, max_frames, &on_frame)
    end

    # The decode loop over a finished prompt. `trailing` holds text rows still to be fed, one per
    # generated frame (the reference's streaming-text layout, used by voice cloning); once they run
    # out, or when it is nil, each step adds the tts_pad embedding instead.
    def generate_from(prompt : SimpleMatrix, trailing : SimpleMatrix?, sampling : Sampling, max_frames : Int32,
                      &on_frame : Array(Int32) ->) : Array(Array(Int32))
      rng = (s = sampling.seed) ? Random.new(s) : Random.new
      @talker.clear_cache!
      h = last_row(@talker.run(prompt, stealth: true))
      frames = [] of Array(Int32)
      seen = Set(Int32).new
      max_frames.times do |step|
        c0 = Qwen3TTS.pick(group0_logits(h, seen, step, sampling.repetition_penalty), sampling, rng)
        break if c0 == @codec_eos
        seen << c0

        frame = predict_rest(h, c0, sampling, rng)
        frames << frame
        on_frame.call(frame)
        h = last_row(@talker.run(next_input(frame, trailing, step), stealth: true))
      end
      frames
    end

    # Next talker input: the frame's 16 code embeddings summed, plus the text row for this step.
    private def next_input(frame : Array(Int32), trailing : SimpleMatrix?, step : Int32) : SimpleMatrix
      d = @hidden
      nxt = SimpleMatrix.new(1, d)
      text = @pad_embed.data
      off = 0
      if (tr = trailing) && step < tr.rows
        text = tr.data
        off = step * d
      end
      e0 = @codec_emb.data
      d.times { |c| nxt.data[c] = e0[frame[0] * d + c] + text[off + c] }
      (1...@num_groups).each do |g|
        e = @cp_emb[g - 1].data
        code = frame[g]
        d.times { |c| nxt.data[c] += e[code * d + c] }
      end
      nxt
    end

    # Feed known frames (teacher forcing) and count how often the model's own greedy choice matches
    # them: {group-0 matches, groups 1-15 matches, frames}. Separates precision loss from a bug,
    # since free-running greedy decoding diverges after the first differing code.
    def agreement(text_ids : Array(Int32), speaker : String?, language : String,
                  frames : Array(Array(Int32)), instruct_ids : Array(Int32)? = nil) : {Int32, Int32, Int32}
      agreement_from(prompt_embeds(text_ids, speaker, language, instruct_ids), nil, frames)
    end

    def agreement_from(prompt : SimpleMatrix, trailing : SimpleMatrix?, frames : Array(Array(Int32))) : {Int32, Int32, Int32}
      @talker.clear_cache!
      h = last_row(@talker.run(prompt, stealth: true))
      g0 = rest = 0
      greedy = Sampling.new(greedy: true)
      seen = Set(Int32).new
      frames.each_with_index do |frame, step|
        g0 += 1 if Qwen3TTS.pick(group0_logits(h, seen, step, greedy.repetition_penalty), greedy, Random.new) == frame[0]
        seen << frame[0]
        @predictor.clear_cache!
        inp = Qwen3TTS.vcat([h, codec_rows([frame[0]])])
        (@num_groups - 1).times do |g|
          hp = last_row(@predictor.run(project(inp), stealth: true))
          lg = Qwen3TTS.matmul(hp, @cp_heads[g]).data
          rest += 1 if Qwen3TTS.pick(lg, greedy, Random.new) == frame[g + 1]
          inp = Qwen3TTS.gather(@cp_emb[g], [frame[g + 1]])
        end
        h = last_row(@talker.run(next_input(frame, trailing, step), stealth: true))
      end
      {g0, rest, frames.size}
    end

    # Group-0 logits after the reference's processors: repetition penalty over the group-0 codes so
    # far, the top 1024 ids suppressed except EOS, and EOS suppressed for the first two steps
    # (min_new_tokens=2).
    private def group0_logits(h : SimpleMatrix, seen : Set(Int32), step : Int32, penalty : Float64) : Array(Float32)
      logits = Qwen3TTS.matmul(h, @codec_head).data
      p = penalty.to_f32
      seen.each { |id| v = logits[id]; logits[id] = v < 0 ? v * p : v / p }
      (@codec_vocab - 1024...@codec_vocab).each { |id| logits[id] = -Float32::INFINITY unless id == @codec_eos }
      logits[@codec_eos] = -Float32::INFINITY if step < 2
      logits
    end

    # Groups 1..15 of one frame from the code predictor (its own short KV cache).
    private def predict_rest(talker_hidden : SimpleMatrix, c0 : Int32, sampling : Sampling, rng : Random) : Array(Int32)
      @predictor.clear_cache!
      inp = Qwen3TTS.vcat([talker_hidden, codec_rows([c0])])
      codes = [c0]
      (@num_groups - 1).times do |g|
        hp = last_row(@predictor.run(project(inp), stealth: true))
        logits = Qwen3TTS.matmul(hp, @cp_heads[g]).data
        code = Qwen3TTS.pick(logits, Sampling.new(sampling.greedy?, sampling.temperature, sampling.top_k, sampling.top_p, 1.0), rng)
        codes << code
        inp = Qwen3TTS.gather(@cp_emb[g], [code]) if g < @num_groups - 2
      end
      codes
    end

    private def project(x : SimpleMatrix) : SimpleMatrix
      return x unless pr = @cp_proj
      y = Qwen3TTS.matmul(x, pr[0])
      Qwen3TTS.add_bias!(y, pr[1])
      y
    end

    private def last_row(m : SimpleMatrix) : SimpleMatrix
      return m if m.rows == 1
      r = SimpleMatrix.new(1, m.cols)
      r.data.to_unsafe.copy_from(m.data.to_unsafe + (m.rows - 1).to_i64 * m.cols, m.cols)
      r
    end

    # Greedy or temperature/top-k/top-p sampling, in the reference's order.
    def self.pick(logits : Array(Float32), s : Sampling, rng : Random) : Int32
      if s.greedy?
        best = 0
        logits.size.times { |i| best = i if logits[i] > logits[best] }
        return best
      end
      order = (0...logits.size).to_a.sort_by! { |i| -logits[i] }
      k = s.top_k > 0 ? Math.min(s.top_k, order.size) : order.size
      cand = order[0, k].reject { |i| logits[i] == -Float32::INFINITY }
      return order[0] if cand.empty?
      t = s.temperature > 0 ? s.temperature : 1.0
      mx = logits[cand[0]] / t
      w = cand.map { |i| Math.exp(logits[i] / t - mx) }
      if s.top_p < 1.0
        total = w.sum
        acc = 0.0
        keep = 0
        while keep < w.size
          acc += w[keep] / total
          keep += 1
          break if acc >= s.top_p
        end
        cand = cand[0, keep]
        w = w[0, keep]
      end
      r = rng.rand * w.sum
      cand.each_with_index do |i, j|
        r -= w[j]
        return i if r <= 0
      end
      cand.last
    end

    def self.matmul(a : SimpleMatrix, b : SimpleMatrix) : SimpleMatrix
      raise ArgumentError.new("matmul #{a.rows}x#{a.cols} * #{b.rows}x#{b.cols}") unless a.cols == b.rows
      if CPUKernels.available?
        c = SimpleMatrix.new(a.rows, b.cols)
        CPUKernels.sgemm(a.data.to_unsafe, b.data.to_unsafe, c.data.to_unsafe, a.rows, b.cols, a.cols)
        c
      else
        a * b
      end
    end

    def self.add_bias!(m : SimpleMatrix, b : Array(Float32))
      m.rows.times { |r| m.cols.times { |c| m.data[r * m.cols + c] += b[c] } }
    end

    def self.gather(table : SimpleMatrix, ids : Array(Int32)) : SimpleMatrix
      d = table.cols
      res = SimpleMatrix.new(ids.size, d)
      ids.each_with_index { |id, i| (res.data.to_unsafe + i.to_i64 * d).copy_from(table.data.to_unsafe + id.to_i64 * d, d) }
      res
    end

    def self.vcat(parts : Array(SimpleMatrix)) : SimpleMatrix
      d = parts[0].cols
      res = SimpleMatrix.new(parts.sum(&.rows), d)
      off = 0_i64
      parts.each do |p|
        (res.data.to_unsafe + off).copy_from(p.data.to_unsafe, p.rows * d)
        off += p.rows.to_i64 * d
      end
      res
    end
  end
end
