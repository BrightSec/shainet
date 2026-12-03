require "./audio_nn"

module SHAInet
  # The Qwen3-TTS 12 Hz speech-tokenizer ENCODER: 24 kHz mono samples -> 16-group code frames, the
  # inverse of Qwen3TTSVocoder. Base voice cloning feeds the reference clip's codes to the talker (ICL
  # mode). A port of the Mimi encoder path (transformers MimiModel._encode_frame) as the 12 Hz
  # tokenizer configures it:
  #
  #   SEANet   causal conv k7 1 -> 64, then per ratio 4/5/6/8: residual unit (ELU, conv k3 -> C/2,
  #            ELU, conv k1 -> C) and ELU + strided conv (k = 2*ratio) doubling channels; ELU, conv
  #            k3 -> 512. 960x down: 25 Hz.
  #   transformer  8 layers, LayerNorm, RoPE, causal sliding window 250, layer scale, GELU MLP
  #   downsample   conv k4 stride 2 (replicate padding, no bias): 12.5 Hz
  #   RVQ      semantic (1 codebook) and acoustic (first 15 of 31) residual quantizers, each with its own
  #            input projection; nearest codebook entry by euclidean distance
  # Causal convs pad the left by span - stride and the right just enough to complete the last window.
  class Qwen3TTSSpeechEncoder
    class ResUnit
      @c1 : AudioNN::Conv1d
      @c2 : AudioNN::Conv1d

      def initialize(sf : SafeTensors::File, p : String, dilation : Int32)
        @c1 = AudioNN::Conv1d.new(sf, "#{p}.block.1.conv", dilation: dilation)
        @c2 = AudioNN::Conv1d.new(sf, "#{p}.block.3.conv")
      end

      def forward(x : SimpleMatrix) : SimpleMatrix
        h = Qwen3TTSSpeechEncoder.causal(@c1, AudioNN.elu!(x.clone))
        h = Qwen3TTSSpeechEncoder.causal(@c2, AudioNN.elu!(h))
        Qwen3TTSVocoder.add!(h, x)
      end
    end

    class TLayer
      @ln1_w : Array(Float32)
      @ln1_b : Array(Float32)
      @ln2_w : Array(Float32)
      @ln2_b : Array(Float32)
      @wq : SimpleMatrix
      @wk : SimpleMatrix
      @wv : SimpleMatrix
      @wo : SimpleMatrix
      @fc1 : SimpleMatrix
      @fc2 : SimpleMatrix
      @attn_scale : Array(Float32)
      @mlp_scale : Array(Float32)

      def initialize(sf : SafeTensors::File, p : String)
        @ln1_w = sf.read_f32("#{p}.input_layernorm.weight")
        @ln1_b = sf.read_f32("#{p}.input_layernorm.bias")
        @ln2_w = sf.read_f32("#{p}.post_attention_layernorm.weight")
        @ln2_b = sf.read_f32("#{p}.post_attention_layernorm.bias")
        @wq = sf.read_matrix("#{p}.self_attn.q_proj.weight").transpose
        @wk = sf.read_matrix("#{p}.self_attn.k_proj.weight").transpose
        @wv = sf.read_matrix("#{p}.self_attn.v_proj.weight").transpose
        @wo = sf.read_matrix("#{p}.self_attn.o_proj.weight").transpose
        @fc1 = sf.read_matrix("#{p}.mlp.fc1.weight").transpose
        @fc2 = sf.read_matrix("#{p}.mlp.fc2.weight").transpose
        @attn_scale = sf.read_f32("#{p}.self_attn_layer_scale.scale")
        @mlp_scale = sf.read_f32("#{p}.mlp_layer_scale.scale")
      end

      def forward!(h : SimpleMatrix, heads : Int32, head_dim : Int32, window : Int32, eps : Float64,
                   cos : Array(Float32), sin : Array(Float32)) : Nil
        n = AudioNN.layer_norm(h, @ln1_w, @ln1_b, eps)
        q = AudioNN.linear(n, @wq)
        k = AudioNN.linear(n, @wk)
        v = AudioNN.linear(n, @wv)
        Qwen3TTSVocoder.rope!(q, heads, head_dim, cos, sin)
        Qwen3TTSVocoder.rope!(k, heads, head_dim, cos, sin)
        a = Qwen3TTSSpeechEncoder.window_attention(q, k, v, heads, head_dim, window)
        Qwen3TTSVocoder.add_scaled!(h, AudioNN.linear(a, @wo), @attn_scale)
        n = AudioNN.layer_norm(h, @ln2_w, @ln2_b, eps)
        Qwen3TTSVocoder.add_scaled!(h, AudioNN.linear(AudioNN.gelu!(AudioNN.linear(n, @fc1)), @fc2), @mlp_scale)
      end
    end

    # One residual quantizer: input projection, then `n` codebooks applied to the running residual.
    class RVQ
      @proj : SimpleMatrix         # [512, 256]
      @books : Array(SimpleMatrix) # [2048, 256]
      @norms : Array(Array(Float32))

      def initialize(sf : SafeTensors::File, p : String, n : Int32)
        shape = sf.tensors["#{p}.input_proj.weight"].shape
        raw = sf.read_f32("#{p}.input_proj.weight")
        out_d, in_d = shape[0].to_i32, shape[1].to_i32
        @proj = SimpleMatrix.new(in_d, out_d)
        out_d.times { |o| in_d.times { |i| @proj.data[i * out_d + o] = raw[o * in_d + i] } }
        @books = (0...n).map do |i|
          cb = "#{p}.layers.#{i}.codebook"
          e = sf.read_matrix("#{cb}.embed_sum")
          usage = sf.read_f32("#{cb}.cluster_usage")
          e.rows.times do |r|
            inv = 1.0_f32 / Math.max(usage[r], 1e-5_f32)
            e.cols.times { |c| e.data[r * e.cols + c] *= inv }
          end
          e
        end
        @norms = @books.map do |e|
          (0...e.rows).map do |r|
            s = 0.0_f32
            e.cols.times { |c| s += e.data[r * e.cols + c] ** 2 }
            s
          end
        end
      end

      # Codes [T, n] for embeddings [T, 512].
      def encode(x : SimpleMatrix) : Array(Array(Int32))
        res = AudioNN.linear(x, @proj)
        t, d = res.rows, res.cols
        codes = Array.new(t) { [] of Int32 }
        @books.each_with_index do |e, bi|
          # argmin ||r - e||^2 = argmin (||e||^2 - 2 r.e); r.e for all rows at once.
          dots = AudioNN.linear(res, e.transpose)
          nb = @norms[bi]
          t.times do |r|
            best = 0
            best_v = Float32::INFINITY
            e.rows.times do |j|
              v = nb[j] - 2.0_f32 * dots.data[r * e.rows + j]
              if v < best_v
                best_v = v
                best = j
              end
            end
            codes[r] << best
            d.times { |c| res.data[r * d + c] -= e.data[best * d + c] }
          end
        end
        codes
      end
    end

    @conv_in : AudioNN::Conv1d
    @stages : Array({ResUnit, AudioNN::Conv1d})
    @conv_out : AudioNN::Conv1d
    @layers : Array(TLayer)
    @downsample : AudioNN::Conv1d
    @semantic : RVQ
    @acoustic : RVQ
    @heads : Int32
    @head_dim : Int32
    @window : Int32
    @eps : Float64
    @rope_theta : Float64
    getter samples_per_frame : Int32
    getter sample_rate : Int32

    # `dir` is the speech_tokenizer directory of a Qwen3-TTS checkpoint.
    def initialize(dir : String)
      cfg = JSON.parse(File.read(File.join(dir, "config.json")))
      c = cfg["encoder_config"]
      @sample_rate = cfg["input_sample_rate"].as_i
      @samples_per_frame = cfg["encode_downsample_rate"].as_i
      groups = cfg["encoder_valid_num_quantizers"].as_i
      semantic = c["num_semantic_quantizers"].as_i
      @heads = c["num_attention_heads"].as_i
      @head_dim = c["head_dim"].as_i
      @window = c["sliding_window"].as_i
      @eps = c["norm_eps"].as_f
      @rope_theta = c["rope_theta"].as_f? || c["rope_theta"].as_i.to_f
      ratios = c["upsampling_ratios"].as_a.map(&.as_i).reverse!
      growth = c["dilation_growth_rate"].as_i
      raise ArgumentError.new("expected one residual layer per stage") unless c["num_residual_layers"].as_i == 1

      sf = SafeTensors::File.new(File.join(dir, "model.safetensors"))
      begin
        e = "encoder.encoder.layers"
        @conv_in = AudioNN::Conv1d.new(sf, "#{e}.0.conv")
        idx = 1
        @stages = ratios.map do |r|
          unit = ResUnit.new(sf, "#{e}.#{idx}", growth ** 0)
          down = AudioNN::Conv1d.new(sf, "#{e}.#{idx + 2}.conv", stride: r)
          idx += 3
          {unit, down}
        end
        @conv_out = AudioNN::Conv1d.new(sf, "#{e}.#{idx + 1}.conv")
        @layers = (0...c["num_hidden_layers"].as_i).map { |i| TLayer.new(sf, "encoder.encoder_transformer.layers.#{i}") }
        @downsample = AudioNN::Conv1d.new(sf, "encoder.downsample.conv", stride: 2)
        q = "encoder.quantizer"
        @semantic = RVQ.new(sf, "#{q}.semantic_residual_vector_quantizer", semantic)
        @acoustic = RVQ.new(sf, "#{q}.acoustic_residual_vector_quantizer", groups - semantic)
      ensure
        sf.close
      end
    end

    # Code frames for 24 kHz mono samples: ceil(samples / 1920) frames of 16 codes.
    def encode(samples : Array(Float32)) : Array(Array(Int32))
      x = SimpleMatrix.new(samples.size, 1)
      samples.each_with_index { |s, i| x.data[i] = s }
      h = Qwen3TTSSpeechEncoder.causal(@conv_in, x)
      @stages.each do |unit, down|
        h = Qwen3TTSSpeechEncoder.causal(down, AudioNN.elu!(unit.forward(h)))
      end
      h = Qwen3TTSSpeechEncoder.causal(@conv_out, AudioNN.elu!(h))
      transformer!(h)
      h = Qwen3TTSSpeechEncoder.causal(@downsample, h, AudioNN::Pad::Replicate)
      sem = @semantic.encode(h)
      aco = @acoustic.encode(h)
      frames = (samples.size + @samples_per_frame - 1) // @samples_per_frame
      (0...Math.min(frames, h.rows)).map { |r| sem[r] + aco[r] }
    end

    private def transformer!(h : SimpleMatrix) : Nil
      t = h.rows
      half = @head_dim // 2
      cos = Array(Float32).new(t * half, 0.0_f32)
      sin = Array(Float32).new(t * half, 0.0_f32)
      t.times do |pos|
        half.times do |i|
          a = pos * @rope_theta ** (-2.0 * i / @head_dim)
          cos[pos * half + i] = Math.cos(a).to_f32
          sin[pos * half + i] = Math.sin(a).to_f32
        end
      end
      @layers.each { |l| l.forward!(h, @heads, @head_dim, @window, @eps, cos, sin) }
    end

    def self.causal(conv : AudioNN::Conv1d, x : SimpleMatrix, mode : AudioNN::Pad = AudioNN::Pad::Zero) : SimpleMatrix
      l, r = conv.causal_pads(x.rows)
      conv.forward(x, l, r, mode)
    end

    # Causal attention over the last `window` positions (keys j with i - window < j <= i).
    def self.window_attention(q : SimpleMatrix, k : SimpleMatrix, v : SimpleMatrix, heads : Int32,
                              head_dim : Int32, window : Int32) : SimpleMatrix
      t = q.rows
      qw = heads * head_dim
      a = SimpleMatrix.new(t, qw)
      scale = 1.0 / Math.sqrt(head_dim.to_f64)
      w = Array(Float64).new(window, 0.0)
      qd, kd, vd, ad = q.data, k.data, v.data, a.data
      heads.times do |hh|
        off = hh * head_dim
        t.times do |i|
          lo = Math.max(0, i - window + 1)
          mx = -Float64::INFINITY
          (lo..i).each do |j|
            s = 0.0
            head_dim.times { |c| s += qd[i * qw + off + c] * kd[j * qw + off + c] }
            s *= scale
            w[j - lo] = s
            mx = s if s > mx
          end
          sum = 0.0
          (lo..i).each { |j| e = Math.exp(w[j - lo] - mx); w[j - lo] = e; sum += e }
          head_dim.times do |c|
            acc = 0.0
            (lo..i).each { |j| acc += w[j - lo] * vd[j * qw + off + c] }
            ad[i * qw + off + c] = (acc / sum).to_f32
          end
        end
      end
      a
    end
  end
end
