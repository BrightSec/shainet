require "./audio_nn"

module SHAInet
  # Qwen3-TTS Base's speaker encoder: 24 kHz mono samples -> one speaker embedding (x-vector) the
  # talker takes in place of a built-in speaker token. A port of Qwen3TTSSpeakerEncoder (ECAPA-TDNN)
  # and the mel_spectrogram it is fed with (qwen_tts/core/models/modeling_qwen3_tts.py).
  #
  #   mel     reflect-pad 384, STFT n_fft 1024 hop 256 periodic Hann, magnitude, 128 slaney mel bands
  #           0-12 kHz, log(max(x, 1e-5))
  #   blocks  TDNN k5 -> 3 x SE-Res2Net (k3, dilation 2/3/4) -> MFA (concat of the three) ->
  #           attentive statistics pooling -> 1x1 conv to the talker width
  # Every conv is padding="same" with reflect padding, followed by ReLU (TimeDelayNetBlock).
  class Qwen3TTSSpeakerEncoder
    N_FFT  =    1024
    HOP    =     256
    N_MELS =     128
    SR     =   24000
    FMAX   = 12000.0

    # TimeDelayNetBlock: same-padded reflect conv + ReLU.
    class TDNN
      def initialize(sf : SafeTensors::File, prefix : String, dilation : Int32 = 1)
        @conv = AudioNN::Conv1d.new(sf, prefix, dilation: dilation)
      end

      @conv : AudioNN::Conv1d

      def forward(x : SimpleMatrix) : SimpleMatrix
        l, r = @conv.same_pads
        AudioNN.relu!(@conv.forward(x, l, r, AudioNN::Pad::Reflect))
      end
    end

    class SERes2Net
      @tdnn1 : TDNN
      @res : Array(TDNN)
      @tdnn2 : TDNN
      @se1 : AudioNN::Conv1d
      @se2 : AudioNN::Conv1d
      @scale : Int32

      def initialize(sf : SafeTensors::File, p : String, dilation : Int32, @scale : Int32)
        @tdnn1 = TDNN.new(sf, "#{p}.tdnn1.conv")
        @res = (0...@scale - 1).map { |i| TDNN.new(sf, "#{p}.res2net_block.blocks.#{i}.conv", dilation) }
        @tdnn2 = TDNN.new(sf, "#{p}.tdnn2.conv")
        @se1 = AudioNN::Conv1d.new(sf, "#{p}.se_block.conv1")
        @se2 = AudioNN::Conv1d.new(sf, "#{p}.se_block.conv2")
      end

      def forward(x : SimpleMatrix) : SimpleMatrix
        h = @tdnn1.forward(x)
        part = h.cols // @scale
        outs = [] of SimpleMatrix
        prev = nil.as(SimpleMatrix?)
        @scale.times do |i|
          xi = AudioNN.channels(h, i * part, part)
          o = case i
              when 0 then xi
              when 1 then @res[0].forward(xi)
              else        @res[i - 1].forward(Qwen3TTSVocoder.add!(xi, prev.not_nil!))
              end
          outs << o
          prev = o
        end
        h = @tdnn2.forward(AudioNN.hcat(outs))
        # Squeeze-excitation over the time mean.
        c = h.cols
        mean = SimpleMatrix.new(1, c)
        h.rows.times { |r| c.times { |i| mean.data[i] += h.data[r * c + i] } }
        mean.data.map! { |v| v / h.rows }
        s = AudioNN.relu!(@se1.forward(mean, 0, 0))
        s = @se2.forward(s, 0, 0)
        s.data.map! { |v| 1.0_f32 / (1.0_f32 + Math.exp(-v)) }
        h.rows.times { |r| c.times { |i| h.data[r * c + i] *= s.data[i] } }
        Qwen3TTSVocoder.add!(h, x)
      end
    end

    @first : TDNN
    @blocks : Array(SERes2Net)
    @mfa : TDNN
    @asp_tdnn : TDNN
    @asp_conv : AudioNN::Conv1d
    @fc : AudioNN::Conv1d
    @mel_basis : Array(Float32) # [N_MELS, N_FFT/2 + 1]
    @window : Array(Float64)
    getter dim : Int32

    # `sf` is the Base checkpoint's model.safetensors (tensors under speaker_encoder.).
    def initialize(sf : SafeTensors::File, cfg : JSON::Any? = nil)
      dil = cfg.try { |c| c["enc_dilations"]?.try(&.as_a.map(&.as_i)) } || [1, 2, 3, 4, 1]
      scale = cfg.try { |c| c["enc_res2net_scale"]?.try(&.as_i) } || 8
      p = "speaker_encoder"
      @first = TDNN.new(sf, "#{p}.blocks.0.conv", dil[0])
      @blocks = (1..3).map { |i| SERes2Net.new(sf, "#{p}.blocks.#{i}", dil[i], scale) }
      @mfa = TDNN.new(sf, "#{p}.mfa.conv", dil[4])
      @asp_tdnn = TDNN.new(sf, "#{p}.asp.tdnn.conv")
      @asp_conv = AudioNN::Conv1d.new(sf, "#{p}.asp.conv")
      @fc = AudioNN::Conv1d.new(sf, "#{p}.fc")
      @dim = @fc.cout
      @mel_basis = Qwen3TTSSpeakerEncoder.slaney_mel(SR, N_FFT, N_MELS, 0.0, FMAX)
      @window = (0...N_FFT).map { |n| 0.5 - 0.5 * Math.cos(2.0 * Math::PI * n / N_FFT) }
    end

    # Speaker embedding for 24 kHz mono samples.
    def embed(samples : Array(Float32)) : Array(Float32)
      x = mel(samples)
      raise ArgumentError.new("reference audio is too short for a speaker embedding") if x.rows < 2
      h = @first.forward(x)
      feats = [] of SimpleMatrix
      @blocks.each do |b|
        h = b.forward(h)
        feats << h
      end
      h = @mfa.forward(AudioNN.hcat(feats))
      pooled = attentive_pool(h)
      @fc.forward(pooled, 0, 0).data.dup
    end

    # Log-mel spectrogram, [frames, N_MELS].
    def mel(samples : Array(Float32)) : SimpleMatrix
      pad = (N_FFT - HOP) // 2
      n = samples.size
      raise ArgumentError.new("reference audio is too short") if n <= pad
      y = Array(Float64).new(n + 2 * pad) do |i|
        s = i - pad
        s = -s if s < 0
        s = 2 * (n - 1) - s if s >= n
        samples[s].to_f64
      end
      frames = (y.size - N_FFT) // HOP + 1
      bins = N_FFT // 2 + 1
      out = SimpleMatrix.new(frames, N_MELS)
      re = Array(Float64).new(N_FFT, 0.0)
      im = Array(Float64).new(N_FFT, 0.0)
      mag = Array(Float64).new(bins, 0.0)
      frames.times do |f|
        N_FFT.times do |i|
          re[i] = y[f * HOP + i] * @window[i]
          im[i] = 0.0
        end
        Qwen3TTSSpeakerEncoder.fft!(re, im)
        bins.times { |b| mag[b] = Math.sqrt(re[b] * re[b] + im[b] * im[b] + 1e-9) }
        N_MELS.times do |m|
          acc = 0.0
          row = m * bins
          bins.times { |b| acc += @mel_basis[row + b] * mag[b] }
          out.data[f * N_MELS + m] = Math.log(Math.max(acc, 1e-5)).to_f32
        end
      end
      out
    end

    # AttentiveStatisticsPooling: channel-wise attention over time from [x, mean, std], then the
    # attention-weighted mean and std. Returns [1, 2C].
    private def attentive_pool(h : SimpleMatrix) : SimpleMatrix
      t, c = h.rows, h.cols
      mean, std = stats(h, nil)
      ctx = SimpleMatrix.new(t, 3 * c)
      t.times do |r|
        base = r * 3 * c
        (ctx.data.to_unsafe + base).copy_from(h.data.to_unsafe + r.to_i64 * c, c)
        c.times do |i|
          ctx.data[base + c + i] = mean[i]
          ctx.data[base + 2 * c + i] = std[i]
        end
      end
      a = @asp_tdnn.forward(ctx)
      a.data.map! { |v| Math.tanh(v) }
      a = @asp_conv.forward(a, 0, 0) # [T, C]
      # softmax over time per channel
      c.times do |i|
        mx = -Float32::INFINITY
        t.times { |r| mx = Math.max(mx, a.data[r * c + i]) }
        sum = 0.0
        t.times { |r| e = Math.exp((a.data[r * c + i] - mx).to_f64); a.data[r * c + i] = e.to_f32; sum += e }
        t.times { |r| a.data[r * c + i] = (a.data[r * c + i] / sum).to_f32 }
      end
      m2, s2 = stats(h, a)
      res = SimpleMatrix.new(1, 2 * c)
      c.times do |i|
        res.data[i] = m2[i]
        res.data[c + i] = s2[i]
      end
      res
    end

    # Weighted mean and std over time (uniform 1/T weights when w is nil), std clamped at 1e-12.
    private def stats(h : SimpleMatrix, w : SimpleMatrix?) : {Array(Float32), Array(Float32)}
      t, c = h.rows, h.cols
      mean = Array(Float64).new(c, 0.0)
      t.times do |r|
        c.times do |i|
          wt = w ? w.data[r * c + i].to_f64 : 1.0 / t
          mean[i] += wt * h.data[r * c + i]
        end
      end
      var = Array(Float64).new(c, 0.0)
      t.times do |r|
        c.times do |i|
          wt = w ? w.data[r * c + i].to_f64 : 1.0 / t
          var[i] += wt * (h.data[r * c + i] - mean[i]) ** 2
        end
      end
      {mean.map(&.to_f32), var.map { |v| Math.sqrt(Math.max(v, 1e-12)).to_f32 }}
    end

    # In-place radix-2 complex FFT (size a power of two).
    def self.fft!(re : Array(Float64), im : Array(Float64)) : Nil
      n = re.size
      j = 0
      (1...n).each do |i|
        bit = n >> 1
        while j & bit != 0
          j ^= bit
          bit >>= 1
        end
        j |= bit
        if i < j
          re[i], re[j] = re[j], re[i]
          im[i], im[j] = im[j], im[i]
        end
      end
      len = 2
      while len <= n
        ang = -2.0 * Math::PI / len
        wr, wi = Math.cos(ang), Math.sin(ang)
        (0...n).step(len) do |i|
          cr, ci = 1.0, 0.0
          (len // 2).times do |k|
            a = i + k
            b = a + len // 2
            tr = re[b] * cr - im[b] * ci
            ti = re[b] * ci + im[b] * cr
            re[b] = re[a] - tr
            im[b] = im[a] - ti
            re[a] += tr
            im[a] += ti
            cr, ci = cr * wr - ci * wi, cr * wi + ci * wr
          end
        end
        len <<= 1
      end
    end

    # librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax) with its defaults: Slaney mel scale and
    # Slaney area normalization. Row-major [n_mels, n_fft/2 + 1].
    def self.slaney_mel(sr : Int32, n_fft : Int32, n_mels : Int32, fmin : Float64, fmax : Float64) : Array(Float32)
      bins = n_fft // 2 + 1
      fft_freqs = (0...bins).map { |i| i * (sr / 2.0) / (bins - 1) }
      lo, hi = hz_to_mel(fmin), hz_to_mel(fmax)
      mel_f = (0...n_mels + 2).map { |i| mel_to_hz(lo + (hi - lo) * i / (n_mels + 1)) }
      w = Array(Float32).new(n_mels * bins, 0.0_f32)
      n_mels.times do |m|
        f0, f1, f2 = mel_f[m], mel_f[m + 1], mel_f[m + 2]
        enorm = 2.0 / (f2 - f0)
        bins.times do |b|
          lower = (fft_freqs[b] - f0) / (f1 - f0)
          upper = (f2 - fft_freqs[b]) / (f2 - f1)
          w[m * bins + b] = (Math.max(0.0, Math.min(lower, upper)) * enorm).to_f32
        end
      end
      w
    end

    F_SP      = 200.0 / 3
    MIN_LOG_H = 1000.0
    MIN_LOG_M = MIN_LOG_H / F_SP
    LOGSTEP   = Math.log(6.4) / 27.0

    def self.hz_to_mel(f : Float64) : Float64
      f >= MIN_LOG_H ? MIN_LOG_M + Math.log(f / MIN_LOG_H) / LOGSTEP : f / F_SP
    end

    def self.mel_to_hz(m : Float64) : Float64
      m >= MIN_LOG_M ? MIN_LOG_H * Math.exp(LOGSTEP * (m - MIN_LOG_M)) : F_SP * m
    end
  end
end
