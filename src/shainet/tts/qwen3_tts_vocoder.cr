require "json"

module SHAInet
  # The Qwen3-TTS 12 Hz speech-tokenizer decoder: 16-group code frames -> 24 kHz mono samples.
  # A port of Qwen3TTSTokenizerV2Decoder (qwen_tts/core/tokenizer_12hz), checked against it in
  # fp32 on CPU.
  #
  # Pipeline per chunk of frames, activations time-major [T, C]:
  #   RVQ decode   sum of 16 codebook rows, each pre-multiplied by its quantizer's output_proj
  #   pre_conv     causal conv k3, 512 -> 1024
  #   transformer  input_proj 1024 -> 512, 8 layers (RoPE, causal sliding window 72, layer scale,
  #                SwiGLU), norm, output_proj 512 -> 1024
  #   upsample     2x (transposed conv k2 s2 + ConvNeXt block)
  #   decoder      conv k7 1024 -> 1536, 4 blocks (SnakeBeta, transposed conv by 8/5/4/3, three
  #                dilated residual units), SnakeBeta, conv k7 -> 1, clamp to [-1, 1]
  # 2 * 2 * 8 * 5 * 4 * 3 = 1920 samples per frame.
  #
  # Convolutions run as im2col + SGEMM in time chunks, so the column buffer stays bounded at the
  # 161K-sample end of the pipeline.
  class Qwen3TTSVocoder
    getter sample_rate : Int32
    getter samples_per_frame : Int32
    getter num_groups : Int32

    # Causal Conv1d (left pad (k-1)*dilation, as Qwen3TTSTokenizerV2CausalConvNet at stride 1).
    # Weight is kept im2col-ready: [k * cin, cout], row j*cin + ci holds torch weight[co, ci, j].
    class Conv
      getter cin : Int32
      getter cout : Int32
      getter k : Int32
      getter dilation : Int32
      getter w : Array(Float32)
      getter b : Array(Float32)

      def initialize(sf : SafeTensors::File, prefix : String, @dilation : Int32 = 1)
        info = sf.tensors["#{prefix}.weight"]
        @cout, @cin, @k = info.shape[0].to_i32, info.shape[1].to_i32, info.shape[2].to_i32
        raw = sf.read_f32("#{prefix}.weight")
        @w = Array(Float32).new(@k * @cin * @cout, 0.0_f32)
        @cout.times do |co|
          @cin.times do |ci|
            @k.times { |j| @w[(j * @cin + ci) * @cout + co] = raw[(co * @cin + ci) * @k + j] }
          end
        end
        @b = sf.read_f32("#{prefix}.bias")
      end

      def forward(x : SimpleMatrix) : SimpleMatrix
        raise ArgumentError.new("conv expects #{@cin} channels, got #{x.cols}") unless x.cols == @cin
        t = x.rows
        y = SimpleMatrix.new(t, @cout)
        pad = (@k - 1) * @dilation
        if @k == 1
          Qwen3TTSVocoder.gemm(x.data.to_unsafe, @w.to_unsafe, y.data.to_unsafe, t, @cout, @cin)
        else
          width = @k * @cin
          chunk = Math.max(1, COL_FLOATS // width)
          col = Array(Float32).new(Math.min(chunk, t) * width, 0.0_f32)
          src = x.data.to_unsafe
          (0...t).step(chunk) do |t0|
            n = Math.min(chunk, t - t0)
            n.times do |r|
              @k.times do |j|
                dst = col.to_unsafe + r.to_i64 * width + j * @cin
                s = t0 + r + j * @dilation - pad
                if s >= 0
                  dst.copy_from(src + s.to_i64 * @cin, @cin)
                else
                  dst.clear(@cin)
                end
              end
            end
            Qwen3TTSVocoder.gemm(col.to_unsafe, @w.to_unsafe, y.data.to_unsafe + t0.to_i64 * @cout, n, @cout, width)
          end
        end
        Qwen3TTSVocoder.add_bias!(y, @b)
        y
      end
    end

    # ConvTranspose1d with stride s and the right side trimmed by k - s (CausalTransConvNet), so
    # T frames become T * s. Weight [cin, k * cout], column j*cout + co holds torch weight[ci, co, j].
    class TransConv
      getter cin : Int32
      getter cout : Int32
      getter k : Int32
      getter stride : Int32
      getter w : Array(Float32)
      getter b : Array(Float32)

      def initialize(sf : SafeTensors::File, prefix : String, @stride : Int32)
        info = sf.tensors["#{prefix}.weight"]
        @cin, @cout, @k = info.shape[0].to_i32, info.shape[1].to_i32, info.shape[2].to_i32
        raw = sf.read_f32("#{prefix}.weight")
        @w = Array(Float32).new(@cin * @k * @cout, 0.0_f32)
        @cin.times do |ci|
          @cout.times do |co|
            @k.times { |j| @w[ci * @k * @cout + j * @cout + co] = raw[(ci * @cout + co) * @k + j] }
          end
        end
        @b = sf.read_f32("#{prefix}.bias")
      end

      def forward(x : SimpleMatrix) : SimpleMatrix
        t = x.rows
        len = t * @stride
        y = SimpleMatrix.new(len, @cout)
        width = @k * @cout
        chunk = Math.max(1, COL_FLOATS // width)
        part = Array(Float32).new(Math.min(chunk, t) * width, 0.0_f32)
        yd = y.data
        (0...t).step(chunk) do |t0|
          n = Math.min(chunk, t - t0)
          Qwen3TTSVocoder.gemm(x.data.to_unsafe + t0.to_i64 * @cin, @w.to_unsafe, part.to_unsafe, n, width, @cin)
          n.times do |r|
            @k.times do |j|
              p = (t0 + r) * @stride + j
              next if p >= len
              base = p * @cout
              off = r * width + j * @cout
              @cout.times { |co| yd[base + co] += part[off + co] }
            end
          end
        end
        Qwen3TTSVocoder.add_bias!(y, @b)
        y
      end
    end

    # x + 1/(exp(beta) + 1e-9) * sin(x * exp(alpha))^2, per channel.
    class SnakeBeta
      @alpha : Array(Float32)
      @inv_beta : Array(Float32)

      def initialize(sf : SafeTensors::File, prefix : String)
        @alpha = sf.read_f32("#{prefix}.alpha").map { |v| Math.exp(v) }
        @inv_beta = sf.read_f32("#{prefix}.beta").map { |v| (1.0 / (Math.exp(v.to_f64) + 1e-9)).to_f32 }
      end

      def forward!(x : SimpleMatrix) : SimpleMatrix
        c = x.cols
        d = x.data
        x.rows.times do |r|
          base = r * c
          c.times do |i|
            v = d[base + i]
            s = Math.sin(v * @alpha[i])
            d[base + i] = v + @inv_beta[i] * s * s
          end
        end
        x
      end
    end

    class ResidualUnit
      @act1 : SnakeBeta
      @conv1 : Conv
      @act2 : SnakeBeta
      @conv2 : Conv

      def initialize(sf : SafeTensors::File, prefix : String, dilation : Int32)
        @act1 = SnakeBeta.new(sf, "#{prefix}.act1")
        @conv1 = Conv.new(sf, "#{prefix}.conv1.conv", dilation)
        @act2 = SnakeBeta.new(sf, "#{prefix}.act2")
        @conv2 = Conv.new(sf, "#{prefix}.conv2.conv")
      end

      def forward(x : SimpleMatrix) : SimpleMatrix
        h = @act1.forward!(x.clone)
        h = @conv2.forward(@act2.forward!(@conv1.forward(h)))
        Qwen3TTSVocoder.add!(h, x)
      end
    end

    # Depthwise causal conv k7 -> LayerNorm -> Linear 4x -> GELU -> Linear -> gamma, residual.
    class ConvNeXt
      @dw_w : Array(Float32)
      @dw_b : Array(Float32)
      @dw_k : Int32
      @norm_w : Array(Float32)
      @norm_b : Array(Float32)
      @pw1 : SimpleMatrix
      @pw1_b : Array(Float32)
      @pw2 : SimpleMatrix
      @pw2_b : Array(Float32)
      @gamma : Array(Float32)

      def initialize(sf : SafeTensors::File, prefix : String)
        @dw_w = sf.read_f32("#{prefix}.dwconv.conv.weight") # [C, 1, K]
        @dw_b = sf.read_f32("#{prefix}.dwconv.conv.bias")
        @dw_k = sf.tensors["#{prefix}.dwconv.conv.weight"].shape[2].to_i32
        @norm_w = sf.read_f32("#{prefix}.norm.weight")
        @norm_b = sf.read_f32("#{prefix}.norm.bias")
        @pw1 = sf.read_matrix("#{prefix}.pwconv1.weight").transpose
        @pw1_b = sf.read_f32("#{prefix}.pwconv1.bias")
        @pw2 = sf.read_matrix("#{prefix}.pwconv2.weight").transpose
        @pw2_b = sf.read_f32("#{prefix}.pwconv2.bias")
        @gamma = sf.read_f32("#{prefix}.gamma")
      end

      def forward(x : SimpleMatrix) : SimpleMatrix
        t, c, k = x.rows, x.cols, @dw_k
        h = SimpleMatrix.new(t, c)
        xd, hd = x.data, h.data
        t.times do |r|
          c.times do |ch|
            acc = @dw_b[ch]
            k.times do |j|
              s = r + j - (k - 1)
              acc += @dw_w[ch * k + j] * xd[s * c + ch] if s >= 0
            end
            hd[r * c + ch] = acc
          end
        end
        t.times do |r|
          base = r * c
          mean = 0.0
          c.times { |i| mean += hd[base + i] }
          mean /= c
          var = 0.0
          c.times { |i| var += (hd[base + i] - mean) ** 2 }
          inv = 1.0 / Math.sqrt(var / c + 1e-6)
          c.times { |i| hd[base + i] = ((hd[base + i] - mean) * inv * @norm_w[i] + @norm_b[i]).to_f32 }
        end
        u = Qwen3TTSVocoder.linear(h, @pw1, @pw1_b)
        u.data.map! { |v| (0.5 * v * (1.0 + Math.erf(v / Math.sqrt(2.0)))).to_f32 }
        o = Qwen3TTSVocoder.linear(u, @pw2, @pw2_b)
        od = o.data
        t.times { |r| c.times { |i| od[r * c + i] = xd[r * c + i] + @gamma[i] * od[r * c + i] } }
        o
      end
    end

    class DecoderBlock
      @snake : SnakeBeta
      @up : TransConv
      @units : Array(ResidualUnit)

      def initialize(sf : SafeTensors::File, prefix : String, rate : Int32)
        @snake = SnakeBeta.new(sf, "#{prefix}.block.0")
        @up = TransConv.new(sf, "#{prefix}.block.1.conv", rate)
        @units = [1, 3, 9].map_with_index { |d, i| ResidualUnit.new(sf, "#{prefix}.block.#{i + 2}", d) }
      end

      def forward(x : SimpleMatrix) : SimpleMatrix
        h = @up.forward(@snake.forward!(x.clone))
        @units.each { |u| h = u.forward(h) }
        h
      end
    end

    # One pre-transformer layer. All weights are [in, out] for x * W.
    class TLayer
      @norm1 : Array(Float32)
      @norm2 : Array(Float32)
      @wq : SimpleMatrix
      @wk : SimpleMatrix
      @wv : SimpleMatrix
      @wo : SimpleMatrix
      @wg : SimpleMatrix
      @wu : SimpleMatrix
      @wd : SimpleMatrix
      @attn_scale : Array(Float32)
      @mlp_scale : Array(Float32)

      def initialize(sf : SafeTensors::File, p : String)
        @norm1 = sf.read_f32("#{p}.input_layernorm.weight")
        @norm2 = sf.read_f32("#{p}.post_attention_layernorm.weight")
        @wq = sf.read_matrix("#{p}.self_attn.q_proj.weight").transpose
        @wk = sf.read_matrix("#{p}.self_attn.k_proj.weight").transpose
        @wv = sf.read_matrix("#{p}.self_attn.v_proj.weight").transpose
        @wo = sf.read_matrix("#{p}.self_attn.o_proj.weight").transpose
        @wg = sf.read_matrix("#{p}.mlp.gate_proj.weight").transpose
        @wu = sf.read_matrix("#{p}.mlp.up_proj.weight").transpose
        @wd = sf.read_matrix("#{p}.mlp.down_proj.weight").transpose
        @attn_scale = sf.read_f32("#{p}.self_attn_layer_scale.scale")
        @mlp_scale = sf.read_f32("#{p}.mlp_layer_scale.scale")
      end

      def forward!(h : SimpleMatrix, heads : Int32, head_dim : Int32, window : Int32, eps : Float64,
                   cos : Array(Float32), sin : Array(Float32)) : Nil
        t = h.rows
        n = Qwen3TTSVocoder.rms_norm(h, @norm1, eps)
        q = Qwen3TTSVocoder.linear(n, @wq)
        k = Qwen3TTSVocoder.linear(n, @wk)
        v = Qwen3TTSVocoder.linear(n, @wv)
        Qwen3TTSVocoder.rope!(q, heads, head_dim, cos, sin)
        Qwen3TTSVocoder.rope!(k, heads, head_dim, cos, sin)
        a = SimpleMatrix.new(t, heads * head_dim)
        scale = 1.0 / Math.sqrt(head_dim.to_f64)
        w = Array(Float64).new(window, 0.0)
        qd, kd, vd, ad = q.data, k.data, v.data, a.data
        qw = heads * head_dim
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
        Qwen3TTSVocoder.add_scaled!(h, Qwen3TTSVocoder.linear(a, @wo), @attn_scale)
        n = Qwen3TTSVocoder.rms_norm(h, @norm2, eps)
        g = Qwen3TTSVocoder.linear(n, @wg)
        u = Qwen3TTSVocoder.linear(n, @wu)
        gd, ud = g.data, u.data
        gd.size.times { |i| x = gd[i]; gd[i] = x / (1.0_f32 + Math.exp(-x)) * ud[i] }
        Qwen3TTSVocoder.add_scaled!(h, Qwen3TTSVocoder.linear(g, @wd), @mlp_scale)
      end
    end

    # Column buffer bound for im2col, in floats (64 MB).
    COL_FLOATS = 16 * 1024 * 1024

    @tables : Array(SimpleMatrix) # per code group: codebook rows times output_proj, [codebook, codebook_dim]
    @pre_conv : Conv
    @in_proj : SimpleMatrix
    @in_proj_b : Array(Float32)
    @layers : Array(TLayer)
    @final_norm : Array(Float32)
    @out_proj : SimpleMatrix
    @out_proj_b : Array(Float32)
    @upsample : Array({TransConv, ConvNeXt})
    @conv_in : Conv
    @blocks : Array(DecoderBlock)
    @snake_out : SnakeBeta
    @conv_out : Conv
    @heads : Int32
    @head_dim : Int32
    @window : Int32
    @eps : Float64
    @rope_theta : Float64

    # `dir` is the speech_tokenizer directory of a Qwen3-TTS checkpoint.
    def self.load(dir : String) : Qwen3TTSVocoder
      new(dir)
    end

    def initialize(dir : String)
      cfg = JSON.parse(File.read(File.join(dir, "config.json")))
      raise ArgumentError.new("#{dir} is not a Qwen3-TTS 12Hz speech tokenizer") unless cfg["model_type"]?.try(&.as_s?) == "qwen3_tts_tokenizer_12hz"
      c = cfg["decoder_config"]
      @sample_rate = cfg["output_sample_rate"].as_i
      @num_groups = c["num_quantizers"].as_i
      @heads = c["num_attention_heads"].as_i
      @head_dim = c["head_dim"].as_i
      @window = c["sliding_window"].as_i
      @eps = c["rms_norm_eps"].as_f
      @rope_theta = c["rope_theta"].as_f? || c["rope_theta"].as_i.to_f
      rates = c["upsample_rates"].as_a.map(&.as_i)
      ratios = c["upsampling_ratios"].as_a.map(&.as_i)
      @samples_per_frame = (rates + ratios).product
      semantic = c["num_semantic_quantizers"]?.try(&.as_i) || 1

      sf = SafeTensors::File.new(File.join(dir, "model.safetensors"))
      begin
        p = "decoder"
        first = codebook_tables(sf, "#{p}.quantizer.rvq_first", semantic)
        rest = codebook_tables(sf, "#{p}.quantizer.rvq_rest", @num_groups - semantic)
        @tables = first + rest
        @pre_conv = Conv.new(sf, "#{p}.pre_conv.conv")
        tp = "#{p}.pre_transformer"
        @in_proj = sf.read_matrix("#{tp}.input_proj.weight").transpose
        @in_proj_b = sf.read_f32("#{tp}.input_proj.bias")
        @layers = (0...c["num_hidden_layers"].as_i).map { |i| TLayer.new(sf, "#{tp}.layers.#{i}") }
        @final_norm = sf.read_f32("#{tp}.norm.weight")
        @out_proj = sf.read_matrix("#{tp}.output_proj.weight").transpose
        @out_proj_b = sf.read_f32("#{tp}.output_proj.bias")
        @upsample = ratios.map_with_index do |f, i|
          {TransConv.new(sf, "#{p}.upsample.#{i}.0.conv", f), ConvNeXt.new(sf, "#{p}.upsample.#{i}.1")}
        end
        @conv_in = Conv.new(sf, "#{p}.decoder.0.conv")
        @blocks = rates.map_with_index { |r, i| DecoderBlock.new(sf, "#{p}.decoder.#{i + 1}", r) }
        @snake_out = SnakeBeta.new(sf, "#{p}.decoder.#{rates.size + 1}")
        @conv_out = Conv.new(sf, "#{p}.decoder.#{rates.size + 2}.conv")
      ensure
        sf.close
      end
    end

    # Codebook i decodes to (embedding_sum / max(cluster_usage, 1e-5)) * output_proj. The projection
    # is linear and applied after the sum, so folding it into each table leaves a plain gather-sum.
    private def codebook_tables(sf : SafeTensors::File, prefix : String, n : Int32) : Array(SimpleMatrix)
      # output_proj is a k=1 Conv1d, [out, dim, 1]; as a matrix it is [dim, out].
      shape = sf.tensors["#{prefix}.output_proj.weight"].shape
      raw = sf.read_f32("#{prefix}.output_proj.weight")
      proj = SimpleMatrix.new(shape[1].to_i32, shape[0].to_i32)
      shape[0].times { |o| shape[1].times { |i| proj.data[i * shape[0] + o] = raw[o * shape[1] + i] } }
      (0...n).map do |i|
        cb = "#{prefix}.vq.layers.#{i}._codebook"
        emb = sf.read_matrix("#{cb}.embedding_sum")
        usage = sf.read_f32("#{cb}.cluster_usage")
        emb.rows.times do |r|
          inv = 1.0_f32 / Math.max(usage[r], 1e-5_f32)
          emb.cols.times { |c| emb.data[r * emb.cols + c] *= inv }
        end
        Qwen3TTSVocoder.linear(emb, proj)
      end
    end

    # Samples for `frames` (each num_groups codes), decoded in chunks of `chunk` frames with
    # `left_context` frames of overlap, as the reference's chunked_decode.
    def decode(frames : Array(Array(Int32)), chunk : Int32 = 300, left_context : Int32 = 25) : Array(Float32)
      res = [] of Float32
      start = 0
      while start < frames.size
        stop = Math.min(start + chunk, frames.size)
        ctx = start - left_context > 0 ? left_context : start
        wav = decode_chunk(frames[(start - ctx)...stop])
        res.concat(wav[(ctx * @samples_per_frame)..])
        start = stop
      end
      res
    end

    # One pass of the decoder over `frames`, returning frames.size * samples_per_frame samples.
    def decode_chunk(frames : Array(Array(Int32))) : Array(Float32)
      x = stages(frames) { }
      x.data.map { |v| v.clamp(-1.0_f32, 1.0_f32) }
    end

    # The decoder with each stage's output yielded as {name, [T, C]}: the check harness compares
    # them against the reference one by one.
    def stages(frames : Array(Array(Int32)), &) : SimpleMatrix
      t = frames.size
      dim = @tables[0].cols
      x = SimpleMatrix.new(t, dim)
      frames.each_with_index do |f, r|
        raise ArgumentError.new("frame #{r} has #{f.size} codes, expected #{@num_groups}") unless f.size == @num_groups
        f.each_with_index do |code, g|
          tb = @tables[g]
          src = Math.max(code, 0) * dim
          dim.times { |c| x.data[r * dim + c] += tb.data[src + c] }
        end
      end
      yield "quantizer", x
      x = @pre_conv.forward(x)
      yield "pre_conv", x
      x = transformer(x)
      yield "pre_transformer", x
      @upsample.each_with_index do |(up, cnx), i|
        x = cnx.forward(up.forward(x))
        yield "upsample#{i}", x
      end
      x = @conv_in.forward(x)
      yield "decoder0", x
      @blocks.each_with_index do |b, i|
        x = b.forward(x)
        yield "decoder#{i + 1}", x
      end
      x = @snake_out.forward!(x)
      yield "decoder#{@blocks.size + 1}", x
      x = @conv_out.forward(x)
      yield "decoder#{@blocks.size + 2}", x
      x
    end

    private def transformer(x : SimpleMatrix) : SimpleMatrix
      h = Qwen3TTSVocoder.linear(x, @in_proj, @in_proj_b)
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
      Qwen3TTSVocoder.linear(Qwen3TTSVocoder.rms_norm(h, @final_norm, @eps), @out_proj, @out_proj_b)
    end

    # --- host math ---

    def self.gemm(a : Pointer(Float32), b : Pointer(Float32), c : Pointer(Float32), m : Int32, n : Int32, k : Int32) : Nil
      return if CPUKernels.available? && CPUKernels.sgemm(a, b, c, m, n, k)
      m.times do |i|
        n.times do |j|
          acc = 0.0_f32
          k.times { |p| acc += a[i.to_i64 * k + p] * b[p.to_i64 * n + j] }
          c[i.to_i64 * n + j] = acc
        end
      end
    end

    def self.linear(x : SimpleMatrix, w : SimpleMatrix, b : Array(Float32)? = nil) : SimpleMatrix
      raise ArgumentError.new("linear #{x.rows}x#{x.cols} * #{w.rows}x#{w.cols}") unless x.cols == w.rows
      y = SimpleMatrix.new(x.rows, w.cols)
      gemm(x.data.to_unsafe, w.data.to_unsafe, y.data.to_unsafe, x.rows, w.cols, x.cols)
      add_bias!(y, b) if b
      y
    end

    def self.add_bias!(m : SimpleMatrix, b : Array(Float32)) : Nil
      c = m.cols
      d = m.data
      m.rows.times { |r| c.times { |i| d[r * c + i] += b[i] } }
    end

    def self.add!(a : SimpleMatrix, b : SimpleMatrix) : SimpleMatrix
      ad, bd = a.data, b.data
      ad.size.times { |i| ad[i] += bd[i] }
      a
    end

    def self.add_scaled!(h : SimpleMatrix, x : SimpleMatrix, scale : Array(Float32)) : Nil
      c = h.cols
      hd, xd = h.data, x.data
      h.rows.times { |r| c.times { |i| hd[r * c + i] += scale[i] * xd[r * c + i] } }
    end

    def self.rms_norm(x : SimpleMatrix, w : Array(Float32), eps : Float64) : SimpleMatrix
      c = x.cols
      y = SimpleMatrix.new(x.rows, c)
      xd, yd = x.data, y.data
      x.rows.times do |r|
        ss = 0.0
        c.times { |i| ss += xd[r * c + i].to_f64 ** 2 }
        inv = 1.0 / Math.sqrt(ss / c + eps)
        c.times { |i| yd[r * c + i] = (xd[r * c + i] * inv).to_f32 * w[i] }
      end
      y
    end

    # Rotate-half RoPE over each head of a [T, heads * head_dim] matrix.
    def self.rope!(x : SimpleMatrix, heads : Int32, head_dim : Int32, cos : Array(Float32), sin : Array(Float32)) : Nil
      half = head_dim // 2
      d = x.data
      w = x.cols
      x.rows.times do |pos|
        heads.times do |h|
          base = pos * w + h * head_dim
          half.times do |i|
            c = cos[pos * half + i]
            s = sin[pos * half + i]
            x1 = d[base + i]
            x2 = d[base + half + i]
            d[base + i] = x1 * c - x2 * s
            d[base + half + i] = x2 * c + x1 * s
          end
        end
      end
    end
  end
end
