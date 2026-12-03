module SHAInet
  # Host-side building blocks shared by the Qwen3-TTS speech encoder (Mimi) and speaker encoder
  # (ECAPA-TDNN). Activations are time-major [T, C] SimpleMatrix, as in Qwen3TTSVocoder.
  module AudioNN
    enum Pad
      Zero
      Reflect
      Replicate
    end

    # Column buffer bound for im2col, in floats (64 MB).
    COL_FLOATS = 16 * 1024 * 1024

    # Conv1d with explicit left/right padding, any stride and dilation. Weight is kept im2col-ready:
    # [k * cin, cout], row j*cin + ci holds torch weight[co, ci, j].
    class Conv1d
      getter cin : Int32
      getter cout : Int32
      getter k : Int32
      getter stride : Int32
      getter dilation : Int32
      @w : Array(Float32)
      @b : Array(Float32)?

      def initialize(sf : SafeTensors::File, prefix : String, @stride : Int32 = 1, @dilation : Int32 = 1)
        info = sf.tensors["#{prefix}.weight"]
        @cout, @cin, @k = info.shape[0].to_i32, info.shape[1].to_i32, info.shape[2].to_i32
        raw = sf.read_f32("#{prefix}.weight")
        @w = Array(Float32).new(@k * @cin * @cout, 0.0_f32)
        @cout.times do |co|
          @cin.times do |ci|
            @k.times { |j| @w[(j * @cin + ci) * @cout + co] = raw[(co * @cin + ci) * @k + j] }
          end
        end
        @b = sf.has_tensor?("#{prefix}.bias") ? sf.read_f32("#{prefix}.bias") : nil
      end

      # Effective kernel span with dilation.
      def span : Int32
        (@k - 1) * @dilation + 1
      end

      # PyTorch padding="same": the dilated span minus one, split left-heavy-right as torch does.
      def same_pads : {Int32, Int32}
        total = span - 1
        {total // 2, total - total // 2}
      end

      # Mimi's causal padding: span - stride on the left, plus whatever right padding makes the last
      # window complete (MimiConv1d._get_extra_padding_for_conv1d).
      def causal_pads(t : Int32) : {Int32, Int32}
        total = span - @stride
        n_frames = ((t - span + total).to_f64 / @stride + 1).ceil.to_i - 1
        ideal = n_frames * @stride + span - total
        {total, ideal - t}
      end

      def forward(x : SimpleMatrix, left : Int32, right : Int32, mode : Pad = Pad::Zero) : SimpleMatrix
        raise ArgumentError.new("conv expects #{@cin} channels, got #{x.cols}") unless x.cols == @cin
        t = x.rows
        out_t = (t + left + right - span) // @stride + 1
        y = SimpleMatrix.new(Math.max(out_t, 0), @cout)
        return y if out_t <= 0
        width = @k * @cin
        if @k == 1 && @stride == 1 && left == 0 && right == 0
          AudioNN.gemm(x.data.to_unsafe, @w.to_unsafe, y.data.to_unsafe, t, @cout, @cin)
        else
          chunk = Math.max(1, COL_FLOATS // width)
          col = Array(Float32).new(Math.min(chunk, out_t) * width, 0.0_f32)
          src = x.data.to_unsafe
          (0...out_t).step(chunk) do |o0|
            n = Math.min(chunk, out_t - o0)
            n.times do |r|
              @k.times do |j|
                dst = col.to_unsafe + r.to_i64 * width + j * @cin
                s = (o0 + r) * @stride + j * @dilation - left
                if s < 0 || s >= t
                  case mode
                  when Pad::Zero
                    dst.clear(@cin)
                    next
                  when Pad::Reflect
                    s = s < 0 ? -s : 2 * (t - 1) - s
                    s = s.clamp(0, t - 1)
                  when Pad::Replicate
                    s = s.clamp(0, t - 1)
                  end
                end
                dst.copy_from(src + s.to_i64 * @cin, @cin)
              end
            end
            AudioNN.gemm(col.to_unsafe, @w.to_unsafe, y.data.to_unsafe + o0.to_i64 * @cout, n, @cout, width)
          end
        end
        if b = @b
          AudioNN.add_bias!(y, b)
        end
        y
      end
    end

    def self.gemm(a : Pointer(Float32), b : Pointer(Float32), c : Pointer(Float32), m : Int32, n : Int32, k : Int32) : Nil
      Qwen3TTSVocoder.gemm(a, b, c, m, n, k)
    end

    def self.linear(x : SimpleMatrix, w : SimpleMatrix, b : Array(Float32)? = nil) : SimpleMatrix
      Qwen3TTSVocoder.linear(x, w, b)
    end

    def self.add_bias!(m : SimpleMatrix, b : Array(Float32)) : Nil
      Qwen3TTSVocoder.add_bias!(m, b)
    end

    def self.relu!(m : SimpleMatrix) : SimpleMatrix
      m.data.map! { |v| v > 0 ? v : 0.0_f32 }
      m
    end

    def self.elu!(m : SimpleMatrix) : SimpleMatrix
      m.data.map! { |v| v > 0 ? v : Math.exp(v) - 1.0_f32 }
      m
    end

    def self.gelu!(m : SimpleMatrix) : SimpleMatrix
      m.data.map! { |v| (0.5 * v * (1.0 + Math.erf(v / Math.sqrt(2.0)))).to_f32 }
      m
    end

    def self.layer_norm(x : SimpleMatrix, w : Array(Float32), b : Array(Float32), eps : Float64) : SimpleMatrix
      c = x.cols
      y = SimpleMatrix.new(x.rows, c)
      xd, yd = x.data, y.data
      x.rows.times do |r|
        base = r * c
        mean = 0.0
        c.times { |i| mean += xd[base + i] }
        mean /= c
        var = 0.0
        c.times { |i| var += (xd[base + i] - mean) ** 2 }
        inv = 1.0 / Math.sqrt(var / c + eps)
        c.times { |i| yd[base + i] = ((xd[base + i] - mean) * inv * w[i] + b[i]).to_f32 }
      end
      y
    end

    # Concatenate along channels: [T, a] ++ [T, b] -> [T, a + b].
    def self.hcat(parts : Array(SimpleMatrix)) : SimpleMatrix
      t = parts[0].rows
      width = parts.sum(&.cols)
      y = SimpleMatrix.new(t, width)
      off = 0
      parts.each do |p|
        t.times { |r| (y.data.to_unsafe + r.to_i64 * width + off).copy_from(p.data.to_unsafe + r.to_i64 * p.cols, p.cols) }
        off += p.cols
      end
      y
    end

    # Channels [c0, c0 + n) of a [T, C] matrix.
    def self.channels(x : SimpleMatrix, c0 : Int32, n : Int32) : SimpleMatrix
      y = SimpleMatrix.new(x.rows, n)
      x.rows.times { |r| (y.data.to_unsafe + r.to_i64 * n).copy_from(x.data.to_unsafe + r.to_i64 * x.cols + c0, n) }
      y
    end
  end
end
