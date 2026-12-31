module SHAInet
  # Symmetric Int8 cache. Each token and head has its own FP32 scale,
  # applied once per score or weighted V row during attention.
  class HostQ8KV
    class Rows
      getter data = [] of Int8
      getter scales = [] of Float32

      def append(src : Pointer(Float32), width : Int32)
        peak = 0_f32
        width.times { |i| peak = Math.max(peak, src[i].abs) }
        @scales << peak / 127_f32
        inv = peak.zero? ? 0.0 : 127.0 / peak
        width.times { |i| @data << (src[i] * inv).round.to_i8 }
      end

      def truncate!(n, width)
        @data.truncate(0, n * width)
        @scales.truncate(0, n)
      end

      # Score eight consecutive unrotated queries together. Use SIMD lanes
      # for independent queries, not partial sums: the reduction order is
      # identical to token-at-a-time decode. Each query reads only its
      # causal prefix from the resulting score rows.
      def score8(q : Float32*, stride : Int32, width : Int32, visible : Int32, scores : Float32*, pitch : Int32)
        packed = uninitialized Float32[1024]
        width.times do |d|
          8.times { |r| packed[d * 8 + r] = q[r * stride + d] }
        end
        key = @data.to_unsafe
        visible.times do |j|
          sums = StaticArray(Float32, 8).new(0_f32)
          src = packed.to_unsafe
          width.times do |d|
            v = key[d].to_f32
            {% for i in 0...8 %}
              sums[{{ i }}] += src[{{ i }}] * v
            {% end %}
            src += 8
          end
          8.times { |r| scores[r * pitch + j] = sums[r] }
          key += width
        end
      end

      def copy
        rows = Rows.new
        rows.data.concat(@data)
        rows.scales.concat(@scales)
        rows
      end
    end

    getter keys : Array(Rows)
    getter values : Array(Rows)
    getter width : Int32

    def initialize(heads : Int32, @width)
      @keys = Array.new(heads) { Rows.new }
      @values = Array.new(heads) { Rows.new }
    end

    def size
      @keys.first.scales.size
    end

    def bytes : Int64
      2_i64 * @keys.size * size * (@width + sizeof(Float32))
    end

    def truncate!(n : Int32)
      @keys.each(&.truncate!(n, @width))
      @values.each(&.truncate!(n, @width))
    end

    def copy
      result = HostQ8KV.new(@keys.size, @width)
      @keys.size.times do |i|
        result.keys[i] = @keys[i].copy
        result.values[i] = @values[i].copy
      end
      result
    end
  end
end
