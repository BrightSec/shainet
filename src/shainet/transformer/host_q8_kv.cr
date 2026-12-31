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
