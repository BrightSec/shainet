module SHAInet::CPUKernels
  @[AlwaysInline]
  private def self.reduce8(sums : StaticArray(Float32, 8)) : Float32
    ((sums[0] + sums[4]) + (sums[1] + sums[5])) +
      ((sums[2] + sums[6]) + (sums[3] + sums[7]))
  end

  private def self.dot_bf16(x : Float32*, src : UInt8*, k : Int32) : Float32
    sums = StaticArray(Float32, 8).new(0_f32)
    (k // 8).times do
      {% for j in 0...8 %}
        sums[{{ j }}] += x[{{ j }}] * (u16(src + {{ 2 * j }}).to_u32 << 16).unsafe_as(Float32)
      {% end %}
      x += 8
      src += 16
    end
    reduce8(sums)
  end

  # One lookup per nibble, including its UE4M3 scale. The tensor-wide
  # scale is still applied once after the dot product.
  private NV_VALUES = Pointer(Float32).malloc(256 * 16) { |i| NV_SCALES[i >> 4] * FP4[i & 15] }

  private def self.dot_nvfp4(x : Float32*, src : UInt8*, k : Int32) : Float32
    {% if flag?(:x86_64) && !flag?(:interpreted) && !flag?(:win32) %}
      return dot_nvfp4_avx2(x, src, k) if AVX2
    {% end %}
    sums = StaticArray(Float32, 8).new(0_f32)
    (k // 64).times do
      4.times do |g|
        table = NV_VALUES + (src[g].to_i << 4)
        qs = src + 4 + g * 8
        {% for j in 0...8 %}
          sums[{{ j }}] += x[{{ j }}] * table[qs[{{ j }}] & 15]
        {% end %}
        {% for j in 0...8 %}
          sums[{{ j }}] += x[{{ 8 + j }}] * table[qs[{{ j }}] >> 4]
        {% end %}
        x += 16
      end
      src += 36
    end
    reduce8(sums)
  end

  private def self.unpack_nvfp4(src : UInt8*, dst : Float32*, k : Int32) : Nil
    (k // 64).times do
      4.times do |g|
        table = NV_VALUES + (src[g].to_i << 4)
        qs = src + 4 + g * 8
        8.times do |j|
          dst[j] = table[qs[j] & 15]
          dst[j + 8] = table[qs[j] >> 4]
        end
        dst += 16
      end
      src += 36
    end
  end
end
