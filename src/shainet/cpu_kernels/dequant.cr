module SHAInet::CPUKernels
  # In particular for dense F16 rows, don't exponentiate per element.
  private HALF = Pointer(Float32).malloc(65536) { |i| HFLoader.half_to_f32(i.to_u16) }

  # GGML NVFP4: four UE4M3 scales followed by four groups of 16 E2M1
  # values. The GGUF tensor-wide multiplier is separate from these blocks.
  private FP4 = StaticArray[0_f32, 0.5_f32, 1_f32, 1.5_f32, 2_f32, 3_f32, 4_f32, 6_f32,
    0_f32, -0.5_f32, -1_f32, -1.5_f32, -2_f32, -3_f32, -4_f32, -6_f32]
  private NV_SCALES = Pointer(Float32).malloc(256) do |i|
    exponent = (i >> 3) & 15
    mantissa = i & 7
    if i == 127
      0_f32
    elsif exponent.zero?
      mantissa / 512_f32
    else
      (1_f32 + mantissa / 8_f32) * (2_f32 ** (exponent - 7))
    end
  end

  @[AlwaysInline]
  private def self.u16(p : UInt8*) : UInt16
    p[0].to_u16 | (p[1].to_u16 << 8)
  end

  @[AlwaysInline]
  private def self.u32(p : UInt8*) : UInt32
    u16(p).to_u32 | (u16(p + 2).to_u32 << 16)
  end

  @[AlwaysInline]
  private def self.half(p : UInt8*) : Float32
    HALF[u16(p)]
  end

  private def self.unpack(type : Type, w : UInt8*, dst : Float32*, k : Int32) : Nil
    case type
    when .f32?
      {% if flag?(:big_endian) %}
        k.times { |i| dst[i] = u32(w + i.to_i64 * 4).unsafe_as(Float32) }
      {% else %}
        dst.as(UInt8*).copy_from(w, k.to_i64 * 4)
      {% end %}
    when .f16?
      k.times { |i| dst[i] = half(w + i.to_i64 * 2) }
    when .bf16?
      k.times { |i| dst[i] = (u16(w + i.to_i64 * 2).to_u32 << 16).unsafe_as(Float32) }
    else
      bytes, values = GGUF::BLOCK_SIZE[type]
      blocks, tail = k.divmod(values)
      blocks.times do
        unpack_block(type, w, dst)
        w += bytes
        dst += values
      end
      # GGUF stores whole blocks even if the caller needs only a prefix.
      if tail > 0
        buf = uninitialized Float32[256]
        unpack_block(type, w, buf.to_unsafe)
        dst.copy_from(buf.to_unsafe, tail)
      end
    end
  end

  private def self.unpack_block(type : Type, w : UInt8*, dst : Float32*) : Nil
    case type
    when .nvfp4?
      4.times do |g|
        d = NV_SCALES[w[g]]
        8.times do |i|
          packed = w[4 + g * 8 + i]
          dst[g * 16 + i] = FP4[packed & 15] * d
          dst[g * 16 + 8 + i] = FP4[packed >> 4] * d
        end
      end
    when .q8_0?
      d = half(w)
      32.times { |i| dst[i] = d * w[i + 2].to_i8! }
    when .q2_k?
      d, dmin = half(w + 80), half(w + 82)
      16.times do |g|
        scale = d * (w[g] & 15)
        min = dmin * (w[g] >> 4)
        qs = w + 16 + (g // 8) * 32 + (g % 2) * 16
        shift = g & 6
        16.times { |i| dst[g * 16 + i] = scale * ((qs[i] >> shift) & 3) - min }
      end
    when .q4_k?
      unpack_q45(w, dst, false)
    when .q5_k?
      unpack_q45(w, dst, true)
    when .q6_k?
      d = half(w + 208)
      16.times do |g|
        scale = d * w[192 + g].to_i8!
        each_q6(w, g) do |i, q|
          dst[16 * g + i] = scale * (q - 32)
        end
      end
    when .iq4_nl?
      unpack_iq4(w + 2, dst, half(w))
    when .iq4_xs?
      d, high = half(w), u16(w + 2)
      8.times do |g|
        scale = nibble(w + 4, g) | (((high >> (2 * g)) & 3).to_i << 4)
        unpack_iq4(w + 8 + 16 * g, dst + 32 * g, d * (scale - 32))
      end
    when .iq3_xxs?, .iq2_xxs?
      unpack_xxs(w, dst, type.iq3_xxs?)
    when .iq3_s?
      unpack_iq3s(w, dst)
    when .iq2_xs?, .iq2_s?
      unpack_iq2(w, dst, type.iq2_xs?)
    when .iq1_s?
      unpack_iq1s(w, dst)
    when .iq1_m?
      unpack_iq1m(w, dst)
    else
      raise ArgumentError.new("Unsupported quantization: #{type}")
    end
  end

  # Q5_K adds a 32-byte bit plane before the Q4_K nibbles.
  @[AlwaysInline]
  private def self.unpack_q45(w : UInt8*, dst : Float32*, q5 : Bool) : Nil
    d, dmin = half(w), half(w + 2)
    8.times do |g|
      sc, mn = HFLoader.get_scale_min_k4_host(g, w + 4)
      scale = d * sc
      min = dmin * mn
      qs = w + (q5 ? 48 : 16) + (g // 2) * 32
      shift = (g % 2) * 4
      32.times do |i|
        q = (qs[i] >> shift) & 15
        q |= ((w[16 + i] >> g) & 1) << 4 if q5
        dst[g * 32 + i] = scale * q - min
      end
    end
  end

  # Each 128-value chunk has two low-nibble planes and one high-bit plane.
  # The fp32 decoder and integer dot use identical 16-value scale groups.
  @[AlwaysInline]
  private def self.each_q6(w : UInt8*, g : Int32, &)
    low = w + (g // 8) * 64 + (g & 3) * 16
    high = w + 128 + (g // 8) * 32 + (g & 1) * 16
    lo_shift, hi_shift = g & 4, g & 6
    16.times do |i|
      q = ((low[i] >> lo_shift) & 15) | (((high[i] >> hi_shift) & 3) << 4)
      yield i, q.to_i
    end
  end
end
