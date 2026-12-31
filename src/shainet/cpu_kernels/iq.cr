module SHAInet::CPUKernels
  private IQ4_VALUES = StaticArray[-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

  @[AlwaysInline]
  private def self.nibble(p : UInt8*, i : Int32) : Int32
    ((p[i // 2] >> (4 * (i & 1))) & 15).to_i
  end

  private def self.unpack_iq4(qs : UInt8*, dst : Float32*, d : Float32) : Nil
    16.times do |i|
      dst[i] = d * IQ4_VALUES[qs[i] & 15]
      dst[i + 16] = d * IQ4_VALUES[qs[i] >> 4]
    end
  end

  @[AlwaysInline]
  private def self.signed_grid(grid : UInt8*, signs : UInt8, dst : Float32*, d : Float32, size : Int32) : Nil
    size.times do |i|
      dst[i] = (signs.bit(i) == 1 ? -d : d) * grid[i]
    end
  end

  # XXS packs four 7-bit sign selectors and a 4-bit scale into one word.
  # IQ2 interleaves those words with indices; IQ3 puts them all at the end.
  private def self.unpack_xxs(w : UInt8*, dst : Float32*, iq3 : Bool) : Nil
    d = half(w)
    8.times do |g|
      qs = w + 2 + g * 8
      aux = u32(iq3 ? w + 66 + 4 * g : qs + 4)
      scale = d * (0.5_f32 + (aux >> 28)) * (iq3 ? 0.5_f32 : 0.25_f32)
      4.times do |j|
        signs = KSIGNS_IQ2XS[(aux >> (7 * j)) & 127]
        if iq3
          signed_grid(IQ3XXS_GRID + 4 * qs[2 * j].to_i, signs, dst, scale, 4)
          signed_grid(IQ3XXS_GRID + 4 * qs[2 * j + 1].to_i, signs >> 4, dst + 4, scale, 4)
        else
          signed_grid(IQ2XXS_GRID + 8 * qs[j].to_i, signs, dst, scale, 8)
        end
        dst += 8
      end
    end
  end

  private def self.unpack_iq3s(w : UInt8*, dst : Float32*) : Nil
    d = half(w)
    8.times do |g|
      scale = d * (1 + 2 * nibble(w + 106, g))
      8.times do |j|
        index = w[2 + 8 * g + j].to_i | (w[66 + g].bit(j).to_i << 8)
        signs = w[74 + 4 * g + j // 2] >> (4 * (j % 2))
        signed_grid(IQ3S_GRID + index * 4, signs, dst, scale, 4)
        dst += 4
      end
    end
  end

  private def self.unpack_iq2(w : UInt8*, dst : Float32*, xs : Bool) : Nil
    d = half(w)
    scales = w + (xs ? 66 : 74)
    32.times do |j|
      scale = d * (0.5_f32 + nibble(scales, j // 2)) * 0.25_f32
      if xs
        code = u16(w + 2 + j * 2)
        grid = IQ2XS_GRID + 8 * (code & 511).to_i
        signs = KSIGNS_IQ2XS[code >> 9]
      else
        high = (w[66 + j // 4] >> (2 * (j % 4))) & 3
        grid = IQ2S_GRID + 8 * (w[2 + j].to_i | (high.to_i << 8))
        signs = w[34 + j]
      end
      signed_grid(grid, signs, dst, scale, 8)
      dst += 8
    end
  end

  @[AlwaysInline]
  private def self.iq1_grid(index : Int32, negative : Bool, dst : Float32*, scale : Float32) : Nil
    grid = IQ1S_GRID + 8 * index
    delta = negative ? -0.125_f32 : 0.125_f32
    8.times { |i| dst[i] = scale * (grid[i].to_i8! + delta) }
  end

  private def self.unpack_iq1s(w : UInt8*, dst : Float32*) : Nil
    d = half(w)
    8.times do |g|
      high = u16(w + 34 + 2 * g).to_i
      scale = d * (2 * ((high >> 12) & 7) + 1)
      4.times do |j|
        index = w[2 + g * 4 + j].to_i | (((high >> (3 * j)) & 7) << 8)
        iq1_grid(index, high.bit(15) == 1, dst, scale)
        dst += 8
      end
    end
  end

  private def self.unpack_iq1m(w : UInt8*, dst : Float32*) : Nil
    # The top nibble of each scale word contributes four bits to the fp16.
    bits = 0
    4.times { |i| bits |= (w[49 + 2 * i] >> 4).to_i << (4 * i) }
    d = HALF[bits]
    16.times do |g|
      scales = u16(w + 48 + (g // 4) * 2).to_i
      scale = d * (2 * ((scales >> (3 * (g % 4))) & 7) + 1)
      2.times do |j|
        i = 2 * g + j
        high = nibble(w + 32, i)
        index = w[i].to_i | ((high & 7) << 8)
        iq1_grid(index, high.bit(3) == 1, dst, scale)
        dst += 8
      end
    end
  end
end
