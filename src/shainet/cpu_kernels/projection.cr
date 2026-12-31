module SHAInet::CPUKernels
  @[AlwaysInline]
  private def self.project_rows(x, weights, y, m, n, k)
    row = 0
    {% if flag?(:x86_64) && !flag?(:interpreted) && !flag?(:win32) %}
      if AVX2 && k % 8 == 0
        while row <= m - 4
          dot4_avx2(x + row.to_i64 * k, weights, y + row.to_i64 * n, n, k)
          row += 4
        end
      end
    {% end %}
    while row < m
      y[row.to_i64 * n] = dot(x + row.to_i64 * k, weights, k)
      row += 1
    end
  end

  # Reuse a cache-sized slab of input activations across several output
  # columns. Keep the entire K reduction intact, including its lane order.
  # Cap both the activation and decoded-weight slabs at 192 KiB each.
  private TILE_FLOATS = 49152

  private def self.prefill_tiles(type, w, x, y, m, n, k, stride)
    cols = Math.min(16, TILE_FLOATS // k)
    rows = (TILE_FLOATS // k // 4) * 4
    parallel((n - 1) // cols + 1, m.to_i64 * k * cols) do |first, last|
      tile = uninitialized Float32[TILE_FLOATS]
      (first...last).each do |idx|
        start = idx * cols
        width = Math.min(n - start, cols)
        width.times do |j|
          src = w + (start + j) * stride
          dst = tile.to_unsafe + j * k
          type.nvfp4? ? unpack_nvfp4(src, dst, k) : unpack(type, src, dst, k)
        end
        (0...m).step(rows) do |r|
          count = Math.min(m - r, rows)
          j = 0
          {% if flag?(:x86_64) && !flag?(:interpreted) && !flag?(:win32) %}
            if AVX2
              while j + 1 < width
                weights = tile.to_unsafe + j * k
                row = r
                while row <= r + count - 4
                  dot4x2_avx2(x + row.to_i64 * k, weights, y + row.to_i64 * n + start + j, n, k)
                  row += 4
                end
                if row < r + count
                  2.times do |c|
                    project_rows(x + row.to_i64 * k, weights + c * k, y + row.to_i64 * n + start + j + c, r + count - row, n, k)
                  end
                end
                j += 2
              end
            end
          {% end %}
          (j...width).each do |col|
            project_rows(x + r.to_i64 * k, tile.to_unsafe + col * k, y + r.to_i64 * n + start + col, count, n, k)
          end
        end
      end
    end
  end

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
