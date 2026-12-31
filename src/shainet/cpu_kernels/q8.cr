module SHAInet::CPUKernels
  # :nodoc:
  def self.weighted_q8(values : Int8*, scales : Float32*, scores : Float32*, inv : Float32, dst : Float32*, rows : Int32, width : Int32) : Bool
    {% if flag?(:x86_64) && !flag?(:interpreted) && !flag?(:win32) %}
      if AVX2 && rows > 0 && width % 64 == 0
        rows.times { |i| scores[i] = scores[i] * inv * scales[i] }
        weighted_q8_avx2(values, scores, dst, rows, width)
        return true
      end
    {% end %}
    false
  end

  # Quantize activations once per token, never materializing fp32 weights.
  # Bound the activation working set per pass to roughly 384 KiB.
  private def self.gemv_k(type : Type, x : Float32*, w : UInt8*, y : Float32*,
                          m : Int32, n : Int32, k : Int32) : Bool
    return true if m <= 0 || n <= 0 || k <= 0
    if k % 256 != 0 || ENV["SHAINET_CPU_Q8"]?.try(&.starts_with?('0'))
      return gemv_any_host(type.value.to_i32, w, x, y, m, n, k)
    end
    {% if flag?(:x86_64) && !flag?(:interpreted) && !flag?(:win32) %}
      if AVX2
        project_k_avx2(type, x, w, y, m, n, k)
        return true
      end
    {% end %}

    blocks = k // 256
    stride = blocks.to_i64 * GGUF::BLOCK_SIZE[type][0]
    batch = (393216 // k).clamp(1, m)
    scales = Pointer(Float32).malloc(batch * blocks)
    quants = Pointer(Int8).malloc(batch * k)
    sums = Pointer(Int16).malloc(batch * blocks * 16)
    start = 0
    while start < m
      rows = Math.min(batch, m - start)
      parallel(rows * blocks, 256_i64) do |first, last|
        (first...last).each do |b|
          scales[b] = quantize(x + start.to_i64 * k + b * 256, quants + b * 256, sums + b * 16)
        end
      end
      parallel(n, rows.to_i64 * k) do |first, last|
        (first...last).each do |col|
          weights = w + col * stride
          rows.times do |r|
            d = scales + r * blocks
            q = quants + r * k
            s = sums + r * blocks * 16
            result = type.q4_k? ? dot_q4(weights, d, q, s, blocks) : dot_q6(weights, d, q, s, blocks)
            y[(start + r).to_i64 * n + col] = result
          end
        end
      end
      start += rows
    end
    true
  end

  private def self.quantize(x : Float32*, q : Int8*, sums : Int16*) : Float32
    max = 0_f32
    256.times { |i| max = Math.max(max, x[i].abs) }
    d = max / 127_f32
    inv = d > 0 ? 1_f32 / d : 0_f32
    16.times do |g|
      sum = 0
      16.times do |j|
        i = g * 16 + j
        v = (x[i] * inv).round(:ties_even).clamp(-128_f32, 127_f32).to_i8!
        q[i] = v
        sum += v
      end
      sums[g] = sum.to_i16
    end
    d
  end

  # Integer sums fit Int32 even for 256 products at the largest scale.
  # Fold the affine min term into two precomputed sums per 32-weight group.
  private def self.dot_q4(w : UInt8*, scales : Float32*, q : Int8*, sums : Int16*, blocks : Int32) : Float32
    result = 0_f32
    blocks.times do |b|
      main = min = 0
      4.times do |pair|
        qs = w + 16 + 32 * pair
        a = q + pair * 64
        low = high = 0
        32.times do |i|
          low &+= (qs[i] & 15).to_i &* a[i].to_i
          high &+= (qs[i] >> 4).to_i &* a[i &+ 32].to_i
        end
        s0, m0 = HFLoader.get_scale_min_k4_host(pair * 2, w + 4)
        s1, m1 = HFLoader.get_scale_min_k4_host(pair * 2 + 1, w + 4)
        main += low * s0 + high * s1
        g = pair * 4
        min += (sums[g].to_i + sums[g + 1]) * m0 + (sums[g + 2].to_i + sums[g + 3]) * m1
      end
      result += scales[b] * (half(w) * main - half(w + 2) * min)
      w += 144
      q += 256
      sums += 16
    end
    result
  end

  private def self.dot_q6(w : UInt8*, scales : Float32*, q : Int8*, sums : Int16*, blocks : Int32) : Float32
    result = 0_f32
    blocks.times do |b|
      main = 0
      16.times do |g|
        a = q + g * 16
        dot = 0
        each_q6(w, g) { |i, value| dot &+= value &* a[i].to_i }
        main += (dot - 32 * sums[g]) * w[192 + g].to_i8!
      end
      result += scales[b] * half(w + 208) * main
      w += 210
      q += 256
      sums += 16
    end
    result
  end
end
