require "wait_group"
require "./gguf_loader"
require "./native/iq_tables"
require "./cpu_kernels/dequant"
require "./cpu_kernels/iq"
require "./cpu_kernels/q8"

module SHAInet::CPUKernels
  private alias Type = GGUF::GGMLType

  def self.available? : Bool
    true
  end

  # GGUF::BLOCK_SIZE also includes formats for which there is no CPU decoder.
  def self.supported?(type : GGUF::GGMLType) : Bool
    case type
    when .f32?, .f16?, .bf16?, .nvfp4?, .q8_0?, .q2_k?, .q4_k?, .q5_k?, .q6_k?,
         .iq1_s?, .iq1_m?, .iq2_xxs?, .iq2_xs?, .iq2_s?, .iq3_xxs?, .iq3_s?, .iq4_nl?, .iq4_xs?
      true
    else
      false
    end
  end

  def self.dequant_iq4xs_row(w : Pointer(UInt8), out_ptr : Pointer(Float32), k : Int32) : Bool
    dequant_row(Type::IQ4_XS.value.to_i32, w, out_ptr, k)
  end

  def self.dequant_row(ggml_type : Int32, w : Pointer(UInt8), out_ptr : Pointer(Float32), k : Int32) : Bool
    type = Type.new(ggml_type.to_u32!)
    return false unless supported?(type)
    unpack(type, w, out_ptr, k) if k > 0
    true
  end

  # X[M,K] * W[N,K]^T. Decode each weight row once, sharing it across tokens.
  def self.gemv_any_host(ggml_type : Int32, w : Pointer(UInt8), x : Pointer(Float32),
                         y : Pointer(Float32), m : Int32, n : Int32, k : Int32) : Bool
    type = Type.new(ggml_type.to_u32!)
    return false unless supported?(type)
    return true if m <= 0 || n <= 0 || k <= 0
    bytes, values = GGUF::BLOCK_SIZE[type]
    stride = (k.to_i64 + values - 1) // values * bytes
    parallel(n, m.to_i64 * k) do |first, last|
      # Each worker owns its row until the range finishes. Avoid a heap
      # allocation per projection for common widths without caching pointers
      # across fibers or sizing a stack allocation from the model.
      scratch = uninitialized Float32[4096]
      weights = k <= scratch.size ? scratch.to_unsafe : Pointer(Float32).malloc(k)
      (first...last).each do |col|
        unpack(type, w + col * stride, weights, k)
        m.times do |row|
          y[row.to_i64 * n + col] = dot(x + row.to_i64 * k, weights, k)
        end
      end
    end
    true
  end

  def self.gemv_q4k(x : Pointer(Float32), w : Pointer(UInt8), y : Pointer(Float32),
                    m : Int32, n : Int32, k : Int32) : Bool
    gemv_k(Type::Q4_K, x, w, y, m, n, k)
  end

  def self.gemv_q6k(x : Pointer(Float32), w : Pointer(UInt8), y : Pointer(Float32),
                    m : Int32, n : Int32, k : Int32) : Bool
    gemv_k(Type::Q6_K, x, w, y, m, n, k)
  end

  # Independent lanes let LLVM vectorize without reassociating fp32 additions.
  private def self.dot(a : Float32*, b : Float32*, k : Int32) : Float32
    sums = StaticArray(Float32, 8).new(0_f32)
    i = 0
    while i <= k - 8
      {% for lane in 0...8 %}
        sums[{{ lane }}] += a[i &+ {{ lane }}] * b[i &+ {{ lane }}]
      {% end %}
      i &+= 8
    end
    sum = ((sums[0] + sums[4]) + (sums[1] + sums[5])) +
          ((sums[2] + sums[6]) + (sums[3] + sums[7]))
    while i < k
      sum += a[i] * b[i]
      i &+= 1
    end
    sum
  end

  # Row-major C[M,N] = A[M,K] * B[K,N]. Tile wide outputs even when M = 1.
  def self.sgemm(a : Pointer(Float32), b : Pointer(Float32), c : Pointer(Float32),
                 m : Int32, n : Int32, k : Int32) : Bool
    return true if m <= 0 || n <= 0
    tiles = (n - 1) // 256 + 1
    parallel(m * tiles, Math.min(n, 256).to_i64 * k) do |first, last|
      (first...last).each do |tile|
        row, col = tile.divmod(tiles)
        start = col * 256
        width = Math.min(256, n - start)
        dst = c + row.to_i64 * n + start
        dst.clear(width)
        src = a + row.to_i64 * k
        k.times do |i|
          scale = src[i]
          weights = b + i.to_i64 * n + start
          width.times { |j| dst[j] += scale * weights[j] }
        end
      end
    end
    true
  end

  # The default Crystal context can be single-threaded. Share a bounded
  # parallel context across calls without resizing the application's context.
  {% if Fiber.has_constant?("ExecutionContext") %}
    private WORKERS = (ENV["OMP_NUM_THREADS"]?.try(&.to_i?) || Fiber::ExecutionContext.default_workers_count).clamp(1, System.cpu_count)
    private POOL    = Fiber::ExecutionContext::Parallel.new("shainet-cpu", WORKERS)

    private def self.parallel(count : Int32, cost : Int64, &job : Int32, Int32 ->) : Nil
      # Avoid scheduling a whole pool for a short projection. Aim for at
      # least 32K scalar operations per worker, even with many output rows.
      workers = Math.min(WORKERS, count)
      if cost < 32768
        workers = Math.min(workers, cost * count // 32768).to_i32
      end
      if workers <= 1
        job.call(0, count)
        return
      end
      done = WaitGroup.new(workers)
      failure = Atomic(Exception?).new(nil)
      workers.times do |i|
        POOL.spawn do
          job.call((count.to_i64 * i // workers).to_i32, (count.to_i64 * (i + 1) // workers).to_i32)
        rescue ex
          failure.set(ex)
        ensure
          done.done
        end
      end
      done.wait
      if ex = failure.get
        raise ex
      end
    end
  {% else %}
    private def self.parallel(count : Int32, cost : Int64, &) : Nil
      yield 0, count
    end
  {% end %}
end
