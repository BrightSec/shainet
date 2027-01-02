require "wait_group"
require "./gguf_loader"
require "./native/iq_tables"
require "./cpu_kernels/dequant"
require "./cpu_kernels/projection"
require "./cpu_kernels/avx2"
require "./cpu_kernels/k_avx2"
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
    if m >= 64 && k.in?(256..12288) && k % 64 == 0 && (type.bf16? || type.nvfp4? || type.q8_0?)
      prefill_tiles(type, w, x, y, m, n, k, stride)
      return true
    end
    parallel(n, m.to_i64 * k) do |first, last|
      # Each worker owns its row until the range finishes. Avoid a heap
      # allocation per projection for common widths without caching pointers
      # across fibers or sizing a stack allocation from the model.
      scratch = uninitialized Float32[12288]
      weights = k <= scratch.size ? scratch.to_unsafe : Pointer(Float32).malloc(k)
      (first...last).each do |col|
        src = w + col * stride
        {% if flag?(:x86_64) && !flag?(:interpreted) && !flag?(:win32) %}
          if AVX2 && m == 1 && type.q8_0? && k % 32 == 0
            y[col] = dot_q8_0_avx2(x, src, k)
            next
          end
        {% end %}
        if m == 1 && type.bf16? && k % 8 == 0
          y[col] = dot_bf16(x, src, k)
          next
        end
        if type.nvfp4? && k % 64 == 0
          if m == 1
            y[col] = dot_nvfp4(x, src, k)
            next
          end
          unpack_nvfp4(src, weights, k)
        else
          unpack(type, src, weights, k)
        end
        project_rows(x, weights, y + col, m, n, k)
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
    sum = reduce8(sums)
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

  # A single Parallel context can give an entire burst of short jobs to one
  # scheduler. Each mailbox here wakes a distinct, otherwise sleeping thread.
  {% if Fiber.has_constant?("ExecutionContext") %}
    private WORKERS = (ENV["OMP_NUM_THREADS"]?.try(&.to_i?) || Fiber::ExecutionContext.default_workers_count).clamp(1, System.cpu_count)
    private LOCK    = Mutex.new
    @@pool = [] of Channel(Proc(Nil))
    # The fiber running its own share of a parallel job, so a nested call from it stays inline.
    # Keyed by fiber: a stale value left on a thread after a fiber moves never matches.
    @[ThreadLocal]
    @@nested : Fiber? = nil

    # Work (cost * count) below this runs on fewer threads. A spec lowers it to split every loop.
    class_property min_cost : Int64 = 131072_i64

    private def self.pool(size)
      LOCK.synchronize do
        # Publish a new array on growth: callers may still be dispatching
        # to the old one, so its backing store must not be reallocated.
        if size > @@pool.size
          larger = @@pool.dup
          (@@pool.size...size).each { |i| larger << start_worker(i) }
          @@pool = larger
        end
        @@pool
      end
    end

    private def self.start_worker(i)
      queue = Channel(Proc(Nil)).new(1)
      Fiber::ExecutionContext::Isolated.new("shainet-cpu-#{i}") do
        loop { queue.receive.call }
      end
      queue
    end

    # :nodoc:
    def self.parallel(count : Int32, cost : Int64, &job : Int32, Int32 ->) : Nil
      # Waking a thread is not worthwhile for very small projections.
      workers = Math.min(WORKERS, count)
      min = @@min_cost
      if cost < min
        workers = Math.min(workers, cost * count // min).to_i32
      end
      # A worker must not dispatch another job to its own mailbox.
      if workers <= 1 || @@nested == Fiber.current || Fiber::ExecutionContext.current?.is_a?(Fiber::ExecutionContext::Isolated)
        job.call(0, count)
        return
      end
      # Spread long projections across fast and slow cores without waiting
      # for the slowest fixed partition. Keep tiles large enough for locality.
      tile = Math.max((count - 1) // (workers * 8) + 1, (min // cost).to_i32.clamp(1, count))
      next_tile = Atomic(Int64).new(0)
      done = WaitGroup.new(workers)
      failure = Atomic(Exception?).new(nil)
      work = -> do
        begin
          loop do
            first = next_tile.add(tile.to_i64, :relaxed)
            break if first >= count
            job.call(first.to_i32, Math.min(first + tile, count).to_i32)
          end
        rescue ex
          failure.set(ex)
        ensure
          done.done
        end
      end
      pool = self.pool(workers - 1)
      (workers - 1).times { |i| pool[i].send(work) }
      outer = @@nested
      @@nested = Fiber.current
      begin
        work.call
      ensure
        @@nested = outer
      end
      Profile.measure("cpu.pool_wait") { done.wait }
      if ex = failure.get
        raise ex
      end
    end
  {% else %}
    # :nodoc:
    def self.parallel(count : Int32, cost : Int64, &) : Nil
      yield 0, count
    end
  {% end %}
end
