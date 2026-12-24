require "./gguf_matrix"

module SHAInet
  # Owned separately from the mmap: CUDA cannot reliably register read-only file pages.
  class PinnedWeights
    getter ptr : Pointer(UInt8)
    getter bytes : UInt64

    def self.allocate_bytes(bytes : UInt64) : PinnedWeights?
      return if bytes.zero?
      if ptr = CUDA.try_malloc_host(bytes)
        new(ptr, bytes)
      end
    end

    private def initialize(@ptr, @bytes)
    end

    def finalize
      CUDA.free_host(@ptr.as(Pointer(Void)))
    end
  end

  # The routed experts of one MoE layer, held in a fixed number of device slots with the least
  # recently used one replaced on a miss.
  #
  # For a model whose experts do not all fit in VRAM (Qwen4-35B-A3B: 15 GB of experts on a 16 GB
  # card). Pinning whole layers on the device and streaming the others makes every streamed layer
  # miss on every token; spreading the same VRAM over all layers as caches lets routing locality do
  # the work, so after warm-up most tokens copy few or no experts.
  #
  # `parts` are the expert tensors ([gate, up, down]) as they sit in host memory: expert e's slice of
  # part p is `bytes` long at `host + e * bytes`. The device pools are part-major, like the GGUF
  # tensors, so the initial fill is one copy per part.
  class GGUFExpertCache
    record Part, rows : Int32, cols : Int32, type : GGUF::GGMLType, host : Pointer(UInt8), bytes : UInt64

    getter n_experts : Int32
    getter n_slots : Int32
    getter hits : UInt64 = 0_u64
    getter misses : UInt64 = 0_u64

    @pools : Array(Pointer(UInt8))
    @views : Array(Array(GGUFMatrix)) # [slot][part]
    @slot_of : Array(Int32)           # expert -> slot, -1 when not cached
    @owner : Array(Int32)             # slot -> expert
    @stamp : Array(UInt64)
    @clock = 0_u64
    @pinned : PinnedWeights?
    @pinned_parts = [] of Pointer(UInt8)
    @first_pinned : Int32

    def initialize(@parts : Array(Part), @n_experts : Int32, @n_slots : Int32, pin_count : Int32 = 0)
      raise ArgumentError.new("expert cache needs 1..#{@n_experts} slots, got #{@n_slots}") unless 1 <= @n_slots <= @n_experts
      raise ArgumentError.new("invalid pinned expert count") unless 0 <= pin_count <= @n_experts
      @first_pinned = @n_experts
      @pools = @parts.map do |p|
        ptr = Pointer(Void).null
        CUDA.malloc(pointerof(ptr), p.bytes * @n_slots)
        raise "expert cache: cudaMalloc of #{p.bytes * @n_slots} bytes failed" if ptr.null?
        ptr.as(Pointer(UInt8))
      end
      @views = Array.new(@n_slots) do |s|
        @parts.map_with_index { |p, i| GGUFMatrix.from_pool(p.rows, p.cols, p.type, @pools[i] + s.to_u64 * p.bytes, p.bytes) }
      end
      # Experts 0...n_slots start resident: one contiguous copy per part.
      @parts.each_with_index do |p, i|
        CUDA.memcpy(@pools[i].as(Pointer(Void)), p.host.as(Pointer(Void)), p.bytes * @n_slots, CUDA::MemcpyKind::HostToDevice)
      end
      @slot_of = Array(Int32).new(@n_experts) { |e| e < @n_slots ? e : -1 }
      @owner = Array(Int32).new(@n_slots) { |s| s }
      @stamp = Array(UInt64).new(@n_slots, 0_u64)
      # Pin the high IDs first: the initial VRAM fill holds the low IDs. Both copies
      # are immutable, so a later LRU eviction never needs a device-to-host copy.
      if !full? && pin_count > 0 && (pin = PinnedWeights.allocate_bytes(@parts.sum(&.bytes) * pin_count))
        @pinned = pin
        @first_pinned -= pin_count
        dst = pin.ptr
        @parts.each do |p|
          @pinned_parts << dst
          dst.copy_from(p.host + @first_pinned.to_u64 * p.bytes, p.bytes * pin_count)
          dst += p.bytes * pin_count
        end
      end
    end

    def pinned_bytes : UInt64
      @pinned.try(&.bytes) || 0_u64
    end

    def device_bytes : UInt64
      @parts.sum(&.bytes) * @n_slots
    end

    def full? : Bool
      @n_slots == @n_experts
    end

    # The default stream orders the replacement after prior readers and before the new GEMVs.
    # A pinned source lets the CPU queue every part without waiting for each copy.
    def view(e : Int32, part : Int32) : GGUFMatrix
      s = @slot_of[e]
      if s < 0
        s = victim
        @slot_of[@owner[s]] = -1
        @parts.each_with_index do |p, i|
          dst = (@pools[i] + s.to_u64 * p.bytes).as(Pointer(Void))
          src = host_part(e, i).as(Pointer(Void))
          if e >= @first_pinned
            CUDA.memcpy_async(dst, src, p.bytes, CUDA::MemcpyKind::HostToDevice, Pointer(Void).null) ||
              raise "expert cache: asynchronous upload failed"
          else
            CUDA.memcpy(dst, src, p.bytes, CUDA::MemcpyKind::HostToDevice)
          end
        end
        @owner[s] = e
        @slot_of[e] = s
        @misses += 1
      elsif part == 0
        @hits += 1
      end
      @stamp[s] = (@clock += 1)
      @views[s][part]
    end

    def view_resident(e : Int32, part : Int32) : GGUFMatrix
      s = @slot_of[e]
      raise "expert #{e} is not resident" if s < 0
      @views[s][part]
    end

    # For a batched product (prefill): a cached expert's view, or, on a miss, the part staged into
    # GGUFMatrix's shared slot WITHOUT entering the cache. A prefill chunk touches nearly every
    # expert once, in index order, and admitting them all would cycle the LRU and evict exactly the
    # experts decode is about to need.
    def view_or_stage(e : Int32, part : Int32) : GGUFMatrix
      if (s = @slot_of[e]) >= 0
        @hits += 1 if part == 0
        @stamp[s] = (@clock += 1)
        return @views[s][part]
      end
      @streamed += 1 if part == 0
      p = @parts[part]
      Profile.measure("ffn.expert_stage") do
        GGUFMatrix.stage_host(p.rows, p.cols, p.type, host_part(e, part), p.bytes) ||
          raise "expert cache: could not stage #{p.bytes} bytes"
      end
    end

    getter streamed : UInt64 = 0_u64

    def part_type(part : Int32) : GGUF::GGMLType
      @parts[part].type
    end

    def part_bytes(part : Int32) : UInt64
      @parts[part].bytes
    end

    # Expert e's bytes of `part` in host memory.
    def host_part(e : Int32, part : Int32) : Pointer(UInt8)
      return @pinned_parts[part] + (e - @first_pinned).to_u64 * @parts[part].bytes if e >= @first_pinned
      @parts[part].host + e.to_u64 * @parts[part].bytes
    end

    # For a batched product that copies the uncached experts itself: the device bytes of part `part`
    # of expert e when it is cached (counted as a hit), else null (counted as streamed, not admitted).
    def batch_ptr(e : Int32, part : Int32) : Pointer(UInt8)
      if (s = @slot_of[e]) >= 0
        @hits += 1 if part == 0
        @stamp[s] = (@clock += 1)
        return @pools[part] + s.to_u64 * @parts[part].bytes
      end
      @streamed += 1 if part == 0
      Pointer(UInt8).null
    end

    private def victim : Int32
      best = 0
      @n_slots.times { |s| best = s if @stamp[s] < @stamp[best] }
      best
    end
  end

  # One part of one expert, resolved through its layer's GGUFExpertCache on every product.
  class GGUFCachedMatrix
    include QuantizedWeight

    getter rows : Int32
    getter cols : Int32

    getter cache : GGUFExpertCache

    getter expert : Int32
    getter part : Int32

    def initialize(@cache : GGUFExpertCache, @expert : Int32, @part : Int32, @rows : Int32, @cols : Int32)
    end

    # The device view now, loading the expert into the cache on a miss.
    def resolve : GGUFMatrix
      @cache.view(@expert, @part)
    end

    def ggml_type : GGUF::GGMLType
      @cache.part_type(@part)
    end

    def device_bytes : UInt64
      0_u64
    end

    def gemv(x : CudaMatrix) : CudaMatrix
      gemv_into(x, CudaMatrix.new(x.rows, @cols))
    end

    def gemv_into(x : CudaMatrix, result : CudaMatrix) : CudaMatrix
      w = x.rows > 1 ? @cache.view_or_stage(@expert, @part) : @cache.view(@expert, @part)
      w.gemv_into(x, result)
    end

    def free!
    end
  end
end
